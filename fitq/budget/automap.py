# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Morrowmake
"""Header-only deterministic FITQ 1.0 mixed-width allocator (``fitq plan`` / ``fitq quantize``).

Inspects ONLY ``config.json`` and ``*.safetensors`` headers (zero weight bytes loaded, zero GPU needed),
imports all canonical role rules from ``fitq.budget.rules``, solves via exact DP knapsack
(``fitq.budget.solve.dp`` + exact single/pair local polish), and delegates ALL VRAM / KV / disk /
conversion-resource calculations to ``fitq.budget.memory``:
  - Target by hardware-neutral VRAM + KV (``vram_gib``, ``cards``, ``context_tokens``, ``users``,
    ``kv_dtype``, ``reserve_gib``, ``drafter``), OR ``target_gb`` (on-disk GB), OR ``bpw`` (bits/weight).
  - Supports both ``alloc="fast"`` (header-only heuristic with ``L0``/``L_last`` soft floor and
    ``lm_head`` pinned to ``plain8``) and ``alloc="sensitivity"`` (real measured KL damage tables,
    unlocking ``lm_head`` across ``{t6, plain8}`` when a ``head`` curve is present).
  - Supports MoE-only ``prefer_speed=True`` (caps always-read non-expert layers at ``t6`` with mild
    active-read weight; refuses on dense models where read bytes are fixed at a given size).
  - Clean ``vision="omit"|"int8"|"exact"`` and ``mtp="omit"|"keep"`` sizing, keeping 1x on-disk
    ``int8row`` vision distinct from 2x BF16 expanded GPU VRAM under ``--include-vision-vram``,
    and accounting for multi-GPU replicated weights (``embed_tokens``, ``norms``, ``routers``, ``vision``).
"""
from __future__ import annotations

import dataclasses
import json
import math
import re
import struct
import sys
from collections import Counter
from pathlib import Path

from fitq.budget import memory as mem
from fitq.budget import rules, solve
from fitq.budget.rules import (
    OPTION2_LADDER,
    SENS_WIDTH_ALIAS as _SENS_WIDTH_ALIAS,
    WIDTH_BITS,
    WIDTH_CODE,
    WIDTH_MSE,
    WIDTH_ORDER,
)
from fitq.format.codes import LOWBIT_GATE_WEIGHTS, VALID_BITS, parse_bits
from fitq.format.hadamard import (
    TP_COL_SHARDED_SUFFIXES,
    TP_ROW_SHARDED_SUFFIXES,
    native_tp_compatibility,
    tp_safe_block,
    validate_tp_safe,
)

WIDTHMAP_FORMAT = "qf-widthmap/1"
ALLOCATION_SOURCE_FAST = "heuristic_no_sensitivity"
ALLOCATION_SOURCE_SENS = "sensitivity_measured"
ALLOCATION_SOURCE = ALLOCATION_SOURCE_FAST
VALID_VISION = ("omit", "int8", "exact")
VALID_MTP = ("keep", "omit")
VALID_EMBEDDING = ("int8row", "exact")
VALID_ALLOC = ("fast", "sensitivity")

# Mapping between automap widthmap spellings and fitq.budget.solve / damage.ORDER spellings
_TO_SOLVE_W: dict[str, str] = {
    "2": "2", "2.5": "2.5", "3": "3", "3.5": "3.5", "4": "4", "t5": "5", "t6": "6p", "8": "8",
}
_FROM_SOLVE_W: dict[str, str] = {v: k for k, v in _TO_SOLVE_W.items()}
# Intermediate fractional per-expert mean widths offered inside DP for skewed MoE units (exact half-bit sums)
_PE_FRAC_MEAN_WIDTHS: tuple[str, ...] = ("2.25", "2.75", "3.125", "3.25", "3.375", "3.75", "4.5")


def _width_bits(width: str) -> float:
    """Bit width of a canonical FITQ width string or fractional per-expert mean width string."""
    b = WIDTH_BITS.get(width)
    return float(b) if b is not None else float(width)


def _to_solve_w(width: str) -> str:
    return _TO_SOLVE_W.get(width, width)


def _from_solve_w(sw: str) -> str:
    return _FROM_SOLVE_W.get(sw, sw)

# Hardware-neutral role sensitivity weights:
#   - On MoE: always-read dense layers get high priority (amplified by (E / topk)^0.85).
#   - On dense (A1 fix): attention has mild priority over MLP (2.0 vs 1.0) with NO forced t6 floor,
#     allowing dense attention smoothly down to 3.5/4-bit so MLPs are never starved.
ROLE_IMPORTANCE_MOE: dict[str, float] = {
    "mixer": 8.0,
    "ple_proj": 8.0,
    "lm_head": 6.0,
    "attn": 5.2,
    "shared": 4.8,
    "linear_attn": 4.4,
    "mlp": 1.4,
    "experts": 1.0,
}
ROLE_IMPORTANCE_DENSE: dict[str, float] = {
    "mixer": 6.0,
    "ple_proj": 6.0,
    "lm_head": 4.0,
    "shared": 2.5,
    "attn": 2.0,
    "linear_attn": 1.8,
    "mlp": 1.0,
    "experts": 1.0,
}

_LAYER_RX = re.compile(r"^(.*layers\.(\d+)\.)(.+)$")
_PER_EXPERT_RX = re.compile(r"^(.*experts)\.(\d+)\.(gate|up|down|w1|w2|w3)(?:_proj)?\.weight$")


class AutoMapError(ValueError):
    """Hard refusal when auto width-map generation cannot satisfy the requested target."""


@dataclasses.dataclass(frozen=True)
class AllocUnit:
    uid: str
    layer: int
    role: str
    keys: tuple[str, ...]
    numel: int
    out_rows: int
    importance: float
    is_expert: bool = False
    passes: int = 1
    in_dim: int = 0
    is_col_sharded: bool = False

    @property
    def id(self) -> str:
        """Alias for ``fitq.budget.solve.dp`` compatibility."""
        return self.uid

    @property
    def scale_bytes(self) -> int:
        return self.out_rows * 2  # fp16 per-row scale

    def payload_bytes(self, width: str) -> float:
        return self.numel * (_width_bits(width) / 8.0)

    def storage_bytes(self, width: str) -> float:
        return self.payload_bytes(width) + self.scale_bytes


def nearest_valid_bits(bpw: float) -> int | float:
    """Return the nearest FITQ 1.0 trellis width in VALID_BITS to ``bpw``."""
    best = min(VALID_BITS, key=lambda b: (abs(float(b) - float(bpw)), float(b)))
    return int(best) if float(best).is_integer() else float(best)


def read_safetensors_headers(model_dir: Path) -> dict[str, dict]:
    """Read ONLY safetensors JSON headers from ``model_dir`` (zero weight bytes loaded)."""
    idx_path = model_dir / "model.safetensors.index.json"
    files: list[Path] = []
    if idx_path.is_file():
        idx = json.loads(idx_path.read_text(encoding="utf-8"))
        wmap = idx.get("weight_map")
        if isinstance(wmap, dict) and wmap:
            seen: set[str] = set()
            for fname in wmap.values():
                if fname not in seen:
                    seen.add(fname)
                    fp = model_dir / fname
                    if not fp.is_file():
                        raise AutoMapError(f"safetensors shard listed in index not found: {fp}")
                    files.append(fp)
    if not files:
        files = sorted(model_dir.glob("*.safetensors"))
    if not files:
        hdr_cache = model_dir / ".fitq_safetensors_headers.json"
        if hdr_cache.is_file():
            cached = json.loads(hdr_cache.read_text(encoding="utf-8"))
            tensors = cached.get("tensors") if isinstance(cached, dict) else None
            if isinstance(tensors, dict) and tensors:
                return tensors
        raise AutoMapError(f"no *.safetensors files found in {model_dir}")

    tensors: dict[str, dict] = {}
    for fp in files:
        with open(fp, "rb") as f:
            raw_len = f.read(8)
            if len(raw_len) < 8:
                raise AutoMapError(f"{fp}: truncated safetensors header")
            hdr_len = struct.unpack("<Q", raw_len)[0]
            hdr = json.loads(f.read(hdr_len).decode("utf-8"))
        for k, meta in hdr.items():
            if k == "__metadata__":
                continue
            shape = [int(d) for d in (meta.get("shape") or [])]
            dtype = str(meta.get("dtype") or "BF16")
            tensors[k] = {"shape": shape, "dtype": dtype}
    if not tensors:
        raise AutoMapError(f"no weight tensors found in safetensors headers of {model_dir}")
    return tensors


def _fallback_classify(name: str) -> tuple[str, str]:
    """Fallback role classifier when no ModelSettings file matches."""
    lo = name.lower()
    if mem.is_vision_name(name):
        return "vision", "exact"
    if lo.startswith(("mtp.", "language_model.mtp.")):
        return "mtp", "packed" if name.endswith(".weight") else "exact"
    if ".ple_embedding.ngram_embedding." in lo:
        return "table", rules.TABLE_DEFAULT
    if "embed_tokens" in lo or "wte" in lo or "word_embeddings" in lo or lo.endswith(".embed.weight"):
        return "embed", rules.EMBEDDING_DEFAULT
    if "lm_head" in lo or lo == "output.weight" or lo.endswith(".unembed.weight"):
        return "lm_head", rules.HEAD_FAST_DEFAULT
    if not name.endswith(".weight") and "experts" not in lo:
        return "other", "exact"
    if any(k in lo for k in (
        "layernorm", "rmsnorm", ".norm.", "q_norm", "k_norm",
        "kv_a_layernorm", "q_a_layernorm", "conv1d", "a_log", "dt_bias",
        "e_score_correction_bias", "dt_proj", "x_proj",
        "block_inject_weight", "hyper_connection_mixer",
    )):
        return "other", "exact"
    if re.search(r"(?:mlp|block_sparse_moe|feed_forward)\.(?:gate|router)\.weight$", lo):
        return "other", "exact"
    if "shared_expert_gate" in lo:
        return "other", "exact"
    if "experts" in lo:
        # Ignore quantization side-scale tensors in NVFP4/MXFP8/FP8 checkpoints
        if any(s in lo for s in ("_scale", ".scales", "scale_inv", "_amax")):
            return "quant_meta", "exact"
        return "experts", "packed"
    if any(s in lo for s in ("_scale", ".scales", "scale_inv", "_amax")):
        return "quant_meta", "exact"
    if "shared_expert" in lo:
        return "shared", "packed"
    if "hyper_connection" in lo and "input_mix" in lo:
        return "mixer", "packed"
    if ".ple." in lo and ("key_proj" in lo or "value_proj" in lo):
        return "ple_proj", "packed"
    if "linear_attn" in lo or "deltanet" in lo:
        if "in_proj_a" in lo or "in_proj_b" in lo:
            return "other", "exact"
        return "linear_attn", "packed"
    if any(k in lo for k in ("self_attn", "q_proj", "k_proj", "v_proj", "o_proj", "qkv_proj", "indexer")):
        return "attn", "packed"
    if any(k in lo for k in (".mlp.", "gate_proj", "up_proj", "down_proj", "gate_up_proj", "fc1", "fc2")):
        return "mlp", "packed"
    return "other", "exact"


def _map_settings_role(st_role: str) -> str:
    if st_role == "embedding":
        return "embed"
    if st_role == "head":
        return "lm_head"
    if st_role == "vision":
        return "vision"
    if st_role in ("mtp", "mtp_experts", "mtp_fc"):
        return "mtp"
    if st_role == "table":
        return "table"
    if st_role in ("attn", "indexer"):
        return "attn"
    if st_role == "linear_attn":
        return "linear_attn"
    if st_role == "shared":
        return "shared"
    if st_role == "mixer":
        return "mixer"
    if st_role == "ple_proj":
        return "ple_proj"
    if st_role == "mlp":
        return "mlp"
    if st_role == "experts":
        return "experts"
    return "other"


def _is_non16_or_tiny_2d(shape: list[int]) -> bool:
    """True when a 2D (or 3D expert) weight is too small (<16) or not 16-aligned for FITQ packed blocks."""
    if len(shape) == 2:
        return min(shape[0], shape[1]) < 16 or (shape[0] % 16 != 0) or (shape[1] % 16 != 0)
    if len(shape) == 3:
        return min(shape[1], shape[2]) < 16 or (shape[1] % 16 != 0) or (shape[2] % 16 != 0)
    return False


def _depth_multiplier(layer: int, n_layers: int) -> float:
    """Smooth U-shaped architectural sensitivity multiplier: protects first and last layers most."""
    if n_layers <= 1:
        return 1.0
    if layer == 0:
        return 2.6
    if layer == n_layers - 1:
        return 2.2
    if n_layers >= 4 and layer == 1:
        return 1.65
    if n_layers >= 6 and layer == n_layers - 2:
        return 1.45
    frac = layer / float(n_layers - 1)
    u_curve = 1.0 + 0.16 * ((2.0 * frac - 1.0) ** 2)
    early_boost = 0.25 * max(0.0, 1.0 - frac / 0.25)
    return u_curve + early_boost


def _extract_loop_passes(cfg: dict, st, n_layers: int) -> dict[int, int]:
    """Return {layer: pass_multiplicity} for looped architectures (e.g. inkling2_loop num_passes=3 on core_start..core_end)."""
    tc = st.text_config(cfg) if st is not None else (cfg.get("text_config") or cfg)
    lc = tc.get("loop_config") or {}
    ls = tc.get("loop_layer_index_start")
    if ls is None:
        ls = tc.get("core_start", lc.get("core_start"))
    le = tc.get("loop_layer_index_end")
    if le is None:
        le = tc.get("core_end", lc.get("core_end"))
    passes = tc.get("loop_num_passes")
    if passes is None:
        passes = tc.get("num_passes", lc.get("num_passes"))
    if ls is None or le is None or passes is None:
        return {}
    ls_i, le_i, p_i = int(ls), int(le), int(passes)
    if p_i <= 1 or not (0 <= ls_i < le_i <= n_layers):
        return {}
    return {l: p_i for l in range(ls_i, le_i)}


def _extract_has_history(cfg: dict, st, loop_passes: dict[int, int]) -> bool:
    """True when the architecture carries block-history states (looped or unlooped AttnRes)."""
    if loop_passes:
        return True
    tc = st.text_config(cfg) if st is not None else (cfg.get("text_config") or cfg)
    lc = tc.get("loop_config") or {}
    block = tc.get("n_layers_per_attn_res_block", lc.get("n_layers_per_attn_res_block"))
    return block is not None and not isinstance(block, bool) and int(block) >= 1


def _extract_loop_carry_mult(cfg: dict, st, n_layers: int, loop_passes: dict[int, int], hc_mult: int) -> int:
    """Compute exact carried-stream width multiplier W/D for looped or unlooped AttnRes models, else hc_mult."""
    tc = st.text_config(cfg) if st is not None else (cfg.get("text_config") or cfg)
    lc = tc.get("loop_config") or {}
    block = tc.get("n_layers_per_attn_res_block", lc.get("n_layers_per_attn_res_block"))
    if not loop_passes:
        if block is not None and not isinstance(block, bool) and int(block) >= 1 and n_layers >= 1:
            blk_i = int(block)
            final_blocks = (int(n_layers) + blk_i - 1) // blk_i
            return max(1, 1 + final_blocks)
        return max(1, int(hc_mult))
    ls = tc.get("loop_layer_index_start")
    if ls is None:
        ls = tc.get("core_start", lc.get("core_start"))
    le = tc.get("loop_layer_index_end")
    if le is None:
        le = tc.get("core_end", lc.get("core_end"))
    passes = tc.get("loop_num_passes")
    if passes is None:
        passes = tc.get("num_passes", lc.get("num_passes"))
    if ls is not None and le is not None and passes is not None and block is not None:
        ls_i, le_i, p_i, blk_i = int(ls), int(le), int(passes), int(block)
        if 0 < ls_i <= le_i <= n_layers and p_i >= 1 and blk_i >= 1:
            sched = (
                [(l, 0) for l in range(ls_i)]
                + [(l, p) for p in range(p_i) for l in range(ls_i, le_i)]
                + [(l, 0) for l in range(le_i, n_layers)]
            )
            counts = []
            nb = npre = nprev = 0
            for l, p in sched:
                if l == ls_i and p == 0:
                    npre = nb
                elif l == ls_i:
                    nprev, nb = nb - npre - 1, npre
                counts.append((nb, npre, nprev))
                nb += int(l % blk_i == 0)
            nbm = max(max((n for n, _, _ in counts), default=0), nb)
            total_slots = 1 + nbm + ((1 + npre + nprev + 1) if p_i > 1 else 0)
            return max(1, int(total_slots))
    return max(int(hc_mult), 9)


def _extract_moe_params(cfg: dict, st) -> tuple[int, int]:
    """Return (topk, n_experts) from ModelSettings/config.json; (0, 0) for dense models."""
    tc = st.text_config(cfg) if st is not None else (cfg.get("text_config") or cfg)
    n_exp = 0
    topk = 0
    if st is not None:
        n_exp = int(st.value(tc, "num_experts", 0) or 0)
        topk = int(st.value(tc, "experts_per_token", 0) or 0)
    if n_exp <= 0:
        for k in ("num_experts", "n_routed_experts", "num_local_experts", "moe_num_experts"):
            if tc.get(k):
                n_exp = int(tc[k])
                break
    if topk <= 0:
        for k in ("num_experts_per_tok", "experts_per_token", "top_k", "moe_top_k"):
            if tc.get(k):
                topk = int(tc[k])
                break
    return topk, n_exp


def _effective_weight_shape(name: str, shape: list[int], dtype: str, all_tensors: dict[str, dict] | None = None) -> list[int]:
    """Return logical weight shape for packed FP4/NVFP4/MXFP4 source tensors (U8/I8 packing 2 nibbles along last dim).

    Detects:
      - NVFP4: U8 + companion ``<name>_scale`` (F8_E4M3, block 1x16 => ``sc[-1] * 8 == shape[-1]``)
      - MXFP4: U8/I8 + companion ``<name>_scale`` or ``<base>.scale`` (U8/F8_E8M0, block 1x32 => ``sc[-1] * 16 == shape[-1]``)
    """
    if dtype.upper() in ("U8", "UINT8", "I8", "INT8") and len(shape) >= 2:
        lo = name.lower()
        if dtype.upper() in ("U8", "UINT8") and ("nvfp4" in lo or "fp4" in lo or "blocks" in lo):
            return [*shape[:-1], shape[-1] * 2]
        if all_tensors is not None:
            sc_cands = [f"{name}_scale"]
            if name.endswith(".weight"):
                sc_cands.append(name[:-len(".weight")] + ".scale")
            for sc_key in sc_cands:
                sc = all_tensors.get(sc_key)
                if sc is None:
                    continue
                sdt = str(sc.get("dtype", "")).upper()
                sc_shape = sc.get("shape") or []
                if len(sc_shape) != len(shape):
                    continue
                if sdt in ("F8_E4M3", "E4M3") and sc_shape[-1] * 8 == shape[-1]:
                    return [*shape[:-1], shape[-1] * 2]
                if sdt in ("U8", "UINT8", "F8_E8M0", "E8M0") and sc_shape[-1] * 16 == shape[-1]:
                    return [*shape[:-1], shape[-1] * 2]
    return list(shape)


def _is_quant_scale_sidecar(name: str, all_tensors: dict[str, dict] | None = None) -> bool:
    """True for FP8 / NVFP4 / MXFP4 / MXFP8 source checkpoint quantization scale/amax sidecar tensors."""
    lo = name.lower()
    if lo.endswith(".scale"):
        # Distinguish quantization sidecars (e.g. wkv.scale alongside wkv.weight) from genuine model parameters
        # (e.g. Ergo's post_attention_residual.scale / expert_output_norm.scale with no .weight sibling).
        if all_tensors is not None:
            return (name[:-len(".scale")] + ".weight") in all_tensors
        return True
    return lo.endswith((
        "_scale", "_scales", "_scale_inv", ".weight_scale", "_weight_scale",
        ".weight_scale_inv", ".input_scale", ".scale_inv", "_amax", ".amax",
        ".weight_scale_2", "_weight_scale_2", "_scale_2", "_outer_scale_denominator",
    ))


def inspect_model(model_dir: Path, model_settings: str | None = None) -> dict:
    """Inspect ``config.json`` + safetensors headers only and build allocation units & memory metadata."""
    model_dir = Path(model_dir)
    cfg_path = model_dir / "config.json"
    if not cfg_path.is_file():
        raise AutoMapError(f"{model_dir}: config.json not found")
    cfg = json.loads(cfg_path.read_text(encoding="utf-8"))
    tensors = read_safetensors_headers(model_dir)

    st = None
    try:
        from fitq.convert.settings import SettingsError, for_model
        st = for_model(model_dir, model_settings)
    except SettingsError:
        if model_settings is not None:
            raise
        st = None

    from fitq.convert.roles import PACKED_ROLES, UnknownRole
    from fitq.convert.widthmap import fused_kind

    total_params = 0
    fixed_text_non_head_bytes = 0.0
    replicated_text_vram_bytes = 0.0
    host_table_bytes = 0.0
    vision_bytes_exact = 0.0
    vision_bytes_int8 = 0.0
    vision_vram_bytes_int8 = 0.0
    mtp_bytes_keep = 0.0
    has_vision = False
    has_mtp = False
    has_table = False
    role_params: Counter[str] = Counter()
    layer_params: Counter[int] = Counter()
    max_linear_dim = 0

    embed_shape: list[int] | None = None
    embed_bytes_int8 = 0.0
    embed_bytes_exact = 0.0
    lm_head_shape: list[int] | None = None
    lm_head_key: str | None = None
    pinned_non16_exact: list[str] = []

    # dense_items[(layer, layer_pfx, local_mod)] = (role, key, numel, out_rows, in_dim)
    dense_items: dict[tuple[int, str, str], tuple[str, str, int, int, int]] = {}
    # expert_items[(layer, map_key)] = [numel, out_rows, n_exp_seen, in_dim]
    expert_items: dict[tuple[int, str], list[int]] = {}
    max_layer = -1

    for name, meta in sorted(tensors.items()):
        if _is_quant_scale_sidecar(name, tensors):
            continue
        raw_shape = meta["shape"]
        dtype = meta["dtype"]
        shape = _effective_weight_shape(name, raw_shape, dtype, tensors)
        numel = math.prod(shape) if shape else 0
        if numel <= 0:
            continue

        st_role = None
        st_kind = None
        if st is not None:
            try:
                st_role, st_kind = st.classify(name)
            except UnknownRole:
                st_role = None

        if st_role is not None:
            role = _map_settings_role(st_role)
            mappable = (st_role in PACKED_ROLES) and (st.layer_of(name) is not None)
            layer = st.layer_of(name)
            layer_pfx = st.layer_prefix(layer) if layer is not None else None
        else:
            role, st_kind = _fallback_classify(name)
            if role == "quant_meta":
                continue
            m_lay = _LAYER_RX.match(name)
            layer = int(m_lay.group(2)) if m_lay else None
            layer_pfx = m_lay.group(1) if m_lay else None
            mappable = (role in ("attn", "linear_attn", "shared", "mixer", "ple_proj", "mlp", "experts")) and (
                layer is not None
            )

        # Pin any tiny (min(shape) < 16) or non-16-aligned 2D/3D matrix to exact so unfamiliar
        # checkpoints never break 16-alignment or quantize tiny gates/projections.
        if mappable and _is_non16_or_tiny_2d(shape):
            mappable = False
            role = "other"
            st_kind = "exact"
            pinned_non16_exact.append(name)

        total_params += numel
        role_params[role] += numel
        is_host_only = (
            role in ("table", "vision", "mtp")
            or (st is not None and st.host_side(name))
        )
        if layer is not None and not is_host_only:
            layer_params[layer] += numel

        if not mappable or layer is None or layer_pfx is None:
            # Always compute FITQ target storage from shape (NEVER assuming source checkpoint is 2B BF16!)
            if role == "embed":
                embed_shape = list(shape)
                emb_b = float(mem.tensor_storage_bytes(shape, rules.EMBEDDING_DEFAULT))
                emb_b_exact = float(mem.tensor_storage_bytes(shape, "exact", dtype=dtype))
                embed_bytes_int8 += emb_b
                embed_bytes_exact += emb_b_exact
                fixed_text_non_head_bytes += emb_b
                replicated_text_vram_bytes += emb_b
            elif role == "lm_head":
                lm_head_shape = list(shape)
                lm_head_key = name[:-len(".weight")] if name.endswith(".weight") else name
            elif role == "vision":
                has_vision = True
                b_ex = float(mem.tensor_storage_bytes(shape, "exact", dtype=dtype))
                vision_bytes_exact += b_ex
                if name.endswith(".weight") and len(shape) == 2:
                    vision_bytes_int8 += float(mem.tensor_storage_bytes(shape, "int8row"))
                    vision_vram_bytes_int8 += float(mem.tensor_storage_bytes(shape, "exact", dtype="BF16"))
                else:
                    vision_bytes_int8 += b_ex
                    vision_vram_bytes_int8 += b_ex
            elif role == "mtp":
                has_mtp = True
                if st_kind == "packed":
                    mtp_bytes_keep += float(mem.tensor_storage_bytes(shape, "packed", bits=4.0))
                else:
                    mtp_bytes_keep += float(mem.tensor_storage_bytes(shape, "exact", dtype=dtype))
            elif role == "table":
                # Host-side PLE n-gram lookup table: defaults to int8row (0 GPU VRAM)
                has_table = True
                host_table_bytes += float(mem.tensor_storage_bytes(shape, rules.TABLE_DEFAULT))
            elif st is not None and st.host_side(name):
                host_table_bytes += float(mem.tensor_storage_bytes(shape, "exact", dtype=dtype))
            else:
                ex_b = float(mem.tensor_storage_bytes(shape, "exact", dtype=dtype))
                fixed_text_non_head_bytes += ex_b
                replicated_text_vram_bytes += ex_b
            continue

        max_layer = max(max_layer, layer)
        if st is not None and st.arch.get("code_path") == "ergo" and len(shape) >= 2:
            rel = name[len(layer_pfx):] if name.startswith(layer_pfx) else name
            if rel in ("feed_forward.shared_up_proj", "feed_forward.shared_down_proj"):
                shape = [*shape[:-2], shape[-1], shape[-2]]
            elif rel in ("feed_forward.up_proj", "feed_forward.down_proj"):
                has_bfp = (
                    any(sc in tensors for sc in (f"{name}_scale", f"{name}_scale_inv", f"{name}_scales", f"{name}.scale"))
                    or dtype.upper() in ("U8", "UINT8", "I8", "INT8", "F8_E4M3", "F8_E5M2")
                )
                if not has_bfp:
                    shape = [*shape[:-2], shape[-1], shape[-2]]
        if len(shape) >= 2:
            max_linear_dim = max(max_linear_dim, int(shape[-1]), int(shape[-2]))

        if role == "experts":
            xm = st.experts_module if st is not None else "mlp.experts"
            pe = _PER_EXPERT_RX.match(name)
            if pe:
                tok = pe.group(3)
                kind = "down" if tok in ("down", "w2") else "gate_up"
                mkey = f"{layer_pfx}{xm}.{kind}"
                out_rows = shape[0] if len(shape) >= 2 else 0
                in_dim = shape[1] if len(shape) >= 2 else 0
            else:
                if st is not None:
                    kind = fused_kind(st, name)
                else:
                    kind = "gate_up" if ("gate_up" in name or "w13" in name) else "down"
                mkey = f"{layer_pfx}{xm}.{kind}"
                out_rows = (shape[0] * shape[1]) if len(shape) == 3 else (shape[0] if len(shape) >= 2 else 0)
                in_dim = shape[-1] if len(shape) >= 2 else 0
            rec = expert_items.setdefault((layer, mkey), [0, 0, 0, in_dim, set()])
            rec[0] += numel
            rec[1] += out_rows
            if pe:
                rec[4].add(pe.group(2))
                rec[2] = len(rec[4])
            else:
                rec[2] = max(rec[2], shape[0] if len(shape) == 3 else 1)
            rec[3] = max(rec[3], in_dim)
        else:
            key = name[:-len(".weight")] if name.endswith(".weight") else name
            local_mod = key[len(layer_pfx):] if key.startswith(layer_pfx) else key
            out_rows = shape[0] if len(shape) >= 2 else 0
            in_dim = shape[1] if len(shape) >= 2 else 0
            dense_items[(layer, layer_pfx, local_mod)] = (role, key, numel, out_rows, in_dim)

    tc = st.text_config(cfg) if st is not None else (cfg.get("text_config") or cfg)
    n_layers = int(tc.get("num_hidden_layers") or tc.get("n_layer") or (max_layer + 1 if max_layer >= 0 else 1))
    if max_layer >= 0:
        n_layers = max(n_layers, max_layer + 1)
    hidden_size = int(tc.get("hidden_size") or tc.get("d_model") or 0)

    # Tied-embedding fix: when tie_word_embeddings=true OR embed_tokens is present without lm_head,
    # FITQ unties lm_head into its own record (plain8 or t6) — account for its disk & GPU VRAM bytes!
    tied_cfg = bool(tc.get("tie_word_embeddings", False) or cfg.get("tie_word_embeddings", False))
    tied_lm_head_added = False
    if lm_head_shape is None and embed_shape is not None and (tied_cfg or True):
        lm_head_shape = list(embed_shape)
        if st is not None and st.head_name:
            lm_head_key = st.head_name[:-len(".weight")] if st.head_name.endswith(".weight") else st.head_name
        else:
            lm_head_key = "lm_head"
        tied_lm_head_added = True
        role_params["lm_head"] += math.prod(lm_head_shape)

    lm_head_16_aligned = bool(
        lm_head_shape is not None
        and len(lm_head_shape) >= 2
        and int(lm_head_shape[0]) % 16 == 0
        and int(lm_head_shape[1]) % 16 == 0
    )
    lm_head_default_kind = rules.HEAD_FAST_DEFAULT if lm_head_16_aligned else "int8row"
    lm_head_bytes_plain8 = (
        float(mem.tensor_storage_bytes(lm_head_shape, lm_head_default_kind)) if lm_head_shape is not None else 0.0
    )
    fixed_text_vram_bytes = fixed_text_non_head_bytes + lm_head_bytes_plain8

    is_moe = bool(expert_items) or bool(st is not None and st.moe)
    topk, n_experts = _extract_moe_params(cfg, st)
    if is_moe and (n_experts <= 0 or topk <= 0):
        inferred_e = max((v[2] for v in expert_items.values()), default=0)
        n_experts = max(n_experts, inferred_e, 8)
        topk = max(topk, min(2, n_experts))

    engine_groups = st.engine_groups if st is not None else (
        ("self_attn.q_proj", "self_attn.k_proj", "self_attn.v_proj"),
        ("mlp.gate_proj", "mlp.up_proj"),
        ("mlp.shared_expert.gate_proj", "mlp.shared_expert.up_proj"),
        ("linear_attn.in_proj_qkv", "linear_attn.in_proj_z"),
    )
    group_of_local: dict[str, tuple[str, ...]] = {}
    for grp in engine_groups:
        for member in grp:
            group_of_local[member] = grp

    role_weights = ROLE_IMPORTANCE_MOE if is_moe else ROLE_IMPORTANCE_DENSE
    loop_passes = _extract_loop_passes(cfg, st, n_layers)
    moe_always_read_boost = (
        min(25.0, (float(n_experts) / float(max(1, topk))) ** 0.85)
        if (is_moe and n_experts > topk > 0)
        else 1.0
    )
    units: list[AllocUnit] = []
    col_sharded_dims: list[int] = []
    row_sharded_dims: list[int] = []

    grouped_dense: dict[tuple[int, str, tuple[str, ...]], list[tuple[str, str, int, int, str, int]]] = {}
    for (layer, layer_pfx, local_mod), (role, key, numel, out_rows, in_dim) in sorted(dense_items.items()):
        grp = group_of_local.get(local_mod, (local_mod,))
        grouped_dense.setdefault((layer, layer_pfx, grp), []).append((role, key, numel, out_rows, local_mod, in_dim))

    for (layer, _lpfx, grp), members in sorted(grouped_dense.items()):
        roles = [m[0] for m in members]
        role = max(roles, key=lambda r: role_weights.get(r, 1.0))
        keys = tuple(sorted(m[1] for m in members))
        numel = sum(m[2] for m in members)
        out_rows = sum(m[3] for m in members)
        in_dim = max(m[5] for m in members)
        is_col = any(f".{m[4]}".endswith(TP_COL_SHARDED_SUFFIXES) for m in members)
        if is_col and in_dim > 0:
            col_sharded_dims.append(in_dim)
        for m in members:
            if f".{m[4]}".endswith(TP_ROW_SHARDED_SUFFIXES) and m[3] > 0:
                row_sharded_dims.append(m[3])
        dm = _depth_multiplier(layer, n_layers)
        p_mult = loop_passes.get(layer, 1)
        # M1: Output projection boost covers down_proj, Mixtral w2, and GPT/Falcon fc2
        sub_mult = 1.12 if (role in ("mlp", "shared") and any(t in m[4] for m in members for t in ("down_proj", ".w2", "w2.", "fc2"))) else 1.0
        # M2: Super-linear looped pass scaling (passes**1.4 for attn/linear_attn, passes**1.2 for mlp/shared)
        pass_scale = (float(p_mult) ** 1.4) if role in ("attn", "linear_attn") else (float(p_mult) ** 1.2)
        imp = role_weights.get(role, 1.0) * moe_always_read_boost * dm * sub_mult * pass_scale
        uid = f"L{layer}.{grp[0]}"
        units.append(AllocUnit(
            uid=uid, layer=layer, role=role, keys=keys, numel=numel, out_rows=out_rows,
            importance=imp, is_expert=False, passes=p_mult, in_dim=in_dim, is_col_sharded=is_col,
        ))

    for (layer, mkey), (numel, out_rows, _cnt, in_dim, _eids) in sorted(expert_items.items()):
        dm = _depth_multiplier(layer, n_layers)
        p_mult = loop_passes.get(layer, 1)
        is_down = mkey.endswith(".down")
        if is_down and in_dim > 0:
            col_sharded_dims.append(in_dim)
        elif not is_down and out_rows > 0:
            per_exp_out = out_rows // max(1, _cnt)
            if per_exp_out > 0:
                row_sharded_dims.append(per_exp_out)
        sub_mult = 1.15 if is_down else 1.0
        # M2: Super-linear looped pass scaling for experts (passes**1.2)
        pass_scale = float(p_mult) ** 1.2
        imp = role_weights["experts"] * dm * sub_mult * pass_scale
        uid = f"L{layer}.experts.{'down' if is_down else 'gate_up'}"
        units.append(AllocUnit(
            uid=uid, layer=layer, role="experts", keys=(mkey,), numel=numel, out_rows=out_rows,
            importance=imp, is_expert=True, passes=p_mult, in_dim=in_dim, is_col_sharded=is_down,
        ))

    if not units:
        raise AutoMapError(f"{model_dir}: no mappable transformer weight tensors found in safetensors headers")

    lm_head_unit: AllocUnit | None = None
    if lm_head_shape is not None and len(lm_head_shape) >= 2:
        lm_head_unit = AllocUnit(
            uid="head",
            layer=-1,
            role="lm_head",
            keys=(lm_head_key or "lm_head",),
            numel=math.prod(lm_head_shape),
            out_rows=int(lm_head_shape[0]),
            importance=role_weights["lm_head"] * moe_always_read_boost,
            is_expert=False,
            passes=1,
            in_dim=int(lm_head_shape[1]),
            is_col_sharded=False,
        )

    kv_spec = mem.extract_kv_spec(cfg, st)
    max_layer_p = max(layer_params.values(), default=0)
    hc_mult = max(1, int(tc.get("hc_count") or tc.get("hc_mult") or 1))
    n_apps = sum(int(loop_passes.get(l, 1)) for l in range(n_layers))
    has_history = _extract_has_history(cfg, st, loop_passes)
    carry_mult = _extract_loop_carry_mult(cfg, st, n_layers, loop_passes, hc_mult)

    return {
        "model_dir": str(model_dir),
        "model_settings": st.name if st is not None else None,
        "settings": st,
        "config": cfg,
        "kv_spec": kv_spec,
        "n_layers": n_layers,
        "n_apps": n_apps,
        "hc_mult": hc_mult,
        "has_history": has_history,
        "carry_mult": carry_mult,
        "hidden_size": hidden_size,
        "is_moe": is_moe,
        "topk": topk,
        "n_experts": n_experts,
        "loop_passes": loop_passes,
        "total_params": total_params,
        "mapped_params": sum(u.numel for u in units),
        "fixed_text_vram_bytes": fixed_text_vram_bytes,
        "fixed_text_non_head_bytes": fixed_text_non_head_bytes,
        "replicated_text_vram_bytes": replicated_text_vram_bytes,
        "embed_shape": embed_shape,
        "embed_bytes_by_mode": {
            "int8row": embed_bytes_int8,
            "exact": embed_bytes_exact,
        },
        "lm_head_shape": lm_head_shape,
        "lm_head_16_aligned": lm_head_16_aligned,
        "lm_head_default_kind": lm_head_default_kind,
        "lm_head_key": lm_head_key,
        "lm_head_unit": lm_head_unit,
        "lm_head_bytes_plain8": lm_head_bytes_plain8,
        "tied_embeddings": tied_lm_head_added,
        "host_table_bytes": host_table_bytes,
        "has_table": has_table,
        "table_mode": rules.TABLE_DEFAULT if has_table else None,
        "has_vision": has_vision,
        "has_mtp": has_mtp,
        "vision_bytes_by_mode": {
            "omit": 0.0,
            "int8": vision_bytes_int8,
            "exact": vision_bytes_exact,
        },
        "vision_vram_bytes_by_mode": {
            "omit": 0.0,
            "int8": vision_vram_bytes_int8,
            "exact": vision_bytes_exact,
        },
        "mtp_bytes_by_mode": {
            "omit": 0.0,
            "keep": mtp_bytes_keep,
        },
        # Backward-compat alias for callers reading info["fixed_bytes"]
        "fixed_bytes": fixed_text_vram_bytes + host_table_bytes + vision_bytes_int8,
        "pinned_non16_exact": pinned_non16_exact,
        "col_sharded_dims": sorted(set(col_sharded_dims)),
        "row_sharded_dims": sorted(set(row_sharded_dims)),
        "max_layer_params": max_layer_p,
        "max_linear_dim": max_linear_dim,
        "role_params": dict(sorted(role_params.items())),
        "units": units,
    }


def _collect_sensitivity_files(p: Path) -> list[Path]:
    """Discover sensitivity JSON files in ``p`` (flat ``*.json`` first; recursive ``<domain>/result.json`` only if top is empty)."""
    if p.is_file():
        return [p]
    if not p.is_dir():
        return []
    top = sorted(f for f in p.glob("*.json") if f.is_file() and not f.name.startswith("shard_"))
    if top:
        return top
    sub_all = sorted(
        f for f in p.rglob("*.json")
        if f.is_file()
        and f.parent != p
        and not any(part.startswith(".") for part in f.relative_to(p).parts)
        and not f.name.startswith("shard_")
    )
    if not sub_all:
        return []
    res_files = [f for f in sub_all if f.name == "result.json"]
    return res_files if res_files else sub_all


def _unit_aliases(
    units: list[AllocUnit],
    *,
    head_unit: AllocUnit | None = None,
    st=None,
) -> tuple[dict[str, str], dict[str, list[str]]]:
    """Build sensitivity-table alias maps: ``(direct_aliases, group_aliases)``.

    ``direct_aliases`` maps exact unit UIDs / tensor keys 1-to-1 to an ``AllocUnit.uid``.
    ``group_aliases`` maps budget group keys (e.g. ``L0.mlp_in`` -> ``[L0.mlp.gate_proj, L0.mlp.up_proj]``,
    ``L0.attn_qkv`` -> ``[q_proj, k_proj, v_proj]``, ``L0.attn_o`` -> ``[o_proj]``, ``L0.mlp_out`` -> ``[down_proj]``)
    1-to-many to ALL matching projections so ``fitq.budget.cli measure`` group tables match every projection cleanly!
    """
    direct: dict[str, str] = {}
    groups: dict[str, list[str]] = {}

    def _add_grp(alias: str, uid: str) -> None:
        lst = groups.setdefault(alias, [])
        if uid not in lst:
            lst.append(uid)

    def _group_of_loc(loc: str, st_obj) -> str:
        b = st_obj.budget
        if loc in b["groups"]:
            return b["groups"][loc]
        for p in b["group_patterns"]:
            m = re.match(p["match"], loc)
            if m:
                return re.sub(r"\{(\d+)\}", lambda g: m.group(int(g.group(1))), p["group"])
        raise KeyError(loc)

    group_of_fn = _group_of_loc if st is not None else None

    all_units = list(units) + ([head_unit] if head_unit is not None else [])
    for u in all_units:
        direct[u.uid] = u.uid
        resolved_from_st = False
        for k in u.keys:
            direct[k] = u.uid
            direct[f"{k}.weight"] = u.uid
            # Settings-defined canonical budget unit id (e.g. L0.attn_in, L0.la_in, L0.sh_in, L0.mix_attn, L0.ple)
            if group_of_fn is not None and u.layer >= 0 and u.role != "experts":
                lpfx = st.layer_prefix(u.layer)
                loc = k[len(lpfx):] if k.startswith(lpfx) else k
                try:
                    g = group_of_fn(loc, st)
                    _add_grp(f"L{u.layer}.{g}", u.uid)
                    resolved_from_st = True
                except Exception:
                    pass

        if u.role == "lm_head":
            direct["head"] = u.uid
            direct["lm_head"] = u.uid
            direct["lm_head.weight"] = u.uid
        elif u.role == "attn":
            if any("o_proj" in k or "wo_ud" in k or k.endswith(".wo") or ".wo." in k for k in u.keys):
                _add_grp(f"L{u.layer}.attn_out", u.uid)
                _add_grp(f"L{u.layer}.attn_o", u.uid)
            else:
                _add_grp(f"L{u.layer}.attn_in", u.uid)
                _add_grp(f"L{u.layer}.attn_qkv", u.uid)
        elif u.role == "linear_attn":
            if not resolved_from_st:
                if any("out_proj" in k or "o_proj" in k for k in u.keys):
                    _add_grp(f"L{u.layer}.la_out", u.uid)
                else:
                    _add_grp(f"L{u.layer}.la_in", u.uid)
        elif u.role == "mlp":
            if any("down_proj" in k or ".w2" in k or "fc2" in k for k in u.keys):
                _add_grp(f"L{u.layer}.mlp_out", u.uid)
            else:
                _add_grp(f"L{u.layer}.mlp_in", u.uid)
        elif u.role == "shared":
            if any("down_proj" in k or ".w2" in k for k in u.keys):
                _add_grp(f"L{u.layer}.sh_out", u.uid)
            else:
                _add_grp(f"L{u.layer}.sh_in", u.uid)
        elif u.role == "mixer":
            if any("attn_hyper_connection" in k for k in u.keys):
                _add_grp(f"L{u.layer}.mix_attn", u.uid)
            if any("mlp_hyper_connection" in k for k in u.keys):
                _add_grp(f"L{u.layer}.mix_mlp", u.uid)
            if any("input_mix_weight_down" in k for k in u.keys):
                _add_grp(f"L{u.layer}.mix_down", u.uid)
            if any("input_mix_weight_up" in k for k in u.keys):
                _add_grp(f"L{u.layer}.mix_up", u.uid)
        elif u.role == "ple_proj":
            _add_grp(f"L{u.layer}.ple", u.uid)
        elif u.role == "experts":
            suf = "ex_down" if u.uid.endswith(".down") else "ex_gate_up"
            _add_grp(f"L{u.layer}.{suf}", u.uid)
    return direct, groups


def _extract_kl_val(val) -> float | None:
    """Extract numeric KL value from either a bare float or a ``measure.py`` ``{"kl": ...}`` dict."""
    if isinstance(val, dict):
        v = val.get("kl")
        if v is None:
            v = val.get("kl_item_mean")
        if v is None:
            return None
        val = v
    try:
        return float(val)
    except (TypeError, ValueError):
        return None


def _load_sensitivity_costs(
    sensitivity_dir: Path,
    units: list[AllocUnit],
    *,
    head_unit: AllocUnit | None = None,
    st=None,
) -> dict[str, dict[str, float]]:
    """Load per-unit sensitivity KL damage curves from ``sensitivity_dir`` (JSON file or directory of JSON tables).

    Accepts standard ``fitq budget measure`` (including recursive ``<domain>/result.json`` subdirs and
    group-level keys like ``L0.mlp_in``/``L0.attn_qkv``/``L0.attn_o``/``L0.mlp_out``) and
    ``fitq.budget.auto_sensitivity`` output layouts.
    Averages KL curves across all JSON files in ``sensitivity_dir`` and extrapolates missing widths via
    the canonical ``OPTION2_LADDER`` MSE ratios.
    """
    p = Path(sensitivity_dir)
    if not p.exists():
        raise AutoMapError(f"--sensitivity {sensitivity_dir}: file or directory not found")
    files = _collect_sensitivity_files(p)
    if not files:
        raise AutoMapError(f"--sensitivity {sensitivity_dir}: no JSON sensitivity tables found")

    direct_aliases, group_aliases = _unit_aliases(units, head_unit=head_unit, st=st)
    all_units = list(units) + ([head_unit] if head_unit is not None else [])
    numel_by_uid = {u.uid: max(1, int(u.numel)) for u in all_units}

    accum: dict[str, dict[str, list[float]]] = {}
    n_tables = 0
    for fp in files:
        try:
            doc = json.loads(fp.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError) as e:
            raise AutoMapError(f"--sensitivity {fp}: invalid JSON ({e})") from None
        if not isinstance(doc, dict):
            continue
        raw_map = doc.get("units") or doc.get("damage") or doc.get("rows") or doc
        if not isinstance(raw_map, dict):
            continue
        matched_here = 0
        direct_matched_uids: set[str] = set()

        # Pass 1: Exact per-projection / tensor-key matches (highest precedence)
        for raw_id, wdict in raw_map.items():
            if not isinstance(wdict, dict):
                continue
            uid = direct_aliases.get(str(raw_id))
            if uid is None:
                continue
            for wk, val in wdict.items():
                cw = _SENS_WIDTH_ALIAS.get(str(wk).strip().lower())
                if cw is None:
                    continue
                fv = _extract_kl_val(val)
                if fv is None:
                    continue
                if not math.isfinite(fv) or fv < 0.0:
                    raise AutoMapError(f"--sensitivity {fp}: non-finite or negative damage for {raw_id}[{wk}]={val!r}")
                accum.setdefault(uid, {}).setdefault(cw, []).append(fv)
                direct_matched_uids.add(uid)
                matched_here += 1

        # Pass 2: Budget group-key aliases (L0.mlp_in -> gate_proj+up_proj, L0.attn_qkv -> q+k+v, etc.)
        # Splits multi-unit group KL proportionally by parameter count so sum(D_i) == D_group & density is preserved!
        for raw_id, wdict in raw_map.items():
            if not isinstance(wdict, dict):
                continue
            targets = group_aliases.get(str(raw_id))
            if not targets:
                continue
            unmatched_targets = [uid for uid in targets if uid not in direct_matched_uids]
            if not unmatched_targets:
                continue
            tot_numel = float(sum(numel_by_uid.get(uid, 1) for uid in targets))
            for wk, val in wdict.items():
                cw = _SENS_WIDTH_ALIAS.get(str(wk).strip().lower())
                if cw is None:
                    continue
                fv = _extract_kl_val(val)
                if fv is None:
                    continue
                if not math.isfinite(fv) or fv < 0.0:
                    raise AutoMapError(f"--sensitivity {fp}: non-finite or negative damage for {raw_id}[{wk}]={val!r}")
                for uid in unmatched_targets:
                    share = float(numel_by_uid.get(uid, 1)) / tot_numel if len(targets) > 1 else 1.0
                    accum.setdefault(uid, {}).setdefault(cw, []).append(fv * share)
                    matched_here += 1

        if matched_here > 0:
            n_tables += 1

    if n_tables == 0 or not accum:
        raise AutoMapError(
            f"--sensitivity {sensitivity_dir}: no matching unit sensitivity rows found for this model"
        )

    # Interpolate any missing widths using canonical OPTION2_LADDER MSE ratio anchored on nearest measured width
    out: dict[str, dict[str, float]] = {}
    for u in all_units:
        meas = accum.get(u.uid)
        if not meas:
            continue
        avg_m = {w: sum(vs) / float(len(vs)) for w, vs in meas.items()}
        curve: dict[str, float] = {}
        for w in WIDTH_ORDER:
            if w in avg_m:
                curve[w] = avg_m[w]
            else:
                nearest_w = min(avg_m, key=lambda mw: abs(WIDTH_BITS[mw] - WIDTH_BITS[w]))
                curve[w] = avg_m[nearest_w] * (WIDTH_MSE[w] / max(WIDTH_MSE[nearest_w], 1e-12))
        # Enforce monotonicity (wider width never predicts higher damage than narrower width)
        run = None
        for w in WIDTH_ORDER:
            run = curve[w] if run is None else min(run, curve[w])
            curve[w] = run
        out[u.uid] = curve
    return out


def _load_route_counts(sensitivity_dir: Path | str | None) -> dict[str, dict[int, list[float]]] | None:
    """Load optional per-domain, per-layer MoE expert routing counts from ``sensitivity_dir``.

    Accepts ``{"route_counts": {domain: {layer_str: [c_0, ..., c_{E-1}]}}}`` (written by
    ``fitq.budget.auto_sensitivity`` or ``fitq.budget.measure --route-counts``).
    Returns ``{domain: {layer_int: [float, ...]}}`` or ``None`` if absent.
    """
    if sensitivity_dir is None:
        return None
    files = _collect_sensitivity_files(Path(sensitivity_dir))
    if not files:
        return None

    merged: dict[str, dict[int, list[float]]] = {}
    for fp in files:
        try:
            doc = json.loads(fp.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            continue
        if not isinstance(doc, dict):
            continue
        rc = doc.get("route_counts")
        if not isinstance(rc, dict) or not rc:
            continue
        for dom, by_layer in rc.items():
            if not isinstance(by_layer, dict):
                continue
            for lkey, counts in by_layer.items():
                if not isinstance(counts, list) or not counts:
                    continue
                try:
                    li = int(lkey)
                    vals = [float(x) for x in counts]
                except (TypeError, ValueError):
                    continue
                cur = merged.setdefault(str(dom), {}).get(li)
                if cur is None:
                    merged[str(dom)][li] = vals
                elif len(cur) == len(vals):
                    merged[str(dom)][li] = [a + b for a, b in zip(cur, vals)]
    return merged if merged else None


def _load_expert_errors(sensitivity_dir: Path | str | None, units: list[AllocUnit], st=None) -> dict[str, list[float]]:
    """Load optional per-expert normalized errors ``expert_errors[uid] = [err_0, ..., err_{E-1}]`` from ``sensitivity_dir``."""
    if sensitivity_dir is None:
        return {}
    files = _collect_sensitivity_files(Path(sensitivity_dir))
    if not files:
        return {}
    direct_aliases, group_aliases = _unit_aliases(units, head_unit=None, st=st)
    out: dict[str, list[float]] = {}
    for fp in files:
        try:
            doc = json.loads(fp.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            continue
        if not isinstance(doc, dict):
            continue
        ee = doc.get("expert_errors")
        if not isinstance(ee, dict):
            continue
        for raw_id, vec in ee.items():
            if not isinstance(vec, list) or not vec:
                continue
            try:
                vals = [max(0.0, float(x)) for x in vec]
            except (TypeError, ValueError):
                continue
            if not all(math.isfinite(x) for x in vals):
                continue
            d_uid = direct_aliases.get(str(raw_id))
            if d_uid is not None:
                out[d_uid] = vals
            else:
                for g_uid in group_aliases.get(str(raw_id), ()):
                    out.setdefault(g_uid, vals)
    return out


_PEREXPERT_CAND_WIDTHS: tuple[str, ...] = ("2", "2.5", "3", "3.5", "4", "t5", "t6")
_BITS_TO_WIDTH_STR: dict[float, str] = {
    2.0: "2", 2.5: "2.5", 3.0: "3", 3.5: "3.5", 4.0: "4", 5.0: "t5", 6.0: "t6",
}
# M3: Smooth Empirical-Bayes / Dirichlet pseudocount fraction (eliminates 0-vs-1 routing cliff!)
_DIRICHLET_PSEUDOCOUNT_FRAC: float = 0.15
# Empirical-Bayes pseudo-hits for per-hit routed output-perturbation energy shrinkage
_ROUTED_ENERGY_SHRINK_HITS: float = 16.0
_EXPERT_ROLE_MSE_CACHE: dict[str, dict[str, float]] | None = None


def _load_expert_role_mses() -> dict[str, dict[str, float]]:
    """Load role-specific FITQ MSE curves from ``codes_fitq10.json`` for ``gate_up`` and ``down`` experts.

    Normalized so ``t3`` equals ``WIDTH_MSE['3']`` (preserving sensitivity curve scale), with ``t2``
    extrapolated cleanly from ``t2p5`` via ``WIDTH_MSE['2'] / WIDTH_MSE['2.5']``.
    """
    global _EXPERT_ROLE_MSE_CACHE
    if _EXPERT_ROLE_MSE_CACHE is not None:
        return _EXPERT_ROLE_MSE_CACHE
    codes_path = Path(__file__).resolve().parent / "presets" / "codes_fitq10.json"
    out: dict[str, dict[str, float]] = {}
    try:
        codes = json.loads(codes_path.read_text(encoding="utf-8")).get("codes") or {}
        for kind, rkey in (("gate_up", "experts_gate_up"), ("down", "experts_down")):
            r25 = float(codes["2.5"]["vs_plain6_role"][rkey])
            r2 = r25 * (WIDTH_MSE["2"] / WIDTH_MSE["2.5"])
            raw = {
                "2": r2,
                "2.5": r25,
                "3": float(codes["3"]["vs_plain6_role"][rkey]),
                "3.5": float(codes["3.5"]["vs_plain6_role"][rkey]),
                "4": float(codes["4"]["vs_plain6_role"][rkey]),
                "t5": float(codes["5"]["vs_plain6_role"][rkey]),
                "t6": float(codes["6"]["vs_plain6_role"][rkey]),
            }
            scale = WIDTH_MSE["3"] / raw["3"]
            out[kind] = {w: v * scale for w, v in raw.items()}
    except Exception:
        out = {
            "gate_up": {w: float(WIDTH_MSE[w]) for w in _PEREXPERT_CAND_WIDTHS},
            "down": {w: float(WIDTH_MSE[w]) for w in _PEREXPERT_CAND_WIDTHS},
        }
    _EXPERT_ROLE_MSE_CACHE = out
    return out


def _load_routed_energy(
    sensitivity_dir: Path | str | None,
) -> dict[str, dict[str, dict[int, list[float]]]] | None:
    """Load optional per-domain, per-layer MoE routed output-perturbation energy from ``sensitivity_dir``.

    Accepts canonical ``auto_sensitivity.py`` keys (``gate_up`` / ``down`` / optional ``counts``) as well as
    ``gate_up_out`` / ``down_out`` aliases. Returns ``None`` when absent (backward compatible with older tables).
    """
    if sensitivity_dir is None:
        return None
    files = _collect_sensitivity_files(Path(sensitivity_dir))
    if not files:
        return None

    merged: dict[str, dict[str, dict[int, list[float]]]] = {
        "gate_up": {},
        "down": {},
        "counts": {},
    }
    key_map = (
        ("gate_up", ("gate_up", "gate_up_out")),
        ("down", ("down", "down_out")),
        ("counts", ("counts",)),
    )
    for fp in files:
        try:
            doc = json.loads(fp.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            continue
        if not isinstance(doc, dict):
            continue
        re_doc = doc.get("routed_energy")
        if not isinstance(re_doc, dict) or not re_doc:
            continue
        for dst_sec, src_keys in key_map:
            sec_obj = None
            for sk in src_keys:
                cand = re_doc.get(sk)
                if isinstance(cand, dict) and cand:
                    sec_obj = cand
                    break
            if sec_obj is None:
                continue
            for dom, by_layer in sec_obj.items():
                if not isinstance(by_layer, dict):
                    continue
                for lkey, vec in by_layer.items():
                    if not isinstance(vec, list) or not vec:
                        continue
                    try:
                        li = int(lkey)
                        vals = [max(0.0, float(x)) for x in vec]
                    except (TypeError, ValueError):
                        continue
                    if not all(math.isfinite(x) for x in vals):
                        continue
                    cur = merged[dst_sec].setdefault(str(dom), {}).get(li)
                    if cur is None:
                        merged[dst_sec][str(dom)][li] = vals
                    elif len(cur) == len(vals):
                        merged[dst_sec][str(dom)][li] = [a + b for a, b in zip(cur, vals)]

    has_any = bool(merged["gate_up"] or merged["down"])
    return merged if has_any else None


def _combine_domain_vectors(
    dom_vecs: list,
    *,
    combine: str = "max",
    max_weight: float = 0.7,
):
    import numpy as np

    um = np.maximum.reduce(dom_vecs)
    uw = np.mean(dom_vecs, axis=0)
    if combine == "max":
        v = um
    elif combine == "blend":
        a = float(max_weight)
        v = a * (um / max(1e-12, float(um.mean()))) + (1.0 - a) * (uw / max(1e-12, float(uw.mean())))
    elif combine == "pnorm":
        v = (np.mean([vk ** 4.0 for vk in dom_vecs], axis=0)) ** 0.25
    else:
        v = uw
    return v / max(1e-12, float(v.mean()))


def _compute_per_expert_usage_and_shares(
    layer: int,
    n_experts: int,
    route_counts: dict[str, dict[int, list[float]]],
    *,
    combine: str = "max",
    max_weight: float = 0.7,
) -> tuple[list[float], list[float]] | None:
    """Compute smooth monotone per-expert importance ``u_norm`` (M3 Dirichlet pseudocount + L2 domain voting) and true routing share ``p_true``.

    For each domain ``d`` with routing counts ``c_e``:
      - ``c_smooth_e = c_e + 0.15 * mean(c)`` (strictly monotone in ``c_e``, zero cliff between 0 and 1 token)
      - ``u_d = c_smooth / ||c_smooth||_2`` (equal L2 voting energy across concentrated and spread-out domains)
      - Combine across domains (default ``combine='max'``) and rescale the combined vector to mean 1.
      - True serving share ``p_true_e = mean_d(c_d / sum(c_d))`` for exact routing-weighted read calculation.
    """
    import numpy as np

    dom_u: list[np.ndarray] = []
    dom_p: list[np.ndarray] = []
    for dom in sorted(route_counts.keys()):
        cnts = route_counts[dom].get(layer)
        if cnts is None or len(cnts) != n_experts:
            continue
        arr = np.asarray(cnts, dtype=float)
        tot = float(arr.sum())
        if tot <= 0.0:
            continue
        dom_p.append(arr / tot)
        mean_c = tot / float(n_experts)
        arr_smooth = np.maximum(arr, 0.0) + _DIRICHLET_PSEUDOCOUNT_FRAC * mean_c
        l2_s = float(np.linalg.norm(arr_smooth))
        if l2_s <= 1e-12:
            continue
        dom_u.append(arr_smooth / l2_s)
    if not dom_u:
        return None

    u_norm = _combine_domain_vectors(dom_u, combine=combine, max_weight=max_weight)
    p_true = np.mean(dom_p, axis=0)
    p_true = p_true / max(1e-12, float(p_true.sum()))
    return u_norm.tolist(), p_true.tolist()


def _compute_per_expert_routed_energy_weight(
    layer: int,
    kind: str,
    n_experts: int,
    route_counts: dict[str, dict[int, list[float]]],
    routed_energy: dict[str, dict[str, dict[int, list[float]]]] | None,
    *,
    combine: str = "max",
    max_weight: float = 0.7,
) -> list[float] | None:
    """Compute domain-balanced per-hit routed output-perturbation energy ``e_hit``.

    Uses empirical-Bayes shrinkage (``16`` pseudo-hits toward the layer median per-hit energy) and
    per-domain L2 normalization so concentrated domains cannot overwhelm spread-out domains.
    """
    if not routed_energy:
        return None
    re_kind = routed_energy.get(kind)
    if not isinstance(re_kind, dict) or not re_kind:
        return None
    re_counts = routed_energy.get("counts") if isinstance(routed_energy.get("counts"), dict) else None

    import numpy as np

    dom_ehit: list[np.ndarray] = []
    for dom in sorted(re_kind.keys()):
        ene = re_kind[dom].get(layer)
        if ene is None or len(ene) != n_experts:
            continue
        cnt = (
            re_counts.get(dom, {}).get(layer)
            if (re_counts and dom in re_counts)
            else None
        )
        if cnt is None or len(cnt) != n_experts:
            cnt = route_counts.get(dom, {}).get(layer)
        if cnt is None or len(cnt) != n_experts:
            continue
        cnt_arr = np.maximum(np.asarray(cnt, dtype=float), 0.0)
        ene_arr = np.maximum(np.asarray(ene, dtype=float), 0.0)
        pos = cnt_arr > 0.0
        if not pos.any():
            continue
        raw_hit = ene_arr[pos] / cnt_arr[pos]
        med_hit = float(np.median(raw_hit))
        if med_hit <= 0.0 and float(ene_arr.sum()) <= 0.0:
            continue
        hit_sm = (ene_arr + _ROUTED_ENERGY_SHRINK_HITS * med_hit) / (cnt_arr + _ROUTED_ENERGY_SHRINK_HITS)
        l2_sm = float(np.linalg.norm(hit_sm))
        if l2_sm <= 1e-30:
            continue
        dom_ehit.append(hit_sm / l2_sm)
    if not dom_ehit:
        return None

    e_hit = _combine_domain_vectors(dom_ehit, combine=combine, max_weight=max_weight)
    return e_hit.tolist()


def _evaluate_per_expert_option(
    u: AllocUnit,
    layer_width: str,
    n_experts: int,
    topk: int,
    route_counts: dict[str, dict[int, list[float]]],
    *,
    expert_err_vec: list[float] | None = None,
    routed_energy: dict[str, dict[str, dict[int, list[float]]]] | None = None,
    routed_energy_weight: list[float] | None = None,
    unit_damage_curve: dict[str, float] | None = None,
    prefer_speed: bool = False,
    allow_lowbit: bool = True,
    combine: str = "max",
    max_weight: float = 0.7,
    beta: float = 0.5,
    usage_res: tuple[list[float], list[float]] | None = None,
) -> dict | None:
    """Solve & price a per-expert MoE option at mean width ``layer_width``.

    Uses:
      - Smooth Dirichlet-smoothed L2-balanced multi-domain ``u_norm`` (default ``combine='max'``)
      - Square-root dampened (``beta=0.5``) per-hit routed output-perturbation energy ``e_hit`` when present
        (falling back cleanly to legacy ``expert_err_vec`` on older sensitivity tables lacking ``routed_energy``)
      - Role-specific FITQ MSE curves from ``codes_fitq10.json`` (``experts_gate_up`` / ``experts_down``)
      - ``pe.solve_capped(..., max_codes=3 if prefer_speed else 4)``
      - Bounded width window ``[max(floor_bits, target_mean - 0.5), target_mean + 1.0]`` where
        ``floor_bits = 3.0`` for ``target_mean >= 3.0`` (never dropping ``3.0+`` layers below ``t3``) and
        ``2.0`` for ``target_mean < 3.0`` under ``allow_lowbit=True``
      - Exact byte-budget conservation (``sum_e WIDTH_BITS[w_e] == target_mean * n_experts``)
      - ``pe.w_equiv`` + ``pe.d_at`` effective per-expert damage and routing-weighted serving reads.
    """
    import numpy as np
    from fitq.budget.tools import perexpert as pe

    if n_experts <= 1 or layer_width == "8":
        return None
    target_mean = _width_bits(layer_width)

    if usage_res is None:
        usage_res = _compute_per_expert_usage_and_shares(
            u.layer, n_experts, route_counts, combine=combine, max_weight=max_weight,
        )
    if usage_res is None:
        return None
    u_norm_list, p_true_list = usage_res
    u_norm = np.asarray(u_norm_list, dtype=float)
    p_true = np.asarray(p_true_list, dtype=float)

    kind = "down" if u.uid.endswith(".down") else "gate_up"
    e_hit_list = routed_energy_weight
    if e_hit_list is None and routed_energy is not None:
        e_hit_list = _compute_per_expert_routed_energy_weight(
            u.layer,
            kind,
            n_experts,
            route_counts,
            routed_energy,
            combine=combine,
            max_weight=max_weight,
        )

    weights_e = np.maximum(u_norm, 1e-6) ** float(beta)
    if e_hit_list is not None and len(e_hit_list) == n_experts:
        eh = np.asarray(e_hit_list, dtype=float)
        eh_mean = float(eh.mean())
        if eh_mean > 1e-12:
            weights_e = ((np.maximum(eh, 1e-12) / eh_mean) ** float(beta)) * weights_e
            weights_e = weights_e / max(1e-12, float(weights_e.mean()))
    elif expert_err_vec is not None and len(expert_err_vec) == n_experts:
        ee = np.asarray(expert_err_vec, dtype=float)
        ee_mean = float(ee.mean())
        if ee_mean > 1e-12:
            weights_e = weights_e * ((np.maximum(ee, 1e-12) / ee_mean) ** float(beta))
            weights_e = weights_e / max(1e-12, float(weights_e.mean()))

    # Bounded width window: 3.0+ layers never drop below t3; <3.0 layers under allow_lowbit may gently
    # split down to max(2.0, target_mean - 0.5); ceiling capped at target_mean + 1.0 to avoid extreme skew.
    floor_bits = 3.0 if target_mean >= 3.0 - 1e-9 else (2.0 if allow_lowbit else 3.0)
    min_bits = max(floor_bits, target_mean - 0.5)
    max_bits = target_mean + 1.0
    cands = [
        w for w in _PEREXPERT_CAND_WIDTHS
        if min_bits - 1e-9 <= WIDTH_BITS[w] <= max_bits + 1e-9
    ]
    if (
        len(cands) <= 1
        or target_mean <= WIDTH_BITS[cands[0]] + 1e-9
        or target_mean >= WIDTH_BITS[cands[-1]] - 1e-9
    ):
        return None

    role_mse_map = _load_expert_role_mses().get(kind, WIDTH_MSE)
    ws = np.array([WIDTH_BITS[w] for w in cands], dtype=float)
    mses = np.array([role_mse_map.get(w, WIDTH_MSE[w]) for w in cands], dtype=float)
    errs = weights_e[:, None] * mses[None, :]
    budget = target_mean * float(n_experts) + 1e-9
    max_codes = 3 if prefer_speed else 4
    idx = pe.solve_capped(errs, ws, budget, max_codes=max_codes)
    pe_widths = [cands[int(i)] for i in idx]

    # Strict byte-budget conservation: mean width must match target_mean exactly (+0 B delta).
    actual_sum_bits = sum(WIDTH_BITS[w_e] for w_e in pe_widths)
    if abs(actual_sum_bits - target_mean * float(n_experts)) > 1e-6:
        return None

    # Effective uniform-equivalent width w_equiv & per-expert damage via perexpert.py math
    rows_arr = np.arange(n_experts)
    Sx = float(errs[rows_arr, idx].sum())
    Su = errs.sum(axis=0)
    w_eq = pe.w_equiv(max(Sx, 1e-30), np.maximum(Su, 1e-30), ws) if Sx > 0 else target_mean
    w_eq = max(target_mean, float(w_eq))

    eff_damage: float | None = None
    if unit_damage_curve:
        d_row = {_TO_SOLVE_W[wk]: float(val) for wk, val in unit_damage_curve.items() if wk in _TO_SOLVE_W and val > 0.0}
        if d_row:
            d_uni = float(unit_damage_curve.get(layer_width, 0.0))
            if d_uni <= 0.0:
                d_uni = pe.d_at(d_row, target_mean, above=True)
            d_pe = pe.d_at(d_row, w_eq, above=True)
            eff_damage = min(d_uni, d_pe) if d_uni > 0.0 else d_pe

    # True routing-weighted serving reads: sum_e (1 - (1 - f_e)^N) * b_e / N
    per_exp_numel = u.numel // n_experts
    per_exp_scale = float(u.scale_bytes) / float(n_experts)
    r1 = 0.0
    r8 = 0.0
    eff_topk = float(max(1, topk)) if topk > 0 else 1.0
    for e_i, w_e in enumerate(pe_widths):
        f_e = min(1.0, eff_topk * float(p_true[e_i]))
        b_e = (per_exp_numel * (WIDTH_BITS[w_e] / 8.0) + per_exp_scale) * float(u.passes)
        r1 += (1.0 - (1.0 - f_e) ** 1) * b_e
        r8 += (1.0 - (1.0 - f_e) ** 8) * b_e / 8.0

    return {
        "widths": pe_widths,
        "w_equiv": w_eq,
        "damage": eff_damage,
        "read_1u": r1,
        "read_8u": r8,
    }


def _allocate_per_expert_widths(
    layer: int,
    layer_width: str,
    n_experts: int,
    route_counts: dict[str, dict[int, list[float]]],
    *,
    expert_err_vec: list[float] | None = None,
    routed_energy: dict[str, dict[str, dict[int, list[float]]]] | None = None,
    kind: str = "gate_up",
    prefer_speed: bool = False,
    allow_lowbit: bool = True,
    combine: str = "max",
    max_weight: float = 0.7,
    beta: float = 0.5,
) -> list[str] | None:
    """Allocate per-expert widths around a layer's width using smooth Dirichlet usage, true routed energy
    when available (else optional ``err_e``), role MSEs, ``perexpert.solve_capped``, and ``allow_lowbit`` floor."""
    dummy_u = AllocUnit(f"L{layer}.experts.{kind}", layer, "experts", (), max(1, n_experts), 0, 1.0, is_expert=True)
    res = _evaluate_per_expert_option(
        dummy_u,
        layer_width,
        n_experts,
        topk=1,
        route_counts=route_counts,
        expert_err_vec=expert_err_vec,
        routed_energy=routed_energy,
        prefer_speed=prefer_speed,
        allow_lowbit=allow_lowbit,
        combine=combine,
        max_weight=max_weight,
        beta=beta,
    )
    return res["widths"] if res is not None else None


def _active_read_bytes(
    u: AllocUnit,
    width: str,
    users: int,
    topk: int,
    n_experts: int,
    p_true: list[float] | None = None,
) -> float:
    """Hardware-neutral active bytes read per generated token at ``users`` concurrent users."""
    if u.is_expert and n_experts > 0 and topk > 0:
        if p_true is not None and len(p_true) == n_experts:
            eff_topk = float(max(1, topk))
            b_e = (u.storage_bytes(width) / float(n_experts)) * float(u.passes)
            return sum(
                (1.0 - (1.0 - min(1.0, eff_topk * float(p_e))) ** users) * b_e / float(users)
                for p_e in p_true
            )
        b = u.storage_bytes(width) * float(u.passes)
        p = 1.0 - (1.0 - min(1.0, topk / float(n_experts))) ** users
        return p * b / float(users)
    b = u.storage_bytes(width) * float(u.passes)
    return b / float(users)


def _median(vals: list[float]) -> float:
    s = sorted(vals)
    n = len(s)
    mid = n // 2
    return s[mid] if n % 2 == 1 else 0.5 * (s[mid - 1] + s[mid])


def _allowed_for_unit(
    u: AllocUnit,
    is_moe: bool,
    prefer_speed: bool,
    cap_level: int,
    *,
    n_layers: int = 1,
    alloc: str = "fast",
    floor_relax: int = 0,
    end_floor_relax: int = 0,
) -> tuple[str, ...]:
    """Delegate allowed Option-2 widths to canonical ``fitq.budget.rules.allowed_widths_for_unit``."""
    return rules.allowed_widths_for_unit(
        u.role,
        u.layer,
        n_layers,
        is_moe=is_moe,
        prefer_speed=prefer_speed,
        alloc=alloc,
        cap_level=cap_level,
        floor_relax=floor_relax,
        end_floor_relax=end_floor_relax,
    )


def _polish_assignment(
    units: list[AllocUnit],
    allowed: dict[str, tuple[str, ...]],
    obj_cost: dict[str, dict[str, float]],
    pos_in: dict[str, int],
    budget_bytes: float,
    *,
    strict_cap: bool,
) -> tuple[dict[str, int], float, float]:
    """Exact local polish for a candidate knapsack assignment (H3):
      - Pass 1: exact single-unit upgrades using leftover bytes below ``budget_bytes``
      - Pass 2 (up to 256 rounds):
          (a) pairwise ``(down, up)`` swaps inspecting ALL allowed widths ``j != idx`` (not just ``idx +/- 1``)
          (b) 1-down-then-greedy-fill so 1 large expert downgrade can fund multiple small dense upgrades!
      - Optional ``--bpw`` overshoot step (only when ``gain > 0``!).
    Returns ``(pos, total_obj, cur_exact)``.
    """
    pos = dict(pos_in)
    cur_exact = sum(u.storage_bytes(allowed[u.uid][pos[u.uid]]) for u in units)

    def _greedy_fill_from(p_cur: dict[str, int], used_cur: float, *, skip_uid: str | None = None) -> tuple[dict[str, int], float, float]:
        p_out = dict(p_cur)
        used = used_cur
        dc_gain = 0.0
        while True:
            rem = budget_bytes - used
            if rem <= 1e-6:
                break
            best_up = None
            for u in units:
                if u.uid == skip_uid:
                    continue
                al = allowed[u.uid]
                idx = p_out[u.uid]
                if idx + 1 >= len(al):
                    continue
                w0 = al[idx]
                b0 = u.storage_bytes(w0)
                c0 = obj_cost[u.uid][w0]
                for j in range(idx + 1, len(al)):
                    wj = al[j]
                    db = u.storage_bytes(wj) - b0
                    if db <= 0.0 or db > rem + 1e-9:
                        continue
                    gain = (c0 - obj_cost[u.uid][wj]) / db
                    if gain > 0.0:
                        cand = (gain, -db, u.uid, j, db, obj_cost[u.uid][wj] - c0)
                        if best_up is None or cand > best_up:
                            best_up = cand
            if best_up is None:
                break
            _, _, uid, nj, db, dc = best_up
            p_out[uid] = nj
            used += db
            dc_gain += dc
        return p_out, used, dc_gain

    # Pass 1: exact single-unit upgrades using any leftover bytes
    pos, cur_exact, _ = _greedy_fill_from(pos, cur_exact)

    # Pass 2: up to 256 rounds of all-width pairwise swaps + 1-down-then-greedy-fill!
    for _ in range(256):
        rem = budget_bytes - cur_exact
        downs: list[tuple[float, float, str, int]] = []
        ups: list[tuple[float, float, str, int]] = []
        for u in units:
            al = allowed[u.uid]
            idx = pos[u.uid]
            w0 = al[idx]
            b0 = u.storage_bytes(w0)
            c0 = obj_cost[u.uid][w0]
            for j in range(idx):
                wj = al[j]
                db = u.storage_bytes(wj) - b0
                if db < -1e-9:
                    downs.append((db, obj_cost[u.uid][wj] - c0, u.uid, j))
            for j in range(idx + 1, len(al)):
                wj = al[j]
                db = u.storage_bytes(wj) - b0
                dc = obj_cost[u.uid][wj] - c0
                if db > 1e-9 and dc < -1e-12:
                    ups.append((db, dc, u.uid, j))
        best_solo_down = None
        for db_d, dc_d, uid_d, idx_d in downs:
            if dc_d < -1e-12:
                cand = (-dc_d, -db_d, uid_d, idx_d, db_d)
                if best_solo_down is None or cand > best_solo_down:
                    best_solo_down = cand
        if best_solo_down is not None:
            _, _, uid_d, idx_d, db_d = best_solo_down
            pos[uid_d] = idx_d
            cur_exact += db_d
            pos, cur_exact, _ = _greedy_fill_from(pos, cur_exact)
            continue
        if not downs or not ups:
            break
        ups.sort(key=lambda t: t[0])
        best_swap = None
        for db_d, dc_d, uid_d, idx_d in downs:
            max_up_db = rem - db_d + 1e-9
            for db_u, dc_u, uid_u, idx_u in ups:
                if db_u > max_up_db:
                    break
                if uid_u == uid_d:
                    continue
                net_dc = dc_d + dc_u
                if net_dc < -1e-12:
                    cand = (-net_dc, -(db_d + db_u), uid_d, idx_d, uid_u, idx_u, db_d + db_u)
                    if best_swap is None or cand > best_swap:
                        best_swap = cand
        if best_swap is not None:
            _, _, uid_d, idx_d, uid_u, idx_u, net_db = best_swap
            pos[uid_d] = idx_d
            pos[uid_u] = idx_u
            cur_exact += net_db
            pos, cur_exact, _ = _greedy_fill_from(pos, cur_exact)
            continue

        # 1-down-then-greedy-fill: 1 large unit downgrade funding MULTIPLE small upgrades!
        # Prioritize top-12 largest-byte / cheapest-damage-per-byte downgrades so runtime stays fast.
        cand_downs = sorted(downs, key=lambda t: (t[1] / max(-t[0], 1.0), t[0]))[:12]
        best_multi = None
        for db_d, dc_d, uid_d, idx_d in cand_downs:
            p_try = dict(pos)
            p_try[uid_d] = idx_d
            p_filled, used_f, dc_fill = _greedy_fill_from(p_try, cur_exact + db_d, skip_uid=uid_d)
            net_dc = dc_d + dc_fill
            if net_dc < -1e-12:
                if best_multi is None or net_dc < best_multi[0]:
                    best_multi = (net_dc, p_filled, used_f)
        if best_multi is not None:
            _, pos, cur_exact = best_multi
            continue
        break

    # For --bpw (non-strict cap), allow one final smallest-overshoot step ONLY when gain > 0!
    if not strict_cap and cur_exact < budget_bytes:
        gap_below = budget_bytes - cur_exact
        best_over = None
        for u in units:
            al = allowed[u.uid]
            idx = pos[u.uid]
            if idx + 1 >= len(al):
                continue
            w0, w1 = al[idx], al[idx + 1]
            db = u.storage_bytes(w1) - u.storage_bytes(w0)
            over = db - gap_below
            if 0.0 < over < gap_below:
                gain = (obj_cost[u.uid][w0] - obj_cost[u.uid][w1]) / db
                if gain > 0.0:
                    cand = (-over, gain, u.uid, idx + 1, db)
                    if best_over is None or cand > best_over:
                        best_over = cand
        if best_over is not None:
            _, _, uid, next_idx, db = best_over
            pos[uid] = next_idx
            cur_exact += db

    total_obj = sum(obj_cost[u.uid][allowed[u.uid][pos[u.uid]]] for u in units)
    return pos, total_obj, cur_exact


def _solve_exact_dp_with_polish(
    units: list[AllocUnit],
    allowed: dict[str, tuple[str, ...]],
    cost_fn,
    budget_bytes: float,
    *,
    strict_cap: bool,
) -> tuple[dict[str, int], float]:
    """Solve multiple-choice knapsack via high-resolution exact DP (>=100k quanta) + 1-byte exact greedy cross-check
    + multi-step local polish (H3), keeping the strictly better feasible solution!"""
    budget_int = int(math.floor(budget_bytes + 1e-6))
    byte_cost: dict[str, dict[str, int]] = {
        u.uid: {w: int(math.ceil(u.storage_bytes(w))) for w in allowed[u.uid]}
        for u in units
    }
    obj_cost: dict[str, dict[str, float]] = {
        u.uid: {w: float(cost_fn(u, w)) for w in allowed[u.uid]}
        for u in units
    }

    min_total = sum(byte_cost[u.uid][allowed[u.uid][0]] for u in units)
    max_total = sum(byte_cost[u.uid][allowed[u.uid][-1]] for u in units)

    candidates: list[dict[str, int]] = []
    if budget_int <= min_total:
        candidates.append({u.uid: 0 for u in units})
    elif budget_int >= max_total:
        # H3: Guard against non-monotone costs under --prefer-speed by picking true min-cost allowed width!
        best_pos = {
            u.uid: min(
                range(len(allowed[u.uid])),
                key=lambda j, uid=u.uid, al=allowed[u.uid]: (obj_cost[uid][al[j]], byte_cost[uid][al[j]]),
            )
            for u in units
        }
        candidates.append(best_pos)
    else:
        slack = budget_int - min_total
        # H3: Discretize to >= 100,000 quanta (4x finer than before) AND cross-check with exact 1-byte solve.greedy!
        quantum = max(1, slack // 100_000)
        D_solve = {
            u.uid: {_to_solve_w(w): obj_cost[u.uid][w] for w in allowed[u.uid]}
            for u in units
        }
        allowed_solve = {
            u.uid: [_to_solve_w(w) for w in allowed[u.uid]]
            for u in units
        }

        def cost_solve(uid: str, sw: str) -> int:
            return byte_cost[uid][_from_solve_w(sw)]

        dp_asg = solve.dp(units, D_solve, cost_solve, allowed_solve, budget_int, fixed=0, quantum=quantum)
        candidates.append({u.uid: allowed[u.uid].index(_from_solve_w(dp_asg[u.uid])) for u in units})

        gr_asg = solve.greedy(units, D_solve, cost_solve, allowed_solve, budget_int, fixed=0)
        candidates.append({u.uid: allowed[u.uid].index(_from_solve_w(gr_asg[u.uid])) for u in units})

    best_res: tuple[float, float, dict[str, int]] | None = None
    for cand_pos in candidates:
        p_pol, tot_obj, used_b = _polish_assignment(
            units, allowed, obj_cost, cand_pos, budget_bytes, strict_cap=strict_cap,
        )
        if strict_cap and used_b > budget_bytes + 1e-6:
            continue
        if best_res is None or (tot_obj, used_b) < (best_res[0], best_res[1]):
            best_res = (tot_obj, used_b, p_pol)

    assert best_res is not None
    return best_res[2], best_res[1]


def generate(
    model_dir: Path,
    *,
    bpw: float | None = None,
    target_gb: float | None = None,
    vram_gib: float | None = None,
    uniform_bits: int | float | None = None,
    cards: int = 1,
    context_tokens: int = 4096,
    users: int = 1,
    kv_dtype: str = "bf16",
    reserve_gib: float = 2.0,
    drafter: str | float | None = "none",
    include_vision_vram: bool = False,
    vision: str = "int8",
    mtp: str = "keep",
    embedding: str = rules.EMBEDDING_DEFAULT,
    prefer_speed: bool = False,
    tp_safe: int | None = None,
    alloc: str = "fast",
    sensitivity_dir: Path | str | None = None,
    model_settings: str | None = None,
    quality: str = "max",
    per_expert: bool | None = None,
    per_expert_beta: float = 0.5,
    per_expert_max_weight: float = 0.7,
    per_expert_combine: str = "max",
    allow_lowbit: bool = True,
) -> dict:
    """Generate a deterministic FITQ 1.0 Option-2 mixed-width (or uniform-bits) map + full memory/VRAM plan from headers only.

    Targeting modes (give exactly one of ``bpw``, ``target_gb``, ``vram_gib``, or ``uniform_bits``):
      - ``vram_gib``: hardware-neutral GPU VRAM budget per card across ``cards`` cards, after KV cache
        (``context_tokens`` x ``users`` in ``kv_dtype``), per-user fixed state, ``drafter``, and ``reserve_gib``.
      - ``target_gb``: on-disk total file size cap in GB (1e9 bytes, including vision/MTP per options).
      - ``bpw``: target average trunk bits per weight in [2.0, 8.0].
      - ``uniform_bits``: uniform FITQ 1.0 trellis width in ``{2, 2.5, 3, 3.5, 4, 5, 6}`` (no mixed-width DP).
    """
    spec_count = sum(x is not None for x in (bpw, target_gb, vram_gib, uniform_bits))
    if spec_count != 1:
        raise AutoMapError("give exactly one of bpw, target_gb, vram_gib, or uniform_bits")
    if vision not in VALID_VISION:
        raise AutoMapError(f"--vision {vision!r}: expected one of {VALID_VISION}")
    if mtp not in VALID_MTP:
        raise AutoMapError(f"--mtp {mtp!r}: expected one of {VALID_MTP}")
    if embedding not in VALID_EMBEDDING:
        raise AutoMapError(f"--embedding {embedding!r}: expected one of {VALID_EMBEDDING}")
    if alloc not in VALID_ALLOC:
        raise AutoMapError(f"--alloc {alloc!r}: expected one of {VALID_ALLOC}")
    if cards < 1:
        raise AutoMapError(f"--cards {cards}: must be >= 1")

    eff_tp_safe = validate_tp_safe(tp_safe if tp_safe is not None else cards)

    norm_uniform_bits: int | float | None = None
    if uniform_bits is not None:
        norm_uniform_bits = parse_bits(uniform_bits)
    if bpw is not None:
        if isinstance(bpw, bool) or not math.isfinite(float(bpw)) or not (2.0 <= float(bpw) <= 8.0):
            raise AutoMapError(f"--bpw {bpw}: must be a finite number in [2.0, 8.0]")
    if target_gb is not None:
        if isinstance(target_gb, bool) or not math.isfinite(float(target_gb)) or float(target_gb) <= 0.0:
            raise AutoMapError(f"--target-gb {target_gb}: must be a finite positive number")
    if vram_gib is not None:
        if isinstance(vram_gib, bool) or not math.isfinite(float(vram_gib)) or float(vram_gib) <= 0.0:
            raise AutoMapError(f"--vram {vram_gib}: must be a finite positive number")

    info = inspect_model(Path(model_dir), model_settings=model_settings)
    trunk_units: list[AllocUnit] = list(info["units"])
    lm_head_unit: AllocUnit | None = info["lm_head_unit"]
    is_moe: bool = info["is_moe"]
    n_layers: int = info["n_layers"]
    topk: int = info["topk"]
    n_experts: int = info["n_experts"]
    total_params: int = info["total_params"]
    mapped_params: int = info["mapped_params"]
    role_params: dict[str, int] = info.get("role_params") or {}

    if prefer_speed and not is_moe:
        raise AutoMapError(
            "--prefer-speed is only supported on MoE models (on dense models every weight is read on every token, "
            "so active bytes read per token are fixed by the target size)"
        )

    sens_curves: dict[str, dict[str, float]] | None = None
    route_counts: dict[str, dict[int, list[float]]] | None = None
    routed_energy: dict[str, dict[str, dict[int, list[float]]]] | None = None
    expert_errors: dict[str, list[float]] = {}
    alloc_source = "uniform_bits" if norm_uniform_bits is not None else ALLOCATION_SOURCE_FAST
    head_in_solver = False
    if norm_uniform_bits is None and alloc == "sensitivity":
        if sensitivity_dir is None:
            raise AutoMapError("--alloc sensitivity requires --sensitivity DIR (path to measured KL damage tables)")
        sens_curves = _load_sensitivity_costs(
            Path(sensitivity_dir), trunk_units, head_unit=lm_head_unit, st=info.get("settings")
        )
        route_counts = _load_route_counts(sensitivity_dir)
        routed_energy = _load_routed_energy(sensitivity_dir)
        expert_errors = _load_expert_errors(sensitivity_dir, trunk_units, st=info.get("settings"))
        alloc_source = ALLOCATION_SOURCE_SENS
        if (
            lm_head_unit is not None
            and lm_head_unit.uid in sens_curves
            and bpw is None
            and lm_head_unit.out_rows % 16 == 0
            and lm_head_unit.in_dim % 16 == 0
        ):
            head_in_solver = True
    elif sensitivity_dir is not None:
        route_counts = _load_route_counts(sensitivity_dir)
        routed_energy = _load_routed_energy(sensitivity_dir)
        expert_errors = _load_expert_errors(sensitivity_dir, trunk_units, st=info.get("settings"))

    if per_expert is True and not is_moe:
        raise AutoMapError("--per-expert is only supported on MoE models")
    if per_expert is True and not route_counts:
        raise AutoMapError("--per-expert requires per-domain expert route_counts in --sensitivity DIR")
    use_per_expert = bool(
        is_moe
        and norm_uniform_bits is None
        and route_counts
        and (per_expert is True or (per_expert is None and (alloc == "sensitivity" or quality == "max")))
    )

    # M4: Under --bpw mode, keep lm_head outside the trunk byte budget so head savings never distort trunk bpw!
    # Under --target-gb / --vram, lm_head competes directly inside the DP so head savings spill into trunk.
    head_in_dp = bool(head_in_solver and lm_head_unit is not None and bpw is None)
    solve_units: list[AllocUnit] = list(trunk_units) + ([lm_head_unit] if head_in_dp else [])
    all_priced_units: list[AllocUnit] = list(trunk_units) + ([lm_head_unit] if (head_in_solver and lm_head_unit is not None) else [])

    emb_bytes_map = info.get("embed_bytes_by_mode") or {}
    emb_default_bytes = float(emb_bytes_map.get(rules.EMBEDDING_DEFAULT, 0.0))
    emb_selected_bytes = float(emb_bytes_map.get(embedding, emb_default_bytes))
    emb_delta_bytes = emb_selected_bytes - emb_default_bytes
    fixed_text_non_head: float = info["fixed_text_non_head_bytes"] + emb_delta_bytes
    lm_head_plain8_bytes: float = info["lm_head_bytes_plain8"]
    fixed_text_bytes: float = fixed_text_non_head if head_in_dp else (fixed_text_non_head + lm_head_plain8_bytes)
    replicated_text_bytes: float = info["replicated_text_vram_bytes"] + emb_delta_bytes
    host_table_bytes: float = info["host_table_bytes"]
    vis_disk_bytes: float = info["vision_bytes_by_mode"][vision]
    vis_vram_map = info.get("vision_vram_bytes_by_mode") or info["vision_bytes_by_mode"]
    vis_vram_bytes: float = 0.0 if vision == "omit" else vis_vram_map[vision]
    mtp_bytes: float = info["mtp_bytes_by_mode"][mtp]
    fixed_disk_bytes = fixed_text_bytes + host_table_bytes + vis_disk_bytes + mtp_bytes

    dropped_params = (
        (role_params.get("vision", 0) if vision == "omit" else 0)
        + (role_params.get("mtp", 0) if mtp == "omit" else 0)
    )
    kept_total_params = max(
        1,
        total_params - dropped_params + (lm_head_unit.numel if info["tied_embeddings"] and lm_head_unit is not None else 0),
    )

    def _hard_min_w(u: AllocUnit) -> str:
        if u.role in rules.PLAIN8_PINNED_ROLES:
            return "8"
        if u.role == "lm_head":
            return "t6" if head_in_solver else "8"
        return "2"

    min_solve_storage = sum(u.storage_bytes(_hard_min_w(u)) for u in solve_units)
    max_solve_storage = sum(u.storage_bytes("8") for u in solve_units)
    trunk_scale_total = sum(u.scale_bytes for u in trunk_units)

    end_floor_relax = 0
    floor_relax = 0
    # H5: Removed redundant always_read_scale=0.78 hack; normalized speed_weight at target_bpw operating point!
    speed_weight = 0.15 if (is_moe and prefer_speed) else 0.0
    matched_units_count = 0
    unmatched_units: list[str] = []
    warnings: list[str] = []
    pe_cache: dict[tuple[str, str], dict | None] = {}

    if norm_uniform_bits is not None:
        u_w = _BITS_TO_WIDTH_STR[float(norm_uniform_bits)]
        target_bpw = float(norm_uniform_bits)
        target_gb_val = None
        allowed = {
            u.uid: (("8",) if u.role in rules.PLAIN8_PINNED_ROLES else (u_w,))
            for u in solve_units
        }
        pos = {u.uid: 0 for u in solve_units}
        cur_bytes = sum(u.storage_bytes(allowed[u.uid][0]) for u in solve_units)

        def raw_q(u: AllocUnit, w: str) -> float:
            return u.importance * (float(u.numel) ** 0.35) * WIDTH_MSE[w]

        solver_name = "uniform_bits"
    else:
        solver_name = "dp_knapsack"
        vram_budget_info: dict | None = None
        if bpw is not None:
            target_bpw = float(bpw)
            # Trunk budgeted strictly at target_bpw (lm_head stays plain8 since head savings aren't reinvested)
            target_solve_bytes = mapped_params * (target_bpw / 8.0) + trunk_scale_total
            strict_cap = False
            target_gb_val = None
        elif target_gb is not None:
            target_gb_val = float(target_gb)
            target_total_bytes = target_gb_val * float(mem.GB)
            min_total_storage = fixed_disk_bytes + min_solve_storage
            max_total_storage = fixed_disk_bytes + max_solve_storage
            if target_total_bytes < min_total_storage - 1e-6:
                min_gb = min_total_storage / float(mem.GB)
                raise AutoMapError(
                    f"--target-gb {target_gb_val:g} is below the 2-bit floor for {kept_total_params / 1e9:.2f}B kept params "
                    f"(need >= {min_gb:.2f} GB)"
                )
            if target_total_bytes > max_total_storage + 1e-6:
                max_gb = max_total_storage / float(mem.GB)
                raise AutoMapError(
                    f"--target-gb {target_gb_val:g} exceeds the 8-bit ceiling for {kept_total_params / 1e9:.2f}B kept params "
                    f"(max <= {max_gb:.2f} GB)"
                )
            target_solve_bytes = min(max_solve_storage, target_total_bytes - fixed_disk_bytes)
            head_nom = lm_head_plain8_bytes if head_in_dp else 0.0
            target_bpw = round(max(2.0, min(8.0, (target_solve_bytes - head_nom - trunk_scale_total) * 8.0 / float(mapped_params))), 4)
            strict_cap = True
        else:
            assert vram_gib is not None
            target_gb_val = None
            vram_budget_info = mem.weight_budget_bytes_for_vram(
                vram_per_card_gib=float(vram_gib),
                cards=cards,
                kv_spec=info["kv_spec"],
                context_tokens=context_tokens,
                users=users,
                kv_dtype=kv_dtype,
                reserve_gib=reserve_gib,
                drafter=drafter,
                hidden_size=info["hidden_size"],
                replicated_text_weights_bytes=replicated_text_bytes,
                vision_bytes=vis_disk_bytes,
                vision_vram_bytes=vis_vram_bytes,
                include_vision_vram=include_vision_vram,
            )
            avail_text_bytes = vram_budget_info["text_weights_budget_bytes"]
            min_text_vram = fixed_text_bytes + min_solve_storage
            if avail_text_bytes < min_text_vram - 1e-6:
                sharded_min = max(0.0, min_text_vram - replicated_text_bytes)
                need_gib = (
                    (sharded_min / float(mem.GIB)) / cards
                    + (replicated_text_bytes / float(mem.GIB))
                    + (vis_vram_bytes / float(mem.GIB) if include_vision_vram else 0.0)
                    + vram_budget_info["kv_gib_per_card"]
                    + vram_budget_info["state_gib_per_card"]
                    + vram_budget_info["drafter_gib_per_card"]
                    + vram_budget_info["overhead_per_card_gib"]
                )
                raise AutoMapError(
                    f"--vram {vram_gib:g} GiB x {cards} cannot fit {kept_total_params / 1e9:.2f}B model + "
                    f"{context_tokens} ctx x {users} users ({kv_dtype} KV = {vram_budget_info['kv_gib_per_card']:.2f} GiB/card); "
                    f"even 2-bit needs >= {need_gib:.2f} GiB/card"
                )
            target_solve_bytes = min(max_solve_storage, avail_text_bytes - fixed_text_bytes)
            head_nom = lm_head_plain8_bytes if head_in_dp else 0.0
            target_bpw = round(max(2.0, min(8.0, (target_solve_bytes - head_nom - trunk_scale_total) * 8.0 / float(mapped_params))), 4)
            strict_cap = True

        # M4 floor relaxation order:
        #   1) Gently relax middle attn/shared down to 3-bit (NOT 2-bit!)
        #   2) Relax L0/L_last end-layer floor (3.5 -> 3 -> 2.5 -> 2) BEFORE crushing middle attn to 2-bit
        #   3) Only if still infeasible, relax middle attn/shared below 3-bit (2.5 -> 2).
        max_mid_before_end = 2 if is_moe else 1  # index of "3" in MOE (4,3.5,3,...) / DENSE (3.5,3,...) ladders
        max_mid_total = (len(rules.MOE_ATTN_SHARED_FLOOR_LADDER) if is_moe else len(rules.DENSE_ATTN_FLOOR_LADDER)) - 1
        cap_level = 0
        while True:
            allowed_try = {
                u.uid: _allowed_for_unit(
                    u, is_moe, prefer_speed, cap_level,
                    n_layers=n_layers, alloc=alloc, floor_relax=floor_relax, end_floor_relax=end_floor_relax,
                )
                for u in solve_units
            }
            floor_min = sum(u.storage_bytes(allowed_try[u.uid][0]) for u in solve_units)
            if floor_min <= target_solve_bytes + 1e-6:
                break
            if floor_relax < max_mid_before_end:
                floor_relax += 1
            elif end_floor_relax < len(rules.END_LAYER_SOFT_FLOOR_LADDER) - 1:
                end_floor_relax += 1
            elif floor_relax < max_mid_total:
                floor_relax += 1
            else:
                break

        while cap_level < 1:
            allowed_try = {
                u.uid: _allowed_for_unit(
                    u, is_moe, prefer_speed, cap_level,
                    n_layers=n_layers, alloc=alloc, floor_relax=floor_relax, end_floor_relax=end_floor_relax,
                )
                for u in solve_units
            }
            cap_max = sum(u.storage_bytes(allowed_try[u.uid][-1]) for u in solve_units)
            if cap_max >= target_solve_bytes - 1e-6:
                break
            cap_level += 1

        allowed = {
            u.uid: _allowed_for_unit(
                u, is_moe, prefer_speed, cap_level,
                n_layers=n_layers, alloc=alloc, floor_relax=floor_relax, end_floor_relax=end_floor_relax,
            )
            for u in solve_units
        }
        # H4: When allow_lowbit=False and the budget is feasible at >= 3-bit, keep all DP options >= 3-bit
        # so neither DP nor per-expert allocation trips the >1B lowbit gate after sensitivity completes!
        if not allow_lowbit:
            al_no_lb = {
                u.uid: tuple(w for w in allowed[u.uid] if WIDTH_BITS[w] >= 3.0 - 1e-9) or allowed[u.uid]
                for u in solve_units
            }
            if sum(u.storage_bytes(al_no_lb[u.uid][0]) for u in solve_units) <= target_solve_bytes + 1e-6:
                allowed = al_no_lb
            else:
                # B-P1-3: Relax soft attn/shared and L0/L_last floors down to 3-bit before falling back to < 3-bit.
                fr_try = floor_relax
                efr_try = end_floor_relax
                max_end_3bit = next(
                    (i for i, w in enumerate(rules.END_LAYER_SOFT_FLOOR_LADDER) if WIDTH_BITS[w] <= 3.0 + 1e-9),
                    len(rules.END_LAYER_SOFT_FLOOR_LADDER) - 1,
                )
                while True:
                    al_relaxed = {
                        u.uid: tuple(
                            w
                            for w in _allowed_for_unit(
                                u, is_moe, prefer_speed, cap_level,
                                n_layers=n_layers, alloc=alloc, floor_relax=fr_try, end_floor_relax=efr_try,
                            )
                            if WIDTH_BITS[w] >= 3.0 - 1e-9
                        ) or allowed[u.uid]
                        for u in solve_units
                    }
                    if sum(u.storage_bytes(al_relaxed[u.uid][0]) for u in solve_units) <= target_solve_bytes + 1e-6:
                        floor_relax = fr_try
                        end_floor_relax = efr_try
                        allowed = al_relaxed
                        break
                    if fr_try < max_mid_before_end:
                        fr_try += 1
                    elif efr_try < max_end_3bit:
                        efr_try += 1
                    else:
                        break

        # M1: Sublayer-normalized heuristic proxy (numel ** 0.35) gives small MLA/GQA bottlenecks proper extra bits
        #     without starving middle MLPs at tight budgets!
        def proxy_q(u: AllocUnit, w: str) -> float:
            return u.importance * (float(u.numel) ** 0.35) * WIDTH_MSE[w]

        sens_calib_scale = 1.0
        if sens_curves is not None:
            ratios: list[float] = []
            for u in all_priced_units:
                u_al = allowed.get(u.uid) or _allowed_for_unit(
                    u, is_moe, prefer_speed, cap_level,
                    n_layers=n_layers, alloc=alloc, floor_relax=floor_relax, end_floor_relax=end_floor_relax,
                )
                if u.uid in sens_curves:
                    matched_units_count += 1
                    for w in u_al:
                        pq = proxy_q(u, w)
                        kv = sens_curves[u.uid][w]
                        if pq > 0.0 and kv > 0.0:
                            ratios.append(kv / pq)
                elif len(u_al) > 1:
                    unmatched_units.append(u.uid)
            if ratios:
                sens_calib_scale = _median(ratios)
            if unmatched_units:
                msg = (
                    f"sensitivity allocator: {len(unmatched_units)} unit(s) unmatched in sensitivity table "
                    f"(calibrated to median KL scale {sens_calib_scale:.3e}): {', '.join(unmatched_units[:5])}"
                )
                warnings.append(msg)
                print(f"[fitq automap] WARNING: {msg}", file=sys.stderr)

        def base_q(u: AllocUnit, w: str) -> float:
            if sens_curves is not None:
                if u.uid in sens_curves:
                    return sens_curves[u.uid][w]
                return sens_calib_scale * proxy_q(u, w)
            return proxy_q(u, w)

        usage_by_layer: dict[int, tuple[list[float], list[float]]] = {}
        p_true_by_layer: dict[int, list[float]] = {}
        if route_counts is not None and n_experts > 1:
            for u in solve_units:
                if u.is_expert and u.layer not in usage_by_layer:
                    usage_res = _compute_per_expert_usage_and_shares(
                        u.layer,
                        n_experts,
                        route_counts,
                        combine=per_expert_combine,
                        max_weight=per_expert_max_weight,
                    )
                    if usage_res is not None:
                        usage_by_layer[u.layer] = usage_res
                        p_true_by_layer[u.layer] = usage_res[1]

        # H4: Precompute per-expert options BEFORE running DP so skewed MoE layers are priced with their true
        #     w_equiv damage and true routing-weighted read_1u / read_8u inside the knapsack!
        #     If tight budget already forced < 3-bit options into the DP, allow < 3-bit inside per-expert too
        #     so 3.0-bit units never hit a silent uniform cliff while 2.5-bit units split.
        eff_pe_allow_lowbit = bool(
            allow_lowbit
            or any(
                _width_bits(w) < 3.0 - 1e-9
                for u in solve_units
                if u.is_expert
                for w in allowed[u.uid]
            )
        )
        if use_per_expert and route_counts is not None and n_experts > 1:
            for u in solve_units:
                if not u.is_expert:
                    continue
                u_curve = {w: base_q(u, w) for w in WIDTH_ORDER}
                err_vec = expert_errors.get(u.uid)
                u_res = usage_by_layer.get(u.layer)
                kind_u = "down" if u.uid.endswith(".down") else "gate_up"
                re_w = (
                    _compute_per_expert_routed_energy_weight(
                        u.layer,
                        kind_u,
                        n_experts,
                        route_counts,
                        routed_energy,
                        combine=per_expert_combine,
                        max_weight=per_expert_max_weight,
                    )
                    if routed_energy is not None
                    else None
                )
                base_al = list(allowed[u.uid])
                lo_b = _width_bits(base_al[0])
                hi_b = _width_bits(base_al[-1])
                for w in base_al:
                    if w == "8":
                        continue
                    pe_cache[(u.uid, w)] = _evaluate_per_expert_option(
                        u,
                        w,
                        n_experts,
                        topk,
                        route_counts,
                        expert_err_vec=err_vec,
                        routed_energy_weight=re_w,
                        unit_damage_curve=u_curve,
                        prefer_speed=prefer_speed,
                        allow_lowbit=eff_pe_allow_lowbit,
                        combine=per_expert_combine,
                        max_weight=per_expert_max_weight,
                        beta=per_expert_beta,
                        usage_res=u_res,
                    )
                # Unlock exact fractional per-expert mean steps strictly inside the unit's allowed interval so
                # budgets near a floor (e.g. 3.20 bpw with allow_lowbit=False) split cleanly instead of snapping
                # 80%+ of units to uniform 3.0.
                if u.numel % n_experts == 0:
                    extra_frac: list[str] = []
                    for fm in _PE_FRAC_MEAN_WIDTHS:
                        fb = float(fm)
                        if not (lo_b + 1e-9 < fb < hi_b - 1e-9):
                            continue
                        if abs(2.0 * fb * n_experts - round(2.0 * fb * n_experts)) > 1e-9:
                            continue
                        pe_f = _evaluate_per_expert_option(
                            u,
                            fm,
                            n_experts,
                            topk,
                            route_counts,
                            expert_err_vec=err_vec,
                            routed_energy_weight=re_w,
                            unit_damage_curve=u_curve,
                            prefer_speed=prefer_speed,
                            allow_lowbit=eff_pe_allow_lowbit,
                            combine=per_expert_combine,
                            max_weight=per_expert_max_weight,
                            beta=per_expert_beta,
                            usage_res=u_res,
                        )
                        if pe_f is not None and pe_f.get("damage") is not None and len(set(pe_f["widths"])) > 1:
                            pe_cache[(u.uid, fm)] = pe_f
                            extra_frac.append(fm)
                    if extra_frac:
                        allowed[u.uid] = tuple(sorted(base_al + extra_frac, key=_width_bits))

        def raw_q(u: AllocUnit, w: str) -> float:
            pe_opt = pe_cache.get((u.uid, w))
            if pe_opt is not None and pe_opt.get("damage") is not None:
                return float(pe_opt["damage"])
            return base_q(u, w)

        def unit_read_1u(u: AllocUnit, w: str) -> float:
            pe_opt = pe_cache.get((u.uid, w))
            if pe_opt is not None:
                return float(pe_opt["read_1u"])
            return _active_read_bytes(u, w, 1, topk, n_experts, p_true=p_true_by_layer.get(u.layer))

        def unit_read_8u(u: AllocUnit, w: str) -> float:
            pe_opt = pe_cache.get((u.uid, w))
            if pe_opt is not None:
                return float(pe_opt["read_8u"])
            return _active_read_bytes(u, w, 8, topk, n_experts, p_true=p_true_by_layer.get(u.layer))

        # H5: Normalize s_q, s_r1, s_r8 independently AT THE OPERATING POINT target_bpw!
        op_w = {
            u.uid: min(allowed[u.uid], key=lambda w: abs(_width_bits(w) - target_bpw))
            for u in solve_units
        }
        s_q = sum(raw_q(u, op_w[u.uid]) for u in solve_units) or 1.0
        s_r1 = sum(unit_read_1u(u, op_w[u.uid]) for u in solve_units) or 1.0
        s_r8 = sum(unit_read_8u(u, op_w[u.uid]) for u in solve_units) or 1.0

        def cost(u: AllocUnit, w: str) -> float:
            qn = raw_q(u, w) / s_q
            if speed_weight <= 0.0:
                return qn
            rn = 0.5 * (unit_read_1u(u, w) / s_r1) + 0.5 * (unit_read_8u(u, w) / s_r8)
            return (1.0 - speed_weight) * qn + speed_weight * rn

        pos, cur_bytes = _solve_exact_dp_with_polish(
            solve_units, allowed, cost, target_solve_bytes, strict_cap=strict_cap
        )

    groups: dict[str, str] = {}
    code_params: Counter[str] = Counter()
    role_widths: dict[str, Counter[str]] = {}
    mapped_payload = 0.0
    actual_solve_bytes = 0.0
    read_1u = 0.0
    read_8u = 0.0
    total_damage = 0.0
    lowbit_params = 0
    head_default_kind = rules.HEAD_FAST_DEFAULT if info.get("lm_head_16_aligned", True) else "int8row"
    head_width = head_default_kind
    per_expert_applied = False
    if norm_uniform_bits is not None:
        p_true_by_layer = {}
        if route_counts is not None and n_experts > 1:
            for u in solve_units:
                if u.is_expert and u.layer not in p_true_by_layer:
                    usage_res = _compute_per_expert_usage_and_shares(
                        u.layer,
                        n_experts,
                        route_counts,
                        combine=per_expert_combine,
                        max_weight=per_expert_max_weight,
                    )
                    if usage_res is not None:
                        p_true_by_layer[u.layer] = usage_res[1]

    for u in solve_units:
        w = allowed[u.uid][pos[u.uid]]
        total_damage += raw_q(u, w)
        if u.role == "lm_head":
            cname = WIDTH_CODE[w]
            head_width = cname
            role_widths.setdefault(u.role, Counter())[cname] += 1
            read_1u += _active_read_bytes(u, w, 1, topk, n_experts)
            read_8u += _active_read_bytes(u, w, 8, topk, n_experts)
            actual_solve_bytes += u.storage_bytes(w)
            continue

        pe_opt = pe_cache.get((u.uid, w)) if (use_per_expert and u.is_expert) else None
        pe_widths = pe_opt["widths"] if pe_opt is not None else None

        if pe_widths is not None and len(set(pe_widths)) > 1:
            per_expert_applied = True
            per_exp_numel = u.numel // n_experts
            base_k, kind_suf = u.keys[0].rsplit(".", 1)
            unit_payload = 0.0
            for e_idx, w_e in enumerate(pe_widths):
                groups[f"{base_k}.{e_idx}.{kind_suf}"] = w_e
                cn_e = WIDTH_CODE[w_e]
                role_widths.setdefault(u.role, Counter())[cn_e] += 1
                code_params[cn_e] += per_exp_numel
                unit_payload += per_exp_numel * (WIDTH_BITS[w_e] / 8.0)
                if WIDTH_BITS[w_e] < 3.0:
                    lowbit_params += per_exp_numel
            mapped_payload += unit_payload
            unit_storage = unit_payload + u.scale_bytes
            actual_solve_bytes += unit_storage
            # H4: True routing-weighted serving reads (hot experts are wider -> read_1u > uniform!)
            read_1u += float(pe_opt["read_1u"])
            read_8u += float(pe_opt["read_8u"])
        else:
            cname = WIDTH_CODE[w]
            role_widths.setdefault(u.role, Counter())[cname] += 1
            read_1u += _active_read_bytes(u, w, 1, topk, n_experts, p_true=p_true_by_layer.get(u.layer))
            read_8u += _active_read_bytes(u, w, 8, topk, n_experts, p_true=p_true_by_layer.get(u.layer))
            code_params[cname] += u.numel
            mapped_payload += u.payload_bytes(w)
            actual_solve_bytes += u.storage_bytes(w)
            if WIDTH_BITS[w] < 3.0:
                lowbit_params += u.numel
            for k in u.keys:
                groups[k] = w

    cur_bytes = actual_solve_bytes

    # Account for default lm_head when not inside solve_units (fast/unmeasured or --bpw mode)
    if not head_in_dp and lm_head_plain8_bytes > 0.0:
        read_1u += lm_head_plain8_bytes
        read_8u += lm_head_plain8_bytes / 8.0
        role_widths.setdefault("lm_head", Counter())[head_default_kind] += 1

    text_weights_bytes = fixed_text_bytes + cur_bytes
    predicted_disk_bytes = fixed_disk_bytes + cur_bytes
    predicted_trunk_bpw = (mapped_payload * 8.0) / float(mapped_params)
    predicted_total_bpw = (predicted_disk_bytes * 8.0) / float(kept_total_params)

    # Full serving VRAM breakdown using memory.py (single source of truth!)
    serving_vram = mem.estimate_serving_vram(
        text_weights_bytes=text_weights_bytes,
        replicated_text_weights_bytes=replicated_text_bytes,
        vision_bytes=vis_disk_bytes,
        vision_vram_bytes=vis_vram_bytes,
        include_vision_vram=include_vision_vram,
        kv_spec=info["kv_spec"],
        context_tokens=context_tokens,
        users=users,
        kv_dtype=kv_dtype,
        cards=cards,
        vram_per_card_gib=vram_gib,
        reserve_gib=reserve_gib,
        drafter=drafter,
        hidden_size=info["hidden_size"],
    )

    # Native TP compatibility under eff_tp_safe (matches settings.recipe['rot_in_max'/'rot_out_max'] / driver.py & fitq verify!)
    st_obj = info.get("settings")
    rec_cfg = st_obj.recipe if (st_obj is not None and hasattr(st_obj, "recipe") and isinstance(st_obj.recipe, dict)) else {}
    rot_in_max_cfg = rec_cfg.get("rot_in_max")
    rot_out_max_cfg = rec_cfg.get("rot_out_max", 128)
    col_sharded_pairs = [
        (k, tp_safe_block(k, tp_div=eff_tp_safe, max_block=rot_in_max_cfg))
        for k in info["col_sharded_dims"]
    ]
    row_sharded_pairs = [
        (n_out, tp_safe_block(n_out, tp_div=eff_tp_safe, max_block=rot_out_max_cfg))
        for n_out in info.get("row_sharded_dims", [])
    ]
    native_tp = native_tp_compatibility(col_sharded_pairs, row_sharded=row_sharded_pairs)

    # Upfront conversion-time RAM/VRAM/scratch estimate (D4, including n_apps/carry_mult for looped & hc_mult for hyper-conn)
    conv_est = mem.estimate_conversion_resources(
        n_layers=info["n_layers"],
        hidden_size=info["hidden_size"],
        max_layer_params=info["max_layer_params"],
        max_linear_dim=info["max_linear_dim"],
        is_moe=is_moe,
        quality=quality,
        total_params=total_params,
        n_apps=info.get("n_apps"),
        hc_mult=int(info.get("hc_mult") or 1),
        carry_mult=info.get("carry_mult"),
        has_history=bool(info.get("has_history", False)),
    )

    code_shares = {
        c: round(n / float(mapped_params), 4)
        for c, n in sorted(code_params.items(), key=lambda kv: -kv[1])
    }
    role_summary = {r: dict(sorted(cnt.items())) for r, cnt in sorted(role_widths.items())}

    needs_lowbit = bool(lowbit_params > LOWBIT_GATE_WEIGHTS)
    loop_passes = info.get("loop_passes") or {}

    width_map = {
        "format": WIDTHMAP_FORMAT,
        "allocation_source": alloc_source,
        "groups": dict(sorted(groups.items())),
    }
    summary = {
        "allocation_source": alloc_source,
        "solver": solver_name,
        "alloc": alloc,
        "prefer_speed": bool(prefer_speed),
        "speed_weight": speed_weight,
        "per_expert": per_expert_applied,
        "is_moe": is_moe,
        "n_layers": info["n_layers"],
        "loop_passes": {str(k): v for k, v in sorted(loop_passes.items())},
        "group_count": len(groups),
        "unit_count": len(trunk_units),
        "mapped_params": mapped_params,
        "total_params": total_params,
        "lowbit_params": lowbit_params,
        "needs_lowbit": needs_lowbit,
        "head_width": head_width,
        "tied_embeddings": info["tied_embeddings"],
        "has_table": info["has_table"],
        "table_mode": info["table_mode"],
        "end_floor_relax": end_floor_relax,
        "floor_relax": floor_relax,
        "target_bpw": round(target_bpw, 4),
        "target_gb": target_gb_val,
        "target_vram_gib": vram_gib,
        "predicted_bpw": round(predicted_trunk_bpw, 4),
        "predicted_total_bpw": round(predicted_total_bpw, 4),
        "predicted_gb": round(predicted_disk_bytes / float(mem.GB), 4),
        "disk_gb": round(predicted_disk_bytes / float(mem.GB), 4),
        "text_gpu_vram_gib": round(text_weights_bytes / float(mem.GIB), 4),
        "replicated_text_vram_gib": round(replicated_text_bytes / float(mem.GIB), 4),
        "vision_mode": vision,
        "vision_disk_gb": round(vis_disk_bytes / float(mem.GB), 4),
        "vision_vram_gib": round(vis_vram_bytes / float(mem.GIB), 4) if include_vision_vram else 0.0,
        "has_vision": info["has_vision"],
        "mtp_mode": mtp,
        "mtp_disk_gb": round(mtp_bytes / float(mem.GB), 4),
        "has_mtp": info["has_mtp"],
        "embedding_mode": embedding,
        "embedding_disk_gb": round(emb_selected_bytes / float(mem.GB), 4),
        "host_table_gb": round(host_table_bytes / float(mem.GB), 4),
        "active_read_gb_1u": round(read_1u / float(mem.GB), 6),
        "active_read_gb_8u": round(read_8u / float(mem.GB), 6),
        "predicted_damage_proxy": round(total_damage, 6),
        "code_shares": code_shares,
        "role_widths": role_summary,
        "tp_safe": eff_tp_safe,
        "native_tp": native_tp,
        "serving_vram": serving_vram,
        "conversion_resources": conv_est,
        "sensitivity_matched_units": matched_units_count,
        "sensitivity_unmatched_units": len(unmatched_units),
        "warnings": warnings,
    }
    return {"width_map": width_map, "summary": summary}


def write_width_map(width_map: dict, path: Path) -> Path:
    """Write a ``qf-widthmap/1`` JSON document to ``path`` atomically."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(width_map, indent=1, sort_keys=True) + "\n", encoding="utf-8")
    tmp.replace(path)
    return path

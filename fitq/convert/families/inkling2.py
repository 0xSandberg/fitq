# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Morrowmake
"""Inkling-2-Mini (transformers 5.24 `inkling2_loop`, text model `inkling2_loop_text` under text_config), one decoder
layer APPLICATION at a time (fitq.convert.arch contract; code path 'inkling2_loop').

Source: transformers 5.24.0 models/inkling2_loop/modeling_inkling2_loop.py (Inkling2LoopTextModel.forward, the four
decoder-layer classes, Inkling2LoopForCausalLM.forward) and conversion_mapping.py / core_model_loading.py (the
load-time conversion of the original checkpoint, used here as transformers uses it). The decoder layers are
transformers' own, called exactly as Inkling2LoopTextModel.forward calls them; tests/test_inkling2_arch.py proves the
layer-by-layer outputs equal the model's own forward.

What differs from the decoder code path (fitq.convert.arch.DecoderArch):
- LOOPED LAYERS. Layers loop_start .. loop_end-1 (config loop_layer_index_start / _end) run loop_num_passes times with
  the same weights. `schedule` lists the layer APPLICATIONS in run order, (layer, pass): 0..ls-1, then the loop layers
  once per pass, then le..L-1 (Inkling-2-Mini: 24 layers, 48 applications). A layer's weights are the same in every
  pass; run_layer(layer, l, x, ids, app=a) runs application a (needed for a loop layer: its inputs depend on the pass).
- ATTENTION RESIDUALS. A layer reads a learned mix of earlier blocks' outputs ("block states", one entry per block of
  n_layers_per_attn_res_block layers, appended at each block-boundary layer's input). Passes after the first restart
  from the pre-loop state (hidden + block states before layer loop_start) and receive "messages" from the previous
  pass (message_input over that pass's own block states and final hidden). The state carried from application to
  application is therefore wider than the hidden size: [B, S, W] with W = D x slots, slots = current hidden, block
  states, pre-loop hidden + block states, previous pass's block states + hidden (`slots`, fixed per model; unused
  slots are zero). Every slot holds the model dtype values transformers holds (bf16 in a bf16 model).
- NAMES. Checkpoint names (model.llm.*: attn.wq_du, controllers.*, attn_res.*_queries.<i>, middle_cycle_* ...) are
  renamed to module names by transformers' own conversion mapping (architecture.conversion_mapping); the converters
  it names (gate/up interleave, message-query merge, padded-vocabulary cut) are applied with transformers' own ops.
  Records keep the checkpoint names (settings architecture.checkpoint_local: decoder-layer module name -> checkpoint
  name, checked against the mapping by the test).
- Routed experts: transformers' per-expert gating (`_apply_gate`, softcapped SwiGLU) with tokens grouped per expert,
  summed in fp32 as Inkling2LoopExperts.forward does; the router pinned to 'sigmoid_score_bias_topk_scaled'.
- Ends: embedding = embedding row then embed_norm; final = final_input (attention residual over the block states) then
  the final norm; logits = head rows 0..unpadded_vocab_size-1, fp32, tanh soft cap (final_logit_softcapping).
- The parameters transformers keeps in fp32 in a 16-bit model (_keep_in_fp32_modules_strict) are filled in fp32.
Not here (refused or not built): the vision tower and the drafter (mtp.safetensors) stay as shipped; a KV cache.
"""
from __future__ import annotations

import importlib
import threading
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from fitq.convert.arch import (
    DecoderArch,
    offloaded_experts_forward,
    pin_router,
    refuse_empty_buffers,
    register_family,
)
from fitq.convert.ckpt import Checkpoint
from fitq.convert.settings import for_model

_CONV_PROBE_LOCK = threading.Lock()


def experts_forward_f32(self, hidden_states, top_k_index, top_k_weights):
    """Inkling2LoopExperts.forward with tokens grouped per expert by one argsort: per expert gate_up linear, the
    class's own _apply_gate, down linear, times the routing weight, summed in fp32 (as the class does), one cast at the
    end. Experts in ascending order, as the class's loop over expert_hit."""
    if (
        self.gate_up_proj.device != hidden_states.device
        or self.down_proj.device != hidden_states.device
        or getattr(self, "_offload_experts", False)
    ):
        return offloaded_experts_forward(self, hidden_states, top_k_index, top_k_weights, variant="f32")
    T, K = top_k_index.shape
    flat = top_k_index.reshape(-1)
    order = torch.argsort(flat, stable=True)
    counts = torch.bincount(flat, minlength=self.num_experts).tolist()
    tok = order // K
    wts = top_k_weights.reshape(-1)[order]
    out = torch.zeros(hidden_states.shape, dtype=torch.float32, device=hidden_states.device)
    a0 = 0
    for e, c in enumerate(counts[: self.num_experts]):
        if not c:
            continue
        t = tok[a0:a0 + c]
        h = self._apply_gate(F.linear(hidden_states[t], self.gate_up_proj[e]))
        h = F.linear(h, self.down_proj[e]) * wts[a0:a0 + c, None]
        out.index_add_(0, t, h.to(out.dtype))
        a0 += c
    return out.to(hidden_states.dtype)


class _DtypeOf:
    """stands for the model in transformers' conversion ops (they ask it the target parameter's dtype only)"""

    def __init__(self, dtype):
        self.dtype = dtype

    def get_parameter(self, name):
        return torch.empty(0, dtype=self.dtype)


@register_family("inkling2_loop")
class Inkling2LoopArch(DecoderArch):
    """Inkling-2-Mini text model, one decoder-layer application at a time (module docstring)."""
    CODE_PATH = "inkling2_loop"

    def __init__(self, path, device="cuda", dtype=torch.bfloat16, settings=None):   # noqa: D401 (own config)
        from transformers import AutoConfig
        from transformers.conversion_mapping import get_checkpoint_conversion_mapping
        from transformers.core_model_loading import WeightConverter, WeightRenaming, rename_source_key
        self.path = Path(path)
        self.dev, self.dtype = device, dtype
        self.st = st = settings or for_model(path)
        self.ck = Checkpoint(path)
        cfg = AutoConfig.from_pretrained(path)
        self.model_type = cfg.model_type
        if self.model_type not in st.model_types or st.arch["code_path"] != self.CODE_PATH:
            raise ValueError(f"{path}: model_type {self.model_type!r} with settings {st.name} (code path "
                             f"{st.arch['code_path']}) is not a {type(self).__name__} model")
        self.M = M = importlib.import_module(st.arch["transformers_module"])
        c = st.arch["classes"]
        self.Norm, self.Rot = getattr(M, c["norm"]), None
        self.layer_classes = {k: getattr(M, v) for k, v in c["layers"].items()}   # 'sliding|full', 'loop|plain'
        self.tc = tc = getattr(cfg, st.arch["text_config"]) if st.arch["text_config"] else cfg
        tc._attn_implementation = "eager"   # the model's only attention (_supports_sdpa / flash / flex False)
        tc.use_cache = False
        self.check_layer_types()
        self.n_layers = L = tc.num_hidden_layers
        self.D = D = tc.hidden_size
        self.moe = st.moe
        self.tied = bool(getattr(tc, "tie_word_embeddings", False))
        if self.tied:
            raise ValueError("inkling2_loop: the converter expects separate embedding and head tensors")
        self.keep_fp32 = tuple(M.Inkling2LoopPreTrainedModel._keep_in_fp32_modules_strict or ())

        # -- the loop schedule and the carried state's slots
        self.loop = (tc.loop_layer_index_start, tc.loop_layer_index_end)
        self.passes = P = tc.loop_num_passes
        self.block = tc.n_layers_per_attn_res_block
        ls, le = self.loop
        if not (0 < ls <= le <= L) or P < 1:
            raise ValueError(f"inkling2_loop: loop layers {ls}..{le - 1} of {L}, {P} passes: not a supported loop")
        self.schedule = ([(l, 0) for l in range(ls)] + [(l, p) for p in range(P) for l in range(ls, le)]
                         + [(l, 0) for l in range(le, L)])
        self.counts = []   # per application: (block states, pre-loop block states, previous pass's block states)
        nb = npre = nprev = 0
        for l, p in self.schedule:
            if l == ls and p == 0:
                npre = nb
            elif l == ls:
                nprev, nb = nb - npre - 1, npre
            self.counts.append((nb, npre, nprev))
            nb += l % self.block == 0
        self.final_blocks = nb
        nbm = max(max(n for n, _, _ in self.counts), nb)
        self.slots = {"h": (0, 1), "blocks": (1, nbm)}
        if P > 1:
            o = 1 + nbm
            self.slots.update(pre_h=(o, 1), pre_blocks=(o + 1, npre), prev_blocks=(o + 1 + npre, nprev),
                              prev_h=(o + 1 + npre + nprev, 1))
        self.W = D * sum(n for _, n in self.slots.values())

        # -- names: transformers' own load-time conversion
        mp = get_checkpoint_conversion_mapping(st.arch["conversion_mapping"])
        ren = [t for t in mp if isinstance(t, WeightRenaming)]
        self._converters = [t for t in mp if isinstance(t, WeightConverter)]
        self.target, self.conv_of = {}, {}
        for k in self.ck.names(st.prefix):
            t, src = rename_source_key(k, ren, self._converters)
            self.target[k] = t
            if src is not None:
                self.conv_of[k] = next(cv for cv in self._converters if src in cv.source_patterns)
        lp = st.arch["module_layer_prefix"]   # the decoder layers' module prefix after the renames ('model.layers.')
        self.layer_src: dict = {}   # layer -> {module-local name: [checkpoint names]}
        self.model_src: dict = {}   # model-level module name -> [checkpoint names]
        for k, t in self.target.items():
            if t.startswith(lp):
                l, _, local = t[len(lp):].partition(".")
                self.layer_src.setdefault(int(l), {}).setdefault(local, []).append(k)
            else:
                self.model_src.setdefault(t, []).append(k)
        for l in range(L):
            if l not in self.layer_src:
                raise KeyError(f"{path}: no checkpoint tensors for decoder layer {l}")
        mn = st.arch["model_names"]   # model-level module names (after the renames)
        self.head_name = st.head_name
        self.embed_w = self._model_tensor(mn["embedding"]).to(device, dtype)
        with torch.device("meta"):
            en = self.Norm(D, eps=tc.rms_norm_eps)
            norm = self.Norm(D, eps=tc.rms_norm_eps)
            fin = M.Inkling2LoopBlockAttentionResidual(tc)
            msg = M.Inkling2LoopMessageAttentionResidual(tc) if P > 1 else None
        self.embed_norm = self._fill(en, {"weight": self._model_tensor(mn["embed_norm"])}, "embedding norm")
        self.norm = self._fill(norm, {"weight": self._model_tensor(mn["final_norm"])}, "final norm")
        self.final_input = self._fill(fin, {"query": self._model_tensor(mn["final_input"])}, "final input",
                                      keep_name="final_input")
        self.message_input = (self._fill(msg, {"query": self._model_tensor(mn["message_input"])}, "message input",
                                         keep_name="message_input") if msg is not None else None)
        self.unpadded = int(getattr(tc, "unpadded_vocab_size", None) or tc.vocab_size)
        self.rotary = None
        self._kw: dict = {}

    def identity(self) -> dict:
        d = super().identity()
        d.update(carry_width=self.W, schedule=[list(a) for a in self.schedule])
        return d

    # -- names ------------------------------------------------------------------------------------------------------
    def _convert(self, cv, srcs: dict) -> torch.Tensor:
        """transformers' converter cv on its source tensors {checkpoint name: tensor} (its own ops, in order)"""
        d = {}
        for k, t in srcs.items():
            pat = next(p for p in cv.source_patterns if self.conv_of[k] is cv and _matches(p, k))
            d[pat] = t
        for op in cv.operations:
            d = op.convert(d, source_patterns=cv.source_patterns, target_patterns=cv.target_patterns,
                           model=_DtypeOf(self.dtype), config=self.tc, full_layer_name=cv.target_patterns[0])
        if len(d) != 1:
            raise RuntimeError(f"converter {cv.source_patterns}: {len(d)} outputs, one expected")
        return next(iter(d.values()))

    def _probe_converter_row_perm(self, cv, src_name: str, shape: tuple[int, ...]) -> tuple[bool, np.ndarray | None]:
        """Verify whether single-source WeightConverter `cv` is a pure dim=-2 row permutation (e.g. Inkling-2
        gate/up de-interleave) so packed NVFP4/MXFP8 weights stay compact on host and dequantize on GPU."""
        if len(shape) not in (2, 3):
            return False, None
        n_rows = int(shape[-2])
        if n_rows <= 0 or n_rows > (1 << 23):
            return False, None
        key = (id(cv), len(shape), n_rows)
        with _CONV_PROBE_LOCK:
            cache = getattr(self, "_conv_row_perm_cache", None)
            if cache is None:
                cache = {}
                self._conv_row_perm_cache = cache
            if key in cache:
                return cache[key]
        probe_shape = (1, n_rows, 1) if len(shape) == 3 else (n_rows, 1)
        try:
            p1 = torch.arange(n_rows, dtype=torch.float32).view(*probe_shape)
            p2 = p1 + 1024.0
            o1 = self._convert(cv, {src_name: p1})
            o2 = self._convert(cv, {src_name: p2})
            ok = False
            perm: np.ndarray | None = None
            if tuple(o1.shape) == probe_shape and tuple(o2.shape) == probe_shape:
                f1 = o1.reshape(-1).float()
                f2 = o2.reshape(-1).float()
                if torch.equal(f2 - f1, torch.full_like(f1, 1024.0)):
                    idx = f1.to(torch.int64).numpy()
                    if torch.equal(f1, torch.from_numpy(idx.astype(np.float32))):
                        ident = np.arange(n_rows, dtype=np.int64)
                        if np.array_equal(idx, ident):
                            ok, perm = True, None
                        elif np.array_equal(np.sort(idx), ident):
                            ok, perm = True, np.ascontiguousarray(idx, dtype=np.int64)
        except Exception:
            ok, perm = False, None
        with _CONV_PROBE_LOCK:
            self._conv_row_perm_cache[key] = (ok, perm)
        return ok, perm

    def _tensor_of(self, names: list, allow_packed: bool = False):
        """the module tensor made from its checkpoint tensors (one renamed tensor, or a converter's inputs).
        When ``allow_packed=True``, block-scaled FP4/FP8 weights stay compact as ``PackedBlockFP``."""
        from fitq.format.blockfp_gpu import PackedBlockFP, is_packed_blockfp_source
        cvs = {id(self.conv_of[k]) for k in names if k in self.conv_of}
        if not cvs:
            if len(names) != 1:
                raise KeyError(f"{names}: several checkpoint tensors renamed to one module tensor")
            if allow_packed:
                bfp = self.ck.blockfp(names[0])
                if bfp is not None and is_packed_blockfp_source(bfp):
                    return PackedBlockFP.from_block_source(bfp)
            return self.ck.get(names[0])
        if len(cvs) != 1 or len(names) != len([k for k in names if k in self.conv_of]):
            raise KeyError(f"{names}: mixed converters")
        cv = self.conv_of[names[0]]
        if allow_packed and len(names) == 1:
            bfp = self.ck.blockfp(names[0])
            if bfp is not None and is_packed_blockfp_source(bfp):
                ok, perm = self._probe_converter_row_perm(cv, names[0], bfp.shape)
                if ok:
                    return PackedBlockFP.from_block_source(bfp, row_order=perm)
        return self._convert(cv, {k: self.ck.get(k) for k in names})

    def _model_tensor(self, name: str) -> torch.Tensor:
        if name not in self.model_src:
            raise KeyError(f"{self.path}: no checkpoint tensor converts to {name}")
        return self._tensor_of(self.model_src[name])

    def layer_names(self, l: int) -> list[str]:
        return [k for v in self.layer_src[l].values() for k in v]

    def read_layer(self, l: int, pool=None) -> dict:
        """layer l's module tensors {module-local name: tensor | PackedBlockFP} (renamed / converted as transformers loads them)"""
        items = list(self.layer_src[l].items())
        if pool is None or len(items) <= 1:
            return {local: self._tensor_of(names, allow_packed=True) for local, names in items}
        futs = {local: pool.submit(self._tensor_of, names, True) for local, names in items}
        return {local: f.result() for local, f in futs.items()}

    # -- layers -----------------------------------------------------------------------------------------------------
    def is_loop(self, l: int) -> bool:
        return self.loop[0] <= l < self.loop[1]

    def new_layer(self, l: int) -> nn.Module:
        kind = "sliding" if self.tc.layer_types[l] == self.st.arch["sliding_type"] else "full"
        return self.layer_classes[f"{kind}_{'loop' if self.is_loop(l) else 'plain'}"](self.tc, l)

    def _fill(self, mod: nn.Module, raw: dict, where: str, keep_name: str = "") -> nn.Module:
        """mod (meta device) filled from raw (name -> tensor or PackedBlockFP, every parameter and buffer exactly once)
        in the model dtype, transformers' fp32-kept ones in fp32 (keep_name: the module's own name in the model)"""
        from fitq.convert.arch import set_module_tensor
        from fitq.format.blockfp_gpu import materialize_tensor
        offload_names, chunk_size = self._plan_layer_offload(raw, where)
        params = dict(mod.named_parameters()) | dict(mod.named_buffers())
        filled = set()
        for name, t in raw.items():
            if name not in params:
                raise KeyError(f"{where}: checkpoint tensor {name} is not a parameter of {type(mod).__name__}")
            p = params[name]
            if tuple(p.shape) != tuple(t.shape):
                raise ValueError(f"{where}: {name} shape {tuple(t.shape)} != module {tuple(p.shape)}")
            full = f"{keep_name}.{name}" if keep_name else name
            want = self._param_dtype(full, p, t)
            target_dev = torch.device("cpu") if name in offload_names else self.dev
            set_module_tensor(mod, name, materialize_tensor(t, target_dev, want, compute_device=self.dev))
            filled.add(name)
        missing = [n for n in params if n not in filled]
        if missing:
            raise KeyError(f"{where}: parameters without a checkpoint tensor: {missing}")
        refuse_empty_buffers(mod, where, filled)
        mod.eval().requires_grad_(False)
        ex = self.experts(mod)
        if ex is not None:
            ex.forward = experts_forward_f32.__get__(ex)
            if offload_names:
                self._mark_offloaded_experts(ex, chunk_size)
            pin_router(self.router(mod), self.st.arch["routers"])
        return mod

    def expert_blocks(self, l: int) -> dict:
        """{kind: (fitq.format.blockfp.BlockSource, row order | None)} of layer l's routed experts as released (NVFP4 /
        MXFP8 w13 / w2, fitq.format.blockfp), for width 'asis' (fitq.convert.layer.asis_record); w13's rows are interleaved gate /
        up in the checkpoint (transformers' Inkling2 converter de-interleaves them): their order into the module's
        gate_up rows. {} when the layer's experts are not block-scaled (e.g. the tiny BF16 model)"""
        from fitq.format.blockfp import gate_up_order
        xm = self.st.arch["experts"]["module"]
        out = {}
        for local, kind in ((f"{xm}.gate_up_proj", "gate_up"), (f"{xm}.down_proj", "down")):
            names = self.layer_src[l].get(local) or []
            src = self.ck.blockfp(names[0]) if len(names) == 1 else None
            if src is None:
                continue
            if not src.experts:
                raise ValueError(f"layer {l}: {names[0]} is block-scaled but not a per-expert tensor")
            out[kind] = (src, gate_up_order(src.shape[1], "interleaved") if kind == "gate_up" else None)
        return out

    def build_layer(self, l: int, raw: dict | None = None) -> nn.Module:
        raw = self.read_layer(l, self.read_pool) if raw is None else raw
        with torch.device("meta"):
            layer = self.new_layer(l)
        layer = self._fill(layer, raw, f"layer {l}")
        ex = self.experts(layer)
        if ex is not None:
            ex.fitq_blocks = self.expert_blocks(l)   # width 'asis': the released bytes (fitq.convert.layer.asis_record)
        return layer

    def layer_kwargs(self, B: int, S: int) -> dict:
        """The kwargs Inkling2LoopTextModel.forward passes to a decoder layer of each config layer type (unpadded
        batch, positions 0..S-1, no cache), made by its own functions."""
        key = (B, S)
        if key not in self._kw:
            x = torch.zeros(B, S, self.D, dtype=self.dtype, device=self.dev)
            pos = torch.arange(S, device=self.dev).unsqueeze(0)
            mk = dict(config=self.tc, inputs_embeds=x, attention_mask=None, cache=None, position_ids=pos)
            conv = getattr(self.M, self.st.arch["conv_mask"])(**mk)
            kw = {}
            for t, fn in self.st.arch["layer_types"].items():
                sliding = t == self.st.arch["sliding_type"]
                kw[t] = dict(attention_mask=getattr(self.M, fn)(**mk), conv_mask=conv, cache=None, position_ids=pos,
                             relative_distance=self.M.get_relative_distance(x, None, is_sliding=sliding))
            self._kw = {key: kw}
        return self._kw[key]

    # -- the carried state ------------------------------------------------------------------------------------------
    def app_of(self, l: int, app: int | None) -> int:
        """the application index of layer l (app: given for a loop layer; checked)"""
        if app is None:
            hits = [a for a, (m, _) in enumerate(self.schedule) if m == l]
            if len(hits) != 1:
                raise ValueError(f"layer {l} runs {len(hits)} times (loop layer): run_layer needs its application")
            return hits[0]
        if self.schedule[app][0] != l:
            raise ValueError(f"application {app} is layer {self.schedule[app][0]}, not {l}")
        return app

    def _get(self, x: torch.Tensor, slot: str, n: int | None = None) -> torch.Tensor:
        o, m = self.slots[slot]
        n = m if n is None else n
        return x[..., o * self.D:(o + n) * self.D].unflatten(-1, (n, self.D))

    def _pack(self, B: int, S: int, **parts) -> torch.Tensor:
        """[B, S, W] from {slot: [B, S, n, D]} (fewer entries than the slot holds: zero tail)"""
        x = torch.zeros(B, S, self.W, dtype=self.dtype, device=self.dev)
        for slot, v in parts.items():
            o, m = self.slots[slot]
            n = v.shape[-2]
            if n > m:
                raise ValueError(f"slot {slot}: {n} entries > {m}")
            x[..., o * self.D:(o + n) * self.D] = v.flatten(-2).to(self.dtype)
        return x

    # -- the state as a history of hidden states (fitq.convert.hout: the forward stores only each application's output)
    def history_refs(self, a: int) -> dict:
        """application a's INPUT state (a = len(schedule): the final state) as indices into the history of hidden
        states: 0 = the embedding, j + 1 = application j's output. {slot: [indices]} (a slot not listed or [] = zeros).
        Every slot of the state is one of these (the block states, pre-loop and previous-pass states are earlier
        hidden states), so the state is rebuilt exactly from the stored history (history_pack)."""
        ls = self.loop[0]
        h, blocks, pre_h, pre_b, prev_b, prev_h = 0, [], [], [], [], []
        for i, (l, p) in enumerate(self.schedule[:a]):
            npre = self.counts[i][1]
            if l == ls and p == 0:
                pre_h, pre_b = [h], list(blocks)
            elif l == ls:
                prev_b, prev_h = blocks[npre + 1:], [h]
                h, blocks = pre_h[0], list(pre_b)
            if l % self.block == 0:
                blocks.append(h)
            h = i + 1
        refs = {"h": [h], "blocks": blocks}
        if self.passes > 1:
            refs.update(pre_h=pre_h, pre_blocks=pre_b, prev_blocks=prev_b, prev_h=prev_h)
        return refs

    def history_pack(self, a: int, hist: dict) -> torch.Tensor:
        """application a's input state [B, S, W] from the history rows hist {index: [B, S, D]} (history_refs)"""
        refs = self.history_refs(a)
        B, S = next(iter(hist.values())).shape[:2]
        return self._pack(B, S, **{s: torch.stack([hist[j].to(self.dev) for j in js], dim=-2)
                                    for s, js in refs.items() if js})

    def history_out(self, x: torch.Tensor) -> torch.Tensor:
        """the hidden state an application outputs (its state's 'h' slot), [B, S, D]: the next history entry"""
        return self._get(x, "h", 1)[..., 0, :]

    def run_layer(self, layer, l: int, x: torch.Tensor, ids: torch.Tensor | None = None,
                  app: int | None = None) -> torch.Tensor:
        """Application `app` of decoder layer l on the carried state x [B, S, W]; ids unused."""
        a = self.app_of(l, app)
        p = self.schedule[a][1]
        nb, npre, nprev = self.counts[a]
        B, S, _ = x.shape
        x = x.to(self.dev)
        ls = self.loop[0]
        restart = l == ls and p > 0   # a new pass: the state holds the last pass's pre-loop + own block states
        h, blocks = self._get(x, "h", 1)[..., 0, :], self._get(x, "blocks", npre + 1 + nprev if restart else nb)
        parts = {}
        if self.passes > 1:
            parts = dict(pre_h=self._get(x, "pre_h"), pre_blocks=self._get(x, "pre_blocks", npre),
                         prev_blocks=self._get(x, "prev_blocks", nprev), prev_h=self._get(x, "prev_h"))
            if l == ls and p == 0:   # the pre-loop state, the start of every pass
                parts.update(pre_h=h.unsqueeze(-2), pre_blocks=blocks)
            elif l == ls:            # a new pass: the last pass's own block states and hidden, then the pre-loop state
                parts.update(prev_blocks=blocks[..., npre + 1:, :], prev_h=h.unsqueeze(-2))
                h, blocks = parts["pre_h"][..., 0, :], parts["pre_blocks"]
        kw = self.layer_kwargs_for(l, B, S)
        if self.is_loop(l) and p > 0:
            msg = self.message_input(parts["prev_blocks"], parts["prev_h"][..., 0, :], l - ls)
            y = layer(h, blocks, msg, **kw)
        else:
            y = layer(h, blocks, **kw)
        if l % self.block == 0:
            blocks = torch.cat([blocks, h.unsqueeze(-2)], dim=-2)
        return self._pack(B, S, h=y.unsqueeze(-2), blocks=blocks, **parts)

    # -- ends -------------------------------------------------------------------------------------------------------
    def embed(self, ids: torch.Tensor) -> torch.Tensor:
        e = self.embed_norm(F.embedding(ids.to(self.dev), self.embed_w))
        return self._pack(e.shape[0], e.shape[1], h=e.unsqueeze(-2))

    def final(self, x: torch.Tensor) -> torch.Tensor:
        """The head's input from the state after the last application: final_input over the block states, then the
        final norm, in the model dtype."""
        x = x.to(self.dev)
        h, blocks = self._get(x, "h", 1)[..., 0, :], self._get(x, "blocks", self.final_blocks)
        return self.norm(self.final_input(blocks, h)[0]).to(self.dtype)

    def logits(self, h: torch.Tensor, W: torch.Tensor) -> torch.Tensor:
        """Inkling2LoopForCausalLM: the head's first unpadded_vocab_size rows, fp32, tanh soft cap"""
        cap = self.tc.final_logit_softcapping
        y = F.linear(h, W[: self.unpadded]).float()
        return torch.tanh(y / cap) * cap if cap else y

    @property
    def has_mtp(self) -> bool:
        return False   # the drafter (mtp.safetensors) is not part of the text checkpoint: kept as shipped


def _matches(pattern: str, name: str) -> bool:
    import re
    return re.search(pattern, name) is not None


@register_family("inkling2_small")
class Inkling2SmallArch(Inkling2LoopArch):
    """Inkling-2-Small (transformers 5.24 inkling2, unlooped 48-layer text model), one decoder layer at a time."""
    CODE_PATH = "inkling2_small"

    def __init__(self, path, device="cuda", dtype=torch.bfloat16, settings=None):
        from transformers import AutoConfig
        from transformers.conversion_mapping import get_checkpoint_conversion_mapping
        from transformers.core_model_loading import WeightConverter, WeightRenaming, rename_source_key
        self.path = Path(path)
        self.dev, self.dtype = device, dtype
        self.st = st = settings or for_model(path)
        self.ck = Checkpoint(path)
        cfg = AutoConfig.from_pretrained(path)
        self.model_type = cfg.model_type
        if self.model_type not in st.model_types or st.arch["code_path"] != self.CODE_PATH:
            raise ValueError(f"{path}: model_type {self.model_type!r} with settings {st.name} (code path "
                             f"{st.arch['code_path']}) is not a {type(self).__name__} model")
        self.M = M = importlib.import_module(st.arch["transformers_module"])
        c = st.arch["classes"]
        self.Norm, self.Rot = getattr(M, c["norm"]), None
        self.layer_classes = {k: getattr(M, v) for k, v in c["layers"].items()}
        self.tc = tc = getattr(cfg, st.arch["text_config"]) if st.arch["text_config"] else cfg
        tc._attn_implementation = "eager"
        tc.use_cache = False
        self.check_layer_types()
        self.n_layers = L = tc.num_hidden_layers
        self.D = D = tc.hidden_size
        self.moe = st.moe
        self.tied = bool(getattr(tc, "tie_word_embeddings", False))
        if self.tied:
            raise ValueError("inkling2_small: the converter expects separate embedding and head tensors")
        self.keep_fp32 = tuple(M.Inkling2PreTrainedModel._keep_in_fp32_modules_strict or ())

        # Unlooped attention-residual carried state: current hidden + block states (one per n_layers_per_attn_res_block)
        self.block = tc.n_layers_per_attn_res_block
        self.final_blocks = (L + self.block - 1) // self.block
        self.slots = {"h": (0, 1), "blocks": (1, self.final_blocks)}
        self.W = D * (1 + self.final_blocks)

        mp = get_checkpoint_conversion_mapping(st.arch["conversion_mapping"])
        ren = [t for t in mp if isinstance(t, WeightRenaming)]
        self._converters = [t for t in mp if isinstance(t, WeightConverter)]
        self.target, self.conv_of = {}, {}
        for k in self.ck.names(st.prefix):
            t, src = rename_source_key(k, ren, self._converters)
            self.target[k] = t
            if src is not None:
                self.conv_of[k] = next(cv for cv in self._converters if src in cv.source_patterns)
        lp = st.arch["module_layer_prefix"]
        self.layer_src: dict = {}
        self.model_src: dict = {}
        for k, t in self.target.items():
            if t.startswith(lp):
                l, _, local = t[len(lp):].partition(".")
                self.layer_src.setdefault(int(l), {}).setdefault(local, []).append(k)
            else:
                self.model_src.setdefault(t, []).append(k)
        for l in range(L):
            if l not in self.layer_src:
                raise KeyError(f"{path}: no checkpoint tensors for decoder layer {l}")
        mn = st.arch["model_names"]
        self.head_name = st.head_name
        self.embed_w = self._model_tensor(mn["embedding"]).to(device, dtype)
        with torch.device("meta"):
            en = self.Norm(D, eps=tc.rms_norm_eps)
            norm = self.Norm(D, eps=tc.rms_norm_eps)
            fin = M.Inkling2BlockAttentionResidual(tc)
        self.embed_norm = self._fill(en, {"weight": self._model_tensor(mn["embed_norm"])}, "embedding norm")
        self.norm = self._fill(norm, {"weight": self._model_tensor(mn["final_norm"])}, "final norm")
        self.final_input = self._fill(fin, {"query": self._model_tensor(mn["final_input"])}, "final input",
                                      keep_name="final_input")
        self.message_input = None
        self.unpadded = int(getattr(tc, "unpadded_vocab_size", None) or tc.vocab_size)
        self.rotary = None
        self._kw: dict = {}

    def identity(self) -> dict:
        d = DecoderArch.identity(self)
        d.update(carry_width=self.W)
        return d

    def is_loop(self, l: int) -> bool:
        return False

    def app_of(self, l: int, app: int | None) -> int:
        if app not in (None, l):
            raise ValueError(f"inkling2_small: application {app} does not match layer {l}")
        return l

    def new_layer(self, l: int) -> nn.Module:
        kind = "sliding" if self.tc.layer_types[l] == self.st.arch["sliding_type"] else "full"
        return self.layer_classes[kind](self.tc, l)

    def history_refs(self, a: int) -> dict:
        """Layer a's INPUT state (a = n_layers: final state) as indices into hidden-state history (0 = embed, j+1 = layer j out)."""
        return {"h": [a], "blocks": [i for i in range(a) if i % self.block == 0]}

    def run_layer(self, layer, l: int, x: torch.Tensor, ids: torch.Tensor | None = None,
                  app: int | None = None) -> torch.Tensor:
        self.app_of(l, app)
        nb = (l + self.block - 1) // self.block
        B, S, _ = x.shape
        x = x.to(self.dev)
        h = self._get(x, "h", 1)[..., 0, :]
        blocks = self._get(x, "blocks", nb)
        kw = self.layer_kwargs_for(l, B, S)
        y = layer(h, blocks, **kw)
        if l % self.block == 0:
            blocks = torch.cat([blocks, h.unsqueeze(-2)], dim=-2)
        return self._pack(B, S, h=y.unsqueeze(-2), blocks=blocks)

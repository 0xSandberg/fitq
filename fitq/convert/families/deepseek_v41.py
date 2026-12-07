# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Morrowmake
"""DeepSeek-V4.1-Flash (model_type ``deepseek_v41``) model-family plugin for FITQ.

Implements the exact DeepSeek-V4.1 layer forward contract (from DeepSeek's reference
``inference/model.py``, ``inference/engram.py``, and ``inference/kernel.py``) in pure
PyTorch (zero TileLang/sympy dependency) for streaming layer-by-layer quantization:

  - **Source checkpoints:** reads 2D ``[32, 32]`` UE8M0 FP8 dense/MLA/shared weights,
    ``1x32`` UE8M0 FP4 routed experts (stored as ``I8`` + ``F8_E8M0``), and host-side
    ``1x32`` MXFP8 Engram hash tables via ``fitq.format.blockfp``.
  - **Cross-layer shared state packed into carry stream ``x: [B, S, W]``:**
    packs ``[h (hc_mult*D), pre_mix (hc_mult), compress_kv (head_dim),
    index_k (index_head_dim), topk_lo (index_topk), topk_hi (index_topk)]`` so
    ``driver.py``, ``hout.py``, ``auto_sensitivity.py``, and ``eval.py`` stream,
    checkpoint, resume, and propagate cross-layer KV/indexer state cleanly with zero
    global mutable cache across batches!
  - **4-stream Sinkhorn Manifold Hyper-Connections** (``hc_split_sinkhorn`` in FP32).
  - **Engram host-side n-gram lookup** at ``engram_layer_ids`` (layers 1 and 14),
    preloaded per calibration batch via ``ple_cache`` so the 98 GB tables never enter VRAM.
  - **Grouped low-rank ``wo_a``** (subclassing ``nn.Linear`` so input/output Hessians
    and packed records are captured seamlessly) + ``wo_b``.
  - **MoE:** 384 routed experts (top-6, clamped SwiGLU ``swiglu_limit=10.0``) + 1 shared
    expert, pinned ``sqrtsoftplus`` ``noaux_tc`` router.
"""
from __future__ import annotations

import contextlib
import json
import math
import re
import threading
import types
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from fitq.convert.ckpt import Checkpoint
from fitq.convert.families import (
    BaseArch,
    grouped_experts_forward,
    pin_router,
    refuse_empty_buffers,
    register_family,
    register_router,
    topk_lowest,
)
from fitq.convert.settings import for_model


# ---------------------------------------------------------------------------------------------------- Pure-PyTorch primitives
def _is_prime(n: int) -> bool:
    if n < 2:
        return False
    if n in (2, 3):
        return True
    if n % 2 == 0 or n % 3 == 0:
        return False
    # Deterministic Miller-Rabin for all 64-bit integers
    d, s = n - 1, 0
    while (d & 1) == 0:
        d >>= 1
        s += 1
    for a in (2, 3, 5, 7, 11, 13, 17, 19, 23, 29, 31, 37):
        if a >= n:
            continue
        x = pow(a, d, n)
        if x == 1 or x == n - 1:
            continue
        for _ in range(s - 1):
            x = pow(x, 2, n)
            if x == n - 1:
                break
        else:
            return False
    return True


def _find_next_prime(start: int, seen: set[int]) -> int:
    cand = start + 1
    while not _is_prime(cand) or cand in seen:
        cand += 1
    return cand


def _precompute_freqs_cis(
    dim: int,
    seqlen: int,
    original_seq_len: int,
    base: float,
    factor: float,
    beta_fast: float,
    beta_slow: float,
    device,
) -> torch.Tensor:
    freqs = 1.0 / (float(base) ** (torch.arange(0, dim, 2, dtype=torch.float32, device=device) / float(dim)))
    if original_seq_len > 0:
        def _corr(rotations: float) -> float:
            return dim * math.log(original_seq_len / (rotations * 2.0 * math.pi)) / (2.0 * math.log(float(base)))

        low = max(math.floor(_corr(beta_fast)), 0)
        high = min(math.ceil(_corr(beta_slow)), dim - 1)
        ramp = ((torch.arange(dim // 2, dtype=torch.float32, device=device) - low) / max(high - low, 1e-3)).clamp(0, 1)
        smooth = 1.0 - ramp
        freqs = freqs / float(factor) * (1.0 - smooth) + freqs * smooth
    t = torch.arange(seqlen, dtype=torch.float32, device=device)
    angles = torch.outer(t, freqs)
    return torch.polar(torch.ones_like(angles), angles)


def _apply_rotary_emb(x: torch.Tensor, freqs_cis: torch.Tensor, inverse: bool = False) -> torch.Tensor:
    """Out-of-place differentiable complex-pair rotary embedding matching DeepSeek-V4.1 apply_rotary_emb."""
    xc = torch.view_as_complex(x.float().unflatten(-1, (-1, 2)))
    fc = freqs_cis.conj() if inverse else freqs_cis
    if xc.ndim == 3:
        fc = fc.view(1, xc.size(1), xc.size(-1))
    else:
        fc = fc.view(1, xc.size(1), 1, xc.size(-1))
    return torch.view_as_real(xc * fc).flatten(-2).to(x.dtype)


def _hc_split_sinkhorn(
    mixes: torch.Tensor,
    hc_scale: torch.Tensor,
    hc_base: torch.Tensor,
    hc_mult: int = 4,
    sinkhorn_iters: int = 20,
    eps: float = 1e-6,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Exact pure-PyTorch equivalent of DeepSeek-V4.1 kernel.hc_split_sinkhorn (FP32, differentiable)."""
    m = mixes.float()
    sc = hc_scale.float()
    ba = hc_base.float()
    pre = torch.sigmoid(m[..., :hc_mult] * sc[0] + ba[:hc_mult]) + eps
    post = 2.0 * torch.sigmoid(m[..., hc_mult : 2 * hc_mult] * sc[1] + ba[hc_mult : 2 * hc_mult])
    comb = (m[..., 2 * hc_mult :] * sc[2] + ba[2 * hc_mult :]).unflatten(-1, (hc_mult, hc_mult))
    comb = comb.softmax(dim=-1) + eps
    comb = comb / (comb.sum(dim=-2, keepdim=True) + eps)
    for _ in range(max(0, sinkhorn_iters - 1)):
        comb = comb / (comb.sum(dim=-1, keepdim=True) + eps)
        comb = comb / (comb.sum(dim=-2, keepdim=True) + eps)
    return pre, post, comb


def _sparse_attn_pytorch(
    q: torch.Tensor,
    kv: torch.Tensor,
    attn_sink: torch.Tensor,
    topk_idxs: torch.Tensor,
    softmax_scale: float,
) -> torch.Tensor:
    """Exact pure-PyTorch equivalent of DeepSeek-V4.1 kernel.sparse_attn (with learnable attn_sink & -1 masking)."""
    bsz, seqlen, n_heads, head_dim = q.shape
    k_sel = topk_idxs.shape[-1]
    if k_sel == 0:
        return torch.zeros_like(q)
    valid = topk_idxs >= 0
    idx_safe = topk_idxs.clamp_min(0).long()
    # Gather [B, S, K_sel, D] from kv [B, N_kv, D]
    flat_idx = idx_safe.reshape(bsz, seqlen * k_sel)
    kv_sel = kv.gather(1, flat_idx.unsqueeze(-1).expand(-1, -1, head_dim)).view(bsz, seqlen, k_sel, head_dim)
    scores = torch.einsum("bshd,bskd->bshk", q.float(), kv_sel.float()) * float(softmax_scale)
    valid_m = valid.unsqueeze(2)  # [B, S, 1, K_sel]
    scores = scores.masked_fill(~valid_m, float("-inf"))
    # Match kernel.py line 355: finite lower bound -1e30 so all-(-1) rows yield 0 instead of NaN
    row_max = scores.amax(dim=-1, keepdim=True).clamp_min(-1e30)
    exp_s = torch.where(valid_m, torch.exp(scores - row_max), torch.zeros_like(scores))
    sink_exp = torch.exp(attn_sink.float().view(1, 1, n_heads, 1) - row_max)
    denom = exp_s.sum(dim=-1, keepdim=True) + sink_exp
    probs = (exp_s / denom).to(q.dtype)
    return torch.einsum("bshk,bskd->bshd", probs, kv_sel)


def _get_window_topk_idxs(window_size: int, bsz: int, seqlen: int, device) -> torch.Tensor:
    end = torch.arange(seqlen, device=device).unsqueeze(1)
    idxs = (end - window_size + 1).clamp_min(0) + torch.arange(min(seqlen, window_size), device=device)
    idxs = torch.where(idxs > end, -1, idxs)
    return idxs.int().unsqueeze(0).expand(bsz, -1, -1).contiguous()


def _select_candidate_blocks(logits: torch.Tensor, compress_lens: torch.Tensor, topk_blocks: int, block_size: int) -> torch.Tensor:
    width = logits.size(-1)
    pad = (-width) % block_size
    scores = F.pad(logits, (0, pad), value=float("-inf")).unflatten(-1, (-1, block_size)).amax(dim=-1)
    num_blocks = scores.size(-1)
    last = (compress_lens - 1) // block_size
    scores = scores.masked_fill(torch.arange(num_blocks, device=logits.device) == last, float("inf"))
    top = scores.topk(min(topk_blocks, num_blocks), dim=-1)
    keep = torch.zeros_like(scores, dtype=torch.bool).scatter_(-1, top.indices, top.values > float("-inf"))
    return keep.repeat_interleave(block_size, dim=-1)[..., :width]


def _encode_topk_pair(idxs: torch.Tensor, index_topk: int, dtype: torch.dtype) -> tuple[torch.Tensor, torch.Tensor]:
    """Encode int32 indices in [-1, 16382] into two exact small-integer tensors [B, S, index_topk] safe in BF16/FP32."""
    bsz, seqlen, k_cur = idxs.shape
    padded = idxs.new_full((bsz, seqlen, index_topk), -1)
    if k_cur > 0:
        padded[:, :, :k_cur] = idxs[:, :, :index_topk]
    shifted = (padded + 1).clamp_min(0)
    if int(shifted.max().item()) >= (1 << 14):
        raise ValueError(f"DeepSeek-V4.1 carry stream supports sequence lengths up to 16382 (got max index {int(padded.max().item())})")
    lo = (shifted & 0x7F).to(dtype)
    hi = (shifted >> 7).to(dtype)
    return lo, hi


def _decode_topk_pair(lo: torch.Tensor, hi: torch.Tensor, k_eff: int) -> torch.Tensor:
    if k_eff <= 0:
        return torch.empty(lo.size(0), lo.size(1), 0, dtype=torch.int32, device=lo.device)
    lo_i = lo[:, :, :k_eff].float().round().to(torch.int32)
    hi_i = hi[:, :, :k_eff].float().round().to(torch.int32)
    return ((hi_i << 7) | lo_i) - 1


# ---------------------------------------------------------------------------------------------------- Engram host hash state
@dataclass(frozen=True)
class _EngramLayout:
    max_ngram_size: int
    layer_ids: tuple[int, ...]
    num_embeddings: tuple[int, ...]
    primes: tuple[tuple[tuple[int, ...], ...], ...]
    n_heads: int
    head_dim: int

    @classmethod
    def from_tc(cls, tc) -> "_EngramLayout | None":
        layer_ids = tuple(getattr(tc, "engram_layer_ids", ()) or ())
        if not layer_ids:
            return None
        max_ngram_size = int(getattr(tc, "engram_max_ngram_size", 4))
        n_heads = int(getattr(tc, "engram_n_heads", 8))
        vocab_base = int(getattr(tc, "engram_vocab_size", 16000000))
        primes, seen = [], set()
        for _ in layer_ids:
            per_ngram = []
            for _ in range(max_ngram_size - 1):
                sizes, cur = [], vocab_base - 1
                for _ in range(n_heads):
                    cur = _find_next_prime(cur, seen)
                    seen.add(cur)
                    sizes.append(cur)
                per_ngram.append(tuple(sizes))
            primes.append(tuple(per_ngram))
        return cls(
            max_ngram_size=max_ngram_size,
            layer_ids=layer_ids,
            num_embeddings=tuple(int(x) for x in getattr(tc, "engram_num_embeddings", ())),
            primes=tuple(primes),
            n_heads=n_heads,
            head_dim=int(getattr(tc, "engram_head_dim", 256)),
        )


class _EngramHasher:
    """Computes exact DeepSeek-V4.1 n-gram hash table indices on CPU from token ids."""

    def __init__(self, tc, layout: _EngramLayout, model_dir: Path):
        self.layout = layout
        vocab_size = int(tc.vocab_size)
        comp_vocab = int(getattr(tc, "engram_compressed_vocab_size", 0) or vocab_size)
        pad_tok = int(getattr(tc, "engram_pad_token_id", 2))
        if comp_vocab != vocab_size:
            tok_map = self._try_build_compressed_map(model_dir, comp_vocab)
            if tok_map is None:
                raise RuntimeError(
                    f"DeepSeek-V4.1 Engram requires a compressed token map "
                    f"(engram_compressed_vocab_size={comp_vocab} != vocab_size={vocab_size}) "
                    f"from {model_dir / 'tokenizer.json'}, but construction returned None; "
                    f"refusing to silently fall back to uncompressed token ids"
                )
        else:
            tok_map = np.arange(vocab_size, dtype=np.int64)
        self.token_map = tok_map
        self.pad_id = int(self.token_map[pad_tok]) if pad_tok < len(self.token_map) else 0
        flat = [[p for per_ngram in layer for p in per_ngram] for layer in layout.primes]
        self.offsets = np.array([np.cumsum([0, *sizes[:-1]]) for sizes in flat], dtype=np.int64)
        self.primes = np.array(layout.primes, dtype=np.int64)
        max_long = np.iinfo(np.int64).max
        bound = max(1, (max_long // max(1, comp_vocab)) // 2)
        mults = []
        for lid in layout.layer_ids:
            rng = np.random.default_rng(10007 * lid)
            vals = rng.integers(low=0, high=bound, size=(layout.max_ngram_size,), dtype=np.int64)
            mults.append(vals * 2 + 1)
        self.multipliers = np.stack(mults, axis=0)  # [n_engram_layers, max_ngram_size]

    @staticmethod
    def _try_build_compressed_map(model_dir: Path, expected_vocab: int) -> np.ndarray:
        try:
            from tokenizers import Regex, Tokenizer, normalizers
        except Exception as e:
            raise RuntimeError(
                f"DeepSeek-V4.1 Engram compressed token map (expected_vocab={expected_vocab}) "
                f"requires the `tokenizers` package: {e}"
            ) from e
        tj = model_dir / "tokenizer.json"
        if not tj.is_file():
            raise RuntimeError(
                f"DeepSeek-V4.1 Engram compressed token map (expected_vocab={expected_vocab}) "
                f"requires {tj}, but the file was not found"
            )
        try:
            backend = Tokenizer.from_file(str(tj))
            v = backend.get_vocab_size(with_added_tokens=True)
            sentinel = "\ue000"
            normalizer = normalizers.Sequence([
                normalizers.NFKC(),
                normalizers.NFD(),
                normalizers.StripAccents(),
                normalizers.Lowercase(),
                normalizers.Replace(Regex(r"[ \t\r\n]+"), " "),
                normalizers.Replace(Regex(r"^ $"), sentinel),
                normalizers.Strip(),
                normalizers.Replace(sentinel, " "),
            ])
            key_to_new: dict[str, int] = {}
            lookup = np.zeros(v, dtype=np.int64)
            for tid in range(v):
                txt = backend.decode([tid], skip_special_tokens=False)
                if "\ufffd" in txt:
                    key = backend.id_to_token(tid) or txt
                else:
                    normed = normalizer.normalize_str(txt)
                    key = normed if normed else txt
                nid = key_to_new.get(key)
                if nid is None:
                    nid = len(key_to_new)
                    key_to_new[key] = nid
                lookup[tid] = nid
        except Exception as e:
            raise RuntimeError(
                f"DeepSeek-V4.1 Engram failed to build compressed token map from {tj} "
                f"(expected_vocab={expected_vocab}): {e}"
            ) from e
        if len(key_to_new) != expected_vocab:
            raise RuntimeError(
                f"DeepSeek-V4.1 Engram compressed token map size mismatch from {tj}: "
                f"got {len(key_to_new)} unique normalized tokens, expected {expected_vocab}"
            )
        return lookup

    def hash_layer(self, input_ids: torch.Tensor, layer_hash_idx: int) -> np.ndarray:
        """Returns [B, S, n_hash_cols] int64 table row indices for engram layer `layer_hash_idx`."""
        ids_np = input_ids.detach().cpu().numpy().astype(np.int64, copy=False)
        comp = self.token_map[np.clip(ids_np, 0, len(self.token_map) - 1)]
        bsz, seqlen = comp.shape
        pos = np.broadcast_to(np.arange(seqlen, dtype=np.int64)[None, :], (bsz, seqlen))
        toks = []
        for shift in range(self.layout.max_ngram_size):
            src = np.take_along_axis(comp, np.maximum(pos - shift, 0), axis=1)
            toks.append(np.where(pos < shift, self.pad_id, src))
        tokens = np.stack(toks, axis=-1)  # [B, S, max_ngram_size]
        prods = tokens * self.multipliers[layer_hash_idx][None, None, :]
        rolling = prods[..., 0]
        hashes = []
        for i in range(1, self.layout.max_ngram_size):
            rolling = np.bitwise_xor(rolling, prods[..., i])
            hashes.append(rolling[..., None] % self.primes[layer_hash_idx, i - 1][None, None, :])
        return np.concatenate(hashes, axis=-1) + self.offsets[layer_hash_idx][None, None, :]


# ---------------------------------------------------------------------------------------------------- Layer modules
class DeepSeekV41RMSNorm(nn.Module):
    def __init__(self, dim: int, eps: float = 1e-20):
        super().__init__()
        self.dim = dim
        self.eps = float(eps)
        self.weight = nn.Parameter(torch.ones(dim))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        xf = x.float()
        r = xf * torch.rsqrt(xf.square().mean(-1, keepdim=True) + self.eps)
        return (self.weight.float() * r).to(x.dtype)


class DeepSeekV41GroupedLinear(nn.Linear):
    """Block-diagonal grouped output projection ``wo_a`` ([n_groups * o_lora_rank, group_in]).

    Subclasses ``nn.Linear`` so FITQ's ``capture.py``, ``hout.py``, and ``layer.py`` automatically
    collect input Hessians over ``group_in``, per-row output Hessians over ``n_groups * o_lora_rank``,
    and pack ``attn.wo_a.weight`` as a single FITQ record while preserving exact grouped einsum math.
    """

    def __init__(self, n_groups: int, group_in: int, o_lora_rank: int):
        super().__init__(group_in, n_groups * o_lora_rank, bias=False)
        self.n_groups = n_groups
        self.o_lora_rank = o_lora_rank

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: [B, S, n_groups, group_in] -> [B, S, n_groups * o_lora_rank]
        w = self.weight.view(self.n_groups, self.o_lora_rank, self.in_features)
        return torch.einsum("bsgd,grd->bsgr", x, w).flatten(2)


class DeepSeekV41Compressor(nn.Module):
    def __init__(self, tc, compress_ratio: int):
        super().__init__()
        self.compress_ratio = int(compress_ratio)
        d = int(tc.hidden_size)
        hd = int(tc.head_dim)
        eps = float(getattr(tc, "rms_norm_eps", 1e-20))
        self.norm = DeepSeekV41RMSNorm(hd, eps)
        self.wkv = nn.Linear(d, hd, bias=False)
        if self.compress_ratio > 1:
            self.wgate = nn.Linear(d, hd, bias=False)
        else:
            self.wgate = None

    def forward(self, x: torch.Tensor) -> torch.Tensor | None:
        bsz, seqlen, _ = x.shape
        ratio = self.compress_ratio
        if ratio == 1:
            return self.norm(self.wkv(x))
        if seqlen < ratio:
            return None
        cutoff = seqlen - (seqlen % ratio)
        xs = x[:, :cutoff]
        kv = self.wkv(xs).float().unflatten(1, (-1, ratio))
        sc = self.wgate(xs).float().unflatten(1, (-1, ratio))
        pooled = (kv * sc.softmax(dim=2)).sum(dim=2)
        return self.norm(pooled.to(x.dtype))


class DeepSeekV41Indexer(nn.Module):
    def __init__(self, tc, layer_id: int, compress_ratio: int, owns_k: bool):
        super().__init__()
        self.owns_k = owns_k
        self.compress_ratio = int(compress_ratio)
        cand_src = int(getattr(tc, "candidate_source_layer_id", -1))
        self.is_candidate_source = (layer_id == cand_src)
        self.uses_candidates = (0 <= cand_src < layer_id)
        self.candidate_topk_blocks = int(getattr(tc, "candidate_topk_blocks", 2048))
        self.candidate_block_size = int(getattr(tc, "candidate_block_size", 8))
        self.n_heads = int(getattr(tc, "index_n_heads", 32))
        self.index_head_dim = int(getattr(tc, "index_head_dim", 128))
        self.rope_head_dim = int(getattr(tc, "qk_rope_head_dim", 64))
        self.index_topk = int(getattr(tc, "index_topk", 512))
        self.softmax_scale = self.index_head_dim ** -0.5

        d = int(tc.hidden_size)
        q_rank = int(tc.q_lora_rank)
        hd = int(tc.head_dim)
        eps = float(getattr(tc, "rms_norm_eps", 1e-20))
        self.wq_b = nn.Linear(q_rank, self.n_heads * self.index_head_dim, bias=False)
        self.weights_proj = nn.Linear(d, self.n_heads, bias=False)
        if owns_k:
            self.wk = nn.Linear(hd, self.index_head_dim, bias=False)
            self.k_norm = DeepSeekV41RMSNorm(self.index_head_dim, eps)
        else:
            self.wk = None
            self.k_norm = None

    def forward(
        self,
        x: torch.Tensor,
        qr: torch.Tensor,
        latent: torch.Tensor | None,
        shared_index_k: torch.Tensor,
        freqs_cis: torch.Tensor,
        offset: int,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        bsz, seqlen, _ = x.shape
        ratio, rd = self.compress_ratio, self.rope_head_dim
        comp_len = seqlen // ratio

        index_k_full = shared_index_k
        if self.owns_k and latent is not None and comp_len > 0:
            freqs = freqs_cis[: seqlen - (seqlen % ratio) : ratio]
            k = self.k_norm(self.wk(latent))
            k_rope = _apply_rotary_emb(k[..., -rd:], freqs)
            k = torch.cat([k[..., :-rd], k_rope], dim=-1)
            index_k_full = torch.zeros(bsz, seqlen, self.index_head_dim, dtype=x.dtype, device=x.device)
            index_k_full[:, :comp_len] = k

        q = self.wq_b(qr).unflatten(-1, (self.n_heads, self.index_head_dim))
        q_rope = _apply_rotary_emb(q[..., -rd:], freqs_cis)
        q = torch.cat([q[..., :-rd], q_rope], dim=-1)
        weights = self.weights_proj(x) * (self.softmax_scale * (self.n_heads ** -0.5))

        if comp_len == 0:
            return torch.empty(bsz, seqlen, 0, dtype=torch.int32, device=x.device), index_k_full

        ik = index_k_full[:, :comp_len]
        scores = torch.einsum("bshd,btd->bsht", q.float(), ik.float())
        scores = (scores.relu() * weights.float().unsqueeze(-1)).sum(dim=2)
        compress_lens = (torch.arange(1, seqlen + 1, device=x.device) // ratio).unsqueeze(-1)
        scores = scores.masked_fill(torch.arange(comp_len, device=x.device) >= compress_lens, float("-inf"))
        if self.uses_candidates and comp_len > self.candidate_topk_blocks * self.candidate_block_size:
            cand = _select_candidate_blocks(scores, compress_lens, self.candidate_topk_blocks, self.candidate_block_size)
            scores = scores.masked_fill(~cand, float("-inf"))
        topk = min(self.index_topk, comp_len)
        idxs = scores.topk(topk, dim=-1, sorted=False).indices.sort(dim=-1).values
        out_idxs = torch.where(idxs < compress_lens, idxs + offset, -1).int()
        return out_idxs, index_k_full


class DeepSeekV41Attention(nn.Module):
    def __init__(self, tc, layer_id: int):
        super().__init__()
        self.layer_id = layer_id
        self.dim = int(tc.hidden_size)
        self.n_heads = int(tc.num_attention_heads)
        self.q_lora_rank = int(tc.q_lora_rank)
        self.o_lora_rank = int(tc.o_lora_rank)
        self.head_dim = int(tc.head_dim)
        self.rope_head_dim = int(tc.qk_rope_head_dim)
        self.n_groups = int(tc.o_groups)
        self.window_size = int(getattr(tc, "sliding_window", 128))
        ratios = list(getattr(tc, "compress_ratios", [0] * int(tc.num_hidden_layers)))
        self.compress_ratio = int(ratios[layer_id])
        self.eps = float(getattr(tc, "rms_norm_eps", 1e-20))
        self.softmax_scale = self.head_dim ** -0.5

        self.attn_sink = nn.Parameter(torch.zeros(self.n_heads, dtype=torch.float32))
        self.wq_a = nn.Linear(self.dim, self.q_lora_rank, bias=False)
        self.q_norm = DeepSeekV41RMSNorm(self.q_lora_rank, self.eps)
        self.wq_b = nn.Linear(self.q_lora_rank, self.n_heads * self.head_dim, bias=False)
        self.wkv = nn.Linear(self.dim, self.head_dim, bias=False)
        self.kv_norm = DeepSeekV41RMSNorm(self.head_dim, self.eps)
        self.wo_a = DeepSeekV41GroupedLinear(self.n_groups, self.n_heads * self.head_dim // self.n_groups, self.o_lora_rank)
        self.wo_b = nn.Linear(self.n_groups * self.o_lora_rank, self.dim, bias=False)

        kv_srcs = set(getattr(tc, "kv_source_layer_ids", ()) or ())
        idx_srcs = set(getattr(tc, "index_source_layer_ids", ()) or ())
        self.is_kv_source = layer_id in kv_srcs
        self.is_index_source = layer_id in idx_srcs
        self.compressor = DeepSeekV41Compressor(tc, self.compress_ratio) if self.is_kv_source else None
        self.indexer = DeepSeekV41Indexer(tc, layer_id, self.compress_ratio, owns_k=self.is_kv_source) if self.is_index_source else None
        self.index_topk = int(getattr(tc, "index_topk", 512))

    def forward(
        self,
        x: torch.Tensor,
        freqs_cis: torch.Tensor,
        shared_kv: torch.Tensor,
        shared_index_k: torch.Tensor,
        shared_topk_lo: torch.Tensor,
        shared_topk_hi: torch.Tensor,
    ):
        bsz, seqlen, _ = x.shape
        rd = self.rope_head_dim

        qr = self.q_norm(self.wq_a(x))
        q = self.wq_b(qr).unflatten(-1, (self.n_heads, self.head_dim))
        q = torch.cat([q[..., :-rd], _apply_rotary_emb(q[..., -rd:], freqs_cis)], dim=-1)

        win_kv = self.kv_norm(self.wkv(x))
        win_kv = torch.cat([win_kv[..., :-rd], _apply_rotary_emb(win_kv[..., -rd:], freqs_cis)], dim=-1)
        topk_idxs = _get_window_topk_idxs(self.window_size, bsz, seqlen, x.device)
        kv = win_kv

        out_shared_kv = shared_kv
        out_shared_ik = shared_index_k
        out_lo, out_hi = shared_topk_lo, shared_topk_hi

        if self.compress_ratio > 0:
            ratio = self.compress_ratio
            comp_len = seqlen // ratio
            latent = self.compressor(x) if self.is_kv_source else None
            if self.is_index_source:
                comp_idxs, out_shared_ik = self.indexer(x, qr, latent, shared_index_k, freqs_cis, offset=kv.size(1))
                out_lo, out_hi = _encode_topk_pair(comp_idxs, self.index_topk, x.dtype)
            else:
                k_eff = min(self.index_topk, comp_len)
                comp_idxs = _decode_topk_pair(shared_topk_lo, shared_topk_hi, k_eff)
            if latent is not None and comp_len > 0:
                freqs = freqs_cis[: seqlen - (seqlen % ratio) : ratio]
                lat_rot = torch.cat([latent[..., :-rd], _apply_rotary_emb(latent[..., -rd:], freqs)], dim=-1)
                out_shared_kv = torch.zeros_like(shared_kv)
                out_shared_kv[:, :comp_len] = lat_rot
            if comp_len > 0:
                kv = torch.cat([kv, out_shared_kv[:, :comp_len]], dim=1)
                topk_idxs = torch.cat([topk_idxs, comp_idxs], dim=-1)

        o = _sparse_attn_pytorch(q, kv, self.attn_sink, topk_idxs, self.softmax_scale)
        o = torch.cat([o[..., :-rd], _apply_rotary_emb(o[..., -rd:], freqs_cis, inverse=True)], dim=-1)
        o_grp = o.view(bsz, seqlen, self.n_groups, -1)
        y = self.wo_b(self.wo_a(o_grp))
        return y, out_shared_kv, out_shared_ik, out_lo, out_hi


class DeepSeekV41Gate(nn.Module):
    def __init__(self, tc):
        super().__init__()
        self.dim = int(tc.hidden_size)
        self.num_experts = int(tc.n_routed_experts)
        self.top_k = int(tc.num_experts_per_tok)
        self.score_func = str(getattr(tc, "scoring_func", "sqrtsoftplus"))
        self.gate_temp = float(getattr(tc, "gate_temp", 1.0))
        self.norm_topk_prob = bool(getattr(tc, "norm_topk_prob", True))
        self.route_scale = float(getattr(tc, "routed_scaling_factor", 1.5))
        self.weight = nn.Parameter(torch.empty(self.num_experts, self.dim))
        self.bias = nn.Parameter(torch.zeros(self.num_experts, dtype=torch.float32))
        self.bias_vl = nn.Parameter(torch.zeros(self.num_experts, dtype=torch.float32))

    def forward(self, hidden_states: torch.Tensor):
        x = hidden_states.reshape(-1, self.dim)
        logits = F.linear(x.float(), self.weight.float()) / self.gate_temp
        if self.score_func == "softmax":
            scores = logits.softmax(dim=-1)
        elif self.score_func == "sigmoid":
            scores = logits.sigmoid()
        else:
            scores = F.softplus(logits).sqrt()
        idx = topk_lowest(scores + self.bias.float(), self.top_k)[1]
        val = scores.gather(1, idx)
        if self.norm_topk_prob and self.top_k > 1:
            val = val / (val.sum(dim=-1, keepdim=True) + 1e-20)
        return logits, val * self.route_scale, idx


@register_router("deepseek_v41_sqrtsoftplus")
def _route_deepseek_v41(self, hidden_states: torch.Tensor):
    x = hidden_states.reshape(-1, self.dim)
    logits = F.linear(x.float(), self.weight.float()) / self.gate_temp
    if self.score_func == "softmax":
        scores = logits.softmax(dim=-1)
    elif self.score_func == "sigmoid":
        scores = logits.sigmoid()
    else:
        scores = F.softplus(logits).sqrt()
    idx = topk_lowest(scores + self.bias.float(), self.top_k)[1]
    val = scores.gather(1, idx)
    if self.norm_topk_prob and self.top_k > 1:
        val = val / (val.sum(dim=-1, keepdim=True) + 1e-20)
    return logits, val * self.route_scale, idx


class DeepSeekV41SharedExpert(nn.Module):
    def __init__(self, tc):
        super().__init__()
        d = int(tc.hidden_size)
        inter = int(tc.moe_intermediate_size)
        self.swiglu_limit = float(getattr(tc, "swiglu_limit", 10.0) or 0.0)
        self.w1 = nn.Linear(d, inter, bias=False)
        self.w2 = nn.Linear(inter, d, bias=False)
        self.w3 = nn.Linear(d, inter, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        g = self.w1(x).float()
        u = self.w3(x).float()
        if self.swiglu_limit > 0:
            g = g.clamp(max=self.swiglu_limit)
            u = u.clamp(min=-self.swiglu_limit, max=self.swiglu_limit)
        return self.w2((F.silu(g) * u).to(x.dtype))


class DeepSeekV41Experts(nn.Module):
    """Fused routed experts [E, 2*I, D] (gate=w1, up=w3) + [E, D, I] (down=w2) with clamped SwiGLU."""

    def __init__(self, tc):
        super().__init__()
        self.num_experts = int(tc.n_routed_experts)
        d = int(tc.hidden_size)
        inter = int(tc.moe_intermediate_size)
        self.swiglu_limit = float(getattr(tc, "swiglu_limit", 10.0) or 0.0)
        self.gate_up_proj = nn.Parameter(torch.empty(self.num_experts, 2 * inter, d))
        self.down_proj = nn.Parameter(torch.empty(self.num_experts, d, inter))
        self.act_fn = F.silu

    def _apply_gate(self, gu: torch.Tensor) -> torch.Tensor:
        g, u = gu.chunk(2, dim=-1)
        gf, uf = g.float(), u.float()
        if self.swiglu_limit > 0:
            gf = gf.clamp(max=self.swiglu_limit)
            uf = uf.clamp(min=-self.swiglu_limit, max=self.swiglu_limit)
        return (F.silu(gf) * uf).to(gu.dtype)

    def forward(self, hidden_states: torch.Tensor, top_k_index: torch.Tensor, top_k_weights: torch.Tensor) -> torch.Tensor:
        return grouped_experts_forward(self, hidden_states, top_k_index, top_k_weights)


class DeepSeekV41MoE(nn.Module):
    def __init__(self, tc):
        super().__init__()
        self.gate = DeepSeekV41Gate(tc)
        self.experts = DeepSeekV41Experts(tc)
        self.shared_experts = DeepSeekV41SharedExpert(tc)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        shape = x.shape
        flat = x.reshape(-1, shape[-1])
        _, topk_weights, topk_indices = self.gate(flat)
        routed = self.experts(flat, topk_indices, topk_weights).view(*shape)
        return routed + self.shared_experts(x)


class DeepSeekV41Engram(nn.Module):
    """Engram layer whose giant embedding table is gathered on host and injected via ``set_precomputed``."""

    def __init__(self, tc, layout: _EngramLayout):
        super().__init__()
        self.dim = int(tc.hidden_size)
        self.hc_mult = int(getattr(tc, "hc_mult", 4))
        self.eps = float(getattr(tc, "rms_norm_eps", 1e-20))
        self.clamp_value = 1e-6
        n_hash_cols = (layout.max_ngram_size - 1) * layout.n_heads
        self.wkv = nn.Linear(n_hash_cols * layout.head_dim, self.dim * (self.hc_mult + 1), bias=False)
        self.q_weight = nn.Parameter(torch.ones(self.hc_mult, self.dim))
        self.k_weight = nn.Parameter(torch.ones(self.hc_mult, self.dim))
        self._tls = threading.local()

    def set_precomputed(self, emb: torch.Tensor | None) -> None:
        self._tls.precomputed = emb

    def forward(self, h: torch.Tensor) -> torch.Tensor:
        pre = getattr(self._tls, "precomputed", None)
        if pre is None:
            raise RuntimeError("DeepSeek-V4.1 Engram precomputed host lookup was not set (run_layer needs token ids)")
        emb = pre.to(device=h.device, dtype=h.dtype)
        if torch.is_grad_enabled():
            emb = emb.requires_grad_(True)
        kv = self.wkv(emb)
        key, value = kv.split([self.hc_mult * self.dim, self.dim], dim=-1)
        key = key.float().unflatten(-1, (self.hc_mult, self.dim))
        weight = self.q_weight.float() * self.k_weight.float()
        hf = h.float()
        rstd = torch.rsqrt(hf.square().mean(-1) + self.eps) * torch.rsqrt(key.square().mean(-1) + self.eps)
        dot = (hf * weight * key).sum(-1) * rstd * (self.dim ** -0.5)
        gate = torch.sigmoid(torch.copysign(dot.abs().clamp_min(self.clamp_value).sqrt(), dot))
        return (hf + gate.unsqueeze(-1) * value.float().unsqueeze(-2)).to(h.dtype)


class DeepSeekV41Block(nn.Module):
    def __init__(self, tc, layer_id: int, engram_layout: _EngramLayout | None):
        super().__init__()
        self.layer_id = layer_id
        self.dim = int(tc.hidden_size)
        self.hc_mult = int(getattr(tc, "hc_mult", 4))
        self.hc_sinkhorn_iters = int(getattr(tc, "hc_sinkhorn_iters", 20))
        self.hc_eps = float(getattr(tc, "hc_eps", 1e-6))
        self.norm_eps = float(getattr(tc, "rms_norm_eps", 1e-20))

        self.attn = DeepSeekV41Attention(tc, layer_id)
        self.ffn = DeepSeekV41MoE(tc)
        self.engram = (
            DeepSeekV41Engram(tc, engram_layout)
            if (engram_layout is not None and layer_id in engram_layout.layer_ids)
            else None
        )
        self.attn_norm = DeepSeekV41RMSNorm(self.dim, self.norm_eps)
        self.ffn_norm = DeepSeekV41RMSNorm(self.dim, self.norm_eps)
        mix_hc = (2 + self.hc_mult) * self.hc_mult
        hc_dim = self.hc_mult * self.dim
        self.hc_attn_fn = nn.Parameter(torch.zeros(mix_hc, hc_dim, dtype=torch.float32))
        self.hc_ffn_fn = nn.Parameter(torch.zeros(mix_hc, hc_dim, dtype=torch.float32))
        self.hc_attn_base = nn.Parameter(torch.zeros(mix_hc, dtype=torch.float32))
        self.hc_ffn_base = nn.Parameter(torch.zeros(mix_hc, dtype=torch.float32))
        self.hc_attn_scale = nn.Parameter(torch.ones(3, dtype=torch.float32))
        self.hc_ffn_scale = nn.Parameter(torch.ones(3, dtype=torch.float32))

    def _hc_mixes(self, h: torch.Tensor, fn: torch.Tensor, sc: torch.Tensor, ba: torch.Tensor):
        flat = h.flatten(2).float()
        rsqrt = torch.rsqrt(flat.square().mean(-1, keepdim=True) + self.norm_eps)
        mixes = F.linear(flat, fn.float()) * rsqrt
        return _hc_split_sinkhorn(mixes, sc, ba, self.hc_mult, self.hc_sinkhorn_iters, self.hc_eps)

    @staticmethod
    def hc_pre(h: torch.Tensor, pre_mix: torch.Tensor) -> torch.Tensor:
        return torch.sum(pre_mix.float().unsqueeze(-1) * h.float(), dim=2).to(h.dtype)

    @staticmethod
    def hc_post(x: torch.Tensor, residual: torch.Tensor, post: torch.Tensor, comb: torch.Tensor) -> torch.Tensor:
        y = (
            post.float().unsqueeze(-1) * x.float().unsqueeze(-2)
            + torch.sum(comb.float().unsqueeze(-1) * residual.float().unsqueeze(-2), dim=2)
        )
        return y.to(x.dtype)

    def forward(
        self,
        h: torch.Tensor,
        pre_mix: torch.Tensor,
        freqs_cis: torch.Tensor,
        shared_kv: torch.Tensor,
        shared_index_k: torch.Tensor,
        shared_topk_lo: torch.Tensor,
        shared_topk_hi: torch.Tensor,
    ):
        if self.engram is not None:
            h = self.engram(h)
        residual = h
        attn_pre, attn_post, attn_comb = self._hc_mixes(h, self.hc_attn_fn, self.hc_attn_scale, self.hc_attn_base)
        x = self.attn_norm(self.hc_pre(h, pre_mix))
        x, shared_kv, shared_index_k, shared_topk_lo, shared_topk_hi = self.attn(
            x, freqs_cis, shared_kv, shared_index_k, shared_topk_lo, shared_topk_hi
        )
        h = self.hc_post(x, residual, attn_post, attn_comb)

        residual = h
        ffn_pre, ffn_post, ffn_comb = self._hc_mixes(h, self.hc_ffn_fn, self.hc_ffn_scale, self.hc_ffn_base)
        x = self.ffn_norm(self.hc_pre(h, attn_pre))
        x = self.ffn(x)
        h = self.hc_post(x, residual, ffn_post, ffn_comb)
        return h, ffn_pre, shared_kv, shared_index_k, shared_topk_lo, shared_topk_hi


# ---------------------------------------------------------------------------------------------------- Model Adapter
@register_family("deepseek_v41")
class DeepSeekV41Arch(BaseArch):
    """DeepSeek-V4.1-Flash streaming adapter (packs 4-stream HC + pre_mix + shared KV/indexer into carry width W)."""

    CODE_PATH = "deepseek_v41"

    _FP32_PARAMS = frozenset({
        "attn.attn_sink",
        "ffn.gate.bias",
        "ffn.gate.bias_vl",
        "hc_attn_fn",
        "hc_ffn_fn",
        "hc_attn_base",
        "hc_ffn_base",
        "hc_attn_scale",
        "hc_ffn_scale",
    })

    def __init__(self, path, device="cuda", dtype=torch.bfloat16, settings=None):
        self.path = Path(path)
        self.dev, self.dtype = device, dtype
        self.st = st = settings or for_model(path)
        self.ck = Checkpoint(path)
        cfg_raw = json.loads((self.path / "config.json").read_text(encoding="utf-8"))
        self.model_type = cfg_raw.get("model_type")
        if self.model_type not in st.model_types or st.arch["code_path"] != self.CODE_PATH:
            raise ValueError(f"{path}: model_type {self.model_type!r} is not a DeepSeek-V4.1 model")
        tc_dict = cfg_raw.get("text_config") if isinstance(cfg_raw.get("text_config"), dict) else cfg_raw
        self.tc = types.SimpleNamespace(**tc_dict)
        self.M = None
        self.Layer = DeepSeekV41Block
        self.Norm = DeepSeekV41RMSNorm
        self.Rot = None
        self.n_layers = int(self.tc.num_hidden_layers)
        self.D = int(self.tc.hidden_size)
        self.hc_mult = int(getattr(self.tc, "hc_mult", 4))
        self.head_dim = int(self.tc.head_dim)
        self.index_head_dim = int(getattr(self.tc, "index_head_dim", 128))
        self.index_topk = int(getattr(self.tc, "index_topk", 512))
        self.moe = True
        self.tied = bool(getattr(self.tc, "tie_word_embeddings", False))

        # Carry stream slices inside x: [B, S, W]
        o = 0
        self._s_h = slice(o, o + self.hc_mult * self.D); o += self.hc_mult * self.D
        self._s_pm = slice(o, o + self.hc_mult); o += self.hc_mult
        self._s_kv = slice(o, o + self.head_dim); o += self.head_dim
        self._s_ik = slice(o, o + self.index_head_dim); o += self.index_head_dim
        self._s_lo = slice(o, o + self.index_topk); o += self.index_topk
        self._s_hi = slice(o, o + self.index_topk); o += self.index_topk
        self.W = o

        self.head_name = st.head_name if self.ck.has(st.head_name) else st.embedding_name
        if not self.ck.has(st.head_name) and not self.tied:
            raise KeyError(f"{path}: no {st.head_name} and config does not tie embeddings")
        self.embed_w = self.ck.get(st.embedding_name).to(device, dtype)
        eps = float(getattr(self.tc, "rms_norm_eps", 1e-20))
        norm = DeepSeekV41RMSNorm(self.D, eps=eps).to(device)
        norm.weight.data = self.ck.get(st.final_norm_name).to(device, dtype)
        self.norm = norm.eval().requires_grad_(False)

        self.engram_layout = _EngramLayout.from_tc(self.tc)
        self.engram_hasher = _EngramHasher(self.tc, self.engram_layout, self.path) if self.engram_layout is not None else None
        self._engram_row_cache: dict[int, tuple[dict[int, int], np.ndarray]] = {}
        self._freqs_cache: dict[tuple[int, bool], torch.Tensor] = {}
        self.check_layer_types()

    @property
    def layer_types(self) -> list[str]:
        ratios = list(getattr(self.tc, "compress_ratios", [0] * self.n_layers))
        return ["compressed_attention" if ratios[i] > 0 else "sliding_attention" for i in range(self.n_layers)]

    def identity(self) -> dict:
        d = super().identity()
        d.update(carry_width=self.W, hc_mult=self.hc_mult)
        return d

    def _freqs_for(self, seqlen: int, is_compressed: bool) -> torch.Tensor:
        key = (seqlen, is_compressed)
        if key not in self._freqs_cache:
            rd = int(self.tc.qk_rope_head_dim)
            if is_compressed:
                rs = getattr(self.tc, "rope_scaling", None) or {}
                orig_sl = int(rs.get("original_max_position_embeddings", 0))
                base = float(getattr(self.tc, "compress_rope_theta", 160000.0))
                factor = float(rs.get("factor", 16.0))
                bf = float(rs.get("beta_fast", 32.0))
                bs = float(rs.get("beta_slow", 1.0))
            else:
                orig_sl, base, factor, bf, bs = 0, float(getattr(self.tc, "rope_theta", 10000.0)), 1.0, 32.0, 1.0
            self._freqs_cache[key] = _precompute_freqs_cis(rd, seqlen, orig_sl, base, factor, bf, bs, self.dev)
        return self._freqs_cache[key]

    def _gather_engram_rows(self, layer_id: int, hash_ids: np.ndarray) -> torch.Tensor:
        """Gather [B, S, n_hash_cols * head_dim] float32/dtype Engram embeddings on host (zero full-table load)."""
        name = f"{self.layer_prefix(layer_id)}engram.embed.weight"
        flat = hash_ids.reshape(-1)
        cached = self._engram_row_cache.get(layer_id)
        if cached is not None:
            uniq_arr, table_vals = cached
            pos = np.searchsorted(uniq_arr, flat)
            if pos.size and (int(pos.max()) >= uniq_arr.size or not np.array_equal(uniq_arr[pos], flat)):
                raise KeyError(f"layer {layer_id}: engram hash id missing from preloaded ple_cache")
            bsz, seqlen, n_cols = hash_ids.shape
            if isinstance(table_vals, torch.Tensor):
                idx_t = torch.from_numpy(pos)
                return table_vals[idx_t].reshape(bsz, seqlen, n_cols * self.engram_layout.head_dim)
            vals = table_vals[pos]
            return torch.from_numpy(vals.reshape(bsz, seqlen, n_cols * self.engram_layout.head_dim))
        else:
            uniq, inv = np.unique(flat, return_inverse=True)
            bfp = self.ck.blockfp(name)
            if bfp is not None:
                uvals = bfp.values(rows=uniq)
            else:
                mm = self.ck.memmap(name)
                raw = np.array(mm[uniq])
                if self.ck.dtype(name) == "BF16":
                    uvals = torch.from_numpy(raw).view(torch.bfloat16).float().numpy()
                else:
                    uvals = raw.astype(np.float32, copy=False)
            vals = uvals[inv]
        bsz, seqlen, n_cols = hash_ids.shape
        return torch.from_numpy(vals.reshape(bsz, seqlen, n_cols * self.engram_layout.head_dim))

    @contextlib.contextmanager
    def ple_cache(self, layers, *ids_list, max_bytes: int | None = None):
        """Preload unique Engram table rows for `layers` over calibration token id batches on host."""
        if self.engram_layout is None or self.engram_hasher is None or not ids_list:
            yield
            return
        engram_layers = [int(l) for l in layers if int(l) in self.engram_layout.layer_ids]
        if not engram_layers:
            yield
            return
        added = []
        try:
            for l in engram_layers:
                if l in self._engram_row_cache:
                    continue
                lhi = self.engram_layout.layer_ids.index(l)
                uniq_parts = [np.unique(self.engram_hasher.hash_layer(ids, lhi)) for ids in ids_list if ids is not None]
                if not uniq_parts:
                    continue
                uniq = np.unique(np.concatenate(uniq_parts))
                name = f"{self.layer_prefix(l)}engram.embed.weight"
                bfp = self.ck.blockfp(name)
                if bfp is not None:
                    uvals = bfp.values(rows=uniq)
                else:
                    mm = self.ck.memmap(name)
                    raw = np.array(mm[uniq])
                    uvals = (
                        torch.from_numpy(raw).view(torch.bfloat16).float().numpy()
                        if self.ck.dtype(name) == "BF16"
                        else raw.astype(np.float32, copy=False)
                    )
                self._engram_row_cache[l] = (uniq, torch.from_numpy(uvals).to(self.dtype))
                del uvals
                added.append(l)
            yield
        finally:
            for l in added:
                self._engram_row_cache.pop(l, None)

    def new_layer(self, l: int) -> nn.Module:
        return DeepSeekV41Block(self.tc, l, self.engram_layout)

    def _dequant_mxfp4_batch(self, data_list: list[np.ndarray], scale_list: list[np.ndarray]) -> torch.Tensor:
        """Exact GPU/device dequantization of a batch of MXFP4 matrices -> [B, N, K] in self.dtype."""
        from fitq.format.blockfp_gpu import dequant_mxfp4_batch
        return dequant_mxfp4_batch(data_list, scale_list, device=self.dev, dtype=self.dtype)

    def read_layer(self, l: int, pool=None) -> dict:
        from fitq.format.blockfp_gpu import PackedBlockFP, is_packed_blockfp_source
        p = self.layer_prefix(l)
        # Skip giant host-side Engram table (engram.embed.weight) so it is NEVER loaded into GPU/RAM!
        names = [k for k in self.layer_names(l) if not k.endswith("engram.embed.weight")]
        rx = re.compile(r"^ffn\.experts\.(\d+)\.(w1|w2|w3)\.weight$")

        # Fast low-RAM path: keep MXFP4 routed experts + FP8 dense/MLA/shared weights compact in host RAM and decode on GPU in build_layer
        mx_names, blk_names, plain_names = [], [], []
        for k in names:
            loc = k[len(p) :]
            bfp = self.ck.blockfp(k)
            if rx.match(loc) and bfp is not None and bfp.kind == "mxfp4":
                mx_names.append((k, loc, bfp))
            elif bfp is not None and is_packed_blockfp_source(bfp):
                blk_names.append((k, loc, bfp))
            else:
                plain_names.append(k)

        got = self.ck.get_many(plain_names, pool) if (plain_names and pool is not None) else [self.ck.get(k) for k in plain_names]
        raw: dict = {k[len(p) :]: t for k, t in zip(plain_names, got)}

        if blk_names:
            def _rd_blk(item):
                _k, loc, bfp = item
                return loc, PackedBlockFP.from_block_source(bfp)

            blk_out = list(pool.map(_rd_blk, blk_names)) if (pool is not None and len(blk_names) > 1) else [_rd_blk(it) for it in blk_names]
            for loc, pk in blk_out:
                raw[loc] = pk

        if mx_names:
            mx_parts: dict[str, dict[int, tuple[np.ndarray, np.ndarray]]] = {}

            def _rd(item):
                _k, loc, bfp = item
                d, s, _ts = bfp.raw_bytes()
                return loc, d, s

            items_out = list(pool.map(_rd, mx_names)) if pool is not None else [_rd(it) for it in mx_names]
            for loc, d, s in items_out:
                m = rx.match(loc)
                mx_parts.setdefault(m.group(2), {})[int(m.group(1))] = (d, s)
            if not {"w1", "w2", "w3"}.issubset(mx_parts):
                raise KeyError(f"layer {l}: mxfp4 ffn.experts missing w1/w2/w3 (got {sorted(mx_parts)})")
            E = len(mx_parts["w2"])
            if any(sorted(d) != list(range(E)) for d in mx_parts.values()):
                raise KeyError(f"layer {l}: mxfp4 ffn.experts indices are not 0..{E - 1}")
            raw["_mxfp4_experts"] = {
                w: [mx_parts[w][e] for e in range(E)] for w in ("w1", "w3", "w2")
            }

        # Fallback for non-MXFP4 checkpoints (e.g. BF16/FP32/FP8/NVFP4/MXFP8 routed experts)
        parts: dict[str, dict[int, torch.Tensor | PackedBlockFP]] = {}
        for k in [k for k in list(raw) if k != "_mxfp4_experts" and rx.match(k)]:
            m = rx.match(k)
            parts.setdefault(m.group(2), {})[int(m.group(1))] = raw.pop(k)
        if parts:
            if not {"w1", "w2", "w3"}.issubset(parts):
                raise KeyError(f"layer {l}: ffn.experts missing w1/w2/w3 (got {sorted(parts)})")
            E = len(parts["w2"])
            if any(sorted(d) != list(range(E)) for d in parts.values()):
                raise KeyError(f"layer {l}: ffn.experts indices are not 0..{E - 1}")
            w1s = [parts["w1"][e] for e in range(E)]
            w3s = [parts["w3"][e] for e in range(E)]
            w2s = [parts["w2"][e] for e in range(E)]
            if all(isinstance(x, PackedBlockFP) for x in w1s) and all(isinstance(x, PackedBlockFP) for x in w3s):
                raw["ffn.experts.gate_up_proj"] = PackedBlockFP.concat_rows(
                    PackedBlockFP.stack_experts(w1s),
                    PackedBlockFP.stack_experts(w3s),
                )
            else:
                raw["ffn.experts.gate_up_proj"] = torch.stack([torch.cat([w1s[e], w3s[e]], dim=0) for e in range(E)])
            if all(isinstance(x, PackedBlockFP) for x in w2s):
                raw["ffn.experts.down_proj"] = PackedBlockFP.stack_experts(w2s)
            else:
                raw["ffn.experts.down_proj"] = torch.stack(w2s)
        return raw

    def build_layer(self, l: int, raw: dict | None = None) -> nn.Module:
        from fitq.convert.arch import set_module_tensor
        from fitq.format.blockfp_gpu import materialize_tensor
        raw = self.read_layer(l, self.read_pool) if raw is None else raw
        mx_exp = raw.get("_mxfp4_experts")
        if mx_exp is not None:
            E_mx = len(mx_exp["w2"])
            I_mx = int(self.tc.moe_intermediate_size)
            plan_raw = {k: v for k, v in raw.items() if k != "_mxfp4_experts"}
            plan_raw["ffn.experts.gate_up_proj"] = torch.empty((E_mx, 2 * I_mx, self.D), device="meta", dtype=self.dtype)
            plan_raw["ffn.experts.down_proj"] = torch.empty((E_mx, self.D, I_mx), device="meta", dtype=self.dtype)
            offload_names, chunk_size = self._plan_layer_offload(plan_raw, f"layer {l}")
        else:
            offload_names, chunk_size = self._plan_layer_offload(raw, f"layer {l}")
        with torch.device("meta"):
            layer = self.new_layer(l)
        params = dict(layer.named_parameters()) | dict(layer.named_buffers())
        filled = set()
        if mx_exp is not None:
            for pname in ("ffn.experts.gate_up_proj", "ffn.experts.down_proj"):
                if pname not in params:
                    raise KeyError(f"layer {l}: checkpoint tensor {pname} is not a parameter of {type(layer).__name__}")
            E = len(mx_exp["w2"])
            I = int(self.tc.moe_intermediate_size)
            D = self.D
            if tuple(params["ffn.experts.gate_up_proj"].shape) != (E, 2 * I, D):
                raise ValueError(
                    f"layer {l}: ffn.experts.gate_up_proj shape {(E, 2 * I, D)} != module {tuple(params['ffn.experts.gate_up_proj'].shape)}"
                )
            if tuple(params["ffn.experts.down_proj"].shape) != (E, D, I):
                raise ValueError(
                    f"layer {l}: ffn.experts.down_proj shape {(E, D, I)} != module {tuple(params['ffn.experts.down_proj'].shape)}"
                )
            gu_dev = torch.device("cpu") if "ffn.experts.gate_up_proj" in offload_names else self.dev
            dn_dev = torch.device("cpu") if "ffn.experts.down_proj" in offload_names else self.dev
            gu_dst = torch.empty((E, 2 * I, D), device=gu_dev, dtype=self.dtype)
            dn_dst = torch.empty((E, D, I), device=dn_dev, dtype=self.dtype)
            chunk = 16
            for e0 in range(0, E, chunk):
                e1 = min(E, e0 + chunk)
                w1_b = self._dequant_mxfp4_batch(
                    [mx_exp["w1"][e][0] for e in range(e0, e1)],
                    [mx_exp["w1"][e][1] for e in range(e0, e1)],
                )
                w3_b = self._dequant_mxfp4_batch(
                    [mx_exp["w3"][e][0] for e in range(e0, e1)],
                    [mx_exp["w3"][e][1] for e in range(e0, e1)],
                )
                w2_b = self._dequant_mxfp4_batch(
                    [mx_exp["w2"][e][0] for e in range(e0, e1)],
                    [mx_exp["w2"][e][1] for e in range(e0, e1)],
                )
                gu_dst[e0:e1, :I] = w1_b if w1_b.device == gu_dst.device else w1_b.to(gu_dev)
                gu_dst[e0:e1, I:] = w3_b if w3_b.device == gu_dst.device else w3_b.to(gu_dev)
                dn_dst[e0:e1] = w2_b if w2_b.device == dn_dst.device else w2_b.to(dn_dev)
            set_module_tensor(layer, "ffn.experts.gate_up_proj", gu_dst)
            set_module_tensor(layer, "ffn.experts.down_proj", dn_dst)
            filled.add("ffn.experts.gate_up_proj")
            filled.add("ffn.experts.down_proj")
        for name, t in raw.items():
            if name == "_mxfp4_experts":
                continue
            if name not in params:
                raise KeyError(f"layer {l}: checkpoint tensor {name} is not a parameter of {type(layer).__name__}")
            p = params[name]
            if tuple(p.shape) != tuple(t.shape):
                raise ValueError(f"layer {l}: {name} shape {tuple(t.shape)} != module {tuple(p.shape)}")
            target_dt = torch.float32 if name in self._FP32_PARAMS else self._param_dtype(name, p, t)
            target_dev = torch.device("cpu") if name in offload_names else self.dev
            set_module_tensor(layer, name, materialize_tensor(t, target_dev, target_dt, compute_device=self.dev))
            filled.add(name)
        # bias_vl is optional in text-only synthetic checkpoints
        if "ffn.gate.bias_vl" in params and "ffn.gate.bias_vl" not in filled:
            set_module_tensor(layer, "ffn.gate.bias_vl", torch.zeros(params["ffn.gate.bias_vl"].shape, device=self.dev, dtype=torch.float32))
            filled.add("ffn.gate.bias_vl")
        missing = [n for n, _ in layer.named_parameters() if n not in filled]
        if missing:
            raise KeyError(f"layer {l}: parameters without a checkpoint tensor: {missing}")
        refuse_empty_buffers(layer, f"layer {l}", filled)
        layer.eval().requires_grad_(False)
        ex = self.experts(layer)
        if ex is not None:
            ex.forward = grouped_experts_forward.__get__(ex)
            if offload_names:
                self._mark_offloaded_experts(ex, chunk_size)
            pin_router(self.router(layer), self.st.arch["routers"])
            ex.fitq_blocks = {}
        self.patch_layer(layer, l)
        return layer

    def embed(self, ids: torch.Tensor) -> torch.Tensor:
        bsz, seqlen = ids.shape
        e = F.embedding(ids.to(self.dev), self.embed_w)  # [B, S, D]
        out = e.new_zeros((bsz, seqlen, self.W))
        out[:, :, self._s_h] = e.unsqueeze(2).repeat(1, 1, self.hc_mult, 1).flatten(2)
        # Initial one-hot pre_mix: [1, 0, 0, 0]
        pm = e.new_zeros((bsz, seqlen, self.hc_mult))
        pm[:, :, 0] = 1.0
        out[:, :, self._s_pm] = pm
        return out

    def run_layer(self, layer, l: int, x: torch.Tensor, ids: torch.Tensor | None = None) -> torch.Tensor:
        bsz, seqlen, _ = x.shape
        if layer.engram is not None:
            if ids is None:
                raise ValueError(f"layer {l} (Engram): run_layer needs token ids [B, S]")
            lhi = self.engram_layout.layer_ids.index(l)
            hids = self.engram_hasher.hash_layer(ids, lhi)
            layer.engram.set_precomputed(self._gather_engram_rows(l, hids))
        h = x[:, :, self._s_h].unflatten(-1, (self.hc_mult, self.D))
        pm = x[:, :, self._s_pm]
        skv = x[:, :, self._s_kv]
        sik = x[:, :, self._s_ik]
        slo = x[:, :, self._s_lo]
        shi = x[:, :, self._s_hi]
        freqs = self._freqs_for(seqlen, is_compressed=(layer.attn.compress_ratio > 0))
        try:
            h_out, pm_out, skv_out, sik_out, slo_out, shi_out = layer(h, pm, freqs, skv, sik, slo, shi)
        finally:
            if layer.engram is not None:
                layer.engram.set_precomputed(None)
        return torch.cat(
            [h_out.flatten(2), pm_out.to(h_out.dtype), skv_out.to(h_out.dtype), sik_out.to(h_out.dtype), slo_out, shi_out],
            dim=-1,
        )

    def final(self, x: torch.Tensor) -> torch.Tensor:
        x_dev = x.to(self.dev)
        h = x_dev[:, :, self._s_h].unflatten(-1, (self.hc_mult, self.D))
        pm = x_dev[:, :, self._s_pm]
        collapsed = DeepSeekV41Block.hc_pre(h, pm)
        return self.norm(collapsed)

    def logits(self, h: torch.Tensor, W: torch.Tensor) -> torch.Tensor:
        return F.linear(h.float(), W.float())

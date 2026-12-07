# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Morrowmake
"""Qwen3.8-Flash-Next (transformers 5.22 `qwen4_exp`), text model, one decoder layer at a time (fitq.convert.arch contract).

Includes host-side n-gram lookup, vectorised QSA indexer, and the FlashMTP block.

What differs from Qwen3.5 (fitq.convert.arch.Qwen35Arch), all inside this module:
- the hidden state passed between layers is the 4-stream gated residual: W = hc_count x hidden = 4 x 2560 = 10240
  wide (`embed` repeats the token embedding into the four streams; `final` = the model's hyper_connection_mixer, no
  final norm);
- layers are transformers' `Qwen4ExpTextDecoderLayer` with three forwards replaced by equal arithmetic: routed experts
  (fitq.convert.arch.grouped_experts_forward), the pinned router (fitq.convert.arch._route_softmax: transformers' router takes the
  top-k of the fp32 softmax, ties unordered; ours the top-k of the bf16 logits, ties to the lowest index; checked
  against the class's own forward by pin_router), and the QSA attention (`attention_forward`: transformers' indexer is
  a Python loop over batch x query positions; for a causal unpadded batch the selection is computed in one pass;
  at S <= budget + compress_ratio - 1 = 2051 tokens it selects every visible token and attention is causal SDPA).
  `index_qk_proj` runs on every forward (its output is unused below 2052 tokens) so its input statistics exist;
- the n-gram table (PLE, decoder layer `ple_layer_ids - 1` = 1): rows gathered on the host from the memory-mapped
  shards (BF16 as stored) and handed to the layer (`PrecomputedNGram`); the layer needs the rows' token ids
  (`run_layer(..., ids)`); the I64 hash constants in the checkpoint are checked against the config's own rule;
- MTP: fc_embedding(norm(embed(token t+1))) + fc_hidden(norm(streams_t)) per stream -> one QSA decoder layer (its own
  512 experts, no PLE) -> its own mixer -> the model's head.
"""
from __future__ import annotations

import contextlib
import copy
import importlib
import math
import os
import threading

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from fitq.convert.arch import Qwen35Arch, grouped_experts_forward, pin_router, refuse_empty_buffers, register_family
from fitq.convert.ckpt import Checkpoint
from fitq.convert.settings import for_model

GATHER_THREADS = 6                    # host threads reading n-gram table rows (lab rule: <= 6 threads)
PLE_CACHE_BYTES = int(os.environ.get("PLE_CACHE_BYTES", str(8 << 30)))  # cap on preloaded unique PLE rows (env override)

TABLE_PREFIX = "ple.ple_embedding."   # inside the PLE decoder layer: the n-gram table and its I64 hash constants


def M():
    from transformers.models.qwen4_exp import modeling_qwen4_exp
    return modeling_qwen4_exp


# ----------------------------------------------------------------------------------------------------------------------
# n-gram table (host)
# ----------------------------------------------------------------------------------------------------------------------
class NGram:
    """Qwen4ExpTextNGramEmbedding lookup on the host: row ids exactly as its forward (no cache: the history starts
    with ngram_size - 1 EOS), rows from the shard memmaps."""

    def __init__(self, ck: Checkpoint, tc, layer_idx: int, layer_prefix: str):
        Mm = M()
        self.layer_idx = layer_idx
        ple_index = tc.ple_layer_ids.index(layer_idx + 1)
        self.n = tc.ngram_size
        self.hpn = tc.heads_per_ngram
        self.heads = (self.n - 1) * self.hpn
        sizes, offs, tot = [], [], 0
        for h in range(self.heads):
            s = Mm._find_nth_prime_after(tc.ngram_vocab_size_base - 1, ple_index * self.heads + h + 1)
            sizes.append(s)
            offs.append(tot)
            tot += s
        self.sizes = torch.tensor(sizes, dtype=torch.long)
        self.offs = torch.tensor(offs, dtype=torch.long)
        base = f"{layer_prefix}{TABLE_PREFIX}"
        mult = Mm._build_layer_multipliers(tc.vocab_size, self.n, ple_index, tc.seed).long()
        for nm, mine in (("layer_multipliers", mult), ("ngram_heads_vocab_sizes", self.sizes),
                         ("ngram_heads_offsets", self.offs)):
            if not ck.has(base + nm):
                raise KeyError(f"n-gram table: checkpoint tensor {base + nm} missing")
            if not torch.equal(ck.get(base + nm).long(), mine):
                raise ValueError(f"n-gram table: {base + nm} differs from the config's rule (transformers would use "
                                 f"the checkpoint's; the converter refuses the disagreement)")
        self.mult = mult
        eos = tc.eos_token_id
        self.eos = eos[0] if isinstance(eos, list) else eos
        shards = sorted((k for k in ck.map if k.startswith(base + "ngram_embedding.shard_")),
                        key=lambda k: int(k.split("shard_")[1].split(".")[0]))
        if [int(k.split("shard_")[1].split(".")[0]) for k in shards] != list(range(len(shards))) or not shards:
            raise KeyError(f"n-gram table: shards of {base}ngram_embedding are not 0..n-1")
        self.names = shards
        self.tables = [ck.memmap(k) for k in shards]
        self.rows = self.tables[0].shape[0]
        if any(t.shape[0] != self.rows for t in self.tables):
            raise ValueError("n-gram table: shards of unequal row counts")
        if self.rows * len(self.tables) < tot:
            raise ValueError(f"n-gram table: {self.rows * len(self.tables)} rows < {tot} hashed rows")
        self.dim = self.tables[0].shape[1]
        self._cache = None   # optional (uniq_r int64 [U] sorted, uniq_vals [U, dim] raw shard dtype)

    def _shift(self, ids: torch.Tensor, shift: int) -> torch.Tensor:
        """Qwen4ExpTextNGramEmbedding._shift_right_ignore_eos."""
        if shift == 0:
            return ids
        B, S = ids.shape
        pos = torch.arange(S, dtype=torch.long)
        eos_pos = torch.where(ids == self.eos, pos, -1)
        prev_incl = torch.cummax(eos_pos, dim=1).values
        prev = torch.cat([eos_pos.new_full((B, 1), -1), prev_incl[:, :-1]], dim=1)
        in_seg = pos.unsqueeze(0) - (prev + 1)
        src = pos - shift
        shifted = ids.gather(1, src.clamp_min(0).unsqueeze(0).expand(B, -1))
        valid = (in_seg >= shift) & (src.unsqueeze(0) >= 0)
        return torch.where(valid, shifted, ids.new_full((), self.eos))

    def ids(self, input_ids: torch.Tensor) -> torch.Tensor:
        """[B, S] token ids -> [B, S, heads] table rows."""
        x = input_ids.long().cpu()
        hist = torch.cat([x.new_full((x.shape[0], self.n - 1), self.eos), x], -1)
        sh = [self._shift(hist, s) for s in range(self.n)]
        blocks = []
        for g in range(2, self.n + 1):
            a, b = (g - 2) * self.hpn, (g - 1) * self.hpn
            mixed = sh[0] * self.mult[0]
            for p in range(1, g):
                mixed = torch.bitwise_xor(mixed, sh[p] * self.mult[p])
            blocks.append(torch.remainder(mixed.unsqueeze(-1), self.sizes[a:b].view(1, 1, -1))
                          + self.offs[a:b].view(1, 1, -1))
        return torch.cat(blocks, -1)[:, -x.shape[1]:]

    def _gather(self, r: np.ndarray) -> np.ndarray:
        """Read 1D int64 row indices `r` from the shard memmaps in sorted sequential page order on `GATHER_THREADS`
        threads (pure copy of stored bytes; result does not depend on thread count)."""
        if r.size == 0:
            return np.empty((0, self.dim), dtype=self.tables[0].dtype)
        from concurrent.futures import ThreadPoolExecutor
        out = np.empty((r.size, self.dim), dtype=self.tables[0].dtype)
        sh, lo = np.divmod(r, self.rows)
        order = np.argsort(r, kind="stable")   # sequential page access per shard
        sh_o, lo_o = sh[order], lo[order]
        bounds = np.searchsorted(sh_o, np.arange(len(self.tables) + 1))

        def one(s):
            a, b = bounds[s], bounds[s + 1]
            if a < b:
                out[order[a:b]] = self.tables[s][lo_o[a:b]]

        with ThreadPoolExecutor(GATHER_THREADS) as ex:
            list(ex.map(one, range(len(self.tables))))
        return out

    def preload(self, *ids_list: torch.Tensor, max_bytes: int | None = PLE_CACHE_BYTES) -> int:
        """Pre-extract unique n-gram rows referenced by `ids_list` in ONE sorted sequential sweep over the memmapped
        shards so repeated batch/row embed() calls hit host RAM bit-identically with zero shard I/O. When `max_bytes`
        is set and the unique set exceeds it, caches the most frequent rows up to the cap (misses fall back to _gather
        on demand, still bit-identical). Returns the number of cached unique rows."""
        parts = [self.ids(x).reshape(-1).numpy() for x in ids_list if x is not None and x.numel()]
        if not parts:
            self._cache = None
            return 0
        all_r = parts[0] if len(parts) == 1 else np.concatenate(parts)
        row_bytes = self.dim * np.dtype(self.tables[0].dtype).itemsize
        if max_bytes is not None:
            max_u = max(0, max_bytes // row_bytes)
            uniq_r, counts = np.unique(all_r, return_counts=True)
            if uniq_r.size > max_u:
                if max_u == 0:
                    self._cache = None
                    return 0
                top = np.argpartition(counts, -max_u)[-max_u:]
                uniq_r = np.sort(uniq_r[top])
        else:
            uniq_r = np.unique(all_r)
        uniq_vals = self._gather(uniq_r)
        self._cache = (uniq_r, uniq_vals)
        return int(uniq_r.size)

    def clear_cache(self) -> None:
        self._cache = None

    def embed(self, input_ids: torch.Tensor) -> torch.Tensor:
        """[B, S] -> [B, S, heads * dim] BF16 as stored (host). Uses the preloaded unique-row cache when active
        (bit-identical raw bytes, zero shard I/O on hits); uncached or missed rows are deduplicated before reading
        the shard memmaps in sorted page order."""
        r = self.ids(input_ids).reshape(-1).numpy()
        cache = self._cache
        if cache is not None and r.size:
            uniq_r, uniq_vals = cache
            pos = np.searchsorted(uniq_r, r)
            hit = (pos < uniq_r.size) & (uniq_r[np.minimum(pos, uniq_r.size - 1)] == r)
            if bool(hit.all()):
                out = uniq_vals[pos]
            else:
                out = np.empty((r.size, self.dim), dtype=self.tables[0].dtype)
                if bool(hit.any()):
                    out[hit] = uniq_vals[pos[hit]]
                u_miss, inv = np.unique(r[~hit], return_inverse=True)
                out[~hit] = self._gather(u_miss)[inv]
        else:
            u_r, inv = np.unique(r, return_inverse=True)
            out = self._gather(u_r)[inv]
        t = torch.from_numpy(out)
        t = t.view(torch.bfloat16) if out.dtype == np.uint16 else t
        B, S = input_ids.shape
        return t.view(B, S, self.heads * self.dim)


class PrecomputedNGram(nn.Module):
    """Stands in for ple.ple_embedding: returns the embeddings set for the current batch. The slot is per thread
    (fitq.convert.hout --row-threads runs the forwards of several rows of one layer at once, each sets its own rows)."""

    def __init__(self):
        super().__init__()
        self._tl = threading.local()

    @property
    def cur(self):
        return getattr(self._tl, "cur", None)

    @cur.setter
    def cur(self, v):
        self._tl.cur = v

    def forward(self, input_ids, past_key_values=None):
        cur = self.cur
        if cur is None or tuple(cur.shape[:2]) != tuple(input_ids.shape):
            raise RuntimeError("n-gram embeddings for this batch were not set (run_layer needs the rows' token ids)")
        return cur


# ----------------------------------------------------------------------------------------------------------------------
# QSA attention
# ----------------------------------------------------------------------------------------------------------------------
@torch.no_grad()
def indexer_mask(ix, qk, cos, sin, qchunk: int = 1024):
    """QSA token selection of Qwen4ExpTextQSAIndexer for a causal unpadded batch from its projection qk =
    index_qk_proj(hidden): bool [B, 1, S, S] (selected and visible), or None when every visible token is selected
    (S <= budget + compress_ratio - 1)."""
    rot = M().apply_rotary_pos_emb
    B, S, _ = qk.shape
    cr, k = ix.compress_ratio, ix.block_topk
    if S <= ix.token_budget + cr - 1:
        return None
    d, H = ix.index_head_dim, ix.index_n_heads
    q, tk = torch.split(qk, [H * d, ix.index_kv_heads * d], dim=-1)
    q = ix.q_layernorm(q.reshape(B, S, -1, d))
    q = rot(q, cos=cos, sin=sin, unsqueeze_dim=2).float()
    keys = tk.reshape(B, S, -1, d).squeeze(2)
    nbt = S // cr
    pooled = keys[:, :nbt * cr].reshape(B, nbt, cr, d).float().mean(2).to(keys.dtype)
    pooled = ix.k_layernorm(pooled)
    starts = torch.arange(nbt, device=keys.device) * cr
    bk = rot(pooled.unsqueeze(2), cos=cos[:, starts], sin=sin[:, starts], unsqueeze_dim=2).squeeze(2).float()
    mask = torch.zeros(B, 1, S, S, dtype=torch.bool, device=keys.device)
    blk = torch.arange(nbt, device=keys.device)
    tokpos = torch.arange(S, device=keys.device)
    for q0 in range(0, S, qchunk):
        q1 = min(S, q0 + qchunk)
        qi = torch.arange(q0, q1, device=keys.device)
        nb = (qi + 1) // cr
        sc = torch.relu(torch.einsum("bqhd,bnd->bqnh", q[:, q0:q1], bk)).sum(-1) / math.sqrt(d)
        avail = blk[None, :] < nb[:, None]
        sc = sc.masked_fill(~avail[None], float("-inf"))
        top = sc.topk(min(k, nbt), dim=-1).indices
        ok = top < nb[None, :, None]
        sel = torch.zeros(B, q1 - q0, nbt + 1, dtype=torch.bool, device=keys.device)
        sel.scatter_(-1, torch.where(ok, top, nbt), True)
        sel = sel[..., :nbt]
        m = sel.repeat_interleave(cr, dim=-1)
        tail = (tokpos[None, :] >= (nb * cr)[:, None]) & (tokpos[None, :] <= qi[:, None])
        mask[:, 0, q0:q1, :nbt * cr] = m
        mask[:, 0, q0:q1] |= tail[None]
    return mask


def attention_forward(self, hidden_states, position_embeddings, attention_mask=None, past_key_values=None, **kw):
    """Qwen4ExpTextAttention.forward (no cache, causal unpadded batch) with the vectorised indexer and SDPA."""
    rot = M().apply_rotary_pos_emb
    B, S, _ = hidden_states.shape
    cos, sin = position_embeddings
    qk = self.indexer.index_qk_proj(hidden_states)   # always (its input statistics); unused below 2052 tokens
    sel = indexer_mask(self.indexer, qk, cos, sin)
    hs = (B, S, -1, self.head_dim)
    q, gate = torch.chunk(self.q_proj(hidden_states).view(B, S, -1, self.head_dim * 2), 2, dim=-1)
    gate = gate.reshape(B, S, -1)
    q = self.q_norm(q.reshape(hs)).transpose(1, 2)
    k = self.k_norm(self.k_proj(hidden_states).view(hs)).transpose(1, 2)
    v = self.v_proj(hidden_states).view(hs).transpose(1, 2)
    q, k = rot(q, k, cos, sin)
    if sel is None:
        o = F.scaled_dot_product_attention(q, k, v, is_causal=True, scale=self.scaling, enable_gqa=True)
    else:   # query chunks: a masked SDPA may fall back to the math kernel ([B, H, Sq, Sk] scores)
        o = torch.empty_like(q)
        qc = max(256, (1 << 28) // (q.shape[1] * S * 4))
        for q0 in range(0, S, qc):
            q1 = min(S, q0 + qc)
            o[:, :, q0:q1] = F.scaled_dot_product_attention(q[:, :, q0:q1], k[:, :, :q1], v[:, :, :q1],
                                                            attn_mask=sel[:, :, q0:q1, :q1], scale=self.scaling,
                                                            enable_gqa=True)
    o = o.transpose(1, 2).reshape(B, S, -1) * torch.sigmoid(gate)
    return self.o_proj(o), None


# ----------------------------------------------------------------------------------------------------------------------
# the family
# ----------------------------------------------------------------------------------------------------------------------
def _load_qwen4_config(path):
    """Load config via AutoConfig, with fallback to Qwen4ExpConfig for qwen4_moe on transformers < 5.26."""
    import json
    from transformers import AutoConfig
    try:
        cfg = AutoConfig.from_pretrained(path)
        return cfg, cfg.model_type
    except (KeyError, ValueError):
        raw = json.loads((path / "config.json").read_text(encoding="utf-8"))
        orig_type = raw.get("model_type")
        if orig_type != "qwen4_moe":
            raise
        from transformers.models.qwen4_exp.configuration_qwen4_exp import Qwen4ExpConfig
        patched = copy.deepcopy(raw)
        patched["model_type"] = "qwen4_exp"
        if isinstance(patched.get("text_config"), dict) and patched["text_config"].get("model_type") == "qwen4_moe_text":
            patched["text_config"]["model_type"] = "qwen4_exp_text"
        if isinstance(patched.get("vision_config"), dict) and patched["vision_config"].get("model_type") == "qwen4_moe_vision":
            patched["vision_config"]["model_type"] = "qwen4_exp_vision"
        return Qwen4ExpConfig(**patched), orig_type


@register_family("qwen4x")
class Qwen4ExpArch(Qwen35Arch):
    """Qwen3.8-Flash-Next / Qwen4 MoE text model (+ MTP), one decoder layer at a time (names and classes from the model
    settings; architecture.no_grad_linears: the linears that reach the loss only through the indexer's top-k, a bool
    mask, have no gradient and no output statistics: the converter rounds them one-sided whatever the recipe)."""

    def __init__(self, path, device="cuda", dtype=torch.bfloat16, settings=None):   # noqa: D401 (own config)
        from pathlib import Path

        self.path = Path(path)
        self.dev, self.dtype = device, dtype
        self.st = st = settings or for_model(path)
        self.ck = Checkpoint(path)
        cfg, self.model_type = _load_qwen4_config(self.path)
        if self.model_type not in st.model_types or st.arch["code_path"] != "qwen4x":
            raise ValueError(f"{path}: model_type {self.model_type!r} with settings {st.name} (code path "
                             f"{st.arch['code_path']}) is not a Qwen4ExpArch model")
        Mm = importlib.import_module(st.arch["transformers_module"])
        self.M = Mm
        c = st.arch["classes"]
        self.Layer, self.Norm, self.Rot = getattr(Mm, c["layer"]), getattr(Mm, c["norm"]), getattr(Mm, c["rotary"])
        self.tc = getattr(cfg, st.arch["text_config"]) if st.arch["text_config"] else cfg
        self.tc._attn_implementation = "sdpa"
        self.tc.use_cache = False
        if not getattr(self.tc, "norm_topk_prob", False):
            raise ValueError("qwen4_exp router without norm_topk_prob: not the pinned router of this converter")
        self.check_layer_types()
        self.n_layers = self.tc.num_hidden_layers
        self.D = self.tc.hidden_size
        self.hc = self.tc.hc_count
        self.W = self.hc * self.D
        self.moe = st.moe
        self.tied = bool(getattr(cfg, "tie_word_embeddings", False) or getattr(self.tc, "tie_word_embeddings", False))
        if self.tied or not self.ck.has(st.head_name):
            raise ValueError(f"qwen4_exp: the converter expects an untied {st.head_name}")
        self.head_name = st.head_name
        self.embed_w = self.ck.get(st.embedding_name).to(device, dtype)
        with torch.device("meta"):
            mixer = Mm.Qwen4ExpTextGatedResidual(self.tc, use_combine=False)
        self.norm = self._fill(mixer, st.final_norm_name)   # the final mixer stands for the final norm
        self.rotary = self.Rot(self.tc).to(device)
        self.ple_layers = [i - 1 for i in self.tc.ple_layer_ids]
        self._ngram: dict = {}
        self._pos: dict = {}
        self._kw: dict = {}

    def _fill(self, mod: nn.Module, prefix: str, *, expert_prefix: str = "") -> nn.Module:
        """A small module filled from the checkpoint tensors under prefix (every parameter exactly once)."""
        from fitq.convert.arch import set_module_tensor
        own = dict(mod.named_parameters())
        offload_names, chunk_size = self._plan_layer_offload(own, prefix, prefix=expert_prefix) if expert_prefix else (set(), None)
        names = self.ck.names(prefix)
        if sorted(k[len(prefix):] for k in names) != sorted(own):
            raise KeyError(f"{prefix}: checkpoint tensors {sorted(names)} != module parameters {sorted(own)}")
        for k in names:
            rel = k[len(prefix):]
            p = own[rel]
            t = self.ck.get(k)
            if tuple(t.shape) != tuple(p.shape):
                raise ValueError(f"{k}: shape {tuple(t.shape)} != module {tuple(p.shape)}")
            dst_dt = self._param_dtype(rel, p, t)
            target_dev = torch.device("cpu") if rel in offload_names else self.dev
            set_module_tensor(mod, rel, t.to(target_dev, dst_dt))
        refuse_empty_buffers(mod, prefix)
        mod = mod.eval().requires_grad_(False)
        if offload_names and hasattr(mod, "layers") and len(mod.layers) > 0:
            self._mark_offloaded_experts(self.experts(mod.layers[0]), chunk_size)
        return mod

    def identity(self) -> dict:
        d = super().identity()
        d.update(carry_width=self.W, ple_layers=self.ple_layers)
        return d

    def ngram(self, l: int) -> NGram:
        if l not in self._ngram:
            self._ngram[l] = NGram(self.ck, self.tc, l, self.layer_prefix(l))
        return self._ngram[l]

    @contextlib.contextmanager
    def ple_cache(self, layers, *ids_list, max_bytes: int | None = PLE_CACHE_BYTES):
        """Preload PLE n-gram rows once for every PLE layer in `layers` across `ids_list`, restoring previous cache
        state (freeing host RAM) on exit."""
        hit = [l for l in dict.fromkeys(layers) if l in self.ple_layers]
        if not hit:
            yield
            return
        saved = []
        try:
            for l in hit:
                ng = self.ngram(l)
                saved.append((ng, ng._cache))
                ng.preload(*ids_list, max_bytes=max_bytes)
            yield
        finally:
            for ng, prev in saved:
                ng._cache = prev

    # -- layers ---------------------------------------------------------------------------------------------------------
    def layer_names(self, l: int) -> list[str]:
        """The layer's tensors except the n-gram table and its hash constants (host side: NGram)."""
        p = self.layer_prefix(l)
        return [k for k in self.ck.names(p) if not k[len(p):].startswith(TABLE_PREFIX)]

    def new_layer(self, l: int) -> nn.Module:
        layer = self.Layer(self.tc, l)
        if layer.ple is not None:
            layer.ple.ple_embedding = PrecomputedNGram()
        return layer

    def patch_layer(self, layer, l: int) -> None:
        attn = getattr(layer, "self_attn", None)
        if attn is not None:
            attn.forward = attention_forward.__get__(attn)

    def _pos_emb(self, B: int, S: int):
        key = (B, S)
        if key not in self._pos:
            p = torch.arange(S, device=self.dev).view(1, 1, -1).expand(3, B, -1)
            x = torch.empty(1, dtype=self.dtype, device=self.dev)
            self._pos = {key: self.rotary(x, p)}
        return self._pos[key]

    def run_layer(self, layer, l: int, x: torch.Tensor, ids: torch.Tensor | None = None) -> torch.Tensor:
        """Decoder layer l on the gated residual x [B, S, W] (causal, unpadded, positions 0..S-1); ids [B, S] are
        required by the PLE layer (n-gram rows)."""
        B, S, _ = x.shape
        ple = layer.ple is not None
        if ple:
            if ids is None or tuple(ids.shape) != (B, S):
                raise ValueError(f"layer {l} (PLE): run_layer needs the rows' token ids [B, S]")
            cur = self.ngram(l).embed(ids.cpu()).to(self.dev, self.dtype)
            # under autograd (output statistics) the table rows are a leaf that requires a gradient, so the PLE
            # projections' outputs carry one (values unchanged; no gradient reaches the checkpoint)
            layer.ple.ple_embedding.cur = cur.requires_grad_(True) if torch.is_grad_enabled() else cur
        try:
            y = layer(x, position_embeddings=self._pos_emb(B, S), attention_mask=None, conv_mask=None,
                      past_key_values=None,
                      ple_input_ids=torch.zeros(B, S, dtype=torch.long, device=self.dev) if ple else None)
        finally:
            if ple:
                layer.ple.ple_embedding.cur = None
        return y[0] if isinstance(y, (tuple, list)) else y

    # -- ends -------------------------------------------------------------------------------------------------------------
    def embed(self, ids: torch.Tensor) -> torch.Tensor:
        return F.embedding(ids.to(self.dev), self.embed_w).repeat(1, 1, self.hc)

    def final(self, x: torch.Tensor) -> torch.Tensor:
        """The head's input: the model's hyper_connection_mixer over the last layer's streams ([B, S, W] -> D)."""
        return self.norm(x.to(self.dev))

    def mtp_input(self, h_last: torch.Tensor) -> torch.Tensor:
        """The MTP reads the last decoder layer's four streams themselves (not the mixer output)."""
        return h_last.to(self.dev)

    def build_mtp(self) -> nn.Module:
        pre = self.check_mtp()
        if getattr(self.tc, "mtp_use_dedicated_embeddings", False):
            raise ValueError("MTP with dedicated embeddings is not supported (Flash-Next: shared)")
        tc_m = copy.deepcopy(self.tc)
        tc_m.layer_types = list(self.tc.layer_types) + ["indexed_attention"]
        tc_m.num_hidden_layers = self.n_layers + 1   # layer index n_layers: no PLE (ple_layer_ids - 1 < n_layers)
        Mm = self.M
        with torch.device("meta"):
            m = nn.Module()
            m.fc_embedding = nn.Linear(self.D, self.D, bias=False)
            m.fc_hidden = nn.Linear(self.D, self.D, bias=False)
            m.pre_fc_norm_embedding = self.Norm(self.D, eps=self.tc.rms_norm_eps)
            m.pre_fc_norm_hidden = self.Norm(self.W, eps=self.tc.rms_norm_eps)   # the four streams as one row
            m.hyper_connection_mixer = Mm.Qwen4ExpTextGatedResidual(self.tc, use_combine=False)
            m.layers = nn.ModuleList([self.Layer(tc_m, self.n_layers)])
        if m.layers[0].ple is not None:
            raise ValueError("MTP layer got a PLE block")
        m = self._fill(m, pre, expert_prefix="layers.0.")
        ex = self.experts(m.layers[0])
        ex.forward = grouped_experts_forward.__get__(ex)
        pin_router(self.router(m.layers[0]), self.st.arch["routers"])
        self.patch_layer(m.layers[0], self.n_layers)
        return m

    def run_mtp(self, m, h_last: torch.Tensor, ids: torch.Tensor) -> torch.Tensor:
        """MTP head input (its mixer output, [B, S-1, D]) at positions 0..S-2: predicts token t+2 from the last
        decoder layer's streams h_last [B, S, W] at t and token t+1."""
        emb = F.embedding(ids[:, 1:].to(self.dev), self.embed_w)
        if torch.is_grad_enabled():   # output statistics: fc_embedding's output carries a gradient (values unchanged)
            emb = emb.detach().requires_grad_(True)
        e = m.fc_embedding(m.pre_fc_norm_embedding(emb))
        h = m.pre_fc_norm_hidden(h_last[:, :-1].to(self.dev))
        B, S1, _ = h.shape
        hs = m.fc_hidden(h.view(B, S1, self.hc, self.D))
        x = (e.unsqueeze(-2) + hs).reshape(B, S1, self.W)
        y = m.layers[0](x, position_embeddings=self._pos_emb(B, S1), attention_mask=None, conv_mask=None,
                        past_key_values=None, ple_input_ids=None)
        y = y[0] if isinstance(y, (tuple, list)) else y
        return m.hyper_connection_mixer(y)

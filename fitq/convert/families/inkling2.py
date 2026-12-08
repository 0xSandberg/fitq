# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Morrowmake
"""Inkling-2-Mini (``code_path = 'inkling2_loop'``) and Inkling-2-Small (``code_path = 'inkling2_small'``)
streaming adapters: looped/unlooped attention-residual carry, transformers conversion-mapping loader,
and FP32-accumulated softcapped SwiGLU MoE experts."""
from __future__ import annotations

import re
import threading

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from fitq.convert.families._common import (
    dispatch_grouped_experts,
    fill_module,
)
from fitq.convert.families.decoder import DecoderArch
from fitq.convert.families.registry import register_family

_CONV_PROBE_LOCK = threading.Lock()


def experts_forward_f32(self, hidden_states, top_k_index, top_k_weights):
    """Routed experts forward with FP32 accumulation across tokens (both on-GPU and CPU-offloaded)."""
    return dispatch_grouped_experts(self, hidden_states, top_k_index, top_k_weights, accum_dtype=torch.float32)


class _DtypeOf:
    """Stands in for the model in transformers' conversion ops (queries target parameter dtype only)."""

    def __init__(self, dtype):
        self.dtype = dtype

    def get_parameter(self, name):
        return torch.empty(0, dtype=self.dtype)


@register_family("inkling2_loop")
class Inkling2LoopArch(DecoderArch):
    """Inkling-2-Mini text model (looped attention-residual schedule), one layer application at a time."""

    CODE_PATH = "inkling2_loop"

    def _resolve_classes(self) -> None:
        c = self.st.arch["classes"]
        self.Norm, self.Rot = getattr(self.M, c["norm"]), None
        self.layer_classes = {k: getattr(self.M, v) for k, v in c["layers"].items()}

    def _configure_text_config(self) -> None:
        self.tc._attn_implementation = "eager"
        self.tc.use_cache = False

    def _resolve_head_name(self) -> str:
        if self.tied:
            raise ValueError(f"{self.CODE_PATH}: the converter expects separate embedding and head tensors")
        return self.st.head_name

    def _init_carry(self) -> None:
        tc, L, D = self.tc, self.n_layers, self.D
        self.loop = (tc.loop_layer_index_start, tc.loop_layer_index_end)
        self.passes = P = tc.loop_num_passes
        self.block = tc.n_layers_per_attn_res_block
        ls, le = self.loop
        if not (0 < ls <= le <= L) or P < 1:
            raise ValueError(f"inkling2_loop: loop layers {ls}..{le - 1} of {L}, {P} passes: not a supported loop")
        self._schedule = (
            [(l, 0) for l in range(ls)]
            + [(l, p) for p in range(P) for l in range(ls, le)]
            + [(l, 0) for l in range(le, L)]
        )
        self.counts = []
        nb = npre = nprev = 0
        for l, p in self._schedule:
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
            self.slots.update(
                pre_h=(o, 1), pre_blocks=(o + 1, npre),
                prev_blocks=(o + 1 + npre, nprev), prev_h=(o + 1 + npre + nprev, 1),
            )
        self.W = D * sum(n for _, n in self.slots.values())
        self._init_conversion_mapping()

    def _init_conversion_mapping(self) -> None:
        from transformers.conversion_mapping import get_checkpoint_conversion_mapping
        from transformers.core_model_loading import WeightConverter, WeightRenaming, rename_source_key

        st = self.st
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
                l, _, local = t[len(lp) :].partition(".")
                self.layer_src.setdefault(int(l), {}).setdefault(local, []).append(k)
            else:
                self.model_src.setdefault(t, []).append(k)
        for l in range(self.n_layers):
            if l not in self.layer_src:
                raise KeyError(f"{self.path}: no checkpoint tensors for decoder layer {l}")

    def _final_input_cls(self):
        return self.M.Inkling2LoopBlockAttentionResidual

    def _message_input_cls(self):
        return self.M.Inkling2LoopMessageAttentionResidual if getattr(self, "passes", 1) > 1 else None

    def _load_ends(self) -> None:
        tc, D = self.tc, self.D
        mn = self.st.arch["model_names"]
        self.embed_w = self._model_tensor(mn["embedding"]).to(self.dev, self.dtype)
        msg_cls = self._message_input_cls()
        with torch.device("meta"):
            en = self.Norm(D, eps=tc.rms_norm_eps)
            norm = self.Norm(D, eps=tc.rms_norm_eps)
            fin = self._final_input_cls()(tc)
            msg = msg_cls(tc) if msg_cls is not None else None
        self.embed_norm = self._fill(en, {"weight": self._model_tensor(mn["embed_norm"])}, "embedding norm")
        self.norm = self._fill(norm, {"weight": self._model_tensor(mn["final_norm"])}, "final norm")
        self.final_input = self._fill(fin, {"query": self._model_tensor(mn["final_input"])}, "final input",
                                      keep_name="final_input")
        self.message_input = (
            self._fill(msg, {"query": self._model_tensor(mn["message_input"])}, "message input",
                       keep_name="message_input")
            if msg is not None else None
        )
        self.unpadded = int(getattr(tc, "unpadded_vocab_size", None) or tc.vocab_size)

    @property
    def schedule(self) -> list[tuple[int, int]]:
        return self._schedule

    def identity(self) -> dict:
        d = super().identity()
        d.update(carry_width=self.W, schedule=[list(a) for a in self.schedule])
        return d

    # -- checkpoint conversion mapping ----------------------------------------------------------------------------------
    def _convert(self, cv, srcs: dict) -> torch.Tensor:
        d = {}
        for k, t in srcs.items():
            pat = next(p for p in cv.source_patterns if self.conv_of[k] is cv and re.search(p, k) is not None)
            d[pat] = t
        for op in cv.operations:
            d = op.convert(d, source_patterns=cv.source_patterns, target_patterns=cv.target_patterns,
                           model=_DtypeOf(self.dtype), config=self.tc, full_layer_name=cv.target_patterns[0])
        if len(d) != 1:
            raise RuntimeError(f"converter {cv.source_patterns}: {len(d)} outputs, one expected")
        return next(iter(d.values()))

    def _probe_converter_row_perm(self, cv, src_name: str, shape: tuple[int, ...]) -> tuple[bool, np.ndarray | None]:
        if len(shape) not in (2, 3):
            return False, None
        n_rows = int(shape[-2])
        if n_rows <= 0 or n_rows > (1 << 23):
            return False, None
        key = (id(cv), len(shape), n_rows)
        with _CONV_PROBE_LOCK:
            cache = getattr(self, "_conv_row_perm_cache", None)
            if cache is None:
                cache = self._conv_row_perm_cache = {}
            if key in cache:
                return cache[key]
        probe_shape = (1, n_rows, 1) if len(shape) == 3 else (n_rows, 1)
        ok, perm = False, None
        try:
            p1 = torch.arange(n_rows, dtype=torch.float32).view(*probe_shape)
            o1, o2 = self._convert(cv, {src_name: p1}), self._convert(cv, {src_name: p1 + 1024.0})
            if tuple(o1.shape) == probe_shape and tuple(o2.shape) == probe_shape:
                f1, f2 = o1.reshape(-1).float(), o2.reshape(-1).float()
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
        items = list(self.layer_src[l].items())
        if pool is None or len(items) <= 1:
            return {local: self._tensor_of(names, allow_packed=True) for local, names in items}
        futs = {local: pool.submit(self._tensor_of, names, True) for local, names in items}
        return {local: f.result() for local, f in futs.items()}

    def is_loop(self, l: int) -> bool:
        return self.loop[0] <= l < self.loop[1]

    def new_layer(self, l: int) -> nn.Module:
        kind = "sliding" if self.tc.layer_types[l] == self.st.arch["sliding_type"] else "full"
        return self.layer_classes[f"{kind}_{'loop' if self.is_loop(l) else 'plain'}"](self.tc, l)

    def _fill(self, mod: nn.Module, raw: dict, where: str, keep_name: str = "", layer_idx: int = -1) -> nn.Module:
        extra_fp32 = frozenset(
            n for n in raw if keep_name and any(k in f"{keep_name}.{n}" for k in getattr(self, "keep_fp32", ()))
        )
        mod, offload_names, chunk_size = fill_module(self, mod, raw, where, extra_fp32=extra_fp32)
        self._bind_experts(mod, layer_idx, offload_names, chunk_size)
        ex = self.experts(mod)
        if ex is not None:
            ex.forward = experts_forward_f32.__get__(ex)
        return mod

    def expert_blocks(self, l: int) -> dict:
        from fitq.format.blockfp import gate_up_order

        if l < 0 or not hasattr(self, "layer_src") or l not in self.layer_src:
            return {}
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
        return self._fill(layer, raw, f"layer {l}", layer_idx=l)

    def layer_kwargs(self, B: int, S: int) -> dict:
        key = (B, S)
        if key not in self._kw:
            x = torch.zeros(B, S, self.D, dtype=self.dtype, device=self.dev)
            pos = torch.arange(S, device=self.dev).unsqueeze(0)
            mk = dict(config=self.tc, inputs_embeds=x, attention_mask=None, cache=None, position_ids=pos)
            conv = getattr(self.M, self.st.arch["conv_mask"])(**mk)
            self._kw = {
                key: {
                    t: dict(
                        attention_mask=getattr(self.M, fn)(**mk), conv_mask=conv, cache=None, position_ids=pos,
                        relative_distance=self.M.get_relative_distance(x, None, is_sliding=(t == self.st.arch["sliding_type"])),
                    )
                    for t, fn in self.st.arch["layer_types"].items()
                }
            }
        return self._kw[key]

    # -- carried state & history ----------------------------------------------------------------------------------------
    def app_of(self, l: int, app: int | None) -> int:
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
        return x[..., o * self.D : (o + n) * self.D].unflatten(-1, (n, self.D))

    def _pack(self, B: int, S: int, **parts) -> torch.Tensor:
        x = torch.zeros(B, S, self.W, dtype=self.dtype, device=self.dev)
        for slot, v in parts.items():
            o, m = self.slots[slot]
            n = v.shape[-2]
            if n > m:
                raise ValueError(f"slot {slot}: {n} entries > {m}")
            x[..., o * self.D : (o + n) * self.D] = v.flatten(-2).to(self.dtype)
        return x

    def history_refs(self, a: int) -> dict:
        ls = self.loop[0]
        h, blocks, pre_h, pre_b, prev_b, prev_h = 0, [], [], [], [], []
        for i, (l, p) in enumerate(self.schedule[:a]):
            npre = self.counts[i][1]
            if l == ls and p == 0:
                pre_h, pre_b = [h], list(blocks)
            elif l == ls:
                prev_b, prev_h = blocks[npre + 1 :], [h]
                h, blocks = pre_h[0], list(pre_b)
            if l % self.block == 0:
                blocks.append(h)
            h = i + 1
        refs = {"h": [h], "blocks": blocks}
        if self.passes > 1:
            refs.update(pre_h=pre_h, pre_blocks=pre_b, prev_blocks=prev_b, prev_h=prev_h)
        return refs

    def history_pack(self, a: int, hist: dict) -> torch.Tensor:
        refs = self.history_refs(a)
        B, S = next(iter(hist.values())).shape[:2]
        return self._pack(B, S, **{
            s: torch.stack([hist[j].to(self.dev) for j in js], dim=-2)
            for s, js in refs.items() if js
        })

    def history_out(self, x: torch.Tensor) -> torch.Tensor:
        return self._get(x, "h", 1)[..., 0, :]

    def run_layer(self, layer, l: int, x: torch.Tensor, ids: torch.Tensor | None = None,
                  app: int | None = None) -> torch.Tensor:
        a = self.app_of(l, app)
        p = self.schedule[a][1]
        nb, npre, nprev = self.counts[a]
        B, S, _ = x.shape
        x = x.to(self.dev)
        ls = self.loop[0]
        restart = l == ls and p > 0
        h, blocks = self._get(x, "h", 1)[..., 0, :], self._get(x, "blocks", npre + 1 + nprev if restart else nb)
        parts = {}
        if self.passes > 1:
            parts = dict(
                pre_h=self._get(x, "pre_h"), pre_blocks=self._get(x, "pre_blocks", npre),
                prev_blocks=self._get(x, "prev_blocks", nprev), prev_h=self._get(x, "prev_h"),
            )
            if l == ls and p == 0:
                parts.update(pre_h=h.unsqueeze(-2), pre_blocks=blocks)
            elif l == ls:
                parts.update(prev_blocks=blocks[..., npre + 1 :, :], prev_h=h.unsqueeze(-2))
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

    def embed(self, ids: torch.Tensor) -> torch.Tensor:
        e = self.embed_norm(F.embedding(ids.to(self.dev), self.embed_w))
        return self._pack(e.shape[0], e.shape[1], h=e.unsqueeze(-2))

    def final(self, x: torch.Tensor) -> torch.Tensor:
        x = x.to(self.dev)
        h, blocks = self._get(x, "h", 1)[..., 0, :], self._get(x, "blocks", self.final_blocks)
        return self.norm(self.final_input(blocks, h)[0]).to(self.dtype)

    def logits(self, h: torch.Tensor, W: torch.Tensor) -> torch.Tensor:
        cap = self.tc.final_logit_softcapping
        y = F.linear(h, W[: self.unpadded]).float()
        return torch.tanh(y / cap) * cap if cap else y

    @property
    def has_mtp(self) -> bool:
        return False


@register_family("inkling2_small")
class Inkling2SmallArch(Inkling2LoopArch):
    """Inkling-2-Small (unlooped 48-layer attention-residual text model), one decoder layer at a time."""

    CODE_PATH = "inkling2_small"

    def _init_carry(self) -> None:
        self.block = self.tc.n_layers_per_attn_res_block
        self.final_blocks = (self.n_layers + self.block - 1) // self.block
        self.slots = {"h": (0, 1), "blocks": (1, self.final_blocks)}
        self.W = self.D * (1 + self.final_blocks)
        self._init_conversion_mapping()

    def _final_input_cls(self):
        return self.M.Inkling2BlockAttentionResidual

    def _message_input_cls(self):
        return None

    @property
    def schedule(self) -> list[tuple[int, int]]:
        return [(l, 0) for l in range(self.n_layers)]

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
        return {"h": [a], "blocks": [i for i in range(a) if i % self.block == 0]}

    def run_layer(self, layer, l: int, x: torch.Tensor, ids: torch.Tensor | None = None,
                  app: int | None = None) -> torch.Tensor:
        self.app_of(l, app)
        nb = (l + self.block - 1) // self.block
        B, S, _ = x.shape
        x = x.to(self.dev)
        h, blocks = self._get(x, "h", 1)[..., 0, :], self._get(x, "blocks", nb)
        y = layer(h, blocks, **self.layer_kwargs_for(l, B, S))
        if l % self.block == 0:
            blocks = torch.cat([blocks, h.unsqueeze(-2)], dim=-2)
        return self._pack(B, S, h=y.unsqueeze(-2), blocks=blocks)

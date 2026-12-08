# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Morrowmake
"""Canonical FORMAT.md §9.2 A8 dynamic activation quantization and module bindings.

Kept strictly independent of ``fitq.eval`` and ``fitq.text.ingest`` so both evaluation
and sensitivity probing share identical A8 quantization behavior.
"""
from __future__ import annotations

import types

import torch
import torch.nn as nn
import torch.nn.functional as F

from fitq.format.hadamard import RHT


def quantize_activation_a8(x: torch.Tensor, U: RHT) -> tuple[torch.Tensor, torch.Tensor]:
    """FORMAT.md §9.2 per-token symmetric INT8 activation quantization in the input-rotated basis.

    Returns ``(a_fp32, scale_fp32)`` where ``a_fp32`` holds exact integer values in ``[-127, 127]``
    and ``scale_fp32 = amax / 127`` has shape ``[..., 1]``.
    """
    if U.signs.device != x.device:
        U.to(x.device)
    x_rot = U.fwd(x.float())
    amax = x_rot.abs().amax(dim=-1, keepdim=True).clamp_min(1e-8)
    s_inv = 127.0 / amax
    a = torch.round(x_rot * s_inv).clamp(-127.0, 127.0)
    return a, amax / 127.0


def a8_matmul_hilo(
    a: torch.Tensor,
    w_hi: torch.Tensor,
    w_lo: torch.Tensor | None,
    scale: torch.Tensor,
) -> torch.Tensor:
    """FORMAT.md §9.2 exact A8 matmul: ``(fl32(a @ hi^T) + fl32(a @ lo^T)) * scale`` (fp32 output before rescale)."""
    from fitq.convert.runtime.compat import mm_f32

    if w_lo is not None:
        if a.is_cuda and w_hi.dtype == torch.bfloat16:
            a2 = a.reshape(-1, a.shape[-1]).to(torch.bfloat16)
            y2 = mm_f32(a2, w_hi.T) + mm_f32(a2, w_lo.T)
            return y2.reshape(*a.shape[:-1], w_hi.shape[0]) * scale
        return (F.linear(a, w_hi.float()) + F.linear(a, w_lo.float())) * scale
    if a.is_cuda and w_hi.dtype == torch.bfloat16:
        a2 = a.reshape(-1, a.shape[-1]).to(torch.bfloat16)
        y2 = mm_f32(a2, w_hi.T)
        return y2.reshape(*a.shape[:-1], w_hi.shape[0]) * scale
    return F.linear(a.to(w_hi.dtype), w_hi).float() * scale


def bind_a8_linear(mod: nn.Module, U: RHT, w_lo: torch.Tensor | None = None) -> None:
    """Bind FORMAT.md §9.2 A8 forward onto an ``nn.Linear`` (weight already in input-rotated basis ``W_c``)."""
    if w_lo is not None:
        mod.register_buffer("_fitq_w_lo", w_lo, persistent=False)

    def _fwd(self, x: torch.Tensor) -> torch.Tensor:
        a, scale = quantize_activation_a8(x, U)
        y = a8_matmul_hilo(a, self.weight, getattr(self, "_fitq_w_lo", None), scale)
        if self.bias is not None:
            y = y + self.bias.float()
        return y.to(x.dtype)

    mod.forward = types.MethodType(_fwd, mod)


def attach_a8_input_hook(mod: nn.Module, U: RHT):
    """Attach equivalent A8 input quantization pre-hook for custom ``nn.Linear`` subclasses (original-basis weight)."""
    def _pre(_m, args):
        x = args[0]
        a, scale = quantize_activation_a8(x, U)
        x_q = U.inv(a * scale).to(x.dtype)
        return (x_q, *args[1:])

    return mod.register_forward_pre_hook(_pre)


def bind_a8_experts(
    ex_mod: nn.Module,
    u_gu_list: list[RHT | None],
    u_dn_list: list[RHT | None],
    shared_u_gu: RHT | None,
    *,
    gu_lo: torch.Tensor | None = None,
    dn_lo: torch.Tensor | None = None,
) -> None:
    """Bind FORMAT.md §9.2 A8 forward onto a fused MoE experts module (supports gated SiLU, ReLU², post_expert_norm)."""
    if gu_lo is not None:
        ex_mod.register_buffer("_fitq_gu_lo", gu_lo, persistent=False)
    if dn_lo is not None:
        ex_mod.register_buffer("_fitq_dn_lo", dn_lo, persistent=False)

    def _fwd(self, hidden_states: torch.Tensor, top_k_index: torch.Tensor, top_k_weights: torch.Tensor) -> torch.Tensor:
        dev = hidden_states.device
        T, K = top_k_index.shape
        flat = top_k_index.reshape(-1)
        order = torch.argsort(flat, stable=True)
        counts = torch.bincount(flat, minlength=self.num_experts).tolist()
        tok = order // K
        wts = top_k_weights.reshape(-1)[order].float()
        out = torch.zeros(hidden_states.shape, dtype=torch.float32, device=dev)
        if shared_u_gu is not None and shared_u_gu.signs.device != dev:
            shared_u_gu.to(dev)
        shared_a, shared_s = (
            quantize_activation_a8(hidden_states, shared_u_gu) if shared_u_gu is not None else (None, None)
        )
        has_gate = hasattr(self, "_apply_gate")
        has_post_norm = hasattr(self, "post_expert_norm")
        gu_lo_buf = getattr(self, "_fitq_gu_lo", None)
        dn_lo_buf = getattr(self, "_fitq_dn_lo", None)
        a0 = 0
        for e, c in enumerate(counts[: self.num_experts]):
            if not c:
                continue
            t = tok[a0 : a0 + c]
            w_gu = self.gate_up_proj[e]
            if w_gu.device != dev:
                w_gu = w_gu.to(dev)
            u_gu = u_gu_list[e]
            if u_gu is not None:
                if shared_a is not None:
                    a_gu, s_gu = shared_a[t], shared_s[t]
                else:
                    if u_gu.signs.device != dev:
                        u_gu.to(dev)
                    a_gu, s_gu = quantize_activation_a8(hidden_states[t], u_gu)
                w_gu_lo = gu_lo_buf[e] if gu_lo_buf is not None else None
                if w_gu_lo is not None and w_gu_lo.device != dev:
                    w_gu_lo = w_gu_lo.to(dev)
                gu = a8_matmul_hilo(a_gu, w_gu, w_gu_lo, s_gu).to(hidden_states.dtype)
            else:
                gu = F.linear(hidden_states[t], w_gu)
            if has_gate:
                h = self._apply_gate(gu)
            else:
                g, u = gu.chunk(2, -1)
                h = self.act_fn(g) * u
            w_dn = self.down_proj[e]
            if w_dn.device != dev:
                w_dn = w_dn.to(dev)
            u_dn = u_dn_list[e]
            if u_dn is not None:
                if u_dn.signs.device != dev:
                    u_dn.to(dev)
                a_dn, s_dn = quantize_activation_a8(h, u_dn)
                w_dn_lo = dn_lo_buf[e] if dn_lo_buf is not None else None
                if w_dn_lo is not None and w_dn_lo.device != dev:
                    w_dn_lo = w_dn_lo.to(dev)
                y = a8_matmul_hilo(a_dn, w_dn, w_dn_lo, s_dn).to(hidden_states.dtype)
            else:
                y = F.linear(h, w_dn)
            if has_post_norm:
                y = self.post_expert_norm(y, e)
            out.index_add_(0, t, y.float() * wts[a0 : a0 + c, None])
            a0 += c
        return out.to(hidden_states.dtype)

    ex_mod.forward = types.MethodType(_fwd, ex_mod)

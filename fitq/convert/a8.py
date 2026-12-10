# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Morrowmake
"""Canonical FORMAT.md §9.2 A8 dynamic activation quantization and module bindings.

Kept strictly independent of ``fitq.eval`` and ``fitq.text.ingest`` so both evaluation
and sensitivity probing share identical A8 quantization behavior.
"""
from __future__ import annotations

import contextlib
import threading
import types
from typing import Any
import weakref

import torch
import torch.nn as nn
import torch.nn.functional as F

from fitq.convert.roles import PACKED_ROLES
from fitq.format.hadamard import RHT, name_seed

_A8_MEMO = threading.local()


def clear_a8_memo() -> None:
    """Clear the thread-local 1-entry dense A8 activation quantization memo."""
    _A8_MEMO.entry = None


def quantize_activation_a8(x: torch.Tensor, U: RHT) -> tuple[torch.Tensor, torch.Tensor]:
    """FORMAT.md §9.2 per-token symmetric INT8 activation quantization in the input-rotated basis.

    Returns ``(a_fp32, scale_fp32)`` where ``a_fp32`` holds exact integer values in ``[-127, 127]``
    and ``scale_fp32 = amax / 127`` has shape ``[..., 1]``.
    Memoizes the most recent ``(x, U)`` quantization per thread (keyed by identity, tensor version,
    and ``U`` identity/signs version via weakrefs) so sibling projections (``q/k/v``, ``gate/up``,
    ``in_proj_qkv/z``) share bit-identical ``(a, scale)`` without retaining input tensors.
    """
    if U.signs.device != x.device:
        U.to(x.device)
    can_memo = not x.requires_grad
    if can_memo:
        ent = getattr(_A8_MEMO, "entry", None)
        if ent is not None:
            x_id, x_ver, u_id, s_ver, dev_s, x_ref, u_ref, a_cached, s_cached = ent
            if (
                x_id == id(x)
                and x_ver == x._version
                and u_id == id(U)
                and s_ver == U.signs._version
                and dev_s == x.device
                and x_ref() is x
                and u_ref() is U
            ):
                return a_cached, s_cached
    x_rot = U.fwd(x.float())
    amax = x_rot.abs().amax(dim=-1, keepdim=True).clamp_min(1e-8)
    s_inv = 127.0 / amax
    a = torch.round(x_rot * s_inv).clamp(-127.0, 127.0)
    scale = amax / 127.0
    if can_memo:
        try:
            _A8_MEMO.entry = (
                id(x), x._version, id(U), U.signs._version, x.device,
                weakref.ref(x), weakref.ref(U), a, scale,
            )
        except TypeError:
            _A8_MEMO.entry = None
    return a, scale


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


def quantize_activation_a8_orig_basis(x: torch.Tensor, U: RHT) -> torch.Tensor:
    """Apply FORMAT.md §9.2 A8 quantization in rotated basis ``U`` and unrotate back to ``x``'s basis & dtype."""
    a, scale = quantize_activation_a8(x, U)
    return U.inv(a * scale).to(x.dtype)


def head_a8_rht(dim: int, seed: int, device: torch.device | str) -> RHT | None:
    """Deterministic FORMAT.md §9.2 input RHT for ``lm_head`` (matches ``HEAD.in.lm_head`` in ``ends.py``)."""
    d = int(dim)
    if d < 16 or (d % 16) != 0:
        return None
    return RHT(d, name_seed("HEAD.in.lm_head", int(seed)), device=device)


class A8HookHandle:
    """Removable handle restoring all A8 linear pre-hooks and fused MoE expert wrappers on a decoder layer."""

    def __init__(
        self,
        handles: list[Any],
        ex_mod: nn.Module | None = None,
        had_orig_ex_fwd: bool = False,
        orig_ex_fwd: Any = None,
        n_linears: int = 0,
        has_experts: bool = False,
    ):
        self._handles = list(handles)
        self._ex_mod = ex_mod
        self._had_orig_ex_fwd = had_orig_ex_fwd
        self._orig_ex_fwd = orig_ex_fwd
        self.n_linears = int(n_linears)
        self.has_experts = bool(has_experts)
        self._removed = False

    def remove(self) -> None:
        if self._removed:
            return
        self._removed = True
        for h in self._handles:
            h.remove()
        self._handles.clear()
        if self._ex_mod is not None:
            if self._had_orig_ex_fwd:
                self._ex_mod.forward = self._orig_ex_fwd
            elif "forward" in self._ex_mod.__dict__:
                del self._ex_mod.__dict__["forward"]
            for attr in ("_fitq_a8_u_gu", "_fitq_a8_u_dn"):
                if hasattr(self._ex_mod, attr):
                    delattr(self._ex_mod, attr)
            self._ex_mod = None
            self._orig_ex_fwd = None

    def __enter__(self) -> "A8HookHandle":
        return self

    def __exit__(self, _exc_type, _exc, _tb) -> None:
        self.remove()


def _bind_a8_experts_orig_basis(
    ex_mod: nn.Module,
    shared_u_gu: RHT | None,
    u_dn_list: list[RHT | None],
) -> tuple[bool, Any]:
    """Wrap fused 3D MoE experts ``forward`` with FORMAT.md §9.2 A8 input quantization (original-basis weights)."""
    had_orig = "forward" in ex_mod.__dict__
    orig_fwd = ex_mod.__dict__.get("forward")
    ex_mod._fitq_a8_u_gu = shared_u_gu
    ex_mod._fitq_a8_u_dn = u_dn_list

    def _fwd(self, hidden_states: torch.Tensor, top_k_index: torch.Tensor, top_k_weights: torch.Tensor) -> torch.Tensor:
        orig_shape = hidden_states.shape
        dev = hidden_states.device
        x_flat = hidden_states.reshape(-1, orig_shape[-1])
        idx_flat = top_k_index.reshape(-1, top_k_index.shape[-1])
        wts_flat = top_k_weights.reshape(-1, top_k_weights.shape[-1])
        K = int(idx_flat.shape[-1])
        n_exp = int(getattr(self, "num_experts", self.gate_up_proj.shape[0]))
        inter_dim = int(self.down_proj.shape[-1])
        flat = idx_flat.reshape(-1).long()
        order = torch.argsort(flat, stable=True)
        counts = torch.bincount(flat, minlength=n_exp).tolist()
        tok = order // K
        wts = wts_flat.reshape(-1)[order].float()
        out = torch.zeros(x_flat.shape, dtype=torch.float32, device=dev)
        x_q = quantize_activation_a8_orig_basis(x_flat, shared_u_gu) if shared_u_gu is not None else x_flat
        has_gate = hasattr(self, "_apply_gate")
        has_post_norm = hasattr(self, "post_expert_norm")
        a0 = 0
        for e, c in enumerate(counts[:n_exp]):
            if not c:
                continue
            t = tok[a0 : a0 + c]
            w_gu = self.gate_up_proj[e]
            if w_gu.device != dev:
                w_gu = w_gu.to(dev)
            gu = F.linear(x_q[t], w_gu)
            if has_gate:
                h = self._apply_gate(gu)
            elif int(gu.shape[-1]) == 2 * inter_dim:
                g, u = gu.chunk(2, -1)
                h = getattr(self, "act_fn", F.silu)(g) * u
            else:
                h = getattr(self, "act_fn", F.silu)(gu)
            u_dn = u_dn_list[e] if e < len(u_dn_list) else None
            h_q = quantize_activation_a8_orig_basis(h, u_dn) if u_dn is not None else h
            w_dn = self.down_proj[e]
            if w_dn.device != dev:
                w_dn = w_dn.to(dev)
            y = F.linear(h_q, w_dn)
            if has_post_norm:
                y = self.post_expert_norm(y, e)
            out.index_add_(0, t, y.float() * wts[a0 : a0 + c, None])
            a0 += c
        return out.reshape(orig_shape).to(hidden_states.dtype)

    ex_mod.forward = types.MethodType(_fwd, ex_mod)
    return had_orig, orig_fwd


def attach_layer_a8_hooks(
    layer_mod: nn.Module,
    arch: Any,
    layer_idx: int,
    seed: int,
    *,
    device: torch.device | str | None = None,
) -> A8HookHandle:
    """Attach deterministic FORMAT.md §9.2 rotated A8 input hooks to every mappable linear & MoE expert on ``layer_mod``.

    Shares one deterministic ``U_gu`` across all ``E`` routed experts (and pinned shared-expert inputs) per layer,
    matching TensorFold and ``fitq eval`` with zero drift while keeping weights in their original basis.
    """
    st = getattr(arch, "st", None)
    router_mod = arch.router(layer_mod) if hasattr(arch, "router") else None
    ex_mod = arch.experts(layer_mod) if hasattr(arch, "experts") else None
    if device is not None:
        exec_dev = torch.device(device)
    elif getattr(arch, "dev", None) is not None:
        exec_dev = torch.device(arch.dev)
    else:
        exec_dev = next((p.device for p in layer_mod.parameters() if p.device.type == "cuda"), None)
        if exec_dev is None:
            exec_dev = next((p.device for p in layer_mod.parameters()), torch.device("cpu"))

    handles: list[Any] = []
    shared_u_gu: RHT | None = None
    bound_ex: nn.Module | None = None
    had_orig_ex_fwd = False
    orig_ex_fwd: Any = None
    ex_submods: set[int] = set()
    xm = getattr(st, "experts_module", None) or "mlp.experts"

    if (
        ex_mod is not None
        and isinstance(getattr(ex_mod, "gate_up_proj", None), torch.Tensor)
        and ex_mod.gate_up_proj.ndim == 3
        and isinstance(getattr(ex_mod, "down_proj", None), torch.Tensor)
        and ex_mod.down_proj.ndim == 3
    ):
        ex_submods = {id(m) for m in ex_mod.modules()}
        E = int(ex_mod.gate_up_proj.shape[0])
        D = int(ex_mod.gate_up_proj.shape[-1])
        I = int(ex_mod.down_proj.shape[-1])
        if D >= 16 and (D % 16) == 0:
            shared_u_gu = RHT(D, name_seed(f"L{layer_idx}.in.{xm}.gate_up", int(seed)), device=exec_dev)
        u_dn_list = [
            RHT(I, name_seed(f"L{layer_idx}.in.{xm}.{e}.down", int(seed)), device=exec_dev)
            if (I >= 16 and (I % 16) == 0) else None
            for e in range(E)
        ]
        if shared_u_gu is not None or any(u is not None for u in u_dn_list):
            had_orig_ex_fwd, orig_ex_fwd = _bind_a8_experts_orig_basis(ex_mod, shared_u_gu, u_dn_list)
            bound_ex = ex_mod

    shared_inputs = set(getattr(st, "shared_expert_inputs", ()) or ()) if st is not None else set()
    n_linears = 0
    for name, mod in layer_mod.named_modules():
        if not isinstance(mod, nn.Linear) or mod is router_mod or id(mod) in ex_submods:
            continue
        if st is not None:
            try:
                role = st.linear_role(name, layer_idx)
            except KeyError:
                if name == "gate" or name.endswith(".gate") or "shared_expert_gate" in name:
                    continue
            else:
                if role not in PACKED_ROLES:
                    continue
        elif name == "gate" or name.endswith(".gate") or "shared_expert_gate" in name:
            continue
        K = int(mod.weight.shape[1])
        if K < 16 or (K % 16) != 0:
            continue
        if shared_u_gu is not None and name in shared_inputs and shared_u_gu.n == K:
            u_in = shared_u_gu
        else:
            u_in = RHT(K, name_seed(f"L{layer_idx}.in.{name}", int(seed)), device=exec_dev)
        handles.append(attach_a8_input_hook(mod, u_in))
        n_linears += 1

    return A8HookHandle(
        handles,
        ex_mod=bound_ex,
        had_orig_ex_fwd=had_orig_ex_fwd,
        orig_ex_fwd=orig_ex_fwd,
        n_linears=n_linears,
        has_experts=(bound_ex is not None),
    )


@contextlib.contextmanager
def a8_layer_context(
    layer_mod: nn.Module,
    arch: Any,
    layer_idx: int,
    seed: int,
    *,
    device: torch.device | str | None = None,
    enabled: bool = True,
):
    """Context manager attaching FORMAT.md §9.2 A8 input hooks on ``layer_mod`` and restoring cleanly on exit."""
    if not enabled:
        yield None
        return
    handle = attach_layer_a8_hooks(layer_mod, arch, layer_idx, seed, device=device)
    try:
        yield handle
    finally:
        handle.remove()

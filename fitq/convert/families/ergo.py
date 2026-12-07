# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Morrowmake
"""Amazon Ergo (model_type ``ergo``) model-family plugin for FITQ.

Implements the exact Ergo layer forward contract (validated against Hugging Face
``transformers`` ``modeling_ergo.py`` and NVIDIA NeMo AutoModel ``ergo``):
  - Hybrid attention: 3:1 sliding-window attention (interleaved RoPE in float64,
    window ``local_attention_window``) and global full attention every
    ``global_attention_every_n_layers`` layers (NoPE, optional ``global_attention_scale``).
  - Fused QKV projection (``attention.wqkv``) with per-head FP32 QK RMSNorm.
  - Gated residual streams (``ErgoResidualGate``) computed in FP32 with
    ``branch_gate = sigmoid(w)`` and ``residual_gate = sqrt(1 + branch_gate) * exp(-0.5 * softplus(w))``.
  - Leading ``num_dense_blocks`` dense ReLU^2 MLP layers (``feed_forward.{up,down}``).
  - MoE layers: 256 routed ReLU^2 experts (no gate half) with per-expert output RMSNorm
    (``expert_output_norm.scale``) applied before routing-weight summation, plus 1 shared
    ReLU^2 expert with output RMSNorm (``shared_expert_output_norm.scale``).
  - Supports BF16 (published transposed ``[E, D, I]`` / ``[E, I, D]`` experts), MXFP8,
    and MXFP4 (published ``[E, I, D]`` / ``[E, D, I]`` experts) source checkpoints without
    requiring a bleeding-edge ``transformers`` install.
"""
from __future__ import annotations

import json
import types
from pathlib import Path

import torch
import torch.nn as nn
import torch.nn.functional as F

from fitq.convert.ckpt import Checkpoint
from fitq.convert.families import (
    BaseArch,
    offloaded_experts_forward,
    pin_router,
    refuse_empty_buffers,
    register_family,
    register_router,
    topk_lowest,
)
from fitq.convert.settings import for_model


def _relu2(x: torch.Tensor) -> torch.Tensor:
    return F.relu(x).square()


class ErgoRMSNorm(nn.Module):
    def __init__(self, hidden_size: int, eps: float = 1e-12):
        super().__init__()
        self.weight = nn.Parameter(torch.ones(hidden_size, dtype=torch.float32))
        self.eps = float(eps)

    def forward(self, hidden_states: torch.Tensor) -> torch.Tensor:
        out = F.rms_norm(hidden_states.float(), self.weight.shape, self.weight.float(), self.eps)
        return out.to(hidden_states.dtype)


class ErgoResidualGate(nn.Module):
    def __init__(self, hidden_size: int):
        super().__init__()
        self.weight = nn.Parameter(torch.zeros(hidden_size, dtype=torch.float32))

    def forward(self, hidden_states: torch.Tensor, residual: torch.Tensor) -> torch.Tensor:
        w = self.weight.float()
        branch_gate = w.sigmoid()
        residual_gate = torch.sqrt(1.0 + branch_gate) * torch.exp(-0.5 * F.softplus(w))
        return branch_gate * hidden_states.float() + residual_gate * residual.float()


def _rotate_half_interleaved(x: torch.Tensor) -> torch.Tensor:
    x1 = x[..., ::2]
    x2 = x[..., 1::2]
    return torch.stack([-x2, x1], dim=-1).flatten(-2)


def _apply_rotary_interleaved(q: torch.Tensor, k: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor):
    dtype = q.dtype
    qf, kf = q.float(), k.float()
    c = cos.unsqueeze(1).float()
    s = sin.unsqueeze(1).float()
    q_embed = (qf * c) + (_rotate_half_interleaved(qf) * s)
    k_embed = (kf * c) + (_rotate_half_interleaved(kf) * s)
    return q_embed.to(dtype=dtype), k_embed.to(dtype=dtype)


class ErgoRotaryEmbedding(nn.Module):
    def __init__(self, head_dim: int, rope_theta: float = 1_000_000.0):
        super().__init__()
        inv_freq = 1.0 / (float(rope_theta) ** (torch.arange(0, head_dim, 2, dtype=torch.float32) / float(head_dim)))
        self.register_buffer("inv_freq", inv_freq, persistent=False)

    def forward(self, position_ids: torch.Tensor, dtype: torch.dtype):
        freqs = position_ids[..., None].double() * self.inv_freq.to(device=position_ids.device, dtype=torch.double)
        emb = torch.repeat_interleave(freqs, 2, dim=-1)
        return emb.cos().to(dtype=dtype), emb.sin().to(dtype=dtype)


class ErgoAttention(nn.Module):
    def __init__(self, tc, layer_idx: int):
        super().__init__()
        self.layer_idx = layer_idx
        self.num_heads = int(tc.num_attention_heads)
        self.num_kv_heads = int(tc.num_key_value_heads)
        self.head_dim = int(getattr(tc, "head_dim", None) or (tc.hidden_size // self.num_heads))
        self.num_kv_groups = self.num_heads // self.num_kv_heads
        self.scaling = self.head_dim ** -0.5
        every = int(getattr(tc, "global_attention_every_n_layers", 4) or 4)
        self.is_global = ((layer_idx + 1) % every == 0)
        self.sliding_window = None if self.is_global else int(getattr(tc, "local_attention_window", 512) or 512)
        gscale = getattr(tc, "global_attention_scale", None)
        self.qk_scale = (float(gscale) ** 0.5) if (self.is_global and gscale is not None) else None

        qkv_out = (self.num_heads + 2 * self.num_kv_heads) * self.head_dim
        self.wqkv = nn.Linear(int(tc.hidden_size), qkv_out, bias=False)
        self.wo = nn.Linear(self.num_heads * self.head_dim, int(tc.hidden_size), bias=False)
        eps = float(getattr(tc, "rms_norm_eps", 1e-12))
        self.q_norm = ErgoRMSNorm(self.head_dim, eps=eps)
        self.k_norm = ErgoRMSNorm(self.head_dim, eps=eps)

    def forward(self, hidden_states: torch.Tensor, position_embeddings, attention_mask):
        bsz, seqlen, _ = hidden_states.shape
        qkv = self.wqkv(hidden_states).view(bsz, seqlen, self.num_heads + 2 * self.num_kv_heads, self.head_dim)
        q, k, v = qkv.split((self.num_heads, self.num_kv_heads, self.num_kv_heads), dim=-2)
        q = self.q_norm(q).transpose(1, 2)
        k = self.k_norm(k).transpose(1, 2)
        v = v.transpose(1, 2)

        if position_embeddings is not None:
            cos, sin = position_embeddings
            q, k = _apply_rotary_interleaved(q, k, cos, sin)

        if self.qk_scale is not None:
            sc = torch.tensor(self.qk_scale, dtype=q.dtype, device=q.device)
            q = q * sc
            k = k * sc

        if self.num_kv_groups > 1:
            k = k[:, :, None, :, :].expand(bsz, self.num_kv_heads, self.num_kv_groups, seqlen, self.head_dim).reshape(
                bsz, self.num_heads, seqlen, self.head_dim
            )
            v = v[:, :, None, :, :].expand(bsz, self.num_kv_heads, self.num_kv_groups, seqlen, self.head_dim).reshape(
                bsz, self.num_heads, seqlen, self.head_dim
            )

        if attention_mask is None:
            out = F.scaled_dot_product_attention(q, k, v, is_causal=True, scale=self.scaling)
        else:
            out = F.scaled_dot_product_attention(q, k, v, attn_mask=attention_mask, scale=self.scaling)
        out = out.transpose(1, 2).contiguous().view(bsz, seqlen, self.num_heads * self.head_dim)
        return self.wo(out)


class ErgoDenseMLP(nn.Module):
    def __init__(self, tc):
        super().__init__()
        d = int(tc.hidden_size)
        inter = int(getattr(tc, "first_dense_intermediate_size", None) or tc.intermediate_size)
        self.up = nn.Linear(d, inter, bias=False)
        self.down = nn.Linear(inter, d, bias=False)

    def forward(self, hidden_states: torch.Tensor) -> torch.Tensor:
        return self.down(_relu2(self.up(hidden_states)))


class ErgoExpertNorm(nn.Module):
    def __init__(self, num_experts: int, hidden_size: int, eps: float = 1e-12):
        super().__init__()
        self.weight = nn.Parameter(torch.ones(num_experts, hidden_size, dtype=torch.float32))
        self.eps = float(eps)

    def forward(self, hidden_states: torch.Tensor, expert_idx: int) -> torch.Tensor:
        normed = F.rms_norm(hidden_states.float(), (hidden_states.shape[-1],), eps=self.eps)
        return (normed * self.weight[expert_idx].float()).to(hidden_states.dtype)


class ErgoTopkRouter(nn.Module):
    def __init__(self, tc):
        super().__init__()
        self.hidden_size = int(tc.hidden_size)
        self.num_experts = int(tc.num_experts)
        self.top_k = int(tc.num_experts_per_tok)
        self.routed_scaling_factor = float(getattr(tc, "moe_routed_scaling_factor", 8.0 ** 0.5))
        self.weight = nn.Parameter(torch.empty(self.num_experts, self.hidden_size, dtype=torch.float32))
        self.e_score_correction_bias = nn.Parameter(torch.zeros(self.num_experts, dtype=torch.float32))

    def forward(self, hidden_states: torch.Tensor):
        x = hidden_states.reshape(-1, self.hidden_size)
        w = self.weight.to(x.dtype)
        logits = F.linear(x.float(), w.float())
        scores = logits.sigmoid()
        idx = topk_lowest(scores + self.e_score_correction_bias.float(), self.top_k)[1]
        val = scores.gather(1, idx)
        val = val / (val.sum(dim=-1, keepdim=True) + 1e-20) * self.routed_scaling_factor
        return logits, val.to(x.dtype).float(), idx


@register_router("ergo_sigmoid_topk")
def _route_ergo_sigmoid_topk(self, hidden_states: torch.Tensor):
    """Pinned ErgoTopkRouter forward: fp32 logits, sigmoid scores, top-k of (scores + router_bias) with lowest-index tie break."""
    x = hidden_states.reshape(-1, self.hidden_size)
    w = self.weight.to(x.dtype)
    logits = F.linear(x.float(), w.float())
    scores = logits.sigmoid()
    idx = topk_lowest(scores + self.e_score_correction_bias.float(), self.top_k)[1]
    val = scores.gather(1, idx)
    val = val / (val.sum(dim=-1, keepdim=True) + 1e-20) * self.routed_scaling_factor
    return logits, val.to(x.dtype).float(), idx


class ErgoExperts(nn.Module):
    """Ergo routed experts: ungated ReLU^2 MLP + per-expert output RMSNorm before routing-weight reduction."""

    _custom_forward = True

    def __init__(self, tc):
        super().__init__()
        self.num_experts = int(tc.num_experts)
        d = int(tc.hidden_size)
        inter = int(tc.moe_intermediate_size)
        eps = float(getattr(tc, "rms_norm_eps", 1e-12))
        # Store as standard FITQ [E, out, in] orientation: gate_up_proj [E, I, D], down_proj [E, D, I]
        self.gate_up_proj = nn.Parameter(torch.empty(self.num_experts, inter, d))
        self.down_proj = nn.Parameter(torch.empty(self.num_experts, d, inter))
        self.post_expert_norm = ErgoExpertNorm(self.num_experts, d, eps=eps)
        self.act_fn = _relu2

    def _apply_gate(self, h: torch.Tensor) -> torch.Tensor:
        return _relu2(h)

    def forward(self, hidden_states: torch.Tensor, top_k_index: torch.Tensor, top_k_weights: torch.Tensor) -> torch.Tensor:
        if (
            self.gate_up_proj.device != hidden_states.device
            or self.down_proj.device != hidden_states.device
            or getattr(self, "_offload_experts", False)
        ):
            return offloaded_experts_forward(self, hidden_states, top_k_index, top_k_weights, variant="ergo")
        T, K = top_k_index.shape
        flat = top_k_index.reshape(-1)
        order = torch.argsort(flat, stable=True)
        counts = torch.bincount(flat, minlength=self.num_experts).tolist()
        tok = order // K
        wts = top_k_weights.reshape(-1)[order].float()
        out = torch.zeros(hidden_states.shape, dtype=torch.float32, device=hidden_states.device)
        a0 = 0
        for e, c in enumerate(counts[: self.num_experts]):
            if not c:
                continue
            t = tok[a0 : a0 + c]
            h = _relu2(F.linear(hidden_states[t], self.gate_up_proj[e]))
            y = F.linear(h, self.down_proj[e])
            y = self.post_expert_norm(y, e)
            out.index_add_(0, t, y.float() * wts[a0 : a0 + c, None])
            a0 += c
        return out.to(hidden_states.dtype)


class ErgoMoE(nn.Module):
    def __init__(self, tc):
        super().__init__()
        d = int(tc.hidden_size)
        sh_inter = int(getattr(tc, "shared_intermediate_size", d))
        eps = float(getattr(tc, "rms_norm_eps", 1e-12))
        self.experts = ErgoExperts(tc)
        self.gate = ErgoTopkRouter(tc)
        self.shared_up_proj = nn.Linear(d, sh_inter, bias=False)
        self.shared_down_proj = nn.Linear(sh_inter, d, bias=False)
        self.shared_expert_output_norm = ErgoRMSNorm(d, eps=eps)

    def forward(self, hidden_states: torch.Tensor) -> torch.Tensor:
        orig_shape = hidden_states.shape
        _, topk_weights, topk_indices = self.gate(hidden_states)
        flat = hidden_states.reshape(-1, orig_shape[-1])
        routed = self.experts(flat, topk_indices, topk_weights).view(*orig_shape)
        shared = self.shared_expert_output_norm(self.shared_down_proj(_relu2(self.shared_up_proj(hidden_states))))
        return routed + shared


class ErgoDecoderLayer(nn.Module):
    def __init__(self, tc, layer_idx: int):
        super().__init__()
        d = int(tc.hidden_size)
        eps = float(getattr(tc, "rms_norm_eps", 1e-12))
        n_dense = int(getattr(tc, "num_dense_blocks", 1))
        self.attention = ErgoAttention(tc, layer_idx)
        self.feed_forward = ErgoDenseMLP(tc) if layer_idx < n_dense else ErgoMoE(tc)
        self.attention_norm = ErgoRMSNorm(d, eps=eps)
        self.post_attention_norm = ErgoRMSNorm(d, eps=eps)
        self.ffn_norm = ErgoRMSNorm(d, eps=eps)
        self.post_ffn_norm = ErgoRMSNorm(d, eps=eps)
        self.post_attention_residual = ErgoResidualGate(d)
        self.post_ffn_residual = ErgoResidualGate(d)

    def forward(self, hidden_states: torch.Tensor, position_embeddings=None, attention_mask=None) -> torch.Tensor:
        branch_dtype = self.attention.wo.weight.dtype
        residual = hidden_states.float()
        h = self.attention_norm(residual).to(branch_dtype)
        h = self.attention(h, position_embeddings=position_embeddings, attention_mask=attention_mask)
        h = self.post_attention_norm(h.float())
        residual = self.post_attention_residual(h, residual)

        h = self.ffn_norm(residual).to(branch_dtype)
        h = self.feed_forward(h)
        h = self.post_ffn_norm(h.float())
        out = self.post_ffn_residual(h, residual)
        return out.to(hidden_states.dtype)


@register_family("ergo")
class ErgoArch(BaseArch):
    """Amazon Ergo adapter (BF16, MXFP8, and MXFP4 checkpoints), one decoder layer at a time."""

    CODE_PATH = "ergo"

    _FP32_PARAMS = frozenset({
        "attention_norm.weight",
        "post_attention_norm.weight",
        "ffn_norm.weight",
        "post_ffn_norm.weight",
        "attention.q_norm.weight",
        "attention.k_norm.weight",
        "post_attention_residual.weight",
        "post_ffn_residual.weight",
        "feed_forward.gate.weight",
        "feed_forward.gate.e_score_correction_bias",
        "feed_forward.experts.post_expert_norm.weight",
        "feed_forward.shared_expert_output_norm.weight",
    })

    def __init__(self, path, device="cuda", dtype=torch.bfloat16, settings=None):
        self.path = Path(path)
        self.dev, self.dtype = device, dtype
        self.st = st = settings or for_model(path)
        self.ck = Checkpoint(path)
        cfg_raw = json.loads((self.path / "config.json").read_text(encoding="utf-8"))
        self.model_type = cfg_raw.get("model_type")
        if self.model_type not in st.model_types or st.arch["code_path"] != self.CODE_PATH:
            raise ValueError(f"{path}: model_type {self.model_type!r} is not an Ergo model")
        self.tc = types.SimpleNamespace(**cfg_raw)
        self.M = None
        self.Layer = ErgoDecoderLayer
        self.Norm = ErgoRMSNorm
        self.Rot = ErgoRotaryEmbedding
        self.n_layers = int(self.tc.num_hidden_layers)
        self.D = int(self.tc.hidden_size)
        self.W = self.D
        self.moe = True
        self.tied = bool(getattr(self.tc, "tie_word_embeddings", False))
        self.head_name = st.head_name if self.ck.has(st.head_name) else st.embedding_name
        if not self.ck.has(st.head_name) and not self.tied:
            raise KeyError(f"{path}: no {st.head_name} and config does not tie embeddings")
        self.embed_w = self.ck.get(st.embedding_name).to(device, dtype)
        eps = float(getattr(self.tc, "rms_norm_eps", 1e-12))
        norm = ErgoRMSNorm(self.D, eps=eps).to(device)
        norm.weight.data = self.ck.get(st.final_norm_name).to(device, torch.float32)
        self.norm = norm.eval().requires_grad_(False)
        head_dim = int(getattr(self.tc, "head_dim", None) or (self.D // int(self.tc.num_attention_heads)))
        rope_theta = float(getattr(self.tc, "rope_theta", 1_000_000.0))
        self.rotary = ErgoRotaryEmbedding(head_dim, rope_theta=rope_theta).to(device)
        self.check_layer_types()
        self._kw: dict = {}

    @property
    def layer_types(self) -> list[str]:
        every = int(getattr(self.tc, "global_attention_every_n_layers", 4) or 4)
        return ["full_attention" if (i + 1) % every == 0 else "sliding_attention" for i in range(self.n_layers)]

    def new_layer(self, l: int) -> nn.Module:
        return ErgoDecoderLayer(self.tc, l)

    def read_layer(self, l: int, pool=None) -> dict:
        from fitq.format.blockfp_gpu import PackedBlockFP
        p = self.layer_prefix(l)
        raw_ckpt = super().read_layer(l, pool)
        out: dict = {}

        def _t2(val):
            return val.with_transpose() if isinstance(val, PackedBlockFP) else val.transpose(-2, -1).contiguous()

        for k, t in raw_ckpt.items():
            full_k = p + k
            if k == "post_attention_residual.scale":
                out["post_attention_residual.weight"] = t
            elif k == "post_ffn_residual.scale":
                out["post_ffn_residual.weight"] = t
            elif k == "feed_forward.expert_output_norm.scale":
                out["feed_forward.experts.post_expert_norm.weight"] = t
            elif k == "feed_forward.shared_expert_output_norm.scale":
                out["feed_forward.shared_expert_output_norm.weight"] = t
            elif k == "feed_forward.gate_kernel":
                # Published Ergo gate_kernel is [hidden, num_experts]; transpose to [num_experts, hidden]
                out["feed_forward.gate.weight"] = _t2(t)
            elif k == "feed_forward.router_bias":
                out["feed_forward.gate.e_score_correction_bias"] = t
            elif k == "feed_forward.shared_up_proj":
                # Published Ergo shared_up_proj is [hidden, shared_inter]; transpose to [shared_inter, hidden]
                out["feed_forward.shared_up_proj.weight"] = _t2(t)
            elif k == "feed_forward.shared_down_proj":
                # Published Ergo shared_down_proj is [shared_inter, hidden]; transpose to [hidden, shared_inter]
                out["feed_forward.shared_down_proj.weight"] = _t2(t)
            elif k == "feed_forward.up_proj":
                # BF16 checkpoints publish [E, D, I] (transposed); MXFP4/MXFP8 checkpoints publish [E, I, D] (kept compact as PackedBlockFP)
                if self.ck.blockfp(full_k) is None:
                    out["feed_forward.experts.gate_up_proj"] = _t2(t)
                else:
                    out["feed_forward.experts.gate_up_proj"] = t
            elif k == "feed_forward.down_proj":
                # BF16 checkpoints publish [E, I, D] (transposed); MXFP4/MXFP8 checkpoints publish [E, D, I] (kept compact as PackedBlockFP)
                if self.ck.blockfp(full_k) is None:
                    out["feed_forward.experts.down_proj"] = _t2(t)
                else:
                    out["feed_forward.experts.down_proj"] = t
            else:
                out[k] = t
        return out

    def build_layer(self, l: int, raw: dict | None = None) -> nn.Module:
        from fitq.convert.arch import set_module_tensor
        from fitq.format.blockfp_gpu import materialize_tensor
        raw = self.read_layer(l, self.read_pool) if raw is None else raw
        offload_names, chunk_size = self._plan_layer_offload(raw, f"layer {l}")
        with torch.device("meta"):
            layer = self.new_layer(l)
        params = dict(layer.named_parameters()) | dict(layer.named_buffers())
        filled = set()
        for name, t in raw.items():
            if name not in params:
                raise KeyError(f"layer {l}: checkpoint tensor {name} is not a parameter of {type(layer).__name__}")
            p = params[name]
            if tuple(p.shape) != tuple(t.shape):
                raise ValueError(f"layer {l}: {name} shape {tuple(t.shape)} != module {tuple(p.shape)}")
            target_dt = torch.float32 if name in self._FP32_PARAMS else self._param_dtype(name, p, t)
            target_dev = torch.device("cpu") if name in offload_names else self.dev
            set_module_tensor(layer, name, materialize_tensor(t, target_dev, target_dt, compute_device=self.dev))
            filled.add(name)
        missing = [n for n, _ in layer.named_parameters() if n not in filled]
        if missing:
            raise KeyError(f"layer {l}: parameters without a checkpoint tensor: {missing}")
        refuse_empty_buffers(layer, f"layer {l}", filled)
        layer.eval().requires_grad_(False)
        ex = self.experts(layer)
        if ex is not None:
            if offload_names:
                self._mark_offloaded_experts(ex, chunk_size)
            pin_router(self.router(layer), self.st.arch["routers"])
            ex.fitq_blocks = {}
        self.patch_layer(layer, l)
        return layer

    def layer_kwargs(self, B: int, S: int) -> dict:
        key = (B, S)
        if key not in self._kw:
            pos = torch.arange(S, device=self.dev).view(1, -1).expand(B, -1)
            pe_slide = self.rotary(pos, self.dtype)
            # Sliding-window causal mask (additive float mask for SDPA; True/0 = allowed, -inf = masked)
            win = int(getattr(self.tc, "local_attention_window", 512) or 512)
            idx = torch.arange(S, device=self.dev)
            diff = idx[:, None] - idx[None, :]  # q_pos - k_pos
            allow_slide = (diff >= 0) & (diff < win)
            slide_mask = torch.zeros((1, 1, S, S), dtype=self.dtype, device=self.dev).masked_fill(
                ~allow_slide[None, None], float("-inf")
            )
            self._kw = {
                key: {
                    "sliding_attention": dict(position_embeddings=pe_slide, attention_mask=slide_mask),
                    "full_attention": dict(position_embeddings=None, attention_mask=None),
                }
            }
        return self._kw[key]

    def logits(self, h: torch.Tensor, W: torch.Tensor) -> torch.Tensor:
        return F.linear(h.to(W.dtype).float(), W.float())

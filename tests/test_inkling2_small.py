# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Morrowmake
"""Unit tests for the Inkling-2-Small (inkling2_small) model spec and converter family."""
from __future__ import annotations

from types import SimpleNamespace

import pytest
import torch
import torch.nn as nn
import torch.nn.functional as F

from fitq.convert import settings
from fitq.convert.families.inkling2 import Inkling2SmallArch
from fitq.convert.roles import UnknownRole


class _TinyRMSNorm(nn.Module):
    def __init__(self, d: int, eps: float = 1e-6):
        super().__init__()
        self.weight = nn.Parameter(torch.ones(d))
        self.eps = eps

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        xf = x.float()
        y = xf * torch.rsqrt(xf.pow(2).mean(dim=-1, keepdim=True) + self.eps)
        return (y * self.weight.float()).to(x.dtype)


class _TinyAttnRes(nn.Module):
    """Minimal block-attention-residual combiner matching Inkling2BlockAttentionResidual."""

    def __init__(self, d: int, seed: int):
        super().__init__()
        g = torch.Generator().manual_seed(seed)
        self.query = nn.Parameter(torch.randn(d, generator=g) * 0.5)

    def forward(self, block_states: torch.Tensor, partial: torch.Tensor) -> tuple[torch.Tensor]:
        stacked = torch.cat([block_states, partial.unsqueeze(-2)], dim=-2).float()
        stacked = stacked * torch.rsqrt(stacked.pow(2).mean(dim=-1, keepdim=True) + 1e-6)
        scores = torch.einsum("...kd,d->...k", stacked, self.query.float()) * (stacked.shape[-1] ** -0.5)
        weights = torch.softmax(scores, dim=-1)
        out = torch.einsum("...k,...kd->...d", weights, stacked)
        return (out,)


class _TinyInkling2Layer(nn.Module):
    """Minimal unlooped Inkling-2 decoder layer exercising attention residuals and block boundaries."""

    def __init__(self, d: int, layer_idx: int, block: int):
        super().__init__()
        self.layer_idx = layer_idx
        self.is_block_boundary = (layer_idx % block == 0)
        self.attn_res = _TinyAttnRes(d, seed=100 + layer_idx) if layer_idx > 0 else None
        self.mlp_res = _TinyAttnRes(d, seed=200 + layer_idx)
        g = torch.Generator().manual_seed(300 + layer_idx)
        self.w_attn = nn.Parameter(torch.randn(d, d, generator=g) * 0.15)
        self.w_mlp = nn.Parameter(torch.randn(d, d, generator=g) * 0.15)

    def forward(self, hidden_states: torch.Tensor, block_states: torch.Tensor, **_kw) -> torch.Tensor:
        dtype = hidden_states.dtype
        block_residual = hidden_states
        if self.attn_res is not None:
            hidden_states = self.attn_res(block_states, hidden_states)[0]
        attn_out = F.linear(hidden_states.to(dtype), self.w_attn.to(dtype)).float()
        if self.is_block_boundary:
            block_states = torch.cat([block_states, block_residual.unsqueeze(-2)], dim=-2)
            residual = hidden_states = attn_out
        else:
            residual = hidden_states = block_residual.float() + attn_out
        mlp_in = self.mlp_res(block_states, hidden_states)[0]
        mlp_out = F.linear(mlp_in.to(dtype), self.w_mlp.to(dtype)).float()
        return (residual + mlp_out).to(dtype)


def _make_stub_arch(*, n_layers: int = 12, block: int = 6, d: int = 16, vocab: int = 32, unpadded: int = 28):
    arch = Inkling2SmallArch.__new__(Inkling2SmallArch)
    arch.dev = "cpu"
    arch.dtype = torch.float32
    arch.n_layers = n_layers
    arch.D = d
    arch.block = block
    arch.final_blocks = (n_layers + block - 1) // block
    arch.slots = {"h": (0, 1), "blocks": (1, arch.final_blocks)}
    arch.W = d * (1 + arch.final_blocks)
    arch.unpadded = unpadded
    arch.tc = SimpleNamespace(
        num_hidden_layers=n_layers,
        hidden_size=d,
        n_layers_per_attn_res_block=block,
        final_logit_softcapping=30.0,
    )
    g = torch.Generator().manual_seed(7)
    arch.embed_w = torch.randn(vocab, d, generator=g) * 0.5
    arch.embed_norm = _TinyRMSNorm(d)
    arch.norm = _TinyRMSNorm(d)
    arch.final_input = _TinyAttnRes(d, seed=999)
    arch.layer_kwargs_for = lambda l, B, S: {}
    layers = [_TinyInkling2Layer(d, l, block) for l in range(n_layers)]
    return arch, layers


def test_inkling2_small_plugin_discovery():
    cp = settings.discover_family_code_paths(force=True)
    assert cp["inkling2_small"] == ("fitq.convert.families.inkling2", "Inkling2SmallArch")
    st = settings.load(settings.DIR / "inkling2_small.json")
    assert st.name == "inkling2_small"
    assert st.arch["code_path"] == "inkling2_small"
    assert st.verified is True


def test_inkling2_config_disambiguation():
    small_cfg = {
        "model_type": "inkling2",
        "text_config": {
            "num_hidden_layers": 48,
            "hidden_size": 4608,
            "num_attention_heads": 48,
            "num_key_value_heads": 8,
            "head_dim": 128,
            "n_routed_experts": 384,
            "num_experts_per_tok": 8,
            "intermediate_size": 2304,
            "n_layers_per_attn_res_block": 6,
        },
    }
    loop_cfg = {
        "model_type": "inkling2_loop",
        "text_config": {
            "num_hidden_layers": 24,
            "hidden_size": 3072,
            "num_attention_heads": 32,
            "num_key_value_heads": 8,
            "head_dim": 128,
            "n_routed_experts": 128,
            "num_experts_per_tok": 8,
            "intermediate_size": 1536,
            "n_layers_per_attn_res_block": 6,
            "loop_layer_index_start": 6,
            "loop_layer_index_end": 18,
            "loop_num_passes": 3,
        },
    }

    st_small = settings.for_config(small_cfg)
    st_loop = settings.for_config(loop_cfg)
    assert st_small.name == "inkling2_small"
    assert st_small.arch["code_path"] == "inkling2_small"
    assert st_loop.name == "inkling2_loop"
    assert st_loop.arch["code_path"] == "inkling2_loop"

    tc = st_small.text_config(small_cfg)
    assert st_small.value(tc, "layers") == 48
    assert st_small.value(tc, "hidden_size") == 4608
    assert st_small.value(tc, "num_experts") == 384
    assert st_small.value(tc, "experts_per_token") == 8
    assert st_small.value(tc, "expert_width") == 2304
    assert st_small.kv_bytes_per_token(tc) == 8 * 2 * 8 * 128 * 2


def test_inkling2_small_tensor_role_classification_and_planted_faults():
    st = settings.load(settings.DIR / "inkling2_small.json")

    expected: list[tuple[str, str, str]] = [
        ("model.llm.embed.weight", "embedding", "int8row"),
        ("model.llm.embed_norm.weight", "norms", "exact"),
        ("model.llm.norm.weight", "norms", "exact"),
        ("model.llm.unembed.weight", "head", "plain8"),
        ("model.llm.attn_res.output_query", "exact_misc", "exact"),
        ("model.visual.blocks.0.attn.qkv.weight", "vision", "exact"),
    ]
    global_layers = {5, 11, 17, 23, 29, 35, 41, 47}
    for l in range(48):
        if l < 47:
            expected.append((f"model.llm.attn_res.attn_queries.{l}", "exact_misc", "exact"))
        expected.append((f"model.llm.attn_res.mlp_queries.{l}", "exact_misc", "exact"))
        p = f"model.llm.layers.{l}."
        for name in ("wq_du", "wk_dv", "wv_dv", "wo_ud", "gate_attn", "wr_du"):
            expected.append((f"{p}attn.{name}.weight", "attn", "packed"))
        expected.extend([
            (f"{p}attn.attn_sink_proj.weight", "linear_gate", "exact"),
            (f"{p}attn.q_l2_clip.scale", "exact_misc", "exact"),
            (f"{p}attn.rel_l2_clip.scale", "exact_misc", "exact"),
            (f"{p}attn.rel_logits_proj.proj", "exact_misc", "exact"),
            (f"{p}attn_sconv.weight", "exact_misc", "exact"),
            (f"{p}mlp_sconv.weight", "exact_misc", "exact"),
            (f"{p}mlp.experts.w13_weight", "experts", "packed"),
            (f"{p}mlp.experts.w2_weight", "experts", "packed"),
            (f"{p}mlp.gate.weight", "router", "exact"),
            (f"{p}mlp.gate.bias", "router", "exact"),
            (f"{p}mlp_norm.weight", "norms", "exact"),
        ])
        if l in global_layers:
            expected.extend([
                (f"{p}attn.k_sconv.static_w", "exact_misc", "exact"),
                (f"{p}attn.v_sconv.static_w", "exact_misc", "exact"),
                (f"{p}attn.k_sconv.weight_proj", "linear_gate", "exact"),
                (f"{p}attn.v_sconv.weight_proj", "linear_gate", "exact"),
                (f"{p}q_input_norm.weight", "norms", "exact"),
                (f"{p}k_input_norm.weight", "norms", "exact"),
                (f"{p}v_input_norm.weight", "norms", "exact"),
            ])
        else:
            expected.extend([
                (f"{p}attn.k_sconv.weight", "exact_misc", "exact"),
                (f"{p}attn.v_sconv.weight", "exact_misc", "exact"),
                (f"{p}attn_norm.weight", "norms", "exact"),
            ])

    for name, role, kind in expected:
        assert st.classify(name) == (role, kind), f"misclassified {name}"

    # Planted faults: loop-only Inkling-2-Mini tensors and bogus tensor names MUST raise UnknownRole.
    planted_invalid = [
        "model.llm.layers.6.controllers.attn.down_weight",
        "model.llm.layers.6.controllers.k.forget_weight",
        "model.llm.layers.6.controllers.v.gain_weight",
        "model.llm.layers.6.controllers.mlp.down_weight",
        "model.llm.middle_cycle_cross_pass_queries",
        "model.llm.middle_cycle_cross_pass_kv_queries",
        "model.llm.layers.0.attn.bogus.weight",
        "model.llm.layers.0.mlp.shared_expert.weight",
        "model.unknown.tensor.weight",
    ]
    for bad in planted_invalid:
        with pytest.raises(UnknownRole):
            st.classify(bad)


def test_inkling2_small_unlooped_contract():
    arch, layers = _make_stub_arch(n_layers=12, block=6, d=16)
    for l in range(arch.n_layers):
        assert arch.is_loop(l) is False
        assert arch.app_of(l, None) == l
        assert arch.app_of(l, l) == l
        with pytest.raises(ValueError):
            arch.app_of(l, l + 1)
        with pytest.raises(ValueError):
            arch.app_of(l, -1)

    x = arch.embed(torch.tensor([[1, 2, 3]]))
    with pytest.raises(ValueError):
        arch.run_layer(layers[0], 0, x, app=1)


def test_inkling2_small_carry_state_and_history_parity_with_planted_fault():
    arch, layers = _make_stub_arch(n_layers=12, block=6, d=16, vocab=32, unpadded=28)
    ids = torch.tensor([[1, 4, 7, 11, 2], [3, 8, 5, 0, 9]], dtype=torch.long)
    g = torch.Generator().manual_seed(123)
    head_w = torch.randn(32, 16, generator=g) * 0.25

    # 1. Reference monolithic forward (matching Inkling2TextModel.forward + softcapped unpadded logits)
    h_ref = arch.embed_norm(F.embedding(ids, arch.embed_w))
    blocks_ref = h_ref.new_zeros(*h_ref.shape[:-1], 0, h_ref.shape[-1])
    for l, layer in enumerate(layers):
        new_h = layer(h_ref, blocks_ref)
        if layer.is_block_boundary:
            blocks_ref = torch.cat([blocks_ref, h_ref.unsqueeze(-2)], dim=-2)
        h_ref = new_h
    final_ref = arch.norm(arch.final_input(blocks_ref, h_ref)[0]).to(arch.dtype)
    logits_ref = torch.tanh(F.linear(final_ref, head_w[:28]).float() / 30.0) * 30.0

    # 2. Streaming run_layer path (alternating app=None and app=l)
    x_stream = arch.embed(ids)
    for l, layer in enumerate(layers):
        x_stream = arch.run_layer(layer, l, x_stream, app=(l if l % 2 else None))
    final_stream = arch.final(x_stream)
    logits_stream = arch.logits(final_stream, head_w)

    assert torch.equal(final_stream, final_ref)
    assert torch.equal(logits_stream, logits_ref)

    # 3. History-rebuilt path (history_refs / history_pack / history_out)
    hist = {0: arch.history_out(arch.embed(ids))}
    for l, layer in enumerate(layers):
        refs = arch.history_refs(l)
        assert refs["h"] == [l]
        assert refs["blocks"] == [i for i in range(l) if i % arch.block == 0]
        x_in = arch.history_pack(l, hist)
        y = arch.run_layer(layer, l, x_in, app=l)
        hist[l + 1] = arch.history_out(y)
    assert arch.history_refs(arch.n_layers) == {"h": [12], "blocks": [0, 6]}
    x_final_hist = arch.history_pack(arch.n_layers, hist)
    final_hist = arch.final(x_final_hist)
    logits_hist = arch.logits(final_hist, head_w)

    assert torch.equal(final_hist, final_ref)
    assert torch.equal(logits_hist, logits_ref)

    # 4. Planted-fault control: corrupting a block-state carry slice MUST cause clear divergence.
    x_corrupt = arch.embed(ids)
    for l, layer in enumerate(layers):
        if l == 7:
            # Corrupt block slot 0 (offset D..2D) while leaving current hidden slot h (0..D) untouched.
            x_corrupt = x_corrupt.clone()
            x_corrupt[..., arch.D : 2 * arch.D] += 5.0
        x_corrupt = arch.run_layer(layer, l, x_corrupt, app=l)
    logits_corrupt = arch.logits(arch.final(x_corrupt), head_w)
    assert (logits_corrupt - logits_ref).abs().max().item() > 1e-2

    # Also verify history corruption at block boundary entry 6 diverges final output.
    hist_bad = dict(hist)
    hist_bad[6] = hist[6] + 5.0
    logits_hist_bad = arch.logits(arch.final(arch.history_pack(arch.n_layers, hist_bad)), head_w)
    assert (logits_hist_bad - logits_ref).abs().max().item() > 1e-2

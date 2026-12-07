# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Morrowmake
"""Regression tests for OOM propagation in Cholesky helpers, exact FP64 CPU fallback,
and bit-exact VRAM-bounded dense batching in ``round_dense``.
"""
from __future__ import annotations

import io
from contextlib import redirect_stdout

import pytest
import torch
import torch.nn as nn

from fitq.convert import layer as fq_layer
from fitq.convert import rounding as fq_rounding
from fitq.convert.layer import LayerCtx, _pack_dense_batches, round_dense, upstream_metric
from fitq.convert.rounding import HessianError, hinv_chol, is_oom_error
from fitq.format.codes import CodeChoice
from fitq.format.hadamard import Rotations
from fitq.format.records import PackedTensor, Plain8Tensor, SignVector


def _make_spd(n: int, seed: int = 0, device: str = "cpu", dtype=torch.float64) -> torch.Tensor:
    g = torch.Generator(device="cpu").manual_seed(seed)
    A = torch.randn(n, n, generator=g, dtype=torch.float64)
    H = (A.T @ A) / n + 0.5 * torch.eye(n, dtype=torch.float64)
    return H.to(device=device, dtype=dtype)


class _DummySettings:
    shared_expert_inputs: tuple[str, ...] = ()
    experts_module: str = "mlp.experts"
    onesided: tuple[str, ...] = ()

    @staticmethod
    def linear_role(name: str, layer: int | None = None) -> str:
        if "attn" in name:
            return "attn"
        return "mlp"

    @staticmethod
    def checkpoint_local(name: str) -> str:
        return name


class _ToyDenseLayer(nn.Module):
    def __init__(self, d: int = 32, inter: int = 64, seed: int = 7):
        super().__init__()
        g = torch.Generator(device="cpu").manual_seed(seed)
        self.self_attn = nn.Module()
        self.self_attn.q_proj = nn.Linear(d, d, bias=False)
        self.self_attn.k_proj = nn.Linear(d, d, bias=False)
        self.self_attn.o_proj = nn.Linear(d, d, bias=False)
        self.mlp = nn.Module()
        self.mlp.gate_proj = nn.Linear(d, inter, bias=False)
        self.mlp.up_proj = nn.Linear(d, inter, bias=False)
        self.mlp.down_proj = nn.Linear(inter, d, bias=False)
        self.mlp.zero_proj = nn.Linear(d, d, bias=False)
        with torch.no_grad():
            for mod in self.modules():
                if isinstance(mod, nn.Linear):
                    mod.weight.copy_(torch.randn(mod.weight.shape, generator=g) * 0.05)
            self.mlp.zero_proj.weight.zero_()


@pytest.mark.parametrize("mode", ["auto", "fp64", "stock"])
def test_hinv_chol_never_swallows_cuda_oom_as_hessian_error(monkeypatch, mode: str):
    H = _make_spd(16, seed=1)
    oom_cls = getattr(torch.cuda, "OutOfMemoryError", getattr(torch, "OutOfMemoryError", RuntimeError))

    def _boom(*_args, **_kwargs):
        raise oom_cls("CUDA out of memory. Tried to allocate 3.61 GiB.")

    monkeypatch.setattr(torch.linalg, "cholesky", _boom)

    with pytest.raises(oom_cls) as exc_info:
        hinv_chol(H, "mlp.down_proj: input Hessian", mode=mode)
    assert not isinstance(exc_info.value, HessianError)
    assert is_oom_error(exc_info.value)


def test_hinv_chol_never_swallows_runtime_oom_string(monkeypatch):
    H = _make_spd(16, seed=2)

    def _boom(*_args, **_kwargs):
        raise RuntimeError("CUDA out of memory. Tried to allocate 3.61 GiB.")

    monkeypatch.setattr(torch.linalg, "cholesky", _boom)

    with pytest.raises(RuntimeError) as exc_info:
        hinv_chol(H, "mlp.down_proj: input Hessian", mode="fp64")
    assert not isinstance(exc_info.value, HessianError)
    assert is_oom_error(exc_info.value)


def test_upstream_metric_never_swallows_cuda_oom(monkeypatch):
    H = _make_spd(16, seed=3, dtype=torch.float32)
    up = {
        "C": torch.zeros(16, 16, dtype=torch.float32),
        "N": torch.zeros(16, 16, dtype=torch.float32),
    }
    oom_cls = getattr(torch.cuda, "OutOfMemoryError", getattr(torch, "OutOfMemoryError", RuntimeError))

    def _boom(*_args, **_kwargs):
        raise oom_cls("CUDA out of memory. Tried to allocate 1.00 GiB.")

    monkeypatch.setattr(torch.linalg, "cholesky", _boom)

    with pytest.raises(oom_cls) as exc_info:
        upstream_metric(H, up, lam=1.0, rho=0.5, damp=0.01)
    assert not isinstance(exc_info.value, HessianError)


@pytest.mark.parametrize("mode", ["auto", "fp64", "stock"])
def test_hinv_chol_still_raises_hessian_error_on_non_spd(mode: str):
    H_bad = -torch.eye(16, dtype=torch.float64)
    with pytest.raises(HessianError):
        hinv_chol(H_bad, "planted-non-spd", mode=mode)


def test_upstream_metric_still_raises_hessian_error_on_non_spd():
    H_bad = -torch.eye(16, dtype=torch.float32)
    up = {
        "C": torch.zeros(16, 16, dtype=torch.float32),
        "N": torch.zeros(16, 16, dtype=torch.float32),
    }
    with pytest.raises(HessianError):
        upstream_metric(H_bad, up, lam=0.0, rho=0.0, damp=0.0)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required to test GPU->CPU FP64 fallback")
def test_hinv_chol_proactive_exact_fp64_cpu_fallback_parity(monkeypatch):
    H_gpu = _make_spd(128, seed=42, device="cuda:0", dtype=torch.float64)
    U_gpu = hinv_chol(H_gpu, "parity-gpu", mode="fp64")

    # Force proactive CPU fallback via low mocked free VRAM and low size threshold
    monkeypatch.setattr(fq_rounding, "_CPU_FALLBACK_MIN_BYTES", 1)
    monkeypatch.setattr(fq_rounding, "_cuda_avail_bytes", lambda _dev: 1024)

    buf = io.StringIO()
    with redirect_stdout(buf):
        U_fb = hinv_chol(H_gpu, "mlp.down_proj: input Hessian", mode="fp64")

    logged = buf.getvalue()
    assert "exact FP64 CPU Cholesky" in logged, f"expected clear fallback log line, got: {logged!r}"
    assert U_fb.device == H_gpu.device
    assert U_fb.dtype == torch.float64
    max_abs = float((U_fb - U_gpu).abs().max().item())
    assert max_abs <= 1e-13, f"CPU FP64 fallback diverged from GPU FP64: max_abs={max_abs:.3e}"

    # Bit-exact match against direct CPU FP64 Cholesky
    U_cpu = hinv_chol(H_gpu.cpu(), "parity-cpu", mode="fp64")
    assert torch.equal(U_fb.cpu(), U_cpu)


def _assert_records_bit_exact(recs_a: list, recs_b: list) -> None:
    assert len(recs_a) == len(recs_b)
    for ra, rb in zip(recs_a, recs_b):
        assert type(ra) is type(rb)
        if isinstance(ra, SignVector):
            assert ra.key == rb.key
            assert ra.block == rb.block
            assert torch.equal(ra.neg, rb.neg)
        elif isinstance(ra, PackedTensor):
            assert ra.name == rb.name
            assert ra.shape == rb.shape
            assert ra.code == rb.code
            assert ra.sign_in == rb.sign_in
            assert ra.rot_in == rb.rot_in
            assert ra.rot_out == rb.rot_out
            assert torch.equal(ra.states, rb.states)
            assert torch.equal(ra.s_row, rb.s_row)
            assert (ra.out_neg is None) == (rb.out_neg is None)
            if ra.out_neg is not None:
                assert torch.equal(ra.out_neg, rb.out_neg)
        elif isinstance(ra, Plain8Tensor):
            assert ra.name == rb.name
            assert ra.shape == rb.shape
            assert torch.equal(ra.u8, rb.u8)
            assert torch.equal(ra.s_row, rb.s_row)
            assert (ra.out_neg is None) == (rb.out_neg is None)
            if ra.out_neg is not None:
                assert torch.equal(ra.out_neg, rb.out_neg)
        else:
            raise AssertionError(f"unexpected record type: {type(ra)}")


def test_round_dense_vram_batched_bit_exact_onesided_and_twosided(monkeypatch):
    dev = "cuda:0" if torch.cuda.is_available() else "cpu"
    d, inter = 32, 64
    layer = _ToyDenseLayer(d=d, inter=inter, seed=11).to(dev)
    hres = {
        "leader": {
            "self_attn.q_proj": "self_attn.q_proj",
            "self_attn.k_proj": "self_attn.q_proj",
            "self_attn.o_proj": "self_attn.o_proj",
            "mlp.gate_proj": "mlp.gate_proj",
            "mlp.up_proj": "mlp.gate_proj",
            "mlp.down_proj": "mlp.down_proj",
            "mlp.zero_proj": "mlp.gate_proj",
        },
        "H": {
            "self_attn.q_proj": _make_spd(d, seed=101, dtype=torch.float32),
            "self_attn.o_proj": _make_spd(d, seed=102, dtype=torch.float32),
            "mlp.gate_proj": _make_spd(d, seed=103, dtype=torch.float32),
            "mlp.down_proj": _make_spd(inter, seed=104, dtype=torch.float32),
        },
        "n": {
            "self_attn.q_proj": 64,
            "self_attn.o_proj": 64,
            "mlp.gate_proj": 64,
            "mlp.down_proj": 64,
        },
        "n_tok": 64,
    }
    hout = {
        "self_attn.q_proj": _make_spd(d, seed=201, dtype=torch.float32),
        "self_attn.k_proj": _make_spd(d, seed=202, dtype=torch.float32),
        "self_attn.o_proj": _make_spd(d, seed=203, dtype=torch.float32),
        "mlp.gate_proj": _make_spd(inter, seed=204, dtype=torch.float32),
        "mlp.up_proj": _make_spd(inter, seed=205, dtype=torch.float32),
        "mlp.down_proj": _make_spd(d, seed=206, dtype=torch.float32),
    }

    # Test both plain8 (one-sided) and tile-code (two-sided + one-sided) paths
    for twosided, choice_obj in (
        (False, "plain8"),
        (False, CodeChoice("t4", effort="1x") if torch.cuda.is_available() else "plain8"),
        (True, CodeChoice("t4", effort="1x") if torch.cuda.is_available() else None),
    ):
        if choice_obj is None:
            continue

        def _make_ctx():
            rots = Rotations(seed=13, device=dev, max_block_out=32)
            return LayerCtx(
                choice=choice_obj,
                rots=rots,
                device=dev,
                twosided=twosided,
                dense_twosided=twosided,
                keep_orig=True,
                settings=_DummySettings(),
            )

        # Single-batch baseline (unlimited budget)
        monkeypatch.setattr(fq_layer, "_dense_vram_budget_bytes", lambda _d: None)
        monkeypatch.setattr(fq_layer, "_LARGE_DENSE_DIM", 1 << 30)
        recs_1, stats_1, orig_1 = round_dense(
            layer, 0, "model.layers.0.", "L0", hres, hout if twosided else None, _make_ctx(), lambda *_: None
        )

        # Forced multi-batch (1 unit per batch) + slim_vram active
        monkeypatch.setattr(fq_layer, "_dense_vram_budget_bytes", lambda _d: 1)
        monkeypatch.setattr(fq_layer, "_LARGE_DENSE_DIM", 16)
        recs_m, stats_m, orig_m = round_dense(
            layer, 0, "model.layers.0.", "L0", hres, hout if twosided else None, _make_ctx(), lambda *_: None
        )

        _assert_records_bit_exact(recs_1, recs_m)
        assert set(orig_1) == set(orig_m)
        for k in orig_1:
            assert torch.equal(orig_1[k], orig_m[k]), f"orig mismatch for {k}"
        assert set(stats_1) == set(stats_m)
        for k in stats_1:
            for field in ("proxy", "wmse", "proxy2", "dead_in", "twosided", "protected"):
                if field in stats_1[k]:
                    assert stats_1[k][field] == stats_m[k][field], f"stat mismatch {k}.{field}"


def test_pack_dense_batches_splits_giant_dense_and_keeps_small_grouped():
    # Simulated Nanbeige4.3-33B Layer 0 shapes (D=7168, I=22016) under 24 GiB budget
    entries = [
        {"name": "self_attn.q_proj", "key": "k0", "plain": None, "two": True, "c": None, "m": 7168, "n": 7168},
        {"name": "self_attn.k_proj", "key": "k0", "plain": None, "two": True, "c": None, "m": 1024, "n": 7168},
        {"name": "self_attn.v_proj", "key": "k0", "plain": None, "two": True, "c": None, "m": 1024, "n": 7168},
        {"name": "self_attn.o_proj", "key": "k1", "plain": None, "two": True, "c": None, "m": 7168, "n": 7168},
        {"name": "mlp.gate_proj", "key": "k2", "plain": None, "two": True, "c": None, "m": 22016, "n": 7168},
        {"name": "mlp.up_proj", "key": "k2", "plain": None, "two": True, "c": None, "m": 22016, "n": 7168},
        {"name": "mlp.down_proj", "key": "k3", "plain": None, "two": True, "c": None, "m": 7168, "n": 22016},
    ]
    batches = _pack_dense_batches(entries, budget_bytes=24 * (1 << 30))
    batch_names = [[e["name"] for e in b] for b in batches]
    # Attention projections stay grouped together; giant 22K MLP projections isolate cleanly
    assert batch_names[0] == ["self_attn.q_proj", "self_attn.k_proj", "self_attn.v_proj", "self_attn.o_proj"]
    assert batch_names[1] == ["mlp.gate_proj"]
    assert batch_names[2] == ["mlp.up_proj"]
    assert batch_names[3] == ["mlp.down_proj"]


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))

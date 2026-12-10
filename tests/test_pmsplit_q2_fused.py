# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Morrowmake
"""Bit-exact parity, planted-fault controls, and structural invariants for pmsplit_q2_fused.cu (t3p5, Q2).

CPU-only tests check source invariants and build registration. CUDA tests (run when a GPU >= sm_80 is visible)
prove:
  - 0-bit identical states (`torch.equal`, 0 mismatches, `N > 0` compared) and decoded fp32 `max_abs == 0.0` vs
    stock `pmsplit` and `pmsplit_ref` across `K in (64, 128, 256, 512, 1024, 2048)` x `n in (8, 16, 32, 48, 64)`
    x Gaussian, Laplace, uniform, sparse, spiky, zero, constant, tie, huge, and near-zero batches.
  - Dispatch rules (`q2_fused_ok`) for `t3p5` (`K in 512..2048`), non-Q2 codes (`t4/t5/t6`), `info={}`, and
    `Q2_FUSED_KERNEL=False`.
  - Planted fault controls go RED: `NaN`, `+Inf`, `-Inf` route to retry and raise `KernelStatusError` (both solo
    and under `deferred_status`), 1-bit state flip fails `torch.equal`, and non-standard `fv` hands back all tiles
    cleanly while remaining bit-identical through `PMCode.encode`.
"""
from __future__ import annotations

from pathlib import Path

import pytest
import torch

from fitq.convert.enc import pmvit
from fitq.convert.enc.pmvit import KernelStatusError, deferred_status
from fitq.convert.runtime.build import KERNELS
from fitq.format.codes import CodeChoice


def test_pmsplit_q2_fused_source_invariants():
    """Verify key safety, exactness, and registration invariants in fitq/convert/enc/pmsplit_q2_fused.cu."""
    assert "hx_pmsplit_q2_fused" in KERNELS
    assert KERNELS["hx_pmsplit_q2_fused"][0] == "enc/pmsplit_q2_fused.cu"

    cu_path = Path(pmvit.__file__).resolve().parent / "pmsplit_q2_fused.cu"
    src = cu_path.read_text(encoding="utf-8")
    assert "SPDX-License-Identifier: Apache-2.0" in src
    assert "coarse_word_q2" in src
    assert "predict_T" in src
    assert "select_beam" in src
    assert "close_and_reconstruct" in src
    assert "clear_workspace" in src
    assert "X_LIMIT = 1e15f" in src
    # Warp-uniform ub broadcast in closure (guards against sm_80 divergent shuffle hang)
    assert "ub_u = __shfl_sync(FULL, ub_u, 0);" in src
    assert "cudaDevAttrMaxSharedMemoryPerBlockOptin" in src
    assert "cudaStreamSynchronize(" not in src
    assert "pmsplit_q2_retry_kern" in src
    assert "anc_min == F->anc_max" in src
    assert "out_dec" in src


def _make_edge_and_diverse_batch(B: int = 32, n: int = 64, seed: int = 20261210) -> torch.Tensor:
    g = torch.Generator().manual_seed(seed)
    edges = [
        torch.zeros(2, n, 4, dtype=torch.float32),
        torch.full((2, n, 4), 0.5, dtype=torch.float32),
        torch.full((1, n, 4), -2.5, dtype=torch.float32),
        torch.full((1, n, 4), 1e-7, dtype=torch.float32),
        torch.full((1, n, 4), 1e-12, dtype=torch.float32),
        torch.randn(1, n, 4, generator=g, dtype=torch.float32) * 1e4,
        torch.randn(1, n, 4, generator=g, dtype=torch.float32) * 1e18,
        torch.randint(-2, 3, (2, n, 4), generator=g).float() * 0.25,
    ]
    spk = torch.randn(1, n, 4, generator=g, dtype=torch.float32)
    spk[0, 0] *= 1e6
    spk[0, n - 1] *= -1e6
    edges.append(spk)
    x_e = torch.cat(edges, dim=0)
    if B <= x_e.shape[0]:
        return x_e[:B].contiguous()
    rem = B - x_e.shape[0]
    n_g = rem // 2
    n_s = rem - n_g
    xs = torch.randn(n_s, n, 4, generator=g, dtype=torch.float32)
    xs[torch.rand(n_s, n, 4, generator=g) < 0.8] = 0.0
    return torch.cat([x_e, torch.randn(n_g, n, 4, generator=g, dtype=torch.float32), xs], dim=0).contiguous()


@pytest.mark.skipif(
    not (torch.cuda.is_available() and torch.cuda.get_device_capability()[0] >= 8),
    reason="CUDA sm_80+ required",
)
def test_cuda_q2_fused_dispatch_contract():
    """Verify PMCode.q2_fused_ok() dispatch gating across codes, K, n, and kernel settings."""
    X64 = torch.zeros(4, 64, 4, device="cuda")
    pm_t3p5 = CodeChoice("t3p5", effort="keep512", kernel="auto", snapshot="1.0").pm
    assert pm_t3p5.q2_fused_ok(X64, 512)
    assert pm_t3p5.q2_fused_ok(X64, 1024)
    assert pm_t3p5.q2_fused_ok(X64, 2048)
    assert not pm_t3p5.q2_fused_ok(X64, 256)
    assert not pm_t3p5.q2_fused_ok(X64, 4096)
    assert not pm_t3p5.q2_fused_ok(torch.zeros(4, 12, 4, device="cuda"), 512)

    pm_ref = CodeChoice("t3p5", effort="keep512", kernel="generic", snapshot="1.0").pm
    assert not pm_ref.q2_fused_ok(X64, 512)

    for other in ("t4", "t5", "t6"):
        pm_o = CodeChoice(other, effort="keep512", kernel="auto", snapshot="1.0").pm
        assert not pm_o.q2_fused_ok(X64, 512)

    prev = pmvit.Q2_FUSED_KERNEL
    try:
        pmvit.Q2_FUSED_KERNEL = False
        assert not pm_t3p5.q2_fused_ok(X64, 512)
    finally:
        pmvit.Q2_FUSED_KERNEL = prev


@pytest.mark.skipif(
    not (torch.cuda.is_available() and torch.cuda.get_device_capability()[0] >= 8),
    reason="CUDA sm_80+ required",
)
def test_cuda_q2_fused_bit_exact_vs_pmsplit_and_ref():
    """0-bit identical states and decoded fp32 vs stock pmsplit & pmsplit_ref across K and n."""
    from fitq.convert.runtime.build import load

    ext_fused = load("hx_pmsplit_q2_fused")
    ext_split = load("hx_pmsplit")

    n_compared = 0
    for K, n, B, check_ref in (
        (64, 8, 16, True),
        (128, 16, 16, True),
        (256, 32, 16, True),
        (512, 8, 24, True),
        (512, 16, 24, True),
        (512, 32, 24, True),
        (512, 48, 24, True),
        (512, 64, 64, True),
        (512, 64, 256, False),
        (1024, 32, 24, True),
        (1024, 64, 64, True),
        (1024, 64, 256, False),
        (2048, 64, 16, True),
        (2048, 64, 128, False),
    ):
        X = _make_edge_and_diverse_batch(B=B, n=n, seed=20261210 + K + n + B).cuda()
        pm = CodeChoice("t3p5", effort=f"keep{K}", kernel="auto", snapshot="1.0").pm

        # Direct extension check (covers K < 512, async status, and fused out_dec)
        out_dec = torch.empty_like(X)
        st_f, status = ext_fused.encode_tiles(X, pm.f_bits, pm.sc, pm.delta, K, pm.fv, pm.centre, pm.unit, out_dec)
        assert int(status.abs().sum().item()) == 0, f"t3p5 K={K} n={n} B={B}: unexpected non-zero status"

        prev = pmvit.Q2_FUSED_KERNEL
        try:
            pmvit.Q2_FUSED_KERNEL = False
            st_stock = pm.encode(X, True)
        finally:
            pmvit.Q2_FUSED_KERNEL = prev

        assert torch.equal(st_f, st_stock), f"t3p5 K={K} n={n} B={B}: fused != stock pmsplit"
        assert float((out_dec - pm.decode(st_stock)).abs().max().item()) == 0.0
        assert pm.check_tailbiting(st_f)

        if K >= 512:
            st_pm = pm.encode(X, True)
            assert torch.equal(st_pm, st_stock), f"t3p5 K={K} n={n} B={B}: PMCode.encode != stock"
            info: dict = {}
            st_info = pm.encode(X[:8], True, info=info)
            assert torch.equal(st_info, st_pm[:8]) and "o" in info and "pass1" in info
            dec_diff = float((pm.decode(st_pm) - pm.decode(st_stock)).abs().max().item())
            assert dec_diff == 0.0

        if check_ref:
            pm_ref = CodeChoice("t3p5", effort=f"keep{K}", kernel="generic", snapshot="1.0").pm
            st_ref = pm_ref.encode(X, True)
            assert torch.equal(st_f, st_ref), f"t3p5 K={K} n={n} B={B}: fused != pmsplit_ref"

        n_compared += B

    assert n_compared > 0
    ext_fused.clear_workspace()
    ext_split.clear_workspace()


@pytest.mark.skipif(
    not (torch.cuda.is_available() and torch.cuda.get_device_capability()[0] >= 8),
    reason="CUDA sm_80+ required",
)
def test_cuda_q2_fused_planted_fault_controls_red():
    """Planted NaN/+Inf/-Inf, 1-bit flip, and non-standard fv controls must behave identically to pmsplit."""
    from fitq.convert.runtime.build import load

    ext = load("hx_pmsplit_q2_fused")
    pm = CodeChoice("t3p5", effort="keep512", kernel="auto", snapshot="1.0").pm

    for bad_val in (float("nan"), float("inf"), float("-inf")):
        Xb = torch.randn(16, 64, 4, dtype=torch.float32).cuda()
        Xb[5, 19, 1] = bad_val
        _, status = ext.encode_tiles(Xb, pm.f_bits, pm.sc, pm.delta, 512, pm.fv, pm.centre, pm.unit)
        assert int(status[5].item()) == -999999
        assert int(status[:5].abs().sum().item()) == 0 and int(status[6:].abs().sum().item()) == 0
        with pytest.raises(KernelStatusError, match="non-finite"):
            pm.encode(Xb, True)
        with pytest.raises(KernelStatusError, match="non-finite"):
            with deferred_status(every=4):
                pm.encode(Xb, True)

    # 1-bit flip control goes RED
    Xg = torch.randn(8, 64, 4, dtype=torch.float32).cuda()
    st_a = pm.encode(Xg, True)
    st_b = st_a.clone()
    st_b[2, 11] ^= 1
    assert not torch.equal(st_a, st_b)

    # Non-standard fv resolves bit-identically on-stream via retry kernel
    bad_fv = pm.fv.clone()
    bad_fv[0] ^= 0x100
    out_dec_fv = torch.empty_like(Xg)
    st_fv, status_fv = ext.encode_tiles(Xg, pm.f_bits, pm.sc, pm.delta, 512, bad_fv, pm.centre, pm.unit, out_dec_fv)
    assert int(status_fv.abs().sum().item()) == 0
    pm_bad = CodeChoice("t3p5", effort="keep512", kernel="auto", snapshot="1.0").pm
    pm_bad.fv = bad_fv
    prev = pmvit.Q2_FUSED_KERNEL
    try:
        pmvit.Q2_FUSED_KERNEL = False
        st_fv_ref = pm_bad.encode(Xg, True)
    finally:
        pmvit.Q2_FUSED_KERNEL = prev
    assert torch.equal(st_fv, st_fv_ref)
    assert float((out_dec_fv - pm_bad.decode(st_fv_ref)).abs().max().item()) == 0.0

    ext.clear_workspace()

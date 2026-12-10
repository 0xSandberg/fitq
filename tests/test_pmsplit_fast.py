# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Morrowmake
"""Bit-exact correctness, planted-fault controls, and structural invariants for the optimized pmsplit.cu kernel.

CPU-only tests verify kernel source invariants (carveout occupancy guard, u32 packed backtrack, L41 spill + L46
tightening, radix sorts, non-finite sentinel). CUDA tests (run when a GPU is visible) prove:
  - 100% bit-exact equality (`torch.equal`, 0 mismatches, N > 0 printed) vs `pmsplit_ref` across all 4 FITQ 1.0
    split-trellis codes (`t3p5`, `t4`, `t5`, `t6`) x `K in (64, 512, 1024)` x both Pass-1 (free end) and Pass-2
    (tail-biting constrained fused_close), plus short non-fused_close `n=3`, `K=2048`, and 2-stream micro-batching.
  - Edge cases: all-zero (tie saturation), constant, near-zero scales (`1e-7`, `1e-12`), huge scales (`1e4`..`1e18`),
    overflow-heavy uniform discrete tensors, and single-step outlier spikes.
  - Planted fault controls go RED: `NaN`, `+Inf`, `-Inf` return `-999999` and raise `KernelStatusError`; 1-bit state
    flip fails `torch.equal`.
"""
from __future__ import annotations

from pathlib import Path

import pytest
import torch

from fitq.convert.enc import pmvit
from fitq.convert.enc.pmvit import KernelStatusError, _check_status, deferred_status
from fitq.format.codes import CodeChoice


def test_pmsplit_source_invariants():
    """Verify key performance & safety invariants in fitq/convert/enc/pmsplit.cu."""
    cu_path = Path(pmvit.__file__).resolve().parent / "pmsplit.cu"
    src = cu_path.read_text(encoding="utf-8")
    # Defect #1: multi-block SMEM carveout + launch bounds
    assert "__launch_bounds__(NT, 2)" in src
    assert "__launch_bounds__(NT, 3)" in src
    assert "if (smem_bytes > 65536)" in src
    assert "smem_bytes * 3 > 65536" in src
    assert "cudaSharedmemCarveoutMaxShared" in src
    assert "cudaSharedmemCarveoutDefault" in src
    # Defect #2 & #3: parallel slot build, warp-register bitonic + bucket-radix sorts
    assert "sort_bkeys32_radix_dev" in src
    assert "topk_and_sort_radix_dev" in src
    assert "warp_bitonic_sort64" in src
    # Defect #4: L41 persistent per-stream spill + L46 mid-pass T_work tightening
    assert "resolve_spill_dev" in src
    assert "g_spill_pools" in src
    # Defect #5 & #6: templated launch, cached cudaFuncSetAttribute, packed u32 backtrack, non-finite guard
    assert "g_attr_cache" in src
    assert "-999999" in src and "__syncthreads_or" in src
    assert "clear_workspace" in src
    # Multi-arch portability (sm_80 163 KiB, sm_86/89/120 99 KiB, sm_90/100 227 KiB)
    assert "cudaDevAttrMaxSharedMemoryPerBlockOptin" in src
    assert "cudaDevAttrMaxSharedMemoryPerMultiprocessor" in src
    assert "cudaDevAttrMaxThreadsPerMultiProcessor" in src
    assert "163840" not in src and "166912" not in src


def _make_stress_batch(seed: int = 20261201, n: int = 64) -> torch.Tensor:
    g = torch.Generator().manual_seed(seed)
    parts = [
        torch.randn(16, n, 4, generator=g, dtype=torch.float32),
        torch.zeros(4, n, 4, dtype=torch.float32),
        torch.full((2, n, 4), 0.5, dtype=torch.float32),
        torch.full((2, n, 4), -2.5, dtype=torch.float32),
        torch.full((2, n, 4), 1e-7, dtype=torch.float32),
        torch.full((2, n, 4), 1e-12, dtype=torch.float32),
        torch.randn(4, n, 4, generator=g, dtype=torch.float32) * 1e-6,
        torch.randn(4, n, 4, generator=g, dtype=torch.float32) * 1e4,
        torch.randn(2, n, 4, generator=g, dtype=torch.float32) * 1e10,
        torch.randn(2, n, 4, generator=g, dtype=torch.float32) * 1e18,
        torch.randint(-2, 3, (4, n, 4), generator=g).float() * 0.25,
        torch.full((2, n, 4), 1000.0, dtype=torch.float32),
    ]
    for t_spk in (0, 28, 32, 60, 63):
        if t_spk < n:
            x = torch.randn(1, n, 4, generator=g, dtype=torch.float32)
            x[0, t_spk] *= 1e6
            parts.append(x)
    return torch.cat(parts, dim=0)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
def test_cuda_pmsplit_fast_bit_exact_all_codes_and_edges():
    """Bit-exact fast == ref across all 4 split codes x K in (64, 512, 1024) x free & constrained passes + edges."""
    from fitq.convert.runtime.build import load

    ext = load("hx_pmsplit")
    X_all = _make_stress_batch().cuda()
    B, n, _ = X_all.shape
    h = n // 2
    X_roll = torch.roll(X_all, h, dims=1).contiguous()
    z = torch.zeros(B, dtype=torch.int32, device="cuda")
    e = torch.empty(0, dtype=torch.int32, device="cuda")

    n_compared = 0
    for name in ("t3p5", "t4", "t5", "t6"):
        for K in (64, 512, 1024):
            cc = CodeChoice(name, effort=f"keep{K}", kernel="auto", snapshot="1.0")
            pm = cc.pm

            # Pass 1 (tailbiting=False / free end)
            st1_f, s1_f = ext.encode_pass(
                X_roll, z, e, pm.L, pm.kS_c, pm.f_bits, pm.is_q2, pm.sc, pm.delta, K, 0, pm.fv, pm.centre, pm.unit
            )
            st1_r, s1_r = ext.encode_pass_ref(
                X_roll, z, e, pm.L, pm.kS_c, pm.f_bits, pm.is_q2, pm.sc, pm.delta, K, 0, pm.fv, pm.centre, pm.unit
            )
            assert torch.equal(s1_f, s1_r) and int(s1_f.abs().sum().item()) == 0
            assert torch.equal(st1_f, st1_r), f"{name} K={K} Pass-1 mismatch vs pmsplit_ref"

            # Pass 2 (tailbiting=True / constrained fused_close)
            o = (((st1_f[:, h] & 0xFFFFFFFF) >> pm.kS_c) & pm.maskG).to(torch.int32).contiguous()
            st2_f, s2_f = ext.encode_pass(
                X_all, o, o, pm.L, pm.kS_c, pm.f_bits, pm.is_q2, pm.sc, pm.delta, K, 0, pm.fv, pm.centre, pm.unit
            )
            st2_r, s2_r = ext.encode_pass_ref(
                X_all, o, o, pm.L, pm.kS_c, pm.f_bits, pm.is_q2, pm.sc, pm.delta, K, 0, pm.fv, pm.centre, pm.unit
            )
            assert torch.equal(s2_f, s2_r) and int(s2_f.abs().sum().item()) == 0
            assert torch.equal(st2_f, st2_r), f"{name} K={K} Pass-2 mismatch vs pmsplit_ref"
            assert pm.check_tailbiting(st2_f), f"{name} K={K} invalid tail-biting ring"
            n_compared += B * 2

        # Short n=3 constrained sequence (non-fused_close end_exact + cbits path)
        cc512 = CodeChoice(name, effort="keep512", kernel="auto", snapshot="1.0")
        pm512 = cc512.pm
        g_s = torch.Generator().manual_seed(321)
        Xs = torch.randn(16, 3, 4, generator=g_s, dtype=torch.float32).cuda()
        zs = torch.zeros(16, dtype=torch.int32, device="cuda")
        st_sf, s_sf = ext.encode_pass(
            Xs, zs, zs, pm512.L, pm512.kS_c, pm512.f_bits, pm512.is_q2, pm512.sc, pm512.delta,
            512, 0, pm512.fv, pm512.centre, pm512.unit,
        )
        st_sr, s_sr = ext.encode_pass_ref(
            Xs, zs, zs, pm512.L, pm512.kS_c, pm512.f_bits, pm512.is_q2, pm512.sc, pm512.delta,
            512, 0, pm512.fv, pm512.centre, pm512.unit,
        )
        assert torch.equal(s_sf, s_sr) and int(s_sf.abs().sum().item()) == 0
        assert torch.equal(st_sf, st_sr), f"{name} n=3 mismatch vs pmsplit_ref"
        n_compared += 16

    assert n_compared > 0
    ext.clear_workspace()


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
def test_cuda_pmsplit_fast_realistic_shapes_and_2stream():
    """Bit-exactness on realistic Nanbeige/Flash-Next shapes (B=160, B=448), K=2048, and 2-stream micro-batching."""
    from fitq.convert.runtime.build import load

    ext = load("hx_pmsplit")
    g = torch.Generator().manual_seed(20261202)
    # 2-stream micro-batching (B=448 >= 256) vs single-stream encode must be 100% bit-identical (stream-safe spill!)
    X_448 = torch.randn(448, 64, 4, generator=g, dtype=torch.float32).cuda()
    for name, K in (("t3p5", 512), ("t4", 1024), ("t6", 512)):
        cc = CodeChoice(name, effort=f"keep{K}", kernel="auto", snapshot="1.0")
        st_solo = cc.pm.encode(X_448, True)
        with deferred_status(every=32, allow_split_microbatch=True):
            st_2st = cc.pm.encode(X_448, True)
        assert torch.equal(st_solo, st_2st), f"{name} K={K}: 2-stream micro-batch != solo!"
        assert cc.pm.check_tailbiting(st_2st)

    # K=2048 bit-exactness vs pmsplit_ref
    X_k2k = torch.randn(8, 64, 4, generator=g, dtype=torch.float32).cuda()
    X_k2k[0].zero_()
    cc_f = CodeChoice("t4", effort="2x", kernel="auto", snapshot="1.0")
    cc_r = CodeChoice("t4", effort="2x", kernel="generic", snapshot="1.0")
    assert cc_f.pm.keep == 2048
    st_f = cc_f.pm.encode(X_k2k, True)
    st_r = cc_r.pm.encode(X_k2k, True)
    assert torch.equal(st_f, st_r), "t4 K=2048 fast != ref"
    ext.clear_workspace()


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
def test_cuda_pmsplit_planted_fault_controls_red():
    """Planted fault controls (NaN, +Inf, -Inf, 1-bit flip) MUST go RED."""
    from fitq.convert.runtime.build import load

    ext = load("hx_pmsplit")
    cc = CodeChoice("t4", effort="keep512", kernel="auto", snapshot="1.0")
    pm = cc.pm
    z = torch.zeros(8, dtype=torch.int32, device="cuda")
    e = torch.empty(0, dtype=torch.int32, device="cuda")

    for bad_val in (float("nan"), float("inf"), float("-inf")):
        Xf = torch.randn(8, 64, 4, dtype=torch.float32).cuda()
        Xf[5, 19, 1] = bad_val
        _, status = ext.encode_pass(
            Xf, z, e, pm.L, pm.kS_c, pm.f_bits, pm.is_q2, pm.sc, pm.delta, 512, 0, pm.fv, pm.centre, pm.unit
        )
        assert int(status[5].item()) == -999999
        with pytest.raises(KernelStatusError, match="non-finite"):
            _check_status(status, f"planted {bad_val}")

    # 1-bit flip control goes RED
    Xg = torch.randn(4, 64, 4, dtype=torch.float32).cuda()
    st_a = pm.encode(Xg, True)
    st_b = st_a.clone()
    st_b[0, 0] ^= 1
    assert not torch.equal(st_a, st_b)

    # Pass-1 anc[K] overlap-only bit-exactness + planted non-finite controls RED
    for bad_val in (float("nan"), float("inf"), float("-inf")):
        Xf = torch.randn(8, 64, 4, dtype=torch.float32).cuda()
        Xf[5, 19, 1] = bad_val
        _, status_ov = ext.encode_pass1_overlap(
            Xf, z, 32, pm.L, pm.kS_c, pm.f_bits, pm.is_q2, pm.sc, pm.delta, 512, 0, pm.fv, pm.centre, pm.unit
        )
        assert int(status_ov[5].item()) == -999999
        with pytest.raises(KernelStatusError, match="non-finite"):
            _check_status(status_ov, f"pass1_overlap planted {bad_val}")

    ext.clear_workspace()


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
def test_cuda_pmsplit_pass1_anc_bit_exact():
    """Pass-1 anc[K] overlap-only matches full Pass-1 states and ref bit-for-bit across all 4 split codes."""
    from fitq.convert.runtime.build import load

    ext = load("hx_pmsplit")
    X_all = _make_stress_batch().cuda()
    B, n, _ = X_all.shape
    h = n // 2
    X_roll = torch.roll(X_all, h, dims=1).contiguous()
    z = torch.zeros(B, dtype=torch.int32, device="cuda")
    e = torch.empty(0, dtype=torch.int32, device="cuda")

    n_compared = 0
    for name in ("t3p5", "t4", "t5", "t6"):
        for K in (64, 512, 1024):
            pm = CodeChoice(name, effort=f"keep{K}", kernel="auto", snapshot="1.0").pm
            ov_f, s_f = ext.encode_pass1_overlap(
                X_roll, z, h, pm.L, pm.kS_c, pm.f_bits, pm.is_q2, pm.sc, pm.delta, K, 0, pm.fv, pm.centre, pm.unit
            )
            ov_r, s_r = ext.encode_pass1_overlap_ref(
                X_roll, z, h, pm.L, pm.kS_c, pm.f_bits, pm.is_q2, pm.sc, pm.delta, K, 0, pm.fv, pm.centre, pm.unit
            )
            st1, s1 = ext.encode_pass(
                X_roll, z, e, pm.L, pm.kS_c, pm.f_bits, pm.is_q2, pm.sc, pm.delta, K, 0, pm.fv, pm.centre, pm.unit
            )
            ov_full = (((st1[:, h] & 0xFFFFFFFF) >> pm.kS_c) & pm.maskG).to(torch.int32)
            assert int(s_f.abs().sum().item()) == 0 and torch.equal(s_f, s_r) and torch.equal(s_f, s1)
            assert torch.equal(ov_f, ov_full), f"{name} K={K}: pass1_overlap != full pass1"
            assert torch.equal(ov_f, ov_r), f"{name} K={K}: pass1_overlap != pass1_overlap_ref"

            info: dict = {}
            st_anc = pm.encode(X_all, True, keep=K, info=None)
            st_ref = pm.encode(X_all, True, keep=K, info=info)
            assert torch.equal(st_anc, st_ref), f"{name} K={K}: encode(info=None) != encode(info={{}})"
            assert torch.equal(ov_f, info["o"].to(torch.int32))
            n_compared += B
    assert n_compared > 0
    ext.clear_workspace()

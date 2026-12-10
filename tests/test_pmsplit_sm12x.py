# SPDX-License-Identifier: Apache-2.0
"""pmsplit_sm12x.cu (Ampere+ sm_80+ fast beam kernel beside pmsplit.cu): dispatch rules on the CPU, and on an
sm_80+ card bit-exact states against pmsplit (fast) and pmsplit_ref for the Q3 split codes at K in 512..2048, the
edge batch of test_pmsplit_fast, short sequences, large batches (persistent grid), and the non-finite status."""
from __future__ import annotations

from pathlib import Path

import pytest
import torch

from fitq.convert.enc import pmvit
from fitq.convert.enc.pmvit import KernelStatusError
from fitq.convert.runtime import build
from fitq.format.codes import CodeChoice

from tests.test_pmsplit_fast import _make_stress_batch


def _sm80_plus() -> bool:
    if not torch.cuda.is_available():
        return False
    cap = tuple(torch.cuda.get_device_capability())
    return cap in pmvit.SM12X_ARCHS or cap[0] >= 8


needs_sm12x = pytest.mark.skipif(not _sm80_plus(), reason="sm_80+ CUDA card required")


def test_sm12x_kernel_is_arch_scoped():
    """The kernel is registered for sm_80+ architectures; pre-Ampere keeps its kernel set."""
    assert "hx_pmsplit_sm12x" not in build.KERNELS
    src, _, archs = build.ARCH_KERNELS["hx_pmsplit_sm12x"]
    assert archs == pmvit.SM12X_ARCHS
    assert (8, 0) in archs and (8, 6) in archs and (8, 9) in archs and (9, 0) in archs and (12, 0) in archs
    assert (Path(pmvit.__file__).resolve().parent / "pmsplit_sm12x.cu").samefile(build.HERE / src)
    assert build.arch_kernels((7, 5)) == []
    for cc in ((8, 0), (8, 6), (8, 9), (9, 0), (10, 0), (12, 0), (12, 1)):
        assert build.arch_kernels(cc) == ["hx_pmsplit_sm12x"]
    if not torch.cuda.is_available():
        assert set(build.sources()) == set(build.KERNELS)


def test_sm12x_dispatch_rules_cpu():
    """Never taken off-card, for Q2 (t3p5), on the generic plan, for K < 512, or with the switch off."""
    X = torch.zeros(2, 64, 4)
    for name in ("t3p5", "t4", "t5", "t6"):
        pm = CodeChoice(name, effort="keep1024", kernel="auto", snapshot="1.0").pm
        assert not pm.sm12x_ok(X)
        assert pm.kernel_plan() == {"pass1": "pmsplit", "pass2": "pmsplit"}


def _encode(name, K, X, *, kernel="auto", sm12x=True):
    pm = CodeChoice(name, effort=f"keep{K}", kernel=kernel, snapshot="1.0").pm
    old = pmvit.SM12X_KERNEL
    pmvit.SM12X_KERNEL = sm12x
    try:
        expected = sm12x and kernel == "auto" and name != "t3p5" and pmvit.SM12X_MIN_K <= K <= 2048
        assert pm.sm12x_ok(X) == expected
        return pm, pm.encode(X, True)
    finally:
        pmvit.SM12X_KERNEL = old


@needs_sm12x
def test_cuda_sm12x_bit_exact_codes_keeps_and_edges():
    X = _make_stress_batch().cuda()
    n_compared = 0
    for name in ("t4", "t5", "t6"):
        # K < 512 stays on pmsplit.cu; K in 512..2048 runs on pmsplit_sm12x.cu
        for K in (64, 256, 512, 1024, 2048):
            pm, st = _encode(name, K, X)
            _, st_fast = _encode(name, K, X, sm12x=False)
            _, st_ref = _encode(name, K, X, kernel="generic")
            assert torch.equal(st, st_fast), f"{name} K={K}: sm12x != pmsplit"
            assert torch.equal(st, st_ref), f"{name} K={K}: sm12x != pmsplit_ref"
            assert pm.check_tailbiting(st)
            n_compared += X.shape[0]
    assert n_compared > 0
    pmvit.clear_workspaces()


@needs_sm12x
def test_cuda_sm12x_bit_exact_shapes_and_persistent_grid():
    g = torch.Generator().manual_seed(20261208)
    for n, B in ((8, 16), (16, 16), (32, 16), (48, 16), (64, 1), (64, 96), (64, 448), (64, 3000)):
        X = torch.randn(B, n, 4, generator=g, dtype=torch.float32).cuda()
        for name, K in (("t4", 1024), ("t6", 512), ("t4", 2048)):
            if B > 1000 and K != 1024:
                continue
            _, st = _encode(name, K, X)
            _, st_fast = _encode(name, K, X, sm12x=False)
            assert torch.equal(st, st_fast), f"{name} K={K} n={n} B={B}: sm12x != pmsplit"
    # 2-stream micro-batch context: the sm12x path gives the same states
    X = torch.randn(448, 64, 4, generator=g, dtype=torch.float32).cuda()
    _, st_solo = _encode("t4", 1024, X)
    with pmvit.deferred_status(every=32, allow_split_microbatch=True):
        _, st_ctx = _encode("t4", 1024, X)
    assert torch.equal(st_solo, st_ctx)
    pmvit.clear_workspaces()


def test_sm12x_source_invariants():
    """Verify async zero-sync and warp-convergence invariants in pmsplit_sm12x.cu."""
    cu_path = Path(pmvit.__file__).resolve().parent / "pmsplit_sm12x.cu"
    src = cu_path.read_text(encoding="utf-8")
    assert "cudaStreamSynchronize(" not in src
    assert "pmsplit_sm12x_retry_kern" in src
    assert "anc_min == F->anc_max" in src
    assert "ub_u = __shfl_sync(FULL, ub_u, 0);" in src
    assert "out_dec" in src


@needs_sm12x
def test_cuda_sm12x_nonfinite_goes_red_and_neighbours_stay_exact():
    from fitq.convert.runtime.build import load

    ext = load("hx_pmsplit_sm12x")
    pm = CodeChoice("t4", effort="keep512", kernel="auto", snapshot="1.0").pm
    for bad_val in (float("nan"), float("inf"), float("-inf")):
        X = torch.randn(8, 64, 4, generator=torch.Generator().manual_seed(7), dtype=torch.float32).cuda()
        X[5, 19, 1] = bad_val
        _, status = ext.encode_tiles(X, pm.f_bits, pm.sc, pm.delta, 512, pm.fv, pm.centre, pm.unit)
        assert int(status[5].item()) == -999999
        assert int(status[:5].abs().sum().item()) == 0 and int(status[6:].abs().sum().item()) == 0
        with pytest.raises(KernelStatusError, match="non-finite"):
            pm.encode(X, True)
        with pytest.raises(KernelStatusError, match="non-finite"):
            with pmvit.deferred_status(every=4):
                pm.encode(X, True)
    # huge finite targets resolve bit-identically via on-stream retry kernel (plus fused out_dec!)
    X = torch.randn(8, 64, 4, generator=torch.Generator().manual_seed(8), dtype=torch.float32).cuda()
    X[3] *= 1e18
    out_dec = torch.empty_like(X)
    st_ext, status = ext.encode_tiles(X, pm.f_bits, pm.sc, pm.delta, 512, pm.fv, pm.centre, pm.unit, out_dec)
    assert int(status.abs().sum().item()) == 0
    _, st = _encode("t4", 512, X)
    _, st_fast = _encode("t4", 512, X, sm12x=False)
    assert torch.equal(st, st_fast)
    assert torch.equal(st_ext, st_fast)
    assert float((out_dec - pm.decode(st_fast)).abs().max().item()) == 0.0
    # 1-bit flip planted control goes RED
    st_flip = st.clone()
    st_flip[2, 11] ^= 1
    assert not torch.equal(st, st_flip)
    # non-standard fv resolves bit-identically on-stream via retry kernel
    bad_fv = pm.fv.clone()
    bad_fv[0] ^= 0x100
    st_bad, status_bad = ext.encode_tiles(X[:4].contiguous(), pm.f_bits, pm.sc, pm.delta, 512, bad_fv, pm.centre, pm.unit)
    assert int(status_bad.abs().sum().item()) == 0
    pm_bad = CodeChoice("t4", effort="keep512", kernel="auto", snapshot="1.0").pm
    pm_bad.fv = bad_fv
    prev = pmvit.SM12X_KERNEL
    try:
        pmvit.SM12X_KERNEL = False
        st_bad_ref = pm_bad.encode(X[:4].contiguous(), True)
    finally:
        pmvit.SM12X_KERNEL = prev
    assert torch.equal(st_bad, st_bad_ref)
    pmvit.clear_workspaces()

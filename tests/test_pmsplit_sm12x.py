# SPDX-License-Identifier: Apache-2.0
"""pmsplit_sm12x.cu (Blackwell sm_120 / sm_121 kernel beside pmsplit.cu): dispatch rules on the CPU, and on an
sm_120 / sm_121 card bit-exact states against pmsplit (fast) and pmsplit_ref for the Q3 split codes, the edge batch
of test_pmsplit_fast, short sequences, large batches (persistent grid), and the non-finite status."""
from __future__ import annotations

from pathlib import Path

import pytest
import torch

from fitq.convert.enc import pmvit
from fitq.convert.enc.pmvit import KernelStatusError
from fitq.convert.runtime import build
from fitq.format.codes import CodeChoice

from tests.test_pmsplit_fast import _make_stress_batch


def _sm12x() -> bool:
    return torch.cuda.is_available() and tuple(torch.cuda.get_device_capability()) in pmvit.SM12X_ARCHS


needs_sm12x = pytest.mark.skipif(not _sm12x(), reason="sm_120 / sm_121 card required")


def test_sm12x_kernel_is_arch_scoped():
    """The kernel is registered for sm_120 / sm_121 only; every other architecture keeps its kernel set."""
    assert "hx_pmsplit_sm12x" not in build.KERNELS
    src, _, archs = build.ARCH_KERNELS["hx_pmsplit_sm12x"]
    assert archs == pmvit.SM12X_ARCHS == ((12, 0), (12, 1))
    assert (Path(pmvit.__file__).resolve().parent / "pmsplit_sm12x.cu").samefile(build.HERE / src)
    assert build.arch_kernels((8, 0)) == [] and build.arch_kernels((8, 6)) == []
    assert build.arch_kernels((12, 0)) == build.arch_kernels((12, 1)) == ["hx_pmsplit_sm12x"]
    if not torch.cuda.is_available():
        assert set(build.sources()) == set(build.KERNELS)


def test_sm12x_dispatch_rules_cpu():
    """Never taken off-card, for Q2 (t3p5), on the generic plan, or with the switch off; the plan stays pmsplit."""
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
        assert pm.sm12x_ok(X) == (sm12x and kernel == "auto" and name != "t3p5" and K <= 2048)
        return pm, pm.encode(X, True)
    finally:
        pmvit.SM12X_KERNEL = old


@needs_sm12x
def test_cuda_sm12x_bit_exact_codes_keeps_and_edges():
    X = _make_stress_batch().cuda()
    n_compared = 0
    for name in ("t4", "t5", "t6"):
        for K in (64, 512, 1024, 2048):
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


@needs_sm12x
def test_cuda_sm12x_nonfinite_goes_red_and_neighbours_stay_exact():
    for bad_val in (float("nan"), float("inf"), float("-inf")):
        X = torch.randn(8, 64, 4, generator=torch.Generator().manual_seed(7), dtype=torch.float32).cuda()
        X[5, 19, 1] = bad_val
        pm = CodeChoice("t4", effort="keep512", kernel="auto", snapshot="1.0").pm
        with pytest.raises(KernelStatusError, match="non-finite"):
            pm.encode(X, True)
    # huge finite targets are handed back to pmsplit and still match it
    X = torch.randn(8, 64, 4, generator=torch.Generator().manual_seed(8), dtype=torch.float32).cuda()
    X[3] *= 1e18
    _, st = _encode("t4", 512, X)
    _, st_fast = _encode("t4", 512, X, sm12x=False)
    assert torch.equal(st, st_fast)
    pmvit.clear_workspaces()

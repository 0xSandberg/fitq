# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Morrowmake
"""Unit, parity, and planted-fault tests for exact single-pass FP64 reverse Cholesky and lower-triangle Triton SYRK."""
from __future__ import annotations

import os
import sys

try:
    import pytest
except ImportError:
    pytest = None
import torch

from fitq.convert.quantizers import Plain8Quantizer
from fitq.convert.rounding import (
    HINV_MODES,
    HessianError,
    hinv_chol,
    ldlq,
    proxy_error,
)
from fitq.convert.syrk import SYRK_MODES, _TRITON_OK, syrk_gram, triton_syrk


def _mark_parametrize(*args, **kwargs):
    return pytest.mark.parametrize(*args, **kwargs) if pytest is not None else (lambda fn: fn)


def _mark_skipif(*args, **kwargs):
    return pytest.mark.skipif(*args, **kwargs) if pytest is not None else (lambda fn: fn)


def _expect_raises(exc_type, fn, *args, **kwargs):
    try:
        fn(*args, **kwargs)
    except exc_type:
        return
    raise AssertionError(f"Expected {exc_type.__name__} to be raised")


def _make_spd(n: int, *, seed: int = 0, scale_span: float = 3.0, damp: float = 0.01, device="cpu") -> torch.Tensor:
    g = torch.Generator(device="cpu").manual_seed(seed)
    scales = torch.exp(torch.linspace(-scale_span, scale_span, n, dtype=torch.float64))
    A = torch.randn(n, n + 32, generator=g, dtype=torch.float64) * scales[:, None]
    H = (A @ A.T) / (n + 32)
    H = 0.5 * (H + H.T)
    H.diagonal().add_(damp * H.diagonal().mean())
    return H.to(device)


@_mark_parametrize("n", [128, 256, 1024, 1536])
def test_hinv_chol_modes_parity(n: int):
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    H = _make_spd(n, seed=10 + n, device=dev)
    U_stock = hinv_chol(H, mode="stock").double()
    ref_norm = float(U_stock.norm().item())
    assert ref_norm > 0.0

    for mode in ("fp64", "auto"):
        U = hinv_chol(H, mode=mode)
        assert U.dtype == torch.float64, f"mode={mode} returned {U.dtype}, expected float64"
        rel = float((U - U_stock).norm().item() / ref_norm)
        assert rel < 1e-10, f"mode={mode} n={n} rel={rel}"


def test_hinv_chol_batched_parity():
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    Hb = torch.stack([_make_spd(128, seed=100 + i, device=dev) for i in range(6)], dim=0)
    U_stock = hinv_chol(Hb, mode="stock").double()
    for mode in ("fp64", "auto"):
        U = hinv_chol(Hb, mode=mode)
        assert U.dtype == torch.float64
        err = float((U - U_stock).norm().item() / U_stock.norm().item())
        assert err < 1e-10, f"batched mode={mode} err={err}"


def test_hinv_chol_ill_conditioned_exact_fp64():
    """Ill-conditioned Hessian (kappa=1e7) stays exact FP64 in auto and fp64 modes."""
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    n = 1024
    g = torch.Generator(device="cpu").manual_seed(77)
    Q, _ = torch.linalg.qr(torch.randn(n, n, generator=g, dtype=torch.float64))
    eig = torch.logspace(0.0, 7.0, n, dtype=torch.float64)
    H = ((Q * eig) @ Q.T).to(dev)
    H = 0.5 * (H + H.T)

    U_stock = hinv_chol(H, mode="stock").double()
    for mode in ("auto", "fp64"):
        U = hinv_chol(H, "ill-conditioned", mode=mode)
        assert U.dtype == torch.float64
        err = float((U - U_stock).norm().item() / U_stock.norm().item())
        assert err < 1e-8, f"mode={mode} ill-conditioned err={err}"


@_mark_parametrize("mode", HINV_MODES)
def test_hinv_chol_planted_fault_non_spd_red(mode: str):
    """Planted fault control: non-SPD Hessian MUST raise HessianError in every mode (no silent extra damping)."""
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    H_bad = torch.eye(1024, dtype=torch.float64, device=dev)
    H_bad[300, 300] = -0.25
    _expect_raises(HessianError, hinv_chol, H_bad, "planted-non-spd", mode=mode)


@_mark_parametrize("mode", HINV_MODES)
def test_hinv_chol_planted_fault_nan_red(mode: str):
    """Planted fault control: NaN Hessian MUST raise HessianError in every mode."""
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    H_nan = torch.eye(256, dtype=torch.float64, device=dev)
    H_nan[10, 20] = float("nan")
    _expect_raises(HessianError, hinv_chol, H_nan, "planted-nan", mode=mode)


def test_invalid_env_modes_refused(monkeypatch=None):
    H = _make_spd(64, seed=1)
    prev_h = os.environ.get("FITQ_HINV_MODE")
    prev_s = os.environ.get("FITQ_SYRK")
    try:
        for bad_mode in ("bogus_mode", "mixed", "fp32_eq"):
            os.environ["FITQ_HINV_MODE"] = bad_mode
            _expect_raises(ValueError, hinv_chol, H)
        os.environ.pop("FITQ_HINV_MODE", None)
        os.environ["FITQ_SYRK"] = "bogus_syrk"
        _expect_raises(ValueError, syrk_gram, torch.randn(16, 16))
    finally:
        if prev_h is None:
            os.environ.pop("FITQ_HINV_MODE", None)
        else:
            os.environ["FITQ_HINV_MODE"] = prev_h
        if prev_s is None:
            os.environ.pop("FITQ_SYRK", None)
        else:
            os.environ["FITQ_SYRK"] = prev_s


def test_ldlq_end_to_end_parity():
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    n_out, n_in = 256, 1024
    g = torch.Generator(device="cpu").manual_seed(9)
    W = torch.randn(n_out, n_in, generator=g, dtype=torch.float32).to(dev)
    H = _make_spd(n_in, seed=11, device=dev).float()

    def _run(mode: str):
        import fitq.convert.rounding as rmod

        orig = rmod.hinv_chol
        rmod.hinv_chol = lambda mat, what="H": orig(mat, what, mode=mode)
        try:
            q = Plain8Quantizer("test")
            Q = ldlq(W, H, q, damp=0.01, lazy=128, what="test")
            return Q, proxy_error(W, Q, H)
        finally:
            rmod.hinv_chol = orig

    Q_st, p_st = _run("stock")
    Q_1p, p_1p = _run("fp64")
    Q_au, p_au = _run("auto")
    assert torch.equal(Q_st, Q_1p) or abs(p_1p - p_st) / max(p_st, 1e-30) < 1e-7
    assert torch.equal(Q_1p, Q_au)


@_mark_skipif(not (torch.cuda.is_available() and _TRITON_OK), reason="CUDA + Triton required")
@_mark_parametrize("dtype", [torch.float32, torch.bfloat16])
@_mark_parametrize("N,D", [(1000, 512), (2048, 1024), (2048, 1536), (4096, 2048)])
def test_triton_syrk_cuda_parity_and_symmetry(dtype: torch.dtype, N: int, D: int):
    if hasattr(torch.backends.cuda.matmul, "fp32_precision"):
        torch.backends.cuda.matmul.fp32_precision = "ieee"
    dev = torch.device("cuda:0")
    torch.manual_seed(123)
    X = torch.randn(N, D, device=dev, dtype=torch.float32).to(dtype)
    H_ref = X.double().T @ X.double()
    ref_max = float(H_ref.abs().max().item())

    H_sym = triton_syrk(X, layout="sym")
    assert H_sym.shape == (D, D) and H_sym.dtype == torch.float32
    assert float((H_sym - H_sym.T).abs().max().item()) == 0.0
    rel = float((H_sym.double() - H_ref).abs().max().item()) / max(ref_max, 1e-30)
    tol = 1e-5 if dtype == torch.float32 else 2e-4
    assert rel < tol, f"dtype={dtype} N={N} D={D} rel={rel} >= {tol}"

    # Verify in-place FP64 accumulation layout
    acc = torch.zeros((D, D), dtype=torch.float64, device=dev)
    triton_syrk(X, out=acc, layout="acc_fp64")
    rel_acc = float((acc - H_ref).abs().max().item()) / max(ref_max, 1e-30)
    assert rel_acc < tol

    # Verify syrk_gram dispatch in all modes
    for m in SYRK_MODES:
        Hg = syrk_gram(X, mode=m)
        assert Hg.shape == (D, D) and Hg.dtype == torch.float32
        rel_g = float((Hg.double() - H_ref).abs().max().item()) / max(ref_max, 1e-30)
        assert rel_g < tol


def _run_standalone() -> int:
    passed = 0
    controls_red = 0
    cases = []
    for n in (128, 256, 1024, 1536):
        cases.append((f"hinv_modes_parity[{n}]", False, lambda n=n: test_hinv_chol_modes_parity(n)))
    cases.append(("hinv_batched_parity", False, test_hinv_chol_batched_parity))
    cases.append(("hinv_ill_conditioned_exact_fp64", False, test_hinv_chol_ill_conditioned_exact_fp64))
    for mode in HINV_MODES:
        cases.append((f"planted_non_spd_RED[{mode}]", True, lambda m=mode: test_hinv_chol_planted_fault_non_spd_red(m)))
        cases.append((f"planted_nan_RED[{mode}]", True, lambda m=mode: test_hinv_chol_planted_fault_nan_red(m)))
    cases.append(("planted_invalid_env_RED", True, test_invalid_env_modes_refused))
    cases.append(("ldlq_end_to_end_parity", False, test_ldlq_end_to_end_parity))
    if torch.cuda.is_available() and _TRITON_OK:
        for dt in (torch.float32, torch.bfloat16):
            for N, D in ((1000, 512), (2048, 1024), (2048, 1536), (4096, 2048)):
                cases.append((f"triton_syrk[{dt},{N}x{D}]", False, lambda dt=dt, N=N, D=D: test_triton_syrk_cuda_parity_and_symmetry(dt, N, D)))

    for name, is_ctrl, fn in cases:
        fn()
        passed += 1
        if is_ctrl:
            controls_red += 1
        print(f"  PASS: {name}")
    total_ctrl = sum(1 for _, c, _ in cases if c)
    print(f"SUMMARY: {passed}/{len(cases)} PASS, {controls_red}/{total_ctrl} planted fault controls RED")
    return 0


if __name__ == "__main__":
    sys.exit(_run_standalone())

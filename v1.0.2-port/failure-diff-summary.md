# Failure diff — v1.0.2 baseline vs PR-#20-port tree (CPU-only suite runs)

Both runs used the same command and environment (see README.md) on the same machine.
The failure lists (`grep '^FAILED'` of each full-suite log) are byte-identical:
`diff v102t-failures.txt v102pr-failures.txt` is empty. 10 failures in both,
falling into two causes:

## 1. Nine CUDA-gated tests (identical in baseline and patched)

```
E   RuntimeError: CUDA toolkit not found: set CUDA_HOME, ensure nvcc is on PATH,
    or install CUDA under /usr/local/cuda
```

These tests build and run the CUDA encoding extensions. The evaluation
environment here is deliberately CPU-only (`CUDA_VISIBLE_DEVICES=""`, no nvcc),
so they cannot pass in it by design. The patch neither adds nor removes any of
them — the same 9 fail in the baseline run.

## 2. One float-tolerance failure in test_eval (pre-existing)

```
tests/test_eval.py::test_eval_kl_mask_auto_vs_off_think_window_fallback_and_sharding
E   AssertionError: assert {'kl_mean': 5...1199e-06, ...} == {'kl_mean': 5...1138e-06, ...}
E   Differing items:
E   {'delta_ppl': -0.030467480329093632} != {'delta_ppl': -0.030459067315803168}
E   {'rev_kl_mean': 5.488251165645359e-07} != {'rev_kl_mean': 5.306016017096871e-07}
```

An exact-dict comparison of eval metrics where several float fields
(`delta_ppl`, `rev_kl_mean`, `rev_kl_macro_mean`, `ppl_orig`, `kl_p95`,
`domain_macro_kl_mean`) differ in trailing digits — a float-tolerance gap in the
metrics comparison on this environment's CPU kernel path. Identical in the
baseline run, i.e. pre-existing and not introduced by the port.

# _AttnMemo lifetime in the sensitivity sweep: repro data

Supporting data for the PR "fix(budget): release _AttnMemo with its layer in the sensitivity sweep".

## Trees tested

| Label | Commit | Description |
|---|---|---|
| v1.0.3 stock | e9345aa | Morrowmake/fitq v1.0.3 |
| v1.0.3 fixed | 50848e3 | e9345aa + the 5-line fix |
| main stock | 5c79229 | Morrowmake/fitq main at the time of testing |
| main fixed | cb30295 | 5c79229 + the same 5-line fix (PR head) |

## Files

- `repro_attnmemo.py`: the repro script. CPU only.
- `output/repro-gc-<tree>-<commit>.txt`: default mode (`gc.collect()` before each count).
- `output/repro-nogc-<tree>-<commit>.txt`: `--no-gc` mode (cyclic collector disabled, `_free_mem` a no-op; reference counting only).
- `output/pytest-<tree>-<commit>.txt`: tail of the unit-test run (v1.0.3 stock, v1.0.3 fixed, main fixed).
  Absolute paths in the warning lines were shortened to `./` and `.venv/`; the content is otherwise unmodified.

## What the script measures

It runs `run_auto_sensitivity(device="cpu")` on the synthetic Qwen3-MoE model from `tests/test_auto_sens_waves.py`
in three configurations that together reach the five sweep loops that create an `_AttnMemo`:

- A: non-looped, no clean cache (fused `layer` loop)
- B: non-looped, 12 layers, clean cache, `shard="2/3"`, `stream_wave_size=2` (standalone `iso_layer` loop and `_run_nl_wave`)
- C: looped/history, clean cache, `shard="0/2"`, `stream_wave_size=2` (looped `iso_layer` and `wave N probe` loops, plus the propagation pass)

It wraps `arch.build_layer`. At each build it counts the expert modules from earlier builds that are still alive,
their parameter bytes, and the build site (line in `auto_sensitivity.py`) that created them. Every sweep loop deletes
its layer before the next build, so any module counted here is one that should already have been freed.

Columns per build site: builds | builds that ran while an earlier build's expert module was alive | max alive |
max alive expert param bytes | build sites the alive modules came from.

## Summary

| Tree | default mode | `--no-gc` |
|---|---|---|
| v1.0.3 stock (e9345aa) | 144/147 | 144/147 |
| v1.0.3 fixed (50848e3) | 0/147 | 0/147 |
| main stock (5c79229) | 144/147 | 144/147 |
| main fixed (cb30295) | 0/147 | 0/147 |

Values are layer builds that ran while an earlier layer's expert module was still alive.

## Commands

Environment: Linux, Python 3.12, torch 2.15.0+cpu, CUDA hidden.

```
git clone https://github.com/Morrowmake/fitq.git && cd fitq
python -m venv .venv && . .venv/bin/activate
pip install --index-url https://download.pytorch.org/whl/cpu torch
pip install numpy safetensors pytest xxhash "transformers>=4.45,<6" huggingface_hub

cp /path/to/repro_attnmemo.py .        # must run from the repo root (imports tests.test_auto_sens_waves)

git checkout 5c79229                   # or e9345aa
python repro_attnmemo.py
python repro_attnmemo.py --no-gc

git checkout <fixed commit>            # cb30295 or 50848e3
python repro_attnmemo.py
python repro_attnmemo.py --no-gc

CUDA_VISIBLE_DEVICES= python -m pytest -q -p no:cacheprovider \
  tests/test_auto_sens_waves.py tests/test_alloc_v2_routed_energy.py tests/test_arch_plugin_contract.py \
  tests/test_hardening_invariants.py tests/test_hout_sens_io_fast.py tests/test_sens_2pt_fp32.py \
  tests/test_varlen_consumer_hooks.py tests/test_wave1_stages_speedups.py tests/test_calib_sens_v102_fixes.py \
  tests/test_expert_offload.py
```

The two `test_expert_offload.py` failures in every tree are `RuntimeError: CUDA toolkit not found`; they need nvcc
and are unrelated to this change.

## GPU observation

Observed on a 64 GB sm_80 card with GLM-5.3-Flash before the fix: the previous layer's fp32 experts (27 GiB) were
still allocated while the next layer was built, `--offload-experts auto` saw 31.8 GiB free instead of about 59 GiB,
put the next layer's experts in host RAM (+27 GiB), and the run went out of memory.

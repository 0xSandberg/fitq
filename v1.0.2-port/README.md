# PR #20 v1.0.2 port — repro data (suite, new tests, failure diff)

Exported 2026-12-10. Base tree: fitq v1.0.2 (`e89c43d`). Patch under test:
`v102-port.patch` (sha256 fa84de91…90fb, +312/−21, 17 files) applied on top of
v1.0.2. Runs are CPU-only (no GPU involved).

## Environment

- python 3.12.16 (venv)
- torch 2.15.0+cu132 (CPU execution; CUDA_VISIBLE_DEVICES="")
- transformers 5.27.0
- full package list: `v102t-pip.log`

## Commands

Baseline tree = pristine v1.0.2 at `e89c43d` (`v102t-*` files);
patched tree = v1.0.2 + `v102-port.patch` (`v102pr-*` files). In both cases,
from the tree root:

```
CUDA_VISIBLE_DEVICES="" nice -n 19 <venv>/bin/python -m pytest tests/ \
    -q --no-header --import-mode=importlib  2>&1 | tee <name>.log
grep '^FAILED' <name>.log > <name>-failures.txt
```

New tests only, on the patched tree:

```
CUDA_VISIBLE_DEVICES="" nice -n 19 <venv>/bin/python -m pytest \
    tests/test_expert_source_names.py tests/test_expert_upload_behavior.py \
    -q --no-header --import-mode=importlib  2>&1 | tee v102pr-tests.log
```

Failure-diff method: `diff v102t-failures.txt v102pr-failures.txt` (empty output
= identical failure lists); causes read from the `E` blocks of the suite logs
(see failure-diff-summary.md).

## Results

| file | tree | result |
|---|---|---|
| v102t-suite.log | baseline | 10 failed, 346 passed, 30 skipped in 260.11s |
| v102pr-suite.log | patched | 10 failed, 352 passed, 36 skipped in 264.67s |
| v102pr-tests.log | patched | 6 passed, 6 skipped in 1.84s |

The +6 passed / +6 skipped are exactly the port's new tests; the 10 failures are
identical to baseline in name and cause (failure-diff-summary.md).

## Scrub conventions

Host-specific paths were replaced: the working root is written as `<work>`, and
pytest tmp roots as `pytest-of-user`. An identifier scan for the substring
"lease" hits only "Ple**ase**" inside an upstream transformers warning
("[transformers] You are using a model of type … to instantiate a model of type
``. This may be expected … can yield errors. Please verify that the checkpoint
is compatible …") — retained as-is, no infra information. `raw/` holds the
pre-scrub originals for audit only; it contains host paths and is not part of
the publishable set.

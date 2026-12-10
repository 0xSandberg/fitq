# Evidence export — `convert: --expert-source mmap` PR

Scrubbed per the agreed rules: no host names, no home paths (`<work>` = working root,
`<src>` = model source), no lease/infra/agent names, no internal arm codes in file names
(the arm-code ↔ directory map is in run-manifest.md). GPU named plainly: RTX 3090 (sm_86).

Start with **run-manifest.md** — every run's tree, exact argv, wall time and Weights SHA.

## single-process-qwen4/ — one-layer Qwen4-35B ladder (a) + final-patch receipt (RTX 3090)

Per-arm directory (default-copy/, always-copy/, always-mmap/, final-patch-mmap/):
- `verify-receipt.txt` — fitq verify PASS receipt: per-tensor payload hash counts, Weights SHA-256.
- `weights-sha-line.txt` — the Weights SHA-256 line alone (the identity gate).
- `hash-log.txt` — transcribed gate record: per-tensor hashes and the gate outcome (ladder arms).
- `rss-log.csv` — `epoch MemAvailable_KiB summed_RSS_KiB`, sampled every 20 s.
- `gpu-clock-log.csv` — nvidia-smi 1 Hz: timestamp, SM clock, power, temp, mem used, util.
- `clock-line.txt` — clock-log header + first + last row.
- `mapped-lines.txt` (always-mmap) — the per-layer `expert-source mmap: layer N: mapped K expert tensors` log lines (direct evidence mmap really served the experts).
- final-patch-mmap/ has the same receipt set (verify, weights-sha, rss, clock, mapped-lines, run log) from the FINAL-patch tree run: rc=0, wall 9,311 s, Weights SHA e0006b59…60cb4 == baseline, mapped lines all layers 0–39 (2 tensors, 1.50 GiB each).

## tiny-ergo/ — the 4-layer synthetic Ergo pair (mismatch investigation → fix → receipts)

Five phase directories in fix order (1-prefix-mismatch → 5-final-tree-green-solo), each with
per-arm subdirs (copy/, mmap/ or copy/, mmap-run1/, mmap-run2/ for the determinism phases):
- `verify-receipt.txt`, `weights-sha.txt`, `weights-sha-line.txt` — as above (116/116 payload hashes, 237,568 FP16 scales finite per arm).
- `mapped-lines.txt` (mmap arms) — layers 1-3 each `mapped 2 expert tensors, 0.25 GiB`; the copy arms show zero such lines.
- `rss-log.csv` (10 s), `gpu-clock-log.csv` (1 Hz), `clock-line.txt`.
- `run-log.txt` — full conversion log (scrubbed paths).
- `names-selftest.txt` (phase level) — the mm_names-non-empty unit test on that phase's tree.

- `generator/` — `gen_tiny_ergo.py` (checkpoint generator), `widthmap-tiny.json`,
  `generator-argv-and-env.md` (generation call, side-file shas, per-arm env),
  `arm-runner-code.sh` (per-arm runner code, comments stripped for scrubbing).
- `stride-check/` — `stride_check.py` + its output: CPU-only reproduction, on the real tiny
  checkpoint bytes, of what mmap serves (transposed views) vs copy (contiguous), the tap's
  list-indexed staging, and `.to(device)`-equivalent stride preservation — the core of the
  root-cause proof (see the PR's re-audit note).

## tests/ — the two new tests plus the existing-suite differential

- `final-tree-selftest-names.txt` — mm_names-non-empty test on the final-patch tree: 2 passed, 5 skipped.
- `final-tree-behavioral.txt` — the new behavioral test on the final-patch tree: 3 passed.
- `red-pre-helper-tree-behavioral.txt` — the same behavioral test against a pre-helper tree: collection error (RED, as designed).
- `final-tree-selftest-names-at-fp2-start.txt`, `final-tree-behavioral-at-fp2-start.txt` — both tests re-verified at the start of the final-patch Qwen4 run (tree-sanity gate).
- `full-suite-main.txt`, `full-suite-final-tree.txt`, `full-suite-diff-summary.md` — the full tests/ dir (CPU-only) on main 0652918 vs the final-patch tree: same 9 pre-existing failures on both, zero differing tests; the patched tree additionally runs its 2 new test files (10 tests, all green) — counts reconcile exactly, see the summary.

## Reproducing

- Checkpoint generation + per-arm argv + env: `run-manifest.md` and `tiny-ergo/generator/generator-argv-and-env.md`.
- Identity check: `python -m fitq.verify <out-dir>` — read the `Weights SHA-256:` line (NOT the
  model file sha printed above it).
- Unit tests: `PYTHONPATH=<tree> python -m pytest <tree>/tests -q --no-header --import-mode=importlib`
  (the two PR tests: `tests/test_expert_source_names.py`, `tests/test_expert_upload_behavior.py`).
- Stride check: `python stride_check.py` (CPU-only; set the tiny checkpoint dir inside the script).
- `multiprocess-ergo/` (6-process Ergo, PSS/shared-page evidence) is provided separately.

## multiprocess-ergo/

Real Ergo (1.1T, bf16 source), `--layers 1`, one lead plus 5 `--worker` processes on 8x CMP 170HX (sm_80, 64 GB, PCIe Gen2 x16), 376 GiB host RAM, `--offload-experts always`. Built from a tree with the folded patch, before the `expert_to_device` helper.

- `a.mem.csv`: `--expert-source copy`. `b3.mem.csv`: `--expert-source mmap`. Columns per driver PID: `a` = RssAnon kB, `f` = RssFile kB, `s` = smaps_rollup Anonymous kB; `avail_kb` = MemAvailable; `g0..g7` = per-card MiB. 2 s sampling.
- `arm-a-cmdlines.txt`, `arm-b3-cmdlines.txt`: the six driver command lines per run (paths replaced with `<data>`).
- `arm-a.done`, `arm-b3.done`: the Weights SHA-256 from `fitq verify` for each run (equal).
- Another job shared the host during the copy run, so wall time and MemAvailable are not comparable between the two files; per-PID RssAnon is.

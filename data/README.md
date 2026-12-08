# Ergo multi-GPU conversion memory: raw data

Branch: `data/ergo-multigpu-memory-20261208` on `0xSandberg/fitq`. This data backs the issues and PRs on `Morrowmake/fitq` about Ergo multi-GPU conversion memory.

## Setup

- Hardware: 8× CMP 170HX (64 GB, sm_80; PyTorch reports 63.40 GiB), 386 GB host RAM. One driver process per card.
- Model: Ergo bf16 (65 shards, ~2.06 TB). Hidden 8192, 256 un-gated routed experts with intermediate 4096.
- Code: fitq v1.0.1 (b2f7e38) plus small env-gated patches.
  - Two of them are not proposed upstream: host staging kept pageable, and serial dense rounding. Neither touches `round_experts` or `capture.py`.
  - The others are the gc / mem-log patch (0101), the load lock (0102) and an earlier fused-blend variant of 0103 (`Rg.addcmul_`), applied as noted per run.

## Commands

Lead (card 0):

```
python -m fitq.convert.driver --model <Ergo-bf16> --text <calib dir from the plan's ingest stage> \
  --bits 4 --format 1.0 --out <out> --work <out>.work --device cuda:0 --threads 6 --calib-bs 8 \
  --rounding onesided --protect auto --head plain8 --vision int8row --mtp packed4 \
  --quality-rows 0 --defer-work-cleanup --capture-spill --coverage auto --moe-cover-cap 2 --moe-cover-n 16384 \
  --width-map <2.75 bpw width map> --embedding exact --tap-chunk 16 --allow-lowbit --offload-experts always \
  --expert-workers --capture-shards 1 --pipeline 1 --lead-claim-idle-min 0 --lead-claim-grace-min 0
```

Workers (cards 1-5): the same arguments, plus `--worker --capture-shards 1` in place of the lead-only flags.

Environment: `FITQ_GC_EACH_TAP=1 FITQ_MEM_LOG=1 FITQ_EXPERT_LOAD_LOCK=<work>/expert-load.lock PYTORCH_CUDA_ALLOC_CONF=garbage_collection_threshold:0.85 CUBLAS_WORKSPACE_CONFIG=:4096:8`.

`--offload-experts` was varied as noted per file.

## Files

| file | what |
|---|---|
| `logs/worker-{1,2,3}-mem-tap.log` | Runs that reached a second tap group. They show the `mem tap` allocated lines (from the gc / mem-log patch, 0101), the `[hess-peak]` lines (from a logging hunk that is not offered upstream) and the `hinv_chol` fallback plus OOM traceback. A tap id is the first expert of the group the process claimed, not a sequence number: each process did exactly one group before t0096. |
| `logs/lead-mem-tap-before-after.txt` | Lead process, Ergo layer 1, allocated after the tap and the `expert_hessians` peak, before and after the release-group change (0001), same config. |
| `logs/lead-offload-auto-oom.log` | `--offload-experts auto`: no offload line, then an OOM at capture.py:767. The header explains the interleaved second process. |
| `logs/worker-1-offload-never-oom.log` | `--offload-experts never`, worker alone: the same OOM site. |
| `logs/lead-lock-wait.log` | `[expert-load-lock]` wait lines. |
| `csv/gpu-mem-used-2s.csv` | Every 2 s: `memory.used` MiB for cards 0-7 (`g0..g7`) and host MemAvailable in kB. `ts` is unix seconds. |
| `csv/process-rss-2s.csv` | Every 2 s: RSS in kB of the lead and workers 1-5. |
| `csv/gpu-sampler-10s.csv` | Every 10 s: per-card util, memory, power and clock. On `host` rows, the last column is host used RAM in MB. |
| `cpu-tests/` | CPU runs for the PRs: the new test, record sha256 before and after, `expert_hessians` bit-equality, the upstream suite per branch, `git apply --check` on a fresh clone, and the ingest no-op. |
| `cuda-tests/` | Tiny Ergo conversion on one CMP 170HX (40 GB, sm_80), five runs with the same arguments: main, each PR alone, and all three stacked. Weights sha256, `fitq verify` output and the conversion logs. See `cuda-tests/README.md`. |
| `older-tree/gc-per-tap-ba9646c.txt` | The same gc-per-tap-group line on ba9646c plus local memory patches (one 24 GB card, 2-expert batches): objects collected and allocated memory before and after. |

## Events (UTC, 2026-12-08)

| time | unix | event | source |
|---|---|---|---|
| 14:24:39 | 1796739879 | lead (`auto`) card 0 at 64779 MiB; OOM at capture.py:767 | gpu-mem-used-2s, lead-offload-auto-oom.log |
| 14:43:28-14:43:59 | | 8 processes with `always`: host used 233 → 371 GB, then a kernel OOM kill | gpu-sampler-10s (host rows) |
| 14:56:50-14:57:25 | 1796741810-1796741845 | trunk start, 8 processes: MemAvailable 362 → 45 GiB | gpu-mem-used-2s |
| 15:58:00-15:58:20 | 1796745470-1796745500 | layer 1→2 boundary, 6 processes, lock around materialization only: MemAvailable 181 → 34 GiB, summed RSS 208 → 337 GB | gpu-mem-used-2s, process-rss-2s |
| 17:01:44-17:03:16 | | worker cards 1-3 peak at 64.2 GiB late in layer 1 (before 0103) | gpu-mem-used-2s |
| 18:02:27-18:02:55 | 1796752947- | worker cards 2-3 at 64242-64244 MiB; worker 2 OOM at rounding.py:189 | gpu-mem-used-2s, worker-2-mem-tap.log |

## Derivations

- Retention per tap group: 48.14 − 23.55 = 24.59 GiB. This is the same on workers 1-3 and on both runs of workers 2 and 3.
- Accounted set (C 16, fp32), 23 GiB in total:
  - up: `Hq` [16,8192,8192] 4 GiB, `R` 4 GiB, Item `H` 16 × 256 MiB = 4 GiB, Item `W` 16 × 128 MiB = 2 GiB, `Ws` 2 GiB;
  - down: `Hq` 1 GiB, `R` 1 GiB, `H` 1 GiB, `W` 2 GiB, `Ws` 2 GiB.
- Tap working set per group: fp64 `R` 8 GiB + `Rd` 2 GiB + `Ad` 2 GiB, plus fp32 results 4 + 1 + 1 GiB, which is 18 GiB = 12 · C · (D² + 2·I²) bytes.
- `expert_hessians` gate_up peak on main: five [16, 8192, 8192] fp32 buffers = 20 GiB. With PR 0103 it is two, plus one [8192, 8192] slice = 8.25 GiB.

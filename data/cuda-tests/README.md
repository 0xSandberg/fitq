# Tiny Ergo conversion on a card

One CMP 170HX (40 GB, sm_80), driver 615.71.09, torch 2.15.0+cu132, Python 3.12. Fresh clone of main b2f7e38, one tree per run. Model: the synthetic 4-layer Ergo (16 routed experts per part, 2.6 GB bf16) with its calibration tokens and a tiny width map.

Five runs, same arguments and environment (`cardcheck.sh`); `runmod.py` only adds a `torch.cuda.max_memory_allocated()` line at exit.

| run | tree | extra env | exit | `fitq verify` | weights sha256 | max allocated |
|---|---|---|---|---|---|---|
| main | main | | 0 | PASS | bf35f46e…a7f94 | 5.907 GiB |
| ret | main + 0001 (release group) | | 0 | PASS | bf35f46e…a7f94 | 5.907 GiB |
| p0103 | main + 0103 (in-place blend) | | 0 | PASS | bf35f46e…a7f94 | 5.907 GiB |
| p0101 | main + 0101 (gc / mem log) | | 0 | PASS | bf35f46e…a7f94 | 5.907 GiB |
| all | main + 0001 + 0103 + 0101 | `FITQ_GC_EACH_TAP=1 FITQ_MEM_LOG=1` | 0 | PASS | bf35f46e…a7f94 | 5.907 GiB |

Full weights sha256: `bf35f46e5d2daff14475ebcbee4f451f1612b0b3c93aede024e1e4b5d49a7f94`. The whole-file sha256 differs per run; the weights sha256 is the one `fitq verify` reports for the tensor payloads.

Only the `all` run prints `mem tap` lines (3), which shows the env reached the driver. The tiny model has one 16-expert tap group per layer, so it checks that outputs are unchanged, not the memory saving; max allocated is the same in all five runs.

Files: `logs/<run>.log` (conversion log, with the tree's `git diff --stat` at the top), `logs/<run>.verify`, `logs/summary.txt`.

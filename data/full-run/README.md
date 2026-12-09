# Full Ergo run, layers 1-38: host memory and layer-load lock waits

Run: Ergo, fitq v1.0.1 (b2f7e38) plus the patches listed in `data/README.md`. One lead and five `--worker` processes,
each on its own CMP 170HX (64 GB, sm_80), `--offload-experts always`, `--tap-chunk 16`, 376 GiB host RAM, two of the
eight cards idle. Layer loads are serialised with the optional `FITQ_EXPERT_LOAD_LOCK` workaround
(`data/patches/0102-ergo-expert-load-lock.patch`).

## lock-waits.csv

One row per lock acquisition: `process,layer,wait_s`. The lead acquires the lock twice per layer, and each worker
acquires it once per layer. Worker summary over layers 1-38: 190 acquisitions, mean wait 145.4 s, max 255.6 s.

## Peak resident memory per process (sampled every 2 s over the run)

| process | peak RSS (GiB) |
|---|---|
| lead | 114.7 |
| worker 1-5 | 65.7 / 66.6 / 67.4 / 66.6 / 66.3 |

MemAvailable over the run (2 s samples, 37,280 of them): min 83.8 GiB, mean 130.5 GiB, of 376 GiB total.
At one point AnonPages (255.8 GiB) equalled the six processes' private memory. Shmem was 0.1 GiB and the slab
3.7 GiB, so the host memory is almost all per-process anonymous copies.

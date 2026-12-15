# Data: offload — tap working-set term conditional on expert taps existing

Raw measurement for the `offload-tap-conditional` branch (the `expert_taps_alloc`
planner signal). Measured on the two patched code trees below; nothing here is needed
to evaluate the change itself — `tests/test_offload_tap_conditional.py` on the branch
reproduces the arms in-process.

## Fixture

No model: the probe drives `FamilyAdapter._plan_layer_offload` directly on meta-device
tensors at DeepSeek-V4.1 production dims (E=424 routed experts, D=5120, I=2304; dense
raw 2.5 GiB/layer) with `_offload_free_vram_override` faking an empty 64 GB card
(10 GiB planner headroom → 54 GiB usable). Expected arithmetic:

- need(taps counted) = experts 27.95 + dense 2.50 + tap[64] 26.64 = **57.09 GiB > 54 → trigger**
- need(taps off) = **30.45 GiB → no trigger**

## Trees and commands

Both trees = pristine base + the branch's code commit (git apply):

| tree | base | patched-file pins |
|------|------|-------------------|
| main | main @ 6d336d2 | base.py 6b832641…, hout.py b392aac0…, hout_run.py 1cb1e3e6…, driver.py 2c7ccbc4… |
| v1.0.5 | 9e323f82 | base.py 7c7f06b9…, hout.py 0c5adaa5…, hout_run.py 1cb1e3e6… (same file both trees), driver.py 21ce9fb5… |

```
git apply tap-bytes-conditional.diff          # per tree
CUDA_VISIBLE_DEVICES="" python gate.py --tree <tree> --variant main|v105 --out report.json
```

Gate script sha256 `d2b601e1d5bb7d07c691fbd69b246873e75969f590ca6021974df49ddabb44d7`
(fix2: binds a truthy captured-list append as `offload_log` — an empty list is falsy so
the planner printed instead of appending — and builds down_proj as fitq's [E, D, I];
the first execution failed rc 2 on BOTH variants from those two script bugs alone,
which is also how the gate proves it detects an unpatched tree's behavior).

## Results (both trees PASS rc 0)

| arm | setting | trigger | tap term | offload set |
|-----|---------|---------|----------|-------------|
| A1 stock-default | flag None | YES | 26.64 GiB | {gate_up, down}, chunk 48 |
| A2 taps-off | flag False | no | — | {} |
| A3 taps-on | flag True | YES | 26.64 GiB | {gate_up, down}, chunk 48 |
| A4 explicit tap_chunk=0 | flag None, chunk 0 | no | — | {} |

The `[offload-experts]` reason line parses with the exact planner terms (A1/A3: "auto:
experts+dense+tap 57.09 GiB (experts 27.95 + dense 2.50 + tap[64] 26.64) > usable VRAM
54.00 GiB (free 64.00 GiB)"). Raw runner receipts are not reproduced here; this README
carries every measured number.

## Full-suite delta (torch venv, both trees)

pristine: 13 failed / 526 passed / 65 skipped — patched main: **identical** (13/526/65),
failure-set diff empty. Zero new failures.

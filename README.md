# Data: sens — keep packed expert sources file-backed instead of anonymous copies

Raw measurement and derivation for the file-backed expert-source change
(`sens-fb-expert-source` branch).

## Fixture

Ergo-family synthetic model, `mxfp4=True` variant (packed block-FP experts; 2 layers,
layer 0 dense + layer 1 MoE with 8 experts top-2), seed 42, ~0.5 MB. Calibration packed
from synthetic text at 32 rows × seq-len 128. All arms `--device cpu`, seed 0.

## Arms

| arm | `FITQ_SENS_EXPERT_SOURCE` | code tree | expected behavior |
|-----|---------------------------|-----------|-------------------|
| A0-clean | (unset) | pristine (pre-change) | silent; stock anonymous copies |
| A1-auto  | `auto`    | patched | file-backed where the source is memmappable |
| A2-force | `force`   | patched | file-backed + in-place stand-ins + chunked q-cache spill |
| A3-off   | `off`     | patched | silent; stock anonymous copies |

## Gates (all PASS — see `task094-report.scrubbed.json`)

- **G1**: every arm exits 0.
- **G2 (the bit-transparency proof)**: `sensitivity.json` byte-identical across all four
  arms, sha `4b17218fdecf53c6e7e8a9b2fd5f1295931ba16cf5cd3412bb3768056d9b96e8`.
  Swapping the anonymous numpy copies for read-only memmaps of the same packed regions
  changes no output byte — not vs the stock path (A0/A3), not between auto and force.
- **G3**: arms A0/A3 print no `sens-expert-src` lines; A1 announces `mode auto`,
  A2 announces `mode force`.
- **G5 (structural)**: the only source-carrying layer is L1 (L0 is dense); it reports
  `src_tensors=2`, `src_anon_bytes=0`, `src_file_bytes=34816` on BOTH A1 and A2 —
  the anonymous copy is structurally gone, not merely smaller.

Per-layer RssAnon (KiB, tiny model — noise-dominated, shown for completeness):
A1 L0 163632 → L1 180456; A2 L0 158344 → L1 176840; rssfile L0→L1 +~9.1 MB
(page cache for the mapped regions).

## Commands

```bash
# 1. build the fixture (pristine fitq source tree on PYTHONPATH)
python check-sens-expert-src-v105.py --make-fixture <DIR> --fitq-clean <FITQ_SRC> --mxfp4

# 2. run the four arms (builds the patched tree itself via git apply of the patch,
#    pins tree hashes, packs calibration, runs arms, writes report.json)
python check-sens-expert-src-v105.py \
  --fitq-clean <FITQ_SRC> --fitq-patched <PATCHED_DIR> \
  --patch sens-expert-src-v105-fb.diff \
  --model <DIR> --text <CALIB.txt> --out <OUT> --rows 32 --seq-len 128 --mxfp4
```

The same gates ship as a pytest in the PR (`tests/test_sens_filebacked_experts.py`),
self-contained: it builds the fixture, regenerates the tokenizer from its own calib
text, packs, runs the four arms as subprocesses and asserts G1/G2/G3/G5.

## Disclosure

- The measured run used the same machinery on fitq **v1.0.5** (patch sha
  `37c966044c06393ee851b29ffbffb050ee1d60e0bd377c635bb047572984aa30`, `tree_eol=LF`),
  before the budget-module refactor. The PR carries the identical machinery rebased
  onto main 6d336d2 (`fitq/budget/sens_clean.py` + `probe_math.py` +
  `auto_sensitivity.py`), compile-checked, with a round-trip proof: `git apply` of the
  PR diff to pristine main reproduces the edited tree byte-identically. The invariant
  under test (G2 byte-equality across modes) is unaffected by the refactor path.
- The tokenizer was regenerated for the fixture (WordLevel, vocab 60 of cfg 128) —
  disclosed, deterministic, identical for every arm.
- Paths in `task094-report.scrubbed.json` are scrubbed to `<scratch>`.

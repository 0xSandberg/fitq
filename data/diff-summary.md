# Conversion-level diff: main vs patched (`__syncwarp()` fix)

Full one-layer Qwen4-35B conversion (`fitq convert --layers 1 --bits 3 --seed 0 …`,
same GPU (one RTX 3090, sm_86), same recorded inputs: recorded calibration text and `--round-from` recorded
plan). Main = pristine tree + pristine `hx_pmfast32` build; patched = pristine tree +
patched `hx_pmfast32` build (the one-hunk `__syncwarp()` fix). Both runs completed
normally (rc=0) and pass `fitq verify` (PASS receipt, 930 tensors, all scales finite).

**Result: the fix changes no model bytes.**

- All 930 per-tensor payload hashes recorded in the container headers are identical
  main vs patched (0 tensors differ).
- Whole-file **Weights SHA-256** is identical on both sides:
  `e0006b59ec76d64ae4ed48cdffd51654a8b4f5d64d4a621c3125ce8b60d60cb4`.
- `fitq_stats.json` (fitq's per-tensor reconstruction-error stats, 524 entries) is
  byte-identical between the two runs.
- Main is deterministic: an independent second main run reproduced the identical
  `model.fitq` file sha256 (`93807024…889d`); the patched run gives `79d34281…fc08b`.

## Where the file-hash difference comes from

The `model.fitq` container hash differs only in recorded header provenance. A recursive
walk of the output header finds exactly three differing leaf fields (plus the signature
fields derived from them):

| header field | main | patched | why it differs |
|---|---|---|---|
| `meta.hout.manifest.row_chunk` | 28 | 22 | auto-selected rows-per-chunk, recorded as "how it ran"; chunking does not affect the result (fitq's own source comment) |
| `meta.signature_inputs.kernels.hx_pmfast32` | `96713d59…045e` | `7c7f5aa2…3797` | hash of the encoder extension build that ran (pristine vs patched) |
| `meta.signature_inputs.package.sha256` | `566c15d6…d186` | `faefa112…63a8` | package hash |

`meta.signature` and `meta.signature_sha256` are derived from `signature_inputs` and
follow them. `meta.tensors` (all 930 entries) is identical.

## Method

- Per-tensor comparison: `meta.tensor_sha256` (930 entries) from both output headers,
  compared by name after confirming identical name sets.
- Weights-level identity: the `Weights SHA-256` field of the `fitq verify` receipts of
  both runs.
- Error-stat identity: sha256 of both runs' `fitq_stats.json`.
- Header leaf diff: recursive walk of `meta.hout` and `meta.signature_inputs` printing
  every unequal leaf.

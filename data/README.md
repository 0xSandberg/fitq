# data/

- `repro-racecheck.py` — standalone probe: loads recorded `encode_pass` inputs and calls
  the built `hx_pmfast32` extension once per record. Run it UNDER compute-sanitizer
  racecheck (exact command in the PR description). No assertions of its own — the
  sanitizer report is the result.
- `enc-dump.py` — records real `encode_pass` inputs+outputs during any fitq conversion
  into `dump_*.pt` files (dicts `{module, call, args, kwargs, out}`). This is how the
  inputs for all numbers in the PR were produced.
- `racecheck-before-after.txt` — racecheck summaries, main vs fixed.
- `racecheck-main.log` / `racecheck-fixed.log` — full sanitizer logs (paths lightly
  scrubbed). main shows the complete hazard profile: one read site racing eight write
  sites in `topk_and_sort_radix_dev<256>`, hazard counts 8..87360 per site; fixed is
  clean (0 hazards, 3/3 recorded inputs run).
- `cost-fresh-process.txt` — first cost protocol (fresh-process, kept for the record);
  superseded by the interleaved A/B table in the PR text.
- `diff-summary.md` — conversion-level quantification: on a full one-layer Qwen4-35B
  conversion, patched weights are byte-identical to main (all 930 per-tensor payload
  hashes and the whole-weights sha256 equal; `fitq_stats.json` byte-identical); the
  `model.fitq` file hash differs only in recorded header provenance.

## Provenance of the recorded inputs

`enc-dump.py` was run during a Qwen4-35B conversion (`--bits 3 --vision omit --layers 1`,
seed 0): it wrote 46 `dump_*.pt` files — 43 `hx_pmsplit` calls (B=1..16 and three B=256)
and 3 `hx_pmfast32` calls (B=1024). The 230 identity-check cases in the PR combine these
records (including synthetic edge variants of the recorded shapes); the 3 racecheck
inputs are the three recorded `hx_pmfast32` calls.

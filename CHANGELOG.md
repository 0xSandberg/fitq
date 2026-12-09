# Changelog

All notable changes to the `fitq` converter and tooling are documented here.
The **FITQ binary format (`FORMAT.md` v1.0)** remains frozen and 100% backward-compatible across all `1.0.x` releases.

## [1.0.2] — 2026-12-10

> **Binary format unchanged:** Every `.fitq` checkpoint created by `1.0.2` conforms to frozen `FORMAT.md` v1.0 and is 100% compatible with existing FITQ decoders, `fitq verify`, and serving engines.

### Quality Improvements (`+0 B` same or smaller file size)
- **Floor-cancelling smooth 2-point FP32 sensitivity (`--sensitivity-mode 2pt-fp32`, now default):** Probes each unit at a low+high trellis pair (`t2p5`/`t5` on FP32 hidden states) and subtracts the shared perturbation noise floor so mixed-precision bit allocation measures true per-unit sensitivity rather than routing/numerical chaos floor. Uses consistent group-level unit shares before 2-point floor cancellation, eliminates noisy `kl_h / mh` slope fallbacks on inverted units (`0.0` below noise floor), and tightens cross-domain worst-case blend (`max_weight = 0.3`). Eliminates early-layer `t2` collapse while cutting `t2` tensor counts by up to `56–63%` at equal or smaller GPU footprint.
- **Assistant-only KL & `H_out` Fisher masking (`kl_mask.pt`) with smart chat windowing:** Calibration ingestion writes a token-aligned `kl_mask.pt` alongside `tokens.pt` (scoring assistant turns on chat documents, all tokens on raw prose/code, and `False` on `system`/`user`/`tool` prompts and `EOS` stitch separators), automatically windows long system-prompt conversations into real assistant turns, and wires next-token-aligned masking into both `auto_sensitivity` and `hout` (with `--kl-mask {auto,off}` and template-marker fallback for older prebuilt calibration directories).
- **Verified `v4` 7-domain calibration & evaluation corpora with 21-sub-domain stratification (now default):** Upgraded bundled `default_calib.jsonl.gz` (`6,956` docs), `default_eval.jsonl.gz` (`1,131` docs), and `self_calib_seeds.jsonl.gz` (`2,100` prompts) to 7 balanced domains (`agentic`, `chat`, `code`, `long_context`, `multilingual`, `stem`, `structured`) across `21` canonical sub-domains (`long_agentic_swe` consistently filed under `long_context` in both calibration and evaluation, and per-category sub-domain round-robin packing so shorter sub-domains such as `code_edit`, `json_schema`, and `constraints` are never starved).
- **Standalone sparse-attention indexer protection (`plain8`):** Pins standalone `role == "indexer"` projections (`indexer.wq_b`, `indexer.wk` on `DeepSeek-V4.1` and `GLM-5.3-Flash`) to `plain8` so short-context (`<= 1K`) sensitivity never drops `> 2K` sparse token-selection weights to 4-bit, while preserving engine-grouped `attn_in` precedence on `Qwen4`.
- **Equal-byte end-to-end GPU proofs across all 3 architecture archetypes (default CLI, `0` extra bytes):**
  - **Hybrid DeltaNet MoE (`Qwen4-35B-A3B 3.20 bpw`, `-13.6 MB` smaller GPU payload):** **`-27.59%` lower KL** vs `1.0.1` on `eval_v4` (`0.071358 → 0.051672`, `7/7` domains improved, Top-1 `92.81% → 93.36%`, HC flips `116 → 89`), **`-27.36%`** on `12×8K` long-context (`0.049447 → 0.035917`, Top-1 `93.80% → 94.41%`, HC flips `69 → 49`), **`-15.88%`** on legacy `eval_v2`, and **`-13.90%`** on held-out own-model responses (`hc_flips` `154 → 112`).
  - **Looped Hybrid MoE (`Inkling-2-Mini 2.89 bpw`, equal bytes):** **`-14.77%` lower KL** vs `1.0.1` on `eval_v4` (`0.028402 → 0.024208`, RevKL `-21.14%`, Top-1 `95.94%`, HC flips `63 → 43`, `ΔPPL` `-49.51%`) and **`-17.48%`** on `eval_v2` (`6/6` domains improved).
  - **Dense (`Nanbeige4.3-33B 3.20 bpw`, `-1,920 B` smaller):** **`-2.51%` lower KL** (`0.091407 → 0.089115`), **`-11.0%` fewer HC flips** (`308 → 274`), and **`-58.6%` smaller `ΔPPL`** (`+1.19% → +0.49%`), with `0/6` domain regressions.

### Evaluation & Multi-GPU Tooling
- **Unified 2-pass `4K + 16K` `fitq eval`:** Default preset runs `72 @ 4K + 12 @ 16K = 84` documents across all `7` domains and `21` sub-domains (with automatic Pass-2 OOM fallback and `--no-long` opt-out); `--preset full` evaluates all `420` documents (`340 @ 4K + 80 @ 16K` = exact `20` documents per sub-domain). Legacy `--preset fast` removed.
- **Bit-exact multi-GPU `fitq eval --gpus auto|0,1,...`:** Row-shards evaluation across multiple GPUs with deterministic merge (`0.0` KL delta vs single-GPU reference).
- **21-sub-domain reporting & `fitq eval-compare`:** Per-domain and per-sub-domain KL, Reverse KL, Top-1 agreement, high-confidence flips, and perplexity diffs.

### Architecture, Memory & Reliability
- **Declarative `FamilyAdapter` plugin architecture:** Refactored all custom model families onto `ModelCapabilities` + `FamilyAdapter` ABC with shared `_common` helpers, eliminating hardcoded family branches from core orchestration and enforcing plugin boundaries via automated contract tests.
- **Wide-`d_ff` `H_out` & low-VRAM sensitivity hardening:** Accounted for `H_out` Gram accumulators and FP64 PSD scratch in `--segment auto`, scaled sensitivity VRAM reserves proportionally to card size, prevented 512-expert VRAM OOMs, resolved nested Linux `/proc/self/cgroup` memory caps, and capped aggregate sensitivity stream RAM cache `<= 32 GiB` across shards.
- **Community memory fixes (`#9`, `#10`, `#11` by `0xSandberg`):** Released trailing expert sub-chunk buffers before the next tap group, formed `Rg` and the Hessian blend in place, and added opt-in `gc.collect()` + per-tap-group memory logging.
- **Pre-flight advisories & defensive fixes:** Added linear-attention backend pre-flight advisory, guarded `hout.py` `_Rows.abort()` against partial-init `AttributeError` in `__del__`, extracted clean modular submodules (`runner.py`, `a8.py`, `solver.py`, `subprocess_orch.py`, `driver_workers.py`, `eval_text.py`, `eval_shards.py`), and added an anti-sprawl + hardening invariant test suite.
- **Verified release gate:** `315` GPU+CPU pytest tests (`0` failed, `0` skipped), `19/19` `FORMAT.md` spec vectors (+ planted-fault RED), bit-exact 2-GPU `fitq eval` parity, and isolated wheel/sdist build verification.

## [1.0.1] — 2026-12-08

> **Binary format unchanged:** Every `.fitq` checkpoint created by `1.0.1` conforms to frozen `FORMAT.md` v1.0 and is 100% compatible with existing FITQ decoders, `fitq verify`, and serving engines.

### Quality Improvements (`+0 B` same file size)
- **Shared `[D, D]` output Hessian (`H_out`) on routed MoE `down_proj`:** Reuses each layer's dense residual-stream output Hessian (rotated by each expert's output signs) to perform two-sided rounding on routed MoE `down_proj` weights with zero extra capture overhead and zero extra bytes.
- **L2-balanced per-expert allocation & adaptive routing coverage:** Replaced fixed `64`-row routing counts and L1 domain blending with an **adaptive streaming routing pass** (`--route-rows auto`) that scales automatically with expert count and stops once tail coverage (`<10`-hit fraction `<= 5%`) and expert rank stability (`Spearman >= 0.99`) converge, paired with per-hit routed output-perturbation energy (`routed_energy`), L2-normalized equal-domain voting, dampened contrast (`beta=0.5`), and a `t3` floor for `>= 3.0`-bit layers.
  - Full end-to-end `Qwen4-35B-A3B 3.20 bpw` (`48×2048` `A8`, `-2.00 MiB` smaller on GPU): **`-8.15%` lower KL** on built-in `default_eval` (`6/6` domains improved: `tools -19.8%`, `multilingual -10.7%`, `code -10.1%`, `chat -8.4%`; `ΔPPL` cut `-45.9%`) and **`-10.42%` lower KL** on held-out own-model replies (`-4` fewer high-confidence flips).
  - Full end-to-end `Inkling-2-Mini 2.89 bpw` (`48×2048` `A8`): **`-0.95%` lower Forward KL**, **`-4.00%` lower Reverse KL**, **`-15.55%` lower median-row KL**, and `+0.13 pp` Top-1 agreement.
- **Multi-turn `role: "tool"` self-calib seeds:** Fixed `load_prompt_seeds()` and added `96` multi-turn `role: "tool"` observation/recovery prompt prefixes (`1,296` total seeds, `0` template fallbacks).

### Converter Speed, Memory & Scalability
- **CUDA encoder & two-sided LDLQ speedups:** Incorporated and verified Apache-2.0 upstream contributions from [`mattbelli`](https://github.com/mattbelli/ds41-flash-3x80gb) (`-29–40%` `pmfast32.cu` register spills on `sm_80`/`sm_86`, `24/24` faster cells with bit-exact parity, `13.7–45.1×` faster `_diag_block_inv_3d`, `5.0–8.8×` faster `_blk_bmm_wavefront`).
- **Asymmetric trellis effort & tile batching:** Added `t6` to `MOE_KEEP_CODES`, decoupled `--bits` from `moe_keep`, locked optimal per-width beam effort, and grouped identical `CodeChoice` value tuples (`40×` fewer launches, bit-exact `2.01×` faster; up to `5.80×` faster uniform `t6` and `2.60×` faster mixed `5.00 bpw` MoE rounding).
- **Within-layer MoE expert streaming (`--offload-experts {auto,always,never}`):** Automatically streams routed expert chunks from host RAM when a single layer exceeds GPU VRAM (`-4.69 GiB` peak GPU VRAM on `Qwen3.8-Flash-Next` Layer 0 with `0` bit diffs / identical `model.fitq` SHA-256 and `0%` slowdown when layers fit in VRAM).
- **Shared packed block-FP GPU-LUT loader (`fitq/format/blockfp_gpu.py`):** Unified MXFP4, NVFP4, MXFP8, and 2D FP8 dequantization across `deepseek_v41`, `ergo`, `inkling2_small`, `glm5n`, and `arch.py` (`3.9×–7.5×` lower staged host RAM, `12.8×–25.0×` faster, bit-exact).
- **Opt-in `--embedding {int8row,exact}`:** Keeps `int8row` as the default while exposing `--embedding exact` on `fitq plan` and `fitq quantize` with exact byte and VRAM accounting.

### Bug Fixes & Robustness
- Fixed dense large-layer (`33B+`) two-sided VRAM OOM (`61.99 GiB` → `39.54 GiB` on real `Nanbeige4.3-33B` `L0`, `0` bit diffs), added exact FP64 CPU Cholesky fallback, and stopped `OutOfMemoryError` from being swallowed as `HessianError`.
- Fixed `syrk_gram` FP64 PSD guard for rank-deficient 4-stream hyper-connection layers (`0%` overhead on per-expert Gram loops).
- Fixed `--low-disk` crash-resume signature matching (verified 3-way bit-identical `model.fitq` SHA-256 across uninterrupted, `--low-disk`, and `SIGKILL`-resumed runs).
- Fixed `_apply_hx_layer` / `_bind_a8_experts` CPU/CUDA device alignment during low-VRAM `A8` evaluation on offloaded looped layers.
- Fixed 10 additional structural bugs across model families: FP8 indexed row-gather OOM & `eval.py` `ple_cache`, silent `_EngramHasher` fallback, all-zero dense linear crash, 6 missing TP sharding suffixes in `hadamard.py` (+ permanent all-15-model CI guard), silent FP32→BF16 truncation of `A_log`/`dt_bias`/`e_score_correction_bias`, Ergo BF16 transpose in `automap.inspect_model`, `plan` vs `quantize` `--quality max` fixed-width parity, `hout_run` auto segment chunking, and `mtp_fc` VRAM overcount.

### Packaging, Attribution & Docs
- Added Apache-2.0 [`NOTICE`](NOTICE), [`CITATION.cff`](CITATION.cff), and `MANIFEST.in` (verified inside both wheel and sdist in clean isolated venvs).
- Synced `README.md` and `docs/CONVERTING.md` with all current CLI flags and defaults.
- Verified `262` pytest tests (`0` failed, `0` skipped), `19/19` `FORMAT.md` spec vectors (+ planted-fault RED), `3/3` golden `.fitq` files, and `sm_80`/`sm_86`/`sm_89`/`sm_90` `nvcc` compilation (`12/12` pass).

## [1.0.0] — 2026-12-06

- Initial public release of frozen FITQ v1.0 specification (`FORMAT.md`), C99 reference decoder, independent Python/NumPy reader (`reader2/`), 19 normative test vectors, and the `fitq` CLI (`plan`, `quantize`, `self-calib`, `verify`, `eval`, `eval-compare`, `drafter`).

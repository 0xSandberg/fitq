# Run manifest — evidence in this export

All runs: single RTX 3090 (sm_86), one conversion process each, `ulimit -c 0`, RSS sampled
every 10–20 s (summed fitq-convert RSS), nvidia-smi clock log at 1 s. Weights SHA-256 is the
identity gate (per-tensor payload hashes checked by the verify receipt; the model FILE sha is
provenance-dependent and NOT the gate).

## Trees (patch lineage)

| label in this export | content |
|---|---|
| patched-tree-0106 | upstream main 0652918 + `--expert-source` patch (pre-0107 form) |
| patched-tree-fold | patched-tree-0106 + 0107 (Ergo checkpoint-name selection + per-layer mapped-count log line), folded patch sha 1b5c5805… |
| fix-tree-round1 | fold + inline `.contiguous()` guards round 1 (Wp + chunk uploads + resident F.linear) |
| fix-tree-round2 | fold + guards round 2 (+ capture.down_input operand + shared-Hout upload) |
| final-patch-tree | main 0652918 + the FINAL patch (expert-source-mmap-final.patch, sha 51d9c68a…): fold + the `expert_to_device` helper at all 15 upload sites, Ho site unguarded |

All trees carry a small transformers>=5.26 compat shim on the qwen4x family (+2/−2, run-time
only, not part of the PR patch). The tiny-Ergo runs do not touch qwen4x.

## single-process-qwen4/ (one-layer Qwen4-35B arms — ladder (a) + final-patch receipt)

Common argv (verbatim; `<work>` = working root, `<src>` = the HF snapshot of Qwen4-35B):
```
python -m fitq convert --model <src-qwen4-35b> --bits 3 --seed 0 --vision omit --layers 1 \
  --text <work>/calib-b3 --coverage auto --calib-bs 1 --round-from <work>/rec-L1 \
  --work <work>/t1/<arm> --out <work>/t1/<arm>-out
```
| dir | tree | extra flags | wall | Weights SHA |
|---|---|---|---|---|
| default-copy | patched-tree-0106 | (none) | 3667 s | e0006b59…60cb4 |
| always-copy | patched-tree-0106 | `--offload-experts always --expert-source copy` | 9227 s | e0006b59…60cb4 |
| always-mmap | patched-tree-0106 | `--offload-experts always --expert-source mmap` | 9283 s | e0006b59…60cb4 |
| final-patch-mmap | final-patch-tree | `--offload-experts always --expert-source mmap` | 9311 s | e0006b59…60cb4 (gate) |

All four == the established baseline Weights SHA e0006b59ec76d64ae4ed48cdffd51654a8b4f5d64d4a621c3125ce8b60d60cb4.
Each arm: 930/930 per-tensor payload hashes, 800,768 FP16 scales finite.

## tiny-ergo/ (4-layer synthetic Ergo pair — the mismatch investigation and its fix)

Common argv (verbatim; per-arm differences: `--expert-source` value and the work/out dirs):
```
env FITQ_DENSE_SERIAL=1 FITQ_PIN_HOST=0 FITQ_GC_EACH_TAP=1 \
  FITQ_EXPERT_LOAD_LOCK=<work>/t1/<arm>.work/expert-load.lock \
  PYTORCH_CUDA_ALLOC_CONF=garbage_collection_threshold:0.85 \
  CUBLAS_WORKSPACE_CONFIG=:4096:8 CUDA_VISIBLE_DEVICES=0 \
  python -m fitq.convert.driver \
  --model <work>/ergo-tiny/tiny-src --text <work>/ergo-tiny/tiny-src-calib \
  --bits 4 --format 1.0 --out <work>/t1/<arm> --work <work>/t1/<arm>.work \
  --device cuda:0 --threads 6 --calib-bs 8 \
  --rounding onesided --protect auto --head plain8 --vision int8row --mtp packed4 \
  --quality-rows 0 --defer-work-cleanup --capture-spill \
  --coverage auto --moe-cover-cap 2 --moe-cover-n 8192 \
  --width-map <work>/ergo-kit/widthmap-tiny.json \
  --embedding exact --tap-chunk 16 --allow-lowbit \
  --offload-experts always --expert-source <copy|mmap>
```
| dir | tree | arms | Weights SHAs (copy / mmap) |
|---|---|---|---|
| 1-prefix-mismatch | patched-tree-fold | copy, mmap | e8b304f1… / **f396ad96…** (12/12 down tensors differ) |
| 2-fix-round1-mismatch | fix-tree-round1 | copy, mmap (co-run) | e8b304f1… / **8387497a…** (12/12 down tensors) |
| 3-fix-round2-green-corun | fix-tree-round2 | copy, mmap (co-run) | e8b304f1… / **e8b304f1… == copy** |
| 4-fix-round2-green-solo | fix-tree-round2 | copy, mmap, mmap (solo, back to back) | e8b304f1… / e8b304f1… / e8b304f1… |
| 5-final-tree-green-solo | final-patch-tree | copy, mmap, mmap (solo, back to back) | e8b304f1… / e8b304f1… / e8b304f1… |

Full reference: e8b304f12fcf2753427d06180df2b909182172bef836a64a86a4574f23b5aa7a.
Phases 4 and 5 establish determinism (two consecutive solo mmap runs identical, equal to copy).
Phase 5 is the PR receipt on the FINAL patch bytes.

Internal arm-code ↔ directory map (kept out of file names per scrub rules):
bp-0/1/2 → default-copy/always-copy/always-mmap; te → 1-prefix-mismatch; tfx → 2;
tfx2 → 3; tfx2b → 4; tfx3 → 5 (b1 = mmap-run1, b2 = mmap-run2).

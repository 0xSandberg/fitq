# Tiny Ergo checkpoint — generation, config, env

## Generator

`gen_tiny_ergo.py OUT [HF_SMALL_DIR]` — writes a 4-layer synthetic Amazon Ergo checkpoint in
the real checkpoint's own form (names, dtypes, grouped [E, in, out] un-gated experts, [in, out]
shared/router kernels, F32 embeddings), seeded random values (torch.Generator().manual_seed(20261207)).
Shape knobs via env (defaults): SYN_D=4096, SYN_E=4, SYN_TOPK=2, SYN_I0=8192, SYN_V=32768,
SYN_L=4, SEQ=8192. Layers: 0 dense local, 1 MoE local, 2 MoE local, 3 MoE global (NoPE).
Calibration: random ids < vocab, pre-packed (tokens.pt + manifest.json) under OUT/calib.
Sharded safetensors output (model-0000{1..5}-of-00005.safetensors + model.safetensors.index.json).

The generation call used the defaults (no SYN_* overrides) and an HF-small dir only for the
tokenizer side files. The config/tokenizer/chat-template side files live beside the checkpoint
(sha256-pinned in every tiny run log):
- config.json f57d7aae…, tokenizer.model 8146667a…, chat_template.jinja e97f1384…,
  model.safetensors.index.json ce43e8f1…

`widthmap-tiny.json` maps the tiny checkpoint's layer shapes onto the packing width plan.

## Per-arm environment (identical across all arms and phases)

```
FITQ_DENSE_SERIAL=1
FITQ_PIN_HOST=0
FITQ_GC_EACH_TAP=1
FITQ_EXPERT_LOAD_LOCK=<work>/<arm>.work/expert-load.lock
PYTORCH_CUDA_ALLOC_CONF=garbage_collection_threshold:0.85
CUBLAS_WORKSPACE_CONFIG=:4096:8
CUDA_VISIBLE_DEVICES=0
```
(FITQ_EXPERT_LOAD_LOCK differs per arm only by path — arms never ran concurrently within a
phase; phase 4 and 5 ran their three arms strictly back to back.)

The full convert argv is in ../../run-manifest.md; the runner code (comments stripped for
scrubbing) is arm-runner-code.sh in this directory.

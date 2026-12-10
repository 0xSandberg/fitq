"""gen_tiny_ergo.py OUT (env SYN_D/E/TOPK/I0/V/L/ROWS/SEQ override the tiny defaults): a 4-layer synthetic Amazon Ergo checkpoint in the real checkpoint's own form (names, dtypes,
grouped [E, in, out] un-gated experts, [in, out] shared / router kernels, F32 embeddings), seeded random values.

Shapes keep the real per-head / per-expert geometry where the engine cares (head_dim 128, 64 q / 8 kv heads,
attention width 8192, shared 8192, expert I 4096) but shrink hidden to 4096, experts to 4 (top-2) and vocab to
32768 so the stock fitq conversion (whole layer on the card) stays under the ~8 GB test limit.
Layers: 0 dense local, 1 MoE local, 2 MoE local, 3 MoE global (NoPE). K = 8192 inputs: wo, shared_down, dense down.
Calibration: random ids < vocab, pre-packed (tokens.pt + manifest.json) under OUT/calib (the real tokenizer's ids
would exceed the tiny vocab).
"""
import json
import math
import os
import shutil
import sys

import torch
from safetensors.torch import save_file

out = sys.argv[1]
hf_small = sys.argv[2] if len(sys.argv) > 2 else None
os.makedirs(out, exist_ok=True)
g = torch.Generator().manual_seed(20261207)
D, H, KV, HD, I, S = int(os.environ.get("SYN_D", 4096)), 64, 8, 128, 4096, 8192
E, TOPK = int(os.environ.get("SYN_E", 4)), int(os.environ.get("SYN_TOPK", 2))
I0, V, L = int(os.environ.get("SYN_I0", 8192)), int(os.environ.get("SYN_V", 32768)), int(os.environ.get("SYN_L", 4))


def rn(shape, std):
    return torch.randn(shape, generator=g, dtype=torch.float32) * std


T = {}
T["tok_embeddings.weight"] = rn([V, D], 1.0)                                  # F32 as shipped
T["norm.weight"] = torch.ones(D)
T["output.weight"] = rn([V, D], 1 / math.sqrt(D)).bfloat16()
for l in range(L):
    p = f"layers.{l}."
    for n in ("attention_norm", "post_attention_norm", "ffn_norm", "post_ffn_norm"):
        T[p + n + ".weight"] = 1.0 + rn([D], 0.05)
    T[p + "post_attention_residual.scale"] = rn([D], 0.5)
    T[p + "post_ffn_residual.scale"] = rn([D], 0.5)
    T[p + "attention.wqkv.weight"] = rn([(H + 2 * KV) * HD, D], 1 / math.sqrt(D)).bfloat16()
    T[p + "attention.wo.weight"] = rn([D, H * HD], 1 / math.sqrt(H * HD)).bfloat16()
    T[p + "attention.q_norm.weight"] = 1.0 + rn([HD], 0.05)
    T[p + "attention.k_norm.weight"] = 1.0 + rn([HD], 0.05)
    if l == 0:
        T[p + "feed_forward.up.weight"] = rn([I0, D], 1 / math.sqrt(D)).bfloat16()
        T[p + "feed_forward.down.weight"] = rn([D, I0], 1 / math.sqrt(I0)).bfloat16()
    else:
        T[p + "feed_forward.gate_kernel"] = rn([D, E], 0.02).bfloat16()       # [in, out], BF16 as shipped
        T[p + "feed_forward.router_bias"] = rn([E], 0.01)
        T[p + "feed_forward.up_proj"] = rn([E, D, I], 1 / math.sqrt(D)).bfloat16()     # [E, in, out]
        T[p + "feed_forward.down_proj"] = rn([E, I, D], 1 / math.sqrt(I)).bfloat16()   # [E, in, out]
        T[p + "feed_forward.expert_output_norm.scale"] = 1.0 + rn([E, D], 0.05)
        T[p + "feed_forward.shared_up_proj"] = rn([D, S], 1 / math.sqrt(D)).bfloat16()  # [in, out]
        T[p + "feed_forward.shared_down_proj"] = rn([S, D], 1 / math.sqrt(S)).bfloat16()
        T[p + "feed_forward.shared_expert_output_norm.scale"] = 1.0 + rn([D], 0.05)

# shard like the real one: embeddings/head/final norm in shard 1, one shard per layer
wmap, shards = {}, []
groups = [["tok_embeddings.weight", "norm.weight", "output.weight"]] + \
         [[k for k in T if k.startswith(f"layers.{l}.")] for l in range(L)]
n = len(groups)
for i, names in enumerate(groups):
    f = f"model-{i + 1:05d}-of-{n:05d}.safetensors"
    save_file({k: T[k].contiguous() for k in names}, os.path.join(out, f), metadata={"format": "pt"})
    for k in names:
        wmap[k] = f
total = sum(t.numel() * t.element_size() for t in T.values())
json.dump({"metadata": {"total_size": total}, "weight_map": dict(sorted(wmap.items()))},
          open(os.path.join(out, "model.safetensors.index.json"), "w"), indent=1)

cfg = json.load(open(os.path.join(hf_small, "config.json"))) if hf_small else {}
cfg.update(hidden_size=D, num_attention_heads=H, num_key_value_heads=KV, head_dim=HD, num_experts=E,
           num_experts_per_tok=TOPK, moe_intermediate_size=I, intermediate_size=I, shared_intermediate_size=S,
           first_dense_intermediate_size=I0, vocab_size=V, num_hidden_layers=L)
json.dump(cfg, open(os.path.join(out, "config.json"), "w"), indent=2)
if hf_small:
    for f in ("tokenizer.json", "tokenizer.model", "tokenizer_config.json", "chat_template.jinja", "generation_config.json"):
        if os.path.exists(os.path.join(hf_small, f)):
            shutil.copy(os.path.join(hf_small, f), out)

# pre-packed calibration: 16 base rows + 16 coverage rows x 256 tokens, ids in [3, V)
cal = os.path.join(out + "-calib")
os.makedirs(cal, exist_ok=True)
rows, seq = int(os.environ.get("SYN_ROWS", 32)), int(os.environ.get("SYN_SEQ", 256))
tok = torch.randint(3, V, (rows, seq), generator=g, dtype=torch.int64)
torch.save(tok, os.path.join(cal, "tokens.pt"))
import hashlib
ids_sha = hashlib.sha256(tok.contiguous().to(torch.int64).numpy().tobytes()).hexdigest()   # = fitq sources.ids_sha256
json.dump({"format": "fitq-calib-ingest/1", "role": "text", "text_id": "tiny-ergo-random-" + ids_sha[:12],
           "rows": rows, "base_rows": rows // 2, "seq_len": seq, "builder": "gen_tiny_ergo.py",
           "files": {"tokens.pt": {"ids_sha256": ids_sha, "rows": rows, "seq_len": seq}},
           "note": "synthetic random ids for the tiny Ergo (vocab 32768)"},
          open(os.path.join(cal, "manifest.json"), "w"), indent=1)
print(f"wrote {out}: {len(T)} tensors, {total / 2**30:.2f} GiB, {n} shards; calib {cal} {tuple(tok.shape)}")

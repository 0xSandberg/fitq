"""CPU-only stride check for the down_input re-audit (2026-12-10).

Reproduces, on the REAL tiny-Ergo checkpoint bytes, exactly what --expert-source mmap
serves (0107: t.transpose(-2, -1) views of the checkpoint pages) vs what copy mode
serves (a contiguous materialized tensor of the same shape), then applies the same
staging op ExpertTap does (advanced indexing with the tap's expert ids) and prints
shapes/strides/contiguity at every step, plus clone() stride preservation (the same
TensorIterator preserve-format allocation path .to(device) uses).
No CUDA, no fitq import needed: reads the safetensors header directly.
"""
import json
import struct

import numpy as np
import torch

TINY = "<work>/ergo-tiny/tiny-src"
IDS = [0, 1, 2, 3]  # tiny pair: E=4 experts, tap covers all ids (staged path)

with open(f"{TINY}/model.safetensors.index.json") as f:
    index = json.load(f)["weight_map"]


def open_shard(fname):
    with open(f"{TINY}/{fname}", "rb") as f:
        n = struct.unpack("<Q", f.read(8))[0]
        hdr = json.loads(f.read(n).decode("utf-8"))
    return hdr, 8 + n


up_keys = sorted(k for k in index if "feed_forward.up_proj" in k)
down_keys = sorted(k for k in index if "feed_forward.down_proj" in k)
print("up_proj keys:", up_keys[:2], "..." if len(up_keys) > 2 else "")
print("down_proj keys:", down_keys[:2], "..." if len(down_keys) > 2 else "")


def load(key):
    fname = index[key]
    hdr, data_start = open_shard(fname)
    meta = hdr[key]
    dt = meta["dtype"]
    shape = meta["shape"]
    beg, end = meta["data_offsets"]
    assert dt == "BF16", f"unexpected dtype {dt} for {key}"
    mm = np.memmap(f"{TINY}/{fname}", dtype=np.uint16, mode="r",
                   offset=data_start + beg, shape=tuple(shape))
    with torch.warnings.catch_warnings():
        torch.warnings.simplefilter("ignore")
        t = torch.from_numpy(np.array(mm)).view(torch.bfloat16)
    return t


def report(tag, t):
    print(f"{tag:26s} shape={tuple(t.shape)!s:16s} stride={tuple(t.stride())!s:20s} "
          f"is_contiguous={t.is_contiguous()}")


for tag, keys in (("up_proj", up_keys), ("down_proj", down_keys)):
    k = keys[0]
    t = load(k)
    print(f"\n== {tag}: {k} ==")
    report("checkpoint tensor t", t)
    v = t.transpose(-2, -1)          # 0107 mmap mode: the served expert tensor
    report("mmap view t.T", v)
    sub = v[IDS]                     # ExpertTap staging: advanced indexing on dim 0
    report("staged sub v[ids]", sub)
    cl = sub.clone()                 # preserve-format allocation (same path as .to(device))
    report("sub.clone()", cl)
    csub = sub.contiguous()
    report("sub.contiguous()", csub)
    same = torch.equal(cl.contiguous(), csub)
    print("clone bytes == contiguous bytes:", same)
    # copy-mode equivalent: contiguous materialized tensor of the module shape
    cc = v.contiguous()
    print("mmap view bytes == copy-mode bytes:", torch.equal(cc, cl.contiguous()))
    print("=> copy mode feeds F.linear a CONTIGUOUS weight; mmap mode (unguarded) feeds it"
          if not sub.is_contiguous() else
          "=> staged sub IS contiguous (unexpected!)",
          "a NON-contiguous weight" if not sub.is_contiguous() else "")
print("\nSTRIDE_CHECK_DONE")

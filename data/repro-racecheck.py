"""Reproduce the topk_and_sort_radix_dev shared-memory race under compute-sanitizer.

Run (see the PR description for context):

    compute-sanitizer --tool racecheck python repro-racecheck.py \
        --dump-dir <recorded-dumps> --so-dir <built-extension-dir>

<recorded-dumps> holds dump_*.pt files as written by enc-dump.py during a conversion
(each: {module, call, args, kwargs, out} for one encode_pass call).
<so-dir> is a built fitq CUDA extension tree, laid out as <so-dir>/<module>-*/*.so
(the standard fitq build layout); pass the same tree for main and for the patched build.

On main this reports data races in topk_and_sort_radix_dev: one read site vs the eight
unrolled bin_off store sites of the prefix-scan loop. With the __syncwarp() fix the
report is clean (0 hazards). The script prints one CASE line per recorded input and
REPRO_DONE at the end; it makes no assertions itself — the sanitizer report is the result.
"""
import argparse
import glob
import importlib.util
import os
import sys

import torch

p = argparse.ArgumentParser()
p.add_argument("--dump-dir", required=True, help="directory of dump_*.pt files")
p.add_argument("--so-dir", required=True, help="built extension tree (<so-dir>/<module>-*/*.so)")
p.add_argument("--module", default="hx_pmfast32")
a = p.parse_args()

files = sorted(glob.glob(os.path.join(a.dump_dir, "dump_*.pt")))
if not files:
    sys.exit(f"no dump_*.pt under {a.dump_dir}")
recs = []
for f in files:
    try:
        rec = torch.load(f, map_location="cpu", weights_only=True)
    except Exception:
        rec = torch.load(f, map_location="cpu", weights_only=False)
    if rec.get("module") == a.module:
        recs.append((f, rec))
if not recs:
    sys.exit(f"no {a.module} records in {a.dump_dir}")

hits = sorted(glob.glob(os.path.join(a.so_dir, f"{a.module}-*", "*.so")))
if not hits:
    sys.exit(f"no .so for {a.module} under {a.so_dir}")
so = hits[-1]
name = os.path.splitext(os.path.basename(so))[0]
spec = importlib.util.spec_from_file_location(name, so)
mod = importlib.util.module_from_spec(spec)
spec.loader.exec_module(mod)
print("loaded", a.module, "<-", so, flush=True)

for i, (f, rec) in enumerate(recs):
    args_ = list(rec["args"])
    # Move the first tensor args (X / constraint starts / ends) to CUDA; scalars and the
    # small fv tensor stay on CPU (pmfast32 checks fv's device).
    for j in range(min(3, len(args_))):
        if torch.is_tensor(args_[j]):
            args_[j] = args_[j].cuda()
    out = mod.encode_pass(*args_, **rec.get("kwargs", {}))
    torch.cuda.synchronize()
    rows = out[0].shape[0] if torch.is_tensor(out[0]) else -1
    nz = int((out[-1] != 0).sum()) if torch.is_tensor(out[-1]) else -1
    print(f"CASE={i} file={os.path.basename(f)} rows={rows} status_nz={nz}", flush=True)

print("REPRO_DONE", flush=True)

# SPDX-License-Identifier: Apache-2.0
"""CPU repro: the previous layer's MLP/MoE module outlives its sweep iteration in auto_sensitivity.

Runs ``run_auto_sensitivity`` on the synthetic Qwen3-MoE-shaped test model from
``tests/test_auto_sens_waves.py`` and wraps ``arch.build_layer``. At every build it counts the
expert modules created by earlier ``build_layer`` calls that are still alive, plus their
parameter bytes, and records which build site created them.

Two modes:

* default: ``gc.collect()`` before each count, so only strongly referenced modules are counted.
  This matches a sweep where ``_free_mem`` runs its collection between layers.
* ``--no-gc``: the cyclic collector is disabled and ``_free_mem`` / ``gc.collect`` are no-ops, so
  a module counts as alive until reference counting frees it. This matches the CUDA path when
  ``_free_mem`` returns early (>= 25% of VRAM free) and no collection runs between layers.

Copy this file to the root of a fitq checkout (it imports ``tests.test_auto_sens_waves`` from the
current directory) and run:

    python repro_attnmemo.py
    python repro_attnmemo.py --no-gc

No GPU is used (``device="cpu"``, CUDA hidden).
"""
from __future__ import annotations

import gc
import os
import re
import sys
import tempfile
from collections import defaultdict
from pathlib import Path

os.environ["CUDA_VISIBLE_DEVICES"] = ""
sys.path.insert(0, os.getcwd())

import torch  # noqa: E402

import fitq.convert.arch as conv_arch  # noqa: E402
from fitq.budget import auto_sensitivity  # noqa: E402
from tests.test_auto_sens_waves import (  # noqa: E402
    _make_calib_dir,
    _make_moe_headers,
    _make_synth_moe_arch,
    _SynthMoEExperts,
)

SRC = Path(auto_sensitivity.__file__).resolve()
NO_GC = "--no-gc" in sys.argv[1:]
_REAL_COLLECT = gc.collect


def _site_names() -> dict[int, str]:
    """Map each ``prefetcher.build(`` line in auto_sensitivity.py to the progress phase logged after it."""
    lines = SRC.read_text(encoding="utf-8").splitlines()
    names: dict[int, str] = {}
    for i, ln in enumerate(lines):
        if "prefetcher.build(" not in ln:
            continue
        phase = "?"
        for j in range(i + 1, min(len(lines), i + 40)):
            m = re.search(r'_maybe_log_progress\(f?"([^"]+)"', lines[j])
            if m:
                phase = m.group(1).replace("{w_idx + 1}/{len(waves)}", "N")
                break
            if "_run_extra_routing_pass" in lines[j] or "def " in lines[j]:
                break
        names[i + 1] = phase
    return names


SITE_NAMES = _site_names()


def _caller_site() -> int:
    f = sys._getframe(2)
    while f is not None and Path(f.f_code.co_filename).resolve() != SRC:
        f = f.f_back
    while f is not None and Path(f.f_code.co_filename).resolve() == SRC:
        if f.f_lineno in SITE_NAMES:
            return f.f_lineno
        f = f.f_back
    return -1


def run_case(label: str, *, looped: bool, use_clean_cache: bool, stream_wave_size, tmp: Path,
             n_layers: int = 4, shard: str | None = None) -> dict:
    mdir = _make_moe_headers(tmp / "m", n_layers=n_layers, D=32, I=32, V=64, n_experts=4, top_k=2, looped=looped)
    tdir = _make_calib_dir(tmp / "t", rows=8, seq_len=8, vocab=64)
    ArchCls = _make_synth_moe_arch(n_layers=n_layers, D=32, I=32, V=64, E=4, top_k=2, looped_history=looped)

    serial = [0]
    stats: dict[int, dict] = defaultdict(lambda: {"builds": 0, "builds_with_stale": 0, "max_stale": 0,
                                                  "max_stale_bytes": 0, "stale_from": set()})
    orig_build = ArchCls.build_layer

    def build_layer(self, l, raw=None):
        site = _caller_site()
        if not NO_GC:
            _REAL_COLLECT()  # count only strongly referenced modules
        stale = [o for o in gc.get_objects()
                 if type(o) is _SynthMoEExperts and getattr(o, "_repro_serial", None) is not None]
        stale_b = sum(p.numel() * p.element_size() for o in stale for p in o.parameters())
        s = stats[site]
        s["builds"] += 1
        s["builds_with_stale"] += int(bool(stale))
        s["max_stale"] = max(s["max_stale"], len(stale))
        s["max_stale_bytes"] = max(s["max_stale_bytes"], stale_b)
        s["stale_from"].update(o._repro_site for o in stale)
        mod = orig_build(self, l, raw)
        serial[0] += 1
        mod.mlp.experts._repro_serial, mod.mlp.experts._repro_site = serial[0], site
        return mod

    ArchCls.build_layer = build_layer
    conv_arch.load_arch = lambda *a, **k: ArchCls()
    common = dict(device="cpu", max_rows=4, max_tokens=8, route_rows=4)
    cc = (tmp / "cc") if use_clean_cache else None
    if cc is not None:
        auto_sensitivity.run_auto_sensitivity(mdir, tdir, tmp / "out_cc", clean_cache_dir=cc, clean_only=True, **common)
        stats.clear()  # count only the sensitivity sweep itself
    auto_sensitivity.run_auto_sensitivity(mdir, tdir, tmp / "out", clean_cache_dir=cc,
                                          stream_wave_size=stream_wave_size, shard=shard, **common)
    return dict(stats)


CASES = [
    ("A  non-looped, no clean cache: fused layer loop",
     dict(looped=False, use_clean_cache=False, stream_wave_size=128)),
    ("B  non-looped, 12 layers, clean cache, --shard 2/3, 2-stream waves: standalone iso + wave loops",
     dict(looped=False, use_clean_cache=True, stream_wave_size=2, n_layers=12, shard="2/3")),
    ("C  looped/history, clean cache, --shard 0/2, 2-stream waves: iso + wave probe (+ wave propagation) loops",
     dict(looped=True, use_clean_cache=True, stream_wave_size=2, shard="0/2")),
]


def main() -> int:
    torch.manual_seed(0)
    if NO_GC:
        gc.disable()
        gc.collect = lambda *a, **k: 0
        auto_sensitivity._free_mem = lambda *a, **k: None
    print(f"fitq source: {SRC.relative_to(Path(os.getcwd()).resolve())}")
    print(f"mode: {'--no-gc (refcount only; cyclic GC disabled, _free_mem no-op)' if NO_GC else 'gc.collect() before each count'}")
    print("per build site: builds | builds that ran while an earlier build's expert module was alive"
          " | max alive | max alive expert param bytes | build sites the alive modules came from")
    total_builds = total_stale = 0
    for label, kw in CASES:
        with tempfile.TemporaryDirectory(prefix="fitq-attnmemo-") as td:
            stats = run_case(label, tmp=Path(td), **kw)
        print(f"\n{label}")
        for line_no in sorted(stats):
            s = stats[line_no]
            name = SITE_NAMES.get(line_no, "?")
            origins = ", ".join(f"{SITE_NAMES.get(o, '?')}@{o}" for o in sorted(s["stale_from"])) or "-"
            print(f"  :{line_no:<5d} {name:<14s} {s['builds']:3d} | {s['builds_with_stale']:3d} | "
                  f"{s['max_stale']:2d} | {s['max_stale_bytes']:6d} | {origins}")
            total_builds += s["builds"]
            total_stale += s["builds_with_stale"]
    print(f"\nTOTAL: {total_stale}/{total_builds} layer builds ran while an earlier layer's expert module was still alive")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Morrowmake
"""Section profiler of the conversion's non-search work. Off unless
the environment sets FITQ_CONV_PROF=1; then every `section(name)` is timed between two card synchronisations (results
unchanged: a synchronisation changes no value) and the encoder time inside it (fitq.convert.runtime.clock's packing timer) is kept
apart, so `wall - packing` is the section's own non-search time. Sections may nest (each is reported on its own).
dump(path) writes {"format": "convprof/1", "pid", "sections": {name: {"s", "packing_s", "n"}}} (per process).
"""
from __future__ import annotations

import json
import os
import time
from contextlib import contextmanager
from pathlib import Path

ON = os.environ.get("FITQ_CONV_PROF", "") not in ("", "0")
_T: dict = {}


def _sync():
    import torch
    if torch.cuda.is_available() and torch.cuda.is_initialized():
        torch.cuda.synchronize()


@contextmanager
def section(name: str):
    if not ON:
        yield
        return
    from fitq.convert.runtime.clock import packing_seconds
    _sync()
    t0, p0 = time.time(), packing_seconds()
    try:
        yield
    finally:
        _sync()
        a = _T.setdefault(name, [0.0, 0.0, 0])
        a[0] += time.time() - t0
        a[1] += packing_seconds() - p0
        a[2] += 1


def dump(path) -> None:
    if not ON:
        return
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    doc = {"format": "convprof/1", "pid": os.getpid(),
           "sections": {k: {"s": round(v[0], 3), "packing_s": round(v[1], 3), "n": v[2]} for k, v in sorted(_T.items())}}
    tmp = p.with_suffix(p.suffix + ".tmp")
    tmp.write_text(json.dumps(doc, indent=1))
    os.replace(tmp, p)


def start(name: str):
    """section(name) as two calls (no re-indented block): tok = start(name) ... stop(tok); None when off"""
    if not ON:
        return None
    from fitq.convert.runtime.clock import packing_seconds
    _sync()
    return (name, time.time(), packing_seconds())


def stop(tok) -> None:
    if tok is None:
        return
    from fitq.convert.runtime.clock import packing_seconds
    _sync()
    name, t0, p0 = tok
    a = _T.setdefault(name, [0.0, 0.0, 0])
    a[0] += time.time() - t0
    a[1] += packing_seconds() - p0
    a[2] += 1

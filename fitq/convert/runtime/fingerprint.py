# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Morrowmake
"""Regression fingerprints (acceptance A1): the original-basis weights of a converted layer hashed exactly as
audit's `review/audit/store_hash.py` hashes a legacy store layer, so a conversion can be compared tensor for
tensor with the reference stores (`review/audit/hashes/*.json`).

legacy stored per linear the evaluation pair hi = bf16(W), lo = bf16(W - hi) (QLinear._set_weight) under
'linears.<name>[0]' / '[1]', and the routed experts as their bf16 parameters 'experts.gate_up_proj' / 'down_proj'.
"""
from __future__ import annotations

import hashlib

import torch


def th(t: torch.Tensor) -> str:
    t = t.detach().contiguous().cpu()
    return (f"{str(t.dtype).replace('torch.', '')}{list(t.shape)}:"
            f"{hashlib.sha256(t.view(torch.uint8).numpy().tobytes() if t.numel() else b'').hexdigest()[:24]}")


def hi_lo(W: torch.Tensor, dtype=torch.bfloat16):
    hi = W.to(dtype)
    lo = (W - hi.float()).to(dtype)
    return hi, lo


def layer_fingerprint(orig: dict, experts: dict | None, dtype=torch.bfloat16) -> dict:
    out = {}
    for name, W in orig.items():
        hi, lo = hi_lo(W.float(), dtype)
        out[f"linears.{name}[0]"] = th(hi)
        out[f"linears.{name}[1]"] = th(lo)
    if experts is not None:
        out["experts.gate_up_proj"] = th(experts["gate_up_proj"].to(dtype))
        out["experts.down_proj"] = th(experts["down_proj"].to(dtype))
    return out


def compare(ref: dict, mine: dict) -> dict:
    """{key: (ref, mine)} for every differing / missing key of two layer fingerprints."""
    keys = sorted(set(ref) | set(mine))
    return {k: (ref.get(k), mine.get(k)) for k in keys if ref.get(k) != mine.get(k)}

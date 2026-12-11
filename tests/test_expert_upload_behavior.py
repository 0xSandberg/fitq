"""Behavioral test: routed-expert weight uploads cross devices through
expert_to_device, which pins a standard (contiguous) layout.

Why: with --expert-source mmap, routed experts can be strided views of the
checkpoint's pages (ErgoArch read_layer serves transposed bf16 views); strides
survive list-indexed staging and .to(device), so an unguarded GEMM-facing consumer
reaches cuBLAS with an op=T weight where the copy path supplies op=N -- same values,
different accumulation order, last-bit rounding drift (proven 2026-12-10, see the
PR re-audit note). The helper is the one normalization point; this test pins its
behavior and its call sites.
"""
from pathlib import Path

import torch

import fitq
from fitq.convert import expert_upload


def _src(rel: str) -> str:
    return (Path(fitq.__file__).parent / "convert" / rel).read_text()


def test_helper_layout_and_values():
    t = torch.arange(24, dtype=torch.float32).reshape(2, 3, 4)
    v = t.transpose(-2, -1)                      # strided view, as mmap serves experts
    assert not v.is_contiguous()
    w = v[[0, 1]]                                # list-indexed staging keeps strides
    assert not w.is_contiguous()
    out = expert_upload.expert_to_device(w, "cpu")
    assert out.is_contiguous()
    assert torch.equal(out, w)                   # values equal, layout normalized
    cont = w.contiguous()
    assert expert_upload.expert_to_device(cont, "cpu") is cont   # no copy on standard layout
    up = expert_upload.expert_to_device(w, "cpu", dtype=torch.float64)
    assert up.dtype == torch.float64 and up.is_contiguous() and torch.equal(up, w.to(torch.float64))


def test_upload_call_sites_use_the_helper():
    cap = _src("capture.py")
    assert "self._gu_sub = expert_to_device(ex.gate_up_proj[self.ids], dev, non_blocking=True)" in cap
    assert "gu = F.linear(x, expert_to_device(w, x.device))" in cap        # down_input operand
    assert "gu = F.linear(x, w)" not in cap
    common = _src("families/_common.py")
    assert common.count("expert_to_device(ex.gate_up_proj[c0:c1], dev, non_blocking=True)") == 4
    assert common.count("expert_to_device(ex.down_proj[c0:c1], dev, non_blocking=True)") == 4
    assert "ex.gate_up_proj[c0:c1].to(dev" not in common
    assert "ex.down_proj[c0:c1].to(dev" not in common
    assert "F.linear(hidden_states[t], expert_to_device(ex.gate_up_proj[e], hidden_states.device))" in common
    assert "F.linear(h, expert_to_device(ex.down_proj[e], h.device))" in common
    ergo = _src("families/ergo.py")
    assert "expert_source_mmap_ok = True" in ergo
    assert "mm_pre[k] = pre.pop(k).transpose(-2, -1)" in ergo
    base = _src("families/base.py")
    assert "expert_source_mmap_ok: bool = True" in base
    assert 'source == "mmap" and not getattr(self, "expert_source_mmap_ok", False)' in base
    layer = _src("layer.py")
    assert "Wp = expert_to_device((ex.down_proj[e] if down else" in layer
    assert "I:]))), dev, torch.float32)" in layer


def test_shared_hout_upload_is_not_guarded():
    # The Ho upload takes arm-symmetric torch.load input (contiguous, byte-identical
    # for both expert sources): deliberately NOT routed through the helper.
    layer = _src("layer.py")
    assert "Ho_shared_dev = shared_down_hout.to(dev) if use_shared_down else None" in layer

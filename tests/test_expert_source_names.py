# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Morrowmake
"""--expert-source mmap: the selected source names must match the checkpoint.

For every registered family with ``expert_source_mmap_ok = True`` the mmap selection
(the family's ``expert_source_names`` override, else the base default derived from the
model settings' ``experts.module``) must return a non-empty set of names that intersect
the family's real checkpoint expert names -- i.e. the ``mm_names`` the layer-staging
code computes under ``--expert-source mmap`` must be non-empty, never a silent no-op.

Regression (the 0106 no-op): ErgoArch declared ``expert_source_mmap_ok = True`` but
did not override ``expert_source_names``, so the selection fell back to the module
names (``feed_forward.experts.*``), which never match Ergo's checkpoint names
(``feed_forward.up_proj`` / ``feed_forward.down_proj``) -- mmap silently mapped zero
tensors. This test fails on that tree.
"""
from __future__ import annotations

import importlib
import types
from pathlib import Path

import pytest

import fitq  # the tree under test -- resolved from sys.path (PYTHONPATH), not from __file__
from fitq.convert.families.registry import _FAMILY_CLASSES, discover_family_code_paths

# families register lazily: run the production discovery, then import every family
# module under the tree-under-test's families/ dir (same enumeration as the production
# loader and test_cross_family_invariants, so a newly added family is picked up)
discover_family_code_paths()
FAMILIES_DIR = Path(fitq.__file__).resolve().parent / "convert" / "families"
for _mod in sorted(p.stem for p in FAMILIES_DIR.glob("*.py") if p.stem != "__init__"):
    importlib.import_module(f"fitq.convert.families.{_mod}")

# Representative CHECKPOINT expert-name contracts per family code_path, relative to a
# decoder-layer prefix ``layers.0.``: the expert tensors a real checkpoint of that
# family publishes, plus a few non-expert keys to keep the intersection honest.
CHECKPOINT_EXPERT_NAMES = {
    "qwen35": (
        "layers.0.mlp.experts.gate_up_proj",
        "layers.0.mlp.experts.down_proj",
        "layers.0.mlp.norm.weight",
        "layers.0.self_attn.q_proj.weight",
    ),
    "qwen4x": (
        "layers.0.mlp.experts.gate_up_proj",
        "layers.0.mlp.experts.down_proj",
        "layers.0.mlp.norm.weight",
        "layers.0.self_attn.q_proj.weight",
    ),
    "ergo": (
        "layers.0.feed_forward.up_proj",
        "layers.0.feed_forward.down_proj",
        "layers.0.attention_norm.weight",
        "layers.0.post_attention_norm.weight",
    ),
}

# The experts.module each family's format config uses (feeds the base expert_source_names
# default when the family does not define its own override).
EXPERTS_MODULE = {
    "qwen35": "mlp.experts",
    "qwen4x": "mlp.experts",
    "ergo": "feed_forward.experts",
}


@pytest.mark.parametrize("code_path", sorted(_FAMILY_CLASSES))
def test_mm_names_nonempty_for_mmap_ok_families(code_path):
    cls = _FAMILY_CLASSES[code_path]
    if not getattr(cls, "expert_source_mmap_ok", False):
        pytest.skip(f"{cls.__name__} does not vouch for expert-source mmap")
    if code_path not in CHECKPOINT_EXPERT_NAMES:
        # a new mmap_ok family must land its checkpoint contract here with the patch
        pytest.fail(f"{cls.__name__}: add a CHECKPOINT_EXPERT_NAMES entry for {code_path!r}")
    ckpt = CHECKPOINT_EXPERT_NAMES[code_path]
    arch = object.__new__(cls)  # name contracts only; no __init__/config needed
    # the base expert_source_names default reads the model settings' experts.module
    arch.st = types.SimpleNamespace(arch={"experts": {"module": EXPERTS_MODULE[code_path]}})
    sel = tuple(arch.expert_source_names("layers.0."))
    assert sel, f"{cls.__name__}: --expert-source mmap selection returned no names"
    mm = {k for k in ckpt if k in set(sel)}
    assert mm, (
        f"{cls.__name__}: mmap selection {sel} matches none of the checkpoint expert "
        f"names {ckpt} -- --expert-source mmap would be a silent no-op"
    )
    assert set(sel) <= set(ckpt), (
        f"{cls.__name__}: mmap selection {sel} is not a subset of the checkpoint names {ckpt}"
    )

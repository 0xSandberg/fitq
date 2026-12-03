# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Morrowmake
"""FITQ 1.0 model-agnostic weight converter."""
from __future__ import annotations


def load(*args, **kwargs):
    from fitq.format.container import load as _load
    return _load(*args, **kwargs)


__all__ = ["load"]

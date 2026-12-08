# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Morrowmake
"""Backward-compatible re-export shim for ``fitq.budget.solver``."""
from __future__ import annotations

from fitq.budget.solver import (
    ORDER,
    dp,
    exl3_rule,
    greedy,
    predicted,
    uniform,
)

__all__ = ["ORDER", "dp", "exl3_rule", "greedy", "predicted", "uniform"]

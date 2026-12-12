# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Morrowmake
"""Skip guard for tests requiring a compiled trellis encoder backend (CUDA/ROCm toolkit or Apple MPS)."""
from __future__ import annotations

import pytest
import torch


def has_trellis_encoder() -> bool:
    """Return True whenever a CUDA/ROCm/MPS trellis encoder can be built or executed.

    Never returns False on a CUDA/ROCm GPU host or a host with a CUDA/ROCm toolkit installed.
    Returns False only on CPU-only environments lacking both GPU backends and CUDA/ROCm toolkits
    (e.g. CPU-only CI runners).
    """
    if torch.cuda.is_available():
        return True
    if hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
        return True
    if getattr(torch.version, "cuda", None) is None and getattr(torch.version, "hip", None) is None:
        return False
    try:
        from fitq.convert.runtime.build import cuda_home

        cuda_home()
        return True
    except RuntimeError:
        return False


needs_trellis_encoder = pytest.mark.skipif(
    not has_trellis_encoder(),
    reason="CUDA/ROCm toolkit or Apple Silicon MPS required to build trellis encoder",
)

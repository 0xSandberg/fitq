"""The single upload path for routed-expert weights (and the tensors derived from
them) crossing to the compute device.

WHY (proven 2026-12-10; see the project's re-audit note): with --expert-source mmap,
Ergo's routed experts are transposed VIEWS of the checkpoint's own pages
(families/ergo.py read_layer). Strides survive list-indexed tap staging AND
``.to(device)`` (TensorIterator preserve-format), so a transposed-layout weight can
reach cuBLAS as an op=T GEMM where the copy path supplies op=N: same values,
different accumulation order, last-bit drift that rounding bakes into different
weights. ``.contiguous()`` makes every upload byte-identical to the copy path; on an
already-contiguous tensor it returns ``self`` (no copy, no behavior change).
``non_blocking`` passes through to ``.to`` (ordering is safe: ``.contiguous()`` runs
on the same stream after the copy).
"""

import torch


def expert_to_device(w: torch.Tensor, dev, dtype=None, non_blocking: bool = False) -> torch.Tensor:
    if dtype is not None:
        w = w.to(dev, dtype, non_blocking=non_blocking)
    else:
        w = w.to(dev, non_blocking=non_blocking)
    return w.contiguous()

# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Morrowmake
"""Model-family architecture plugin namespace.

To add a new model family without modifying core converter code:
  1. Add ``fitq/format/models/<family>.json`` (format ``fitq-model/1``).
  2. Add ``fitq/convert/families/<family>.py`` subclassing ``DecoderArch`` (or ``BaseArch``)
     decorated with ``@register_family("<code_path>")`` (and ``@register_router(...)`` if needed).
"""
from fitq.convert.arch import (
    BaseArch,
    DecoderArch,
    grouped_experts_forward,
    offloaded_experts_forward,
    pin_router,
    refuse_empty_buffers,
    register_family,
    register_router,
    topk_lowest,
)

__all__ = [
    "BaseArch",
    "DecoderArch",
    "grouped_experts_forward",
    "offloaded_experts_forward",
    "pin_router",
    "refuse_empty_buffers",
    "register_family",
    "register_router",
    "topk_lowest",
]

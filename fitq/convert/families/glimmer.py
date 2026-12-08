# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Morrowmake
"""Muse-Glimmer compatibility alias (all family behavior is declared in ``fitq/format/models/muse_glimmer.json``)."""
from __future__ import annotations

from fitq.convert.families.decoder import DecoderArch
from fitq.convert.families.registry import register_family


@register_family("glimmer")
class MuseGlimmerArch(DecoderArch):
    """Compatibility alias delegating entirely to declarative ``DecoderArch`` capabilities."""

    CODE_PATH = "glimmer"

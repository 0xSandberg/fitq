# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Morrowmake
"""Canonical domain and sub-domain schema for FITQ evaluation and text ingestion."""
from __future__ import annotations

from typing import Any

# Canonical v4 top-level domains (7 total; 6 standard 2K domains + long_context).
CANONICAL_V4_DOMAINS: tuple[str, ...] = (
    "agentic",
    "code",
    "chat",
    "multilingual",
    "stem",
    "long_context",
    "structured",
)

CANONICAL_V4_2K_DOMAINS: tuple[str, ...] = (
    "agentic",
    "code",
    "chat",
    "multilingual",
    "stem",
    "structured",
)

# Canonical v4 21 sub-domains grouped by top-level domain.
CANONICAL_V4_SUB_DOMAINS: dict[str, tuple[str, ...]] = {
    "agentic": (
        "agentic_swe",
        "tools_multistep",
        "tools_nocall",
        "tools_parallel",
        "tools_single",
    ),
    "chat": (
        "chat_general",
        "constraints",
        "creative_prose",
        "factual_knowledge",
    ),
    "code": (
        "code_edit",
        "code_gen",
    ),
    "long_context": (
        "long_code_trees",
        "long_papers",
        "long_qa_synthesis",
    ),
    "multilingual": (
        "multilingual_chat",
        "multilingual_prose",
    ),
    "stem": (
        "stem_math",
        "stem_science",
    ),
    "structured": (
        "extraction_conversion",
        "json_schema",
        "sql_tables",
    ),
}

# Legacy v2 -> canonical v4 domain alias map.
# Used ONLY when comparing across v2/v4 reports in `fitq eval-compare`; standalone
# `fitq eval` never mutates legacy `category` labels on a v2 input file.
LEGACY_DOMAIN_ALIASES: dict[str, str] = {
    "tools": "agentic",
    "math": "stem",
}

DEFAULT_V3_CALIB_DOMAIN_WEIGHTS: dict[str, float] = {
    "code": 0.20,
    "tools": 0.20,
    "math": 0.15,
    "multilingual": 0.15,
    "chat": 0.15,
    "structured": 0.15,
}

DEFAULT_V4_CALIB_DOMAIN_WEIGHTS: dict[str, float] = {
    "agentic": 0.20,
    "code": 0.16,
    "chat": 0.15,
    "multilingual": 0.14,
    "stem": 0.13,
    "long_context": 0.12,
    "structured": 0.10,
}

DEFAULT_V4_EVAL_DOMAIN_WEIGHTS: dict[str, float] = {
    d: 1.0 / float(len(CANONICAL_V4_DOMAINS)) for d in CANONICAL_V4_DOMAINS
}

DEFAULT_HC_THRESHOLD: float = 0.90
CODE_SUB_DOMAIN_HC_THRESHOLD: float = 0.70


def default_calib_domain_weights_for(categories: Any) -> dict[str, float] | None:
    """Return canonical default calibration weights matching ``categories`` (v4 7-domain or v3 6-domain), else None."""
    cats = set(categories)
    if all(c in cats for c in DEFAULT_V4_CALIB_DOMAIN_WEIGHTS):
        return dict(DEFAULT_V4_CALIB_DOMAIN_WEIGHTS)
    if all(c in cats for c in DEFAULT_V3_CALIB_DOMAIN_WEIGHTS):
        return dict(DEFAULT_V3_CALIB_DOMAIN_WEIGHTS)
    return None


def canonical_compare_domain(domain: str | None) -> str | None:
    """Map legacy v2 domain aliases (``tools -> agentic``, ``math -> stem``) for cross-version comparison."""
    if domain is None:
        return None
    d = str(domain).strip()
    if not d:
        return None
    return LEGACY_DOMAIN_ALIASES.get(d, d)


def hc_threshold_for_sub_domain(sub_domain: str | None, *, default: float = DEFAULT_HC_THRESHOLD) -> float:
    """Return high-confidence flip probability threshold for a sub-domain (0.70 for ``code_*``, else 0.90)."""
    if isinstance(sub_domain, str) and sub_domain.strip().startswith("code_"):
        return CODE_SUB_DOMAIN_HC_THRESHOLD
    return float(default)


def extract_sub_domain(obj: dict[str, Any]) -> str | None:
    """Extract optional normalized ``sub_domain`` tag from a JSONL / HF record, else ``None``."""
    raw = obj.get("sub_domain")
    if isinstance(raw, str):
        s = raw.strip()
        if s:
            return s
    return None


def extract_sub_lang(obj: dict[str, Any]) -> str | None:
    """Extract optional normalized ``sub_lang`` tag from a JSONL / HF record, else ``None``."""
    raw = obj.get("sub_lang")
    if isinstance(raw, str):
        s = raw.strip()
        if s:
            return s
    return None


def extract_record_tags(obj: dict[str, Any]) -> tuple[str | None, str | None]:
    """Extract optional ``(sub_domain, sub_lang)`` metadata tags from a record."""
    return extract_sub_domain(obj), extract_sub_lang(obj)

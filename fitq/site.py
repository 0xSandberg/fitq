# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Morrowmake
"""Unified site configuration loader (format ``qf-site/1``) and dual-env helper.

Site file lookup order:
1. Environment variable ``FITQ_SITE`` (absolute path).
2. Legacy fallback ``QF_SITE`` (emits a one-time DeprecationWarning).
3. ``site.json`` in the parent of the repository / deploy root.

No built-in machine paths: a missing file or key raises ``SiteError`` only where a value is needed.
"""
from __future__ import annotations

import json
import os
import warnings
from functools import lru_cache
from pathlib import Path

FORMAT = "qf-site/1"
ROOT = Path(__file__).resolve().parent.parent
_WARNED_ENV: set[tuple[str, str]] = set()


class SiteError(RuntimeError):
    """Raised when the site configuration file or a requested key is missing or malformed."""


def env(new_key: str, legacy_key: str | None = None, default: str | None = None) -> str | None:
    """Read ``new_key`` from ``os.environ``, falling back to ``legacy_key`` with a one-time DeprecationWarning."""
    val = os.environ.get(new_key)
    if val is not None:
        return val
    if legacy_key:
        legacy = os.environ.get(legacy_key)
        if legacy is not None:
            pair = (new_key, legacy_key)
            if pair not in _WARNED_ENV:
                _WARNED_ENV.add(pair)
                warnings.warn(
                    f"Environment variable {legacy_key} is deprecated; use {new_key} instead.",
                    DeprecationWarning,
                    stacklevel=2,
                )
            return legacy
    return default


def site_path() -> Path:
    raw = env("FITQ_SITE", "QF_SITE")
    if raw:
        p = Path(raw)
        if not p.is_absolute():
            raise SiteError(f"FITQ_SITE / QF_SITE must be an absolute path, got {raw!r}")
        return p
    return ROOT.parent / "site.json"


@lru_cache(maxsize=None)
def site() -> dict:
    p = site_path()
    if not p.exists():
        raise SiteError(
            f"site configuration {p} not found (set FITQ_SITE or write site.json beside the package root)"
        )
    d = json.loads(p.read_text())
    if d.get("format") != FORMAT:
        raise SiteError(f"{p}: format {d.get('format')!r}, expected {FORMAT!r}")
    return d


def clear_cache() -> None:
    site.cache_clear()


def value(*keys: str):
    d = site()
    for k in keys:
        if not isinstance(d, dict) or k not in d:
            raise SiteError(f"{site_path()}: no key {'.'.join(keys)}")
        d = d[k]
    return d

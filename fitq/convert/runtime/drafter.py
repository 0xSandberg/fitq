# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Morrowmake
"""Compatibility re-export of ``fitq.convert.drafter``."""
from fitq.convert.drafter import *  # noqa: F401, F403
from fitq.convert.drafter import main

if __name__ == "__main__":
    raise SystemExit(main())

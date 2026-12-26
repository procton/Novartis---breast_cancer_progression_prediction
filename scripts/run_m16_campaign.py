#!/usr/bin/env python3
"""Run the M16 CPU-only joint longitudinal health-state research campaign."""

from __future__ import annotations

import json
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
SRC = REPO_ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from novartis_pfs.m16.runner import main  # noqa: E402

if __name__ == "__main__":
    raise SystemExit(main())

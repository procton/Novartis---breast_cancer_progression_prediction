#!/usr/bin/env python3
"""Run versioned M22.1 documentation comparator-attribution correction."""

from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))

from novartis_pfs.m22_1.correction import run_m22_1_correction


def main() -> int:
    result = run_m22_1_correction(ROOT)
    print(json.dumps(result, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

#!/usr/bin/env python3
"""Run the locked M25R.2 PriorMED temporal eligibility four-arm campaign."""

from __future__ import annotations

import json
import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))

for key in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
    os.environ.setdefault(key, "1")

from novartis_pfs.m25r_2.runner import run_m25r2_campaign


def main() -> int:
    result = run_m25r2_campaign(repo_root=ROOT, data_root=ROOT / "data")
    print(json.dumps(result, indent=2, sort_keys=True, default=str))
    return 0 if str(result.get("status")) == "M25R_2_TEMPORAL_CONTRACT_VERIFIED" else 2


if __name__ == "__main__":
    raise SystemExit(main())

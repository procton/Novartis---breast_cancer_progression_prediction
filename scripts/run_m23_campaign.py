#!/usr/bin/env python3
"""Run the locked M23 score-normalization and component-integration campaign."""

from __future__ import annotations

import json
import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))

# Bounded deterministic thread policy (CPU-only, no nested oversubscription).
for key in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
    os.environ.setdefault(key, "1")

from novartis_pfs.m23.runner import run_m23_campaign


def main() -> int:
    result = run_m23_campaign(repo_root=ROOT)
    print(json.dumps(result, indent=2, sort_keys=True, default=str))
    return 0 if result.get("execution_status") == "COMPLETE" else 2


if __name__ == "__main__":
    raise SystemExit(main())

#!/usr/bin/env python3
"""Run the authorized M30.1 bootstrap reporting correction and verification."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
SRC = REPO_ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from novartis_pfs.m30_1.correction import run_m30_1_correction  # noqa: E402


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--repo-root", default=str(REPO_ROOT))
    parser.add_argument("--data-root", default="data")
    parser.add_argument("--config", default="configs/m30_1_bootstrap_reporting_correction.json")
    args = parser.parse_args()
    result = run_m30_1_correction(
        repo_root=args.repo_root,
        data_root=args.data_root,
        config_path=args.config,
    )
    print(json.dumps({
        "final_correction_status": result["status"],
        "scientific_status": result["scientific_status"],
        "config_file_sha256": result["config_file_sha256"],
        "implementation_combined_sha256": result["implementation_combined_sha256"],
        "defect_affected_count": result["defect_affected_count"],
        "oracle_status": result["oracle_status"],
        "consistency_status": result["consistency_status"],
        "protected_evidence_status": result["protected_evidence_status"],
    }, indent=2, sort_keys=True))
    return 0 if result["status"] != "M30_1_CORRECTION_BLOCKED" else 1


if __name__ == "__main__":
    raise SystemExit(main())

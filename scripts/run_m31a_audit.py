#!/usr/bin/env python3
"""Run the authorized M31A static competitive architecture audit (no training)."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
SRC = REPO_ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from novartis_pfs.m31a.runner import run_m31a_audit  # noqa: E402


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--repo-root", default=str(REPO_ROOT))
    parser.add_argument("--config", default="configs/m31a_competitive_architecture_audit.json")
    args = parser.parse_args()
    result = run_m31a_audit(repo_root=args.repo_root, config_path=args.config)
    print(json.dumps({
        "final_status": result["status"],
        "config_file_sha256": result["config_file_sha256"],
        "implementation_combined_sha256": result["implementation_combined_sha256"],
        "notebooks_verified": result["notebooks_verified"],
        "branch_count": result["branch_count"],
        "feature_rows": result["feature_rows"],
        "restriction_rows": result["restriction_rows"],
        "historical_coverage_rows": result["historical_coverage_rows"],
        "findings_count": result["findings_count"],
        "internal_consistency_status": result["internal_consistency_status"],
        "protected_evidence_status": result["protected_evidence_status"],
    }, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

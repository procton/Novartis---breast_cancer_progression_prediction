#!/usr/bin/env python3
"""Run the authorized M32A foundation-model/dependency reassessment (no training)."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
SRC = REPO_ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from novartis_pfs.m32a.runner import run_m32a_audit  # noqa: E402


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--repo-root", default=str(REPO_ROOT))
    parser.add_argument("--config", default="configs/m32a_foundation_dependency_reassessment.json")
    args = parser.parse_args()
    result = run_m32a_audit(repo_root=args.repo_root, config_path=args.config)
    print(json.dumps({
        "final_status": result["final_status"],
        "config_file_sha256": result["config_file_sha256"],
        "implementation_combined_sha256": result["implementation_combined_sha256"],
        "component_count": result["component_count"],
        "source_count": result["source_count"],
        "models_assessed": result["models_assessed"],
        "rubric_candidate_count": result["rubric_candidate_count"],
        "csv_rows": result["csv_rows"],
        "internal_consistency_status": result["internal_consistency_status"],
        "protected_evidence_status": result["protected_evidence_status"],
        "campaign_wall_seconds": result["runtime"]["campaign_wall_seconds"],
        "peak_rss_kib": result["runtime"]["peak_rss_kib"],
    }, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

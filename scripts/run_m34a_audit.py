#!/usr/bin/env python3
"""Run the authorized M34A static competitive-reference replication audit."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
SRC = REPO_ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from novartis_pfs.m34a.runner import run_m34a_audit  # noqa: E402


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--repo-root", default=str(REPO_ROOT))
    parser.add_argument("--config", default="configs/m34a_competitive_replication.json")
    parser.add_argument("--no-write", action="store_true")
    args = parser.parse_args()
    result = run_m34a_audit(repo_root=args.repo_root, config_path=args.config, write_reports=not args.no_write)
    print(json.dumps({
        "final_status": result["final_status"],
        "config_file_sha256": result["config_file_sha256"],
        "implementation_combined_sha256": result["implementation_combined_sha256"],
        "reference_sha256": result["reference_sha256"],
        "exact_reference_identified": result["exact_reference_identified"],
        "compliance_material_blocker_count": result["compliance_material_blocker_count"],
        "traceability_operation_count": result["traceability_operation_count"],
        "model_inventory_row_count": result["model_inventory_row_count"],
        "numerical_parity": result["numerical_parity"],
        "runtime": {
            "analysis_wall_seconds": result["runtime"]["analysis_wall_seconds"],
            "wall_seconds_before_runtime_write": result["runtime"]["wall_seconds_before_runtime_write"],
            "peak_rss_kib": result["runtime"]["peak_rss_kib"],
            "peak_rss_gib": result["runtime"]["peak_rss_gib"],
            "within_wall_budget": result["runtime"]["within_wall_budget"],
            "within_target_rss": result["runtime"]["within_target_rss"],
        },
        "reports_written": len(result["reports_written"]),
    }, indent=2, sort_keys=True, default=str))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

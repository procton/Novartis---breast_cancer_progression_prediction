#!/usr/bin/env python3
"""Run the authorized M33B cross-modal temporal survival correction campaign."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
SRC = REPO_ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from novartis_pfs.m33b.runner import run_m33b_campaign  # noqa: E402


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--repo-root", default=str(REPO_ROOT))
    parser.add_argument("--data-root", default="data")
    parser.add_argument("--config", default="configs/m33b_temporal_survival_correction.json")
    parser.add_argument("--no-resume", action="store_true")
    args = parser.parse_args()
    result = run_m33b_campaign(
        repo_root=args.repo_root,
        data_root=args.data_root,
        config_path=args.config,
        resume=not args.no_resume,
    )
    print(
        json.dumps(
            {
                "final_status": result.get("status"),
                "config_sha256": result.get("config_sha256"),
                "experiment_fingerprint": result.get("experiment_fingerprint"),
                "implementation_combined_sha256": result.get("implementation_combined_sha256"),
                "runtime": result.get("runtime"),
                "primary_passes": result.get("decision", {}).get("primary_candidate_all_checks_pass"),
                "secondary_passing": result.get("decision", {}).get("secondary_candidates_passing"),
            },
            indent=2,
            sort_keys=True,
            default=str,
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

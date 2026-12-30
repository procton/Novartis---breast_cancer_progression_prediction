#!/usr/bin/env python3
"""Run the authorized M32B CatBoost survival and kernel reconstruction campaign."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
SRC = REPO_ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from novartis_pfs.m32b.runner import run_m32b_campaign  # noqa: E402


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--repo-root", default=str(REPO_ROOT))
    parser.add_argument("--data-root", default="data")
    parser.add_argument("--config", default="configs/m32b_catboost_kernel_competitive.json")
    parser.add_argument("--no-resume", action="store_true")
    args = parser.parse_args()
    result = run_m32b_campaign(repo_root=args.repo_root, data_root=args.data_root,
                               config_path=args.config, resume=not args.no_resume)
    print(json.dumps({
        "final_status": result.get("status"),
        "config_sha256": result.get("config_sha256"),
        "experiment_fingerprint": result.get("experiment_fingerprint"),
        "implementation_combined_sha256": result.get("implementation_combined_sha256"),
        "protected_status": result.get("protected", {}).get("status"),
        "consistency_status": result.get("consistency", {}).get("status"),
        "campaign_wall_seconds": result.get("runtime", {}).get("campaign_wall_seconds"),
        "main_peak_rss_kib": result.get("runtime", {}).get("measured_main_peak_rss_kib"),
        "worker_peak_rss_kib_max": result.get("runtime", {}).get("measured_worker_peak_rss_kib_max"),
        "first_fold_feasibility_probe": result.get("first_fold_feasibility_probe"),
    }, indent=2, sort_keys=True, default=str))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

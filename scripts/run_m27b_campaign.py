#!/usr/bin/env python3
"""Run the authorized M27B targeted ECOG change and incremental risk correction campaign (CPU-only)."""

from __future__ import annotations

import argparse
import json
import os
import resource
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))

# Conservative CPU-only thread settings established before NumPy/SciPy/XGBoost imports.
os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--repo-root", default=str(ROOT))
    parser.add_argument("--data-root", default="data")
    parser.add_argument("--config", default="configs/m27b_ecog_incremental_risk.json")
    parser.add_argument("--no-resume", action="store_true", help="Recompute folds even if valid checkpoints exist")
    args = parser.parse_args()
    from novartis_pfs.m27b.runner import run_m27b_campaign

    t0 = time.perf_counter()
    result = run_m27b_campaign(
        repo_root=args.repo_root,
        data_root=args.data_root,
        config_path=args.config,
        resume=not args.no_resume,
    )
    wall = time.perf_counter() - t0
    peak = int(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)
    summary = {
        "final_scientific_status": result["status"],
        "config_file_sha256": result["config_sha256"],
        "experiment_fingerprint": result["experiment_fingerprint"],
        "implementation_combined_sha256": result["implementation_combined_sha256"],
        "campaign_wall_seconds": float(wall),
        "peak_rss_kib": peak,
        "protected_evidence_status": result.get("protected_evidence", {}).get("status"),
        "historical_protection_status": result.get("protected_evidence", {}).get("historical_protection_verifier", {}).get("status"),
    }
    print(json.dumps(summary, indent=2, sort_keys=True))
    return 0 if result["status"] in (
        "M27B_COMPETITIVE_CANDIDATE_FOR_REVIEW",
        "M27B_COMPETITIVE_PRIORITY_UNRESOLVED",
        "M27B_COMPETITIVE_PRIORITY_NOT_SUPPORTED",
    ) else 2


if __name__ == "__main__":
    raise SystemExit(main())

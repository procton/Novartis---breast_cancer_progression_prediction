#!/usr/bin/env python3
"""Run the complete authorized M26 frozen-development research campaign (CPU-only)."""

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

# CPU-only single-thread settings must be established before NumPy/SciPy imports.
os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--repo-root", default=str(ROOT))
    parser.add_argument("--data-root", default="data")
    parser.add_argument("--config", default="configs/m26_time_dependent_pairwise_survival.json")
    parser.add_argument("--no-resume", action="store_true", help="Recompute folds even if valid checkpoints exist")
    args = parser.parse_args()
    from novartis_pfs.m26.runner import run_m26_campaign

    t0 = time.perf_counter()
    result = run_m26_campaign(
        repo_root=args.repo_root,
        data_root=args.data_root,
        config_path=args.config,
        resume=not args.no_resume,
    )
    wall = time.perf_counter() - t0
    peak = int(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)
    summary = {
        "principal_status": result["status"],
        "config_sha256": result["config_sha256"],
        "experiment_fingerprint": result["experiment_fingerprint"],
        "implementation_combined_sha256": result["implementation_combined_sha256"],
        "campaign_wall_seconds": float(wall),
        "peak_rss_kib": peak,
        "protected_evidence_status": result["protected_evidence"]["status"],
    }
    print(json.dumps(summary, indent=2, sort_keys=True))
    return 0 if result["protected_evidence"]["status"] == "PASS" else 2


if __name__ == "__main__":
    raise SystemExit(main())

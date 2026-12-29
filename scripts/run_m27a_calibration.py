#!/usr/bin/env python3
"""Run the complete authorized M27A synthetic statistical calibration (CPU-only)."""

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

os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--repo-root", default=str(ROOT))
    parser.add_argument("--config", default="configs/m27a_birs_statistical_engine.json")
    parser.add_argument("--no-resume", action="store_true", help="Ignore existing M27A private checkpoints")
    args = parser.parse_args()
    from novartis_pfs.m27a.runner import run_m27a_calibration

    t0 = time.perf_counter()
    result = run_m27a_calibration(
        repo_root=args.repo_root,
        config_path=args.config,
        resume=not args.no_resume,
    )
    wall = time.perf_counter() - t0
    peak = int(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)
    summary = {
        "principal_status": result["status"],
        "config_sha256": result.get("config_sha256"),
        "canonical_config_sha256": result.get("canonical_config_sha256"),
        "experiment_fingerprint": result.get("experiment_fingerprint"),
        "implementation_combined_sha256": result.get("implementation_combined_sha256"),
        "scientific_wall_seconds": float(wall),
        "peak_rss_kib": peak,
        "protected_evidence_status": result.get("protected_evidence", {}).get("status"),
        "numerical_verification_status": result.get("numerical_verification", {}).get("status"),
    }
    print(json.dumps(summary, indent=2, sort_keys=True))
    return 0 if result.get("numerical_verification", {}).get("status") == "PASS" else 2


if __name__ == "__main__":
    raise SystemExit(main())

#!/usr/bin/env python3
"""Run the authorized M21 anonymous phenotype representation-learning campaign (CPU-only)."""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path

os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")

from novartis_pfs.m21.runner import run_m21_campaign


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--repo-root", default=".")
    parser.add_argument("--config", default="configs/m21_anonymous_phenotype_learning.json")
    parser.add_argument("--data-root", default="data")
    parser.add_argument("--artifacts-root", default="artifacts/m21")
    parser.add_argument("--skip-campaign", action="store_true")
    args = parser.parse_args()
    summary = run_m21_campaign(
        repo_root=Path(args.repo_root),
        config_path=Path(args.config),
        data_root=Path(args.data_root),
        artifacts_root=Path(args.artifacts_root),
        skip_campaign=bool(args.skip_campaign),
    )
    print(json.dumps(summary, indent=2, sort_keys=True))
    return 0 if summary.get("principal_status") != "M21_BLOCKED_INTEGRITY_OR_NUMERICAL_FAILURE" else 2


if __name__ == "__main__":
    raise SystemExit(main())

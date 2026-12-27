#!/usr/bin/env python3
"""Run the authorized M21.1 effective-regularization decomposition campaign (CPU-only)."""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path

os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")

from novartis_pfs.m21_1.runner import run_m21_1_campaign


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--repo-root", default=".")
    parser.add_argument("--config", default="configs/m21_1_regularization_decomposition.json")
    parser.add_argument("--data-root", default="data")
    parser.add_argument("--artifacts-root", default="artifacts/m21_1")
    args = parser.parse_args()
    summary = run_m21_1_campaign(
        repo_root=Path(args.repo_root),
        config_path=Path(args.config),
        data_root=Path(args.data_root),
        artifacts_root=Path(args.artifacts_root),
    )
    print(json.dumps(summary, indent=2, sort_keys=True))
    return 0 if summary.get("execution_status") != "BLOCKED_OR_FAILED" else 2


if __name__ == "__main__":
    raise SystemExit(main())

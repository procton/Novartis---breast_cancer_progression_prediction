#!/usr/bin/env python3
"""Run the M12B CPU-only survival-aware augmentation campaign (resumable checkpoints)."""

from __future__ import annotations

import os

os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")

import argparse
import dataclasses
import json
from pathlib import Path

from novartis_pfs.m12b.runner import run_m12b_campaign


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--repo-root", default=None)
    parser.add_argument("--config", default="configs/m12b_survival_augmentation.json")
    parser.add_argument("--data-root", default="data")
    parser.add_argument("--artifacts-root", default="artifacts/m12b")
    parser.add_argument("--reports-dir", default=None)
    args = parser.parse_args()
    root = Path(args.repo_root).resolve() if args.repo_root else Path(__file__).resolve().parents[1]
    result = run_m12b_campaign(
        repo_root=root,
        config_path=args.config,
        data_root=args.data_root,
        artifacts_root=args.artifacts_root,
        reports_dir=args.reports_dir,
    )
    print(json.dumps(result, indent=2, sort_keys=True, allow_nan=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

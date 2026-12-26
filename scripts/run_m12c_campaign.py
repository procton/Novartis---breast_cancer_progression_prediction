#!/usr/bin/env python3
"""Run the M12C locked CPU-only clinical information recovery campaign."""

from __future__ import annotations

import os

os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")

import argparse
import json
from pathlib import Path

from novartis_pfs.m12c.runner import run_m12c_campaign


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--repo-root", default=None)
    parser.add_argument("--config", default="configs/m12c_clinical_information_recovery.json")
    parser.add_argument("--data-root", default="data")
    parser.add_argument("--artifacts-root", default="artifacts/m12c")
    parser.add_argument("--reports-dir", default=None)
    args = parser.parse_args()
    root = Path(args.repo_root).resolve() if args.repo_root else Path(__file__).resolve().parents[1]
    result = run_m12c_campaign(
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

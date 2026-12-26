#!/usr/bin/env python3
"""Run the M13 CPU-only nonlinear multi-horizon survival-learning campaign."""

from __future__ import annotations

import os

os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")

import argparse
import json
from pathlib import Path

from novartis_pfs.m13.runner import (
    M13BudgetStop,
    M13ResourceError,
    run_m13_campaign,
)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--repo-root", default=None)
    parser.add_argument("--config", default="configs/m13_multihorizon_survival.json")
    parser.add_argument("--data-root", default="data")
    parser.add_argument("--artifacts-root", default="artifacts/m13")
    parser.add_argument("--reports-dir", default=None)
    parser.add_argument("--budget-seconds", type=float, default=None)
    args = parser.parse_args()
    root = Path(args.repo_root).resolve() if args.repo_root else Path(__file__).resolve().parents[1]
    try:
        result = run_m13_campaign(
            repo_root=root,
            config_path=args.config,
            data_root=args.data_root,
            artifacts_root=args.artifacts_root,
            reports_dir=args.reports_dir,
            budget_seconds=args.budget_seconds,
        )
    except M13BudgetStop as exc:
        print(json.dumps({
            "status": "RESUMABLE_BUDGET_STOP",
            "stop_condition": "M13_BLOCKED_VALIDATION_OR_RESOURCE_FAILURE",
            "message": str(exc),
        }, indent=2, sort_keys=True))
        return 3
    except M13ResourceError as exc:
        print(json.dumps({
            "status": "RESOURCE_FAILURE",
            "stop_condition": "M13_BLOCKED_VALIDATION_OR_RESOURCE_FAILURE",
            "message": str(exc),
        }, indent=2, sort_keys=True))
        return 3
    print(json.dumps(result, indent=2, sort_keys=True, allow_nan=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

#!/usr/bin/env python3
"""Run the M15 CPU-only cross-fitted concordance stacking research campaign."""

from __future__ import annotations

import os

os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")

import argparse
import json
from pathlib import Path

from novartis_pfs.m15.runner import (
    M15BudgetStop,
    M15ExperimentError,
    M15IntegrityError,
    run_m15_campaign,
)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--repo-root", default=None)
    parser.add_argument("--config", default="configs/m15_concordance_stacking.json")
    parser.add_argument("--data-root", default="data")
    parser.add_argument("--artifacts-root", default="artifacts/m15")
    parser.add_argument("--reports-dir", default=None)
    parser.add_argument("--budget-seconds", type=float, default=None)
    args = parser.parse_args()
    root = Path(args.repo_root).resolve() if args.repo_root else Path(__file__).resolve().parents[1]
    try:
        result = run_m15_campaign(
            repo_root=root,
            config_path=args.config,
            data_root=args.data_root,
            artifacts_root=args.artifacts_root,
            reports_dir=args.reports_dir,
            budget_seconds=args.budget_seconds,
        )
    except M15BudgetStop as exc:
        print(json.dumps({
            "status": "RESUMABLE_BUDGET_STOP",
            "stop_condition": "M15_PARTIAL_RESUMABLE",
            "message": str(exc),
        }, indent=2, sort_keys=True))
        return 3
    except M15IntegrityError as exc:
        print(json.dumps({
            "status": "BLOCKED_INTEGRITY",
            "stop_condition": "M15_BLOCKED_REFERENCE_OR_CROSSFIT_INTEGRITY",
            "message": str(exc)[:1000],
        }, indent=2, sort_keys=True))
        return 4
    except M15ExperimentError as exc:
        print(json.dumps({
            "status": "FAILED",
            "message": str(exc)[:1000],
        }, indent=2, sort_keys=True))
        return 4
    print(json.dumps(result, indent=2, sort_keys=True, allow_nan=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

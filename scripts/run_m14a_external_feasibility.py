#!/usr/bin/env python3
"""Run M14A bounded private feasibility inspection and emit aggregate reports."""

from __future__ import annotations

import os

os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")

import argparse
import json
from pathlib import Path

from novartis_pfs.m14a.runner import (
    M14ADataIntegrityError,
    M14AFeasibilityError,
    M14ALicenseGateError,
    run_m14a_feasibility,
)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--repo-root", default=None)
    parser.add_argument("--config", default="configs/m14a_external_transfer_feasibility.json")
    parser.add_argument("--local-root", default="experiments/local/m14a")
    parser.add_argument("--reports-dir", default=None)
    parser.add_argument("--offline", action="store_true", help="Use validated private metadata/file snapshots without network")
    args = parser.parse_args()
    root = Path(args.repo_root).resolve() if args.repo_root else Path(__file__).resolve().parents[1]
    try:
        result = run_m14a_feasibility(
            repo_root=root,
            config_path=args.config,
            local_root=args.local_root,
            reports_dir=args.reports_dir,
            offline=args.offline,
        )
    except (M14ALicenseGateError, M14ADataIntegrityError, M14AFeasibilityError) as exc:
        print(json.dumps({
            "status": "BLOCKED_OR_INVALID",
            "stop_condition": "M14A_BLOCKED_BY_LICENSE_ACCESS_OR_DATA_INTEGRITY",
            "message": str(exc),
        }, indent=2, sort_keys=True))
        return 3
    print(json.dumps(result, indent=2, sort_keys=True, allow_nan=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

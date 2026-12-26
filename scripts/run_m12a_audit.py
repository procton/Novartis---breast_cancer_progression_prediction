#!/usr/bin/env python3
"""Generate the M12A data-centric survival learning audit deliverables.

CPU-only metadata/evidence audit: no model training, no synthetic campaign, no external
patient-level download, no confirmation/test access, no notebook or submission.
"""

from __future__ import annotations

import os

os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")

import argparse
import dataclasses
import json
from pathlib import Path

from novartis_pfs.m12a.runner import run_m12a_audit


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--repo-root", default=None)
    parser.add_argument("--config", default="configs/m12a_data_centric_research.json")
    args = parser.parse_args()
    repo_root = Path(args.repo_root).resolve() if args.repo_root else Path(__file__).resolve().parents[1]
    result = run_m12a_audit(repo_root=repo_root, config_path=args.config)
    print(
        json.dumps(
            {
                "config_sha256": result.config_sha256,
                "deliverables": result.deliverables,
                "protected_files_verified": result.protected_files_verified,
                "raw_csvs_verified": result.raw_csvs_verified,
                "private_artifacts_verified": result.private_artifacts_verified,
                "stop_condition": result.stop_condition,
            },
            indent=2,
            sort_keys=True,
            allow_nan=False,
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

#!/usr/bin/env python3
"""Run M10 selected-architecture interpretability and final robustness audit."""

from __future__ import annotations

import os

os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")

import argparse
import json
from pathlib import Path

from novartis_pfs.m10.runner import run_m10_audit


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-root", default="data")
    parser.add_argument("--config", default="configs/m10_interpretability_audit.json")
    parser.add_argument("--artifacts-root", default="artifacts/m10")
    parser.add_argument(
        "--force-refit",
        action="store_true",
        help="Ignore cached per-fold audit results and refit the locked K03 components on all 15 folds.",
    )
    args = parser.parse_args()
    repo_root = Path(__file__).resolve().parents[1]
    config_path = Path(args.config)
    if not config_path.is_absolute():
        config_path = repo_root / config_path
    summary = run_m10_audit(
        data_root=args.data_root,
        config_path=config_path,
        artifacts_root=args.artifacts_root,
        force_refit=bool(args.force_refit),
    )
    print(json.dumps(summary, indent=2, sort_keys=True, allow_nan=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

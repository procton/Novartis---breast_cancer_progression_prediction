#!/usr/bin/env python3
"""Run M11/K04 final release audit, full-data refit, notebook generation and parity."""

from __future__ import annotations

import os

os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")

import argparse
import json
from pathlib import Path

from novartis_pfs.m11.runner import run_m11_k04_release


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-root", default="data")
    parser.add_argument("--config", default="configs/k04_full_data_refit.json")
    parser.add_argument("--notebook", default="notebooks/k04_full_data_three_family_ensemble.ipynb")
    parser.add_argument("--provenance", default="reports/k04_notebook_provenance.json")
    parser.add_argument("--artifacts-root", default="artifacts/k04")
    args = parser.parse_args()
    repo_root = Path(__file__).resolve().parents[1]
    summary = run_m11_k04_release(
        data_root=args.data_root,
        config_path=args.config,
        notebook_path=args.notebook,
        provenance_path=args.provenance,
        artifacts_root=args.artifacts_root,
    )
    print(json.dumps(summary, indent=2, sort_keys=True, allow_nan=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

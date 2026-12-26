#!/usr/bin/env python3
"""Run K04.1a native-runtime compatibility audit, notebook check and parity reports."""

from __future__ import annotations

import os

os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")

import argparse
import json
from pathlib import Path

from novartis_pfs.m11.k04_1a_runner import run_k04_1a_compatibility


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-root", default="data")
    parser.add_argument("--config", default="configs/k04_1a_kaggle_native_runtime.json")
    parser.add_argument("--notebook", default="notebooks/k04_1a_native_runtime_ensemble.ipynb")
    parser.add_argument("--provenance", default="reports/k04_1a_notebook_provenance.json")
    parser.add_argument("--native-python", default=None)
    args = parser.parse_args()
    summary = run_k04_1a_compatibility(
        data_root=args.data_root,
        config_path=args.config,
        notebook_path=args.notebook,
        provenance_path=args.provenance,
        native_python_path=args.native_python,
    )
    print(json.dumps(summary, indent=2, sort_keys=True, allow_nan=False))
    return 0 if summary.get("status") == "PASS" else 1


if __name__ == "__main__":
    raise SystemExit(main())

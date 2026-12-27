#!/usr/bin/env python3
"""Run authorized M21.1a evidence corrections and provenance/standardization audits."""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path

os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")

from novartis_pfs.m21_1a.runner import run_m21_1a_corrections


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--repo-root", default=".")
    parser.add_argument("--data-root", default="data")
    parser.add_argument("--artifacts-root", default="artifacts/m21")
    parser.add_argument("--no-write", action="store_true")
    args = parser.parse_args()
    result = run_m21_1a_corrections(
        repo_root=Path(args.repo_root),
        data_root=Path(args.data_root),
        artifacts_root=Path(args.artifacts_root),
        write=not args.no_write,
    )
    print(json.dumps(result, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

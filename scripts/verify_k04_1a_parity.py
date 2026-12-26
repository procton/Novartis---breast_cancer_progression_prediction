#!/usr/bin/env python3
"""Run K04.1a cross-environment and same-runtime parity verification only."""

from __future__ import annotations

import os
os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
import argparse
import json
from pathlib import Path
from novartis_pfs.deployment.k04_1a_parity import run_k04_1a_parity


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-root", default="data")
    parser.add_argument("--config", default="configs/k04_1a_kaggle_native_runtime.json")
    parser.add_argument("--notebook", default="notebooks/k04_1a_native_runtime_ensemble.ipynb")
    parser.add_argument("--native-python", default=None)
    args = parser.parse_args()
    root = Path(__file__).resolve().parents[1]
    res = run_k04_1a_parity(repo_root=root, data_root=root / args.data_root,
                           config_path=args.config, notebook_path=args.notebook,
                           native_python_path=args.native_python)
    print(json.dumps({
        "local_notebook_parity_status": res["local_notebook_parity"]["parity_status"],
        "cross_environment_parity_status": res["cross_environment_parity"]["parity_status"],
        "timing": res["timing"],
    }, indent=2, sort_keys=True))
    return 0 if (res["local_notebook_parity"]["parity_status"] == "PASS"
                 and res["cross_environment_parity"]["parity_status"] == "PASS") else 1


if __name__ == "__main__":
    raise SystemExit(main())

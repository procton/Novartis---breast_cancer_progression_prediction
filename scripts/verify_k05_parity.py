#!/usr/bin/env python3
"""Run M25B K05 cross-runtime, clean-process notebook and dynamic fixture parity."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))

from novartis_pfs.deployment.k05_parity import run_k05_parity


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--repo-root", default=str(ROOT))
    parser.add_argument("--reuse-existing", action="store_true")
    args = parser.parse_args()
    result = run_k05_parity(Path(args.repo_root), reuse_existing=bool(args.reuse_existing))
    print(json.dumps({
        "local_notebook_parity": result["local_notebook_parity"]["status"],
        "dynamic_inference": result["dynamic_inference"]["status"],
        "cross_environment": result["cross_environment"]["status"],
        "native_runtime": result["native_runtime"]["status"],
    }, sort_keys=True))
    if any(result[k]["status"] == "FAIL" for k in ("local_notebook_parity", "dynamic_inference", "cross_environment", "native_runtime")):
        return 2
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

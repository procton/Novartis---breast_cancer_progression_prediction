#!/usr/bin/env python3
"""Run K06 same-runtime notebook parity, dynamic cohort and cross-runtime checks."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--repo-root", default=str(ROOT))
    parser.add_argument("--reuse-existing", action="store_true")
    args = parser.parse_args()
    from novartis_pfs.deployment.k06_parity import run_k06_parity
    result = run_k06_parity(Path(args.repo_root), reuse_existing=bool(args.reuse_existing))
    print(json.dumps({
        "local_notebook_parity": result["local_notebook_parity"]["status"],
        "dynamic_cohort_validation": result["local_notebook_parity"]["dynamic_cohort_validation"]["status"],
        "cross_environment_parity": result["cross_environment"]["status"],
        "native_runtime_compatibility": result["native_runtime"]["status"],
        "supported_runtime_profile_ids": result["native_runtime"]["supported_runtime_profile_ids"],
        "total_wall_seconds": result["runtime_summary"]["total_wall_seconds"],
    }, sort_keys=True))
    ok = all(result[k]["status"] == "PASS" for k in ("local_notebook_parity", "cross_environment", "native_runtime"))
    return 0 if ok else 2


if __name__ == "__main__":
    raise SystemExit(main())

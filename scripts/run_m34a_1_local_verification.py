#!/usr/bin/env python3
"""Run M34A.1 local safe verification and write required reports."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))

from novartis_pfs.m34a_1.local_verify import run_local_verification  # noqa: E402
from novartis_pfs.m34a_1.reporting import write_m34a_1_reports  # noqa: E402


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--repo-root", default=str(ROOT))
    args = parser.parse_args()
    result = run_local_verification(args.repo_root)
    written = write_m34a_1_reports(args.repo_root, result)
    print(json.dumps({
        "final_principal_status": written["decision"]["final_principal_status"],
        "all_local_checks_passed": result["all_local_checks_passed"],
        "checks": result["checks"],
        "runtime_seconds": result["runtime_seconds"],
        "actual_survivalpfn_status": result["actual_local_survivalpfn_result"].get("status"),
        "actual_tabpfn_status": result["actual_local_tabpfn_result"].get("status"),
        "reports_written": len(written["reports_written"]),
    }, indent=2, sort_keys=True, default=str))
    return 0 if result["all_local_checks_passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())

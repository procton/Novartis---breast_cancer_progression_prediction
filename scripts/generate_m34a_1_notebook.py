#!/usr/bin/env python3
"""Deterministically generate the M34A.1 Kaggle research preflight notebook."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))

from novartis_pfs.m34a_1.notebook import build_m34a_1_notebook, verify_m34a_1_notebook  # noqa: E402


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--repo-root", default=str(ROOT))
    parser.add_argument("--config", default="configs/m34a_1_runtime_preflight.json")
    parser.add_argument("--notebook-path", default="notebooks/releases/m34a_1_kaggle_runtime_preflight.ipynb")
    parser.add_argument("--provenance-path", default="reports/m34a_1_notebook_provenance.json")
    args = parser.parse_args()
    prov = build_m34a_1_notebook(
        repo_root=args.repo_root, config_path=args.config,
        notebook_path=args.notebook_path, provenance_path=args.provenance_path,
        write_files=True, require_locked_config=True,
    )
    check = verify_m34a_1_notebook(args.repo_root)
    print(json.dumps({
        "status": "PASS" if check["all_checks_passed"] else "FAIL",
        "notebook_path": prov["notebook_path"],
        "notebook_sha256": prov["notebook_sha256"],
        "size_bytes": prov["size_bytes"],
        "cell_counts": prov["cell_counts"],
        "source_definition_count": prov["source_definition_count"],
        "policy_scan_passed": prov["policy_scan"]["all_checks_passed"],
    }, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

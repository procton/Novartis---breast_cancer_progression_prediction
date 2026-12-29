#!/usr/bin/env python3
"""Run the complete K06 release audit and write all required evidence reports."""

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
    parser.add_argument("--data-root", default="data")
    parser.add_argument("--config", default="configs/k06_treatment_neutral_ensemble.json")
    parser.add_argument("--reuse-parity", action="store_true")
    args = parser.parse_args()
    from novartis_pfs.deployment.k06_release import audit_k06_release
    result = audit_k06_release(
        repo_root=args.repo_root, data_root=args.data_root, config_path=args.config,
        reuse_parity=bool(args.reuse_parity),
    )
    dec = result["decision"]
    print(json.dumps({
        "final_release_status": dec["final_release_status"],
        "all_checks_passed": dec["all_checks_passed"],
        "notebook_sha256": dec["notebook_sha256"],
        "notebook_size_bytes": dec["notebook_size_bytes"],
        "campaign_wall_seconds": result["runtime_resources"]["campaign_wall_seconds"],
        "peak_rss_kib_process": result["runtime_resources"]["peak_rss_kib_process"],
    }, sort_keys=True))
    return 0 if dec["final_release_status"] == "K06_READY_FOR_MANUAL_KAGGLE_EXECUTION" else 2


if __name__ == "__main__":
    raise SystemExit(main())

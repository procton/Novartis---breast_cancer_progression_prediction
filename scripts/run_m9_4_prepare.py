#!/usr/bin/env python3
"""M9.4A PREPARE: verify/lock confirmation protocol, candidate lock and reference normalization.

Development-only preparation; never evaluates confirmation outcomes or scores
confirmation performance. Requires prior acceptance of M9.3 and separate Owner
authorization for the later M9.4B execution stage.
"""

from __future__ import annotations

import os

os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")

import argparse
import json
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT / "src") not in sys.path:
    sys.path.insert(0, str(REPO_ROOT / "src"))

from novartis_pfs.m9_4.protocol import prepare_m9_4a_reports  # noqa: E402


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-root", default="data")
    parser.add_argument("--protocol", default="configs/m9_4_confirmation_protocol.json")
    parser.add_argument("--reports-dir", default="reports")
    parser.add_argument("--artifacts-root", default=None)
    parser.add_argument(
        "--force-recompute-reference",
        action="store_true",
        help="Recompute the development-only cross-fitted TabICL reference normalization.",
    )
    args = parser.parse_args()
    result = prepare_m9_4a_reports(
        data_root=args.data_root,
        config_path=args.protocol,
        artifacts_root=args.artifacts_root,
        force_recompute_reference=bool(args.force_recompute_reference),
        reports_dir=args.reports_dir,
    )
    payload = {
        "status": "PASS",
        "stage": "PREPARE",
        "protocol_config_sha256": result["readiness"]["protocol_config_sha256"],
        "panel_lock_sha256": result["candidate_lock"]["panel_lock_sha256"],
        "candidate_lock_hashes": result["candidate_lock"]["candidate_lock_hashes"],
        "reference_split_fingerprint": result["reference_manifest"]["reference_split"]["overall_fingerprint"],
        "reference_normalization_all_checks_passed": result["reference_manifest"]["frozen_reference_normalization"]["all_checks_passed"],
        "confirmation_scoring_executed": False,
        "confirmation_execution_authorized": False,
        "expected_m9_4b_command": result["readiness"]["irreversible_access_gate"]["expected_command"],
        "deliverables": result["paths"],
    }
    print(json.dumps(payload, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

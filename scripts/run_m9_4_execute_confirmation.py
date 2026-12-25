#!/usr/bin/env python3
"""M9.4B EXECUTE_CONFIRMATION (NOT AUTHORIZED IN M9.4A).

Requires separate explicit Owner authorization via environment:
  M9_4_CONFIRMATION_AUTHORIZED=1
  M9_4_AUTHORIZATION_REFERENCE=<non-empty owner authorization reference>
  M9_4_LOCKED_PROTOCOL_SHA256=<locked protocol SHA-256>
and matching --expected-protocol-sha256. Verifies protocol hash before any
confirmation feature/outcome access; enforces the canonical protocol execution/
marker/receipt location (non-canonical --output-root/--reports-dir refused);
acquires an exclusive execution lock; fits development-only models; freezes
and verifies clean+stressed confirmation predictions from disk; exclusively
persists a persistent access-intent marker BEFORE invoking the target loader;
scores only the verified frozen arrays loaded from disk in one predeclared
batch; and exclusively writes an immutable evaluation receipt. The access-intent
marker persists on failure and blocks all new primary executions. --verify-only
requires an existing valid completed receipt and runs exact reproduction in an
isolated temporary directory without modifying any original artifact.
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

from novartis_pfs.m9_4.config import (  # noqa: E402
    M94ConfigError,
    load_m9_4_config,
    resolve_repo_path,
)
from novartis_pfs.m9_4.evaluation import (  # noqa: E402
    M94AuthorizationError,
    M94ConfirmationAccessError,
    execute_confirmation_evaluation,
    require_confirmation_authorization,
)
from novartis_pfs.m9_4.pipeline import build_m94_context  # noqa: E402


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-root", default="data")
    parser.add_argument("--protocol", default="configs/m9_4_confirmation_protocol.json")
    parser.add_argument("--expected-protocol-sha256", default=None)
    parser.add_argument("--output-root", default=None)
    parser.add_argument("--reports-dir", default="reports")
    parser.add_argument("--verify-only", action="store_true")
    args = parser.parse_args()
    try:
        config, config_sha, _specs = load_m9_4_config(args.protocol)
    except M94ConfigError as exc:
        print(f"M9.4 protocol verification failed: {exc}")
        return 2
    # Gate BEFORE building context or reading any confirmation feature/outcome.
    try:
        auth = require_confirmation_authorization(
            config_sha,
            expected_protocol_sha256=args.expected_protocol_sha256,
            env=os.environ,
        )
    except M94AuthorizationError as exc:
        print(f"M9.4 EXECUTE_CONFIRMATION refused: {exc}")
        return 3
    try:
        ctx = build_m94_context(
            data_root=args.data_root,
            config_path=args.protocol,
            artifacts_root=None,
        )
        result = execute_confirmation_evaluation(
            ctx,
            authorization_env=os.environ,
            expected_protocol_sha256=args.expected_protocol_sha256,
            output_root=args.output_root,
            reports_dir=args.reports_dir,
            verify_only=bool(args.verify_only),
        )
    except (M94AuthorizationError, M94ConfirmationAccessError) as exc:
        print(f"M9.4 EXECUTE_CONFIRMATION failed: {exc}")
        return 4
    receipt = result.get("receipt") or result.get("receipt_verified")
    scoring = result["scoring"]
    print(
        json.dumps(
            {
                "status": result["status"],
                "protocol_config_sha256": config_sha,
                "authorization_reference_sha256": auth["authorization_reference_sha256"],
                "recommendation": scoring["recommendation"]["recommendation"],
                "criteria_met": scoring["recommendation"]["criteria_met"],
                "inconclusive": scoring["recommendation"]["inconclusive"],
                "clean_delta_challenger_minus_k03": scoring["primary_endpoint"]["delta_challenger_minus_k03"],
                "paired_ci_95": [
                    scoring["paired_confidence_interval"]["bootstrap_delta_ci_95_low"],
                    scoring["paired_confidence_interval"]["bootstrap_delta_ci_95_high"],
                ],
                "receipt_checksum_sha256": receipt.get("receipt_checksum_sha256") if receipt else None,
                "aggregate_reports": receipt.get("aggregate_reports") if receipt else None,
            },
            indent=2,
            sort_keys=True,
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

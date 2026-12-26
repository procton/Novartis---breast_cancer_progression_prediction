#!/usr/bin/env python
"""Entry point for the M19 asymmetric/residual survival research campaign."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from novartis_pfs.m19.runner import M19BudgetError, M19ExperimentError, run_campaign


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--repo-root", default=".")
    parser.add_argument("--config", default="configs/m19_asymmetric_residual_survival.json")
    parser.add_argument("--data-root", default="data")
    parser.add_argument("--artifacts-root", default="artifacts/m19")
    parser.add_argument("--skip-campaign", action="store_true", help="Run only verification and Stage 0 reports")
    args = parser.parse_args()
    try:
        result = run_campaign(
            repo_root=args.repo_root,
            config_path=args.config,
            data_root=args.data_root,
            artifacts_root=args.artifacts_root,
            skip_campaign=args.skip_campaign,
        )
    except M19BudgetError as exc:
        print(json.dumps({"status": "M19_PARTIAL_RESUMABLE", "error": str(exc)}, indent=2))
        return 3
    except M19ExperimentError as exc:
        print(json.dumps({"status": "M19_BLOCKED_INTEGRITY_OR_PROTOCOL", "error": str(exc)}, indent=2))
        return 2
    print(json.dumps(result, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

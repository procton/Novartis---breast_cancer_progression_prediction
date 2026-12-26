#!/usr/bin/env python3
"""Run the M18 strategic reset, domain-shift adaptation and robust-ranking campaign."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))

from novartis_pfs.m18.runner import run_m18_campaign  # noqa: E402


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default="configs/m18_strategic_reset.json")
    parser.add_argument("--data-root", default="data")
    parser.add_argument("--artifacts-root", default="artifacts/m18")
    parser.add_argument("--quiet", action="store_true")
    args = parser.parse_args()
    result = run_m18_campaign(
        repo_root=ROOT,
        config_path=args.config,
        data_root=args.data_root,
        artifacts_root=args.artifacts_root,
        verbose=not args.quiet,
    )
    print(
        json.dumps(
            {
                "status": result.get("status"),
                "config_sha256": result.get("config_sha256"),
                "runtime_seconds": result.get("runtime", {}).get("wall_seconds"),
                "reports": result.get("reports", {}),
            },
            indent=2,
            sort_keys=True,
        )
    )
    return 0 if result.get("status") not in ("M18_BLOCKED_INTEGRITY_OR_PROTOCOL",) else 1


if __name__ == "__main__":
    raise SystemExit(main())

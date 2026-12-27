#!/usr/bin/env python3
"""Run only the authorized M19R descriptive diagnostics (no model training)."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from novartis_pfs.m19r.runner import run_m19r_audit


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--repo-root", default=".")
    parser.add_argument("--config", default="configs/m19r_independent_review.json")
    args = parser.parse_args()
    manifest = run_m19r_audit(Path(args.repo_root), args.config)
    print(json.dumps(manifest, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

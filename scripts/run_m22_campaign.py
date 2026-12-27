#!/usr/bin/env python
"""Deterministic CPU-only M22 prevalence-aware toxicity campaign runner."""

from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("NUMEXPR_NUM_THREADS", "1")

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))

from novartis_pfs.m22.config import M22_CONFIG_PATH, M22_PRIVATE_ARTIFACTS_ROOT  # noqa: E402
from novartis_pfs.m22.runner import run_m22_campaign  # noqa: E402


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Run M22 locked prevalence-aware toxicity campaign (CPU-only).")
    parser.add_argument("--repo-root", default=str(ROOT))
    parser.add_argument("--config", default=M22_CONFIG_PATH)
    parser.add_argument("--data-root", default="data")
    parser.add_argument("--artifacts-root", default=M22_PRIVATE_ARTIFACTS_ROOT)
    args = parser.parse_args(argv)
    result = run_m22_campaign(
        repo_root=args.repo_root,
        config_path=args.config,
        data_root=args.data_root,
        artifacts_root=args.artifacts_root,
    )
    print(json.dumps(result, indent=2, sort_keys=True))
    return 0 if result.get("execution_status") == "COMPLETE" else 2


if __name__ == "__main__":
    raise SystemExit(main())

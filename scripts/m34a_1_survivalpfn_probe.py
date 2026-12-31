#!/usr/bin/env python3
"""Run the actual local ignored SurvivalPFN v0.1 synthetic inference probe (M34A.1)."""

from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))

from novartis_pfs.m34a_1.config import M34A_1_CONFIG_PATH, load_config  # noqa: E402
from novartis_pfs.m34a_1.core import jsonable, run_survivalpfn_synthetic  # noqa: E402


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--repo-root", default=str(ROOT))
    parser.add_argument("--config", default=M34A_1_CONFIG_PATH)
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--source-root", required=True)
    parser.add_argument("--output", required=True)
    args = parser.parse_args()
    root = Path(args.repo_root).resolve()
    config, _, _ = load_config(root, args.config)
    os.environ["HF_HUB_OFFLINE"] = "1"
    os.environ["TORCH_FORCE_WEIGHTS_ONLY_LOAD"] = "1"
    os.environ["CUDA_VISIBLE_DEVICES"] = ""
    result = run_survivalpfn_synthetic(args.checkpoint, args.source_root, config)
    out = Path(args.output)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(jsonable(result), indent=2, sort_keys=True, allow_nan=False) + "\n", encoding="utf-8")
    print(json.dumps({"status": result.get("status"), "mocked": result.get("mocked"), "executed": result.get("executed"), "elapsed_seconds": result.get("elapsed_seconds"), "peak_rss_kib": result.get("peak_rss_kib")}, sort_keys=True))
    return 0 if result.get("status") == "PASS" else 1


if __name__ == "__main__":
    raise SystemExit(main())

#!/usr/bin/env python3
"""Aggregate-only local analysis of downloaded private M8B checkpoints vs accepted K03."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT / "src") not in sys.path:
    sys.path.insert(0, str(REPO_ROOT / "src"))

from novartis_pfs.m8b.local_analysis import analyze_private_candidate_against_k03  # noqa: E402


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint-root", required=True, help="Downloaded private M8B results/checkpoints root")
    parser.add_argument("--candidate-id", required=True)
    parser.add_argument("--repo-root", default=str(REPO_ROOT))
    parser.add_argument(
        "--output",
        default=None,
        help="Optional aggregate-only JSON output path (default artifacts/m8b/private_analysis/<candidate>.json)",
    )
    args = parser.parse_args()
    result = analyze_private_candidate_against_k03(
        checkpoint_root=args.checkpoint_root,
        candidate_id=args.candidate_id,
        repo_root=args.repo_root,
    )
    output = (
        Path(args.output)
        if args.output
        else REPO_ROOT / "artifacts" / "m8b" / "private_analysis" / f"{args.candidate_id}_vs_k03.json"
    )
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(result, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print("M8B local private K03 analysis complete (aggregate only):")
    print(f"output={output}")
    print(
        f"candidate={args.candidate_id} k03_complementarity_mean_spearman="
        f"{result['complementarity']['k03_ensemble_mean_spearman']} "
        f"candidate_primary={result['paired_bootstrap_vs_k03']['candidate_primary_mean_outer_fold_c_index']}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

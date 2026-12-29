#!/usr/bin/env python3
"""Run K06 full-data production refit on all 1,146 labeled registry patients."""

from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))
os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--repo-root", default=str(ROOT))
    parser.add_argument("--data-root", default="data")
    parser.add_argument("--config", default="configs/k06_treatment_neutral_ensemble.json")
    parser.add_argument("--outdir", default="artifacts/k06/refit_run1")
    args = parser.parse_args()
    from novartis_pfs.deployment.k06_release import run_k06_refit_worker
    result = run_k06_refit_worker(
        repo_root=args.repo_root, data_root=args.data_root,
        config_path=args.config, outdir=args.outdir,
    )
    print(json.dumps({
        "status": "COMPLETE",
        "release_identifier": result["release_identifier"],
        "config_file_sha256": result["config_file_sha256"],
        "scientific_definition_sha256": result["scientific_definition_sha256"],
        "training_population": {
            "total_patients": result["training_population"]["total_patients"],
            "observed_events": result["training_population"]["observed_events"],
            "right_censored_observations": result["training_population"]["right_censored_observations"],
            "training_membership_sha256": result["training_population"]["training_membership_sha256"],
        },
        "fit_wall_seconds": result["fit_wall_seconds"],
        "peak_rss_kib_process": result["peak_rss_kib_process"],
        "outdir": str(Path(args.outdir)),
    }, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

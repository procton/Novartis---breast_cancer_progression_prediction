#!/usr/bin/env python3
"""Generate the deterministic K06 treatment-neutral Kaggle notebook and provenance."""

from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--repo-root", default=str(ROOT))
    parser.add_argument("--config", default="configs/k06_treatment_neutral_ensemble.json")
    parser.add_argument("--notebook-path", default="notebooks/releases/k06_treatment_neutral_ensemble.ipynb")
    parser.add_argument("--provenance-path", default="reports/k06_notebook_provenance.json")
    args = parser.parse_args()
    from novartis_pfs.deployment.k06_notebook import build_k06_notebook
    prov = build_k06_notebook(
        repo_root=args.repo_root, config_path=args.config,
        notebook_path=args.notebook_path, provenance_path=args.provenance_path,
    )
    print(json.dumps({
        "status": "PASS",
        "notebook_path": prov["notebook_path"],
        "notebook_sha256": prov["notebook_sha256"],
        "notebook_size_bytes": prov["notebook_size_bytes"],
        "cell_counts": prov["cell_counts"],
        "source_definition_count": prov["source_provenance"]["source_definition_count"],
        "source_file_count": prov["source_provenance"]["source_file_count"],
        "provenance_path": args.provenance_path,
    }, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

#!/usr/bin/env python3
"""Generate the deterministic human-readable K02 Kaggle calibration notebook and provenance."""

from __future__ import annotations

from pathlib import Path

from novartis_pfs.deployment.k02_notebook import build_k02_notebook


def main() -> int:
    root = Path(__file__).resolve().parents[1]
    provenance = build_k02_notebook(
        repo_root=root,
        config_path="configs/k02_calibration.json",
        notebook_path="notebooks/k02_xgb_aft_ecog.ipynb",
        provenance_path="reports/k02_notebook_provenance.json",
    )
    source_info = provenance["source_provenance"]
    print(
        "K02 readable notebook generated: "
        f"path={provenance['notebook_path']}; sha256={provenance['notebook_sha256']}; "
        f"bytes={provenance['notebook_size_bytes']}; cells={provenance['cell_counts']}; "
        f"source_definitions={source_info['source_definition_count']}; "
        f"source_files={source_info['source_file_count']}; "
        f"source_lines={source_info['exported_source_line_count']}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

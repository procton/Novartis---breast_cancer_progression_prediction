#!/usr/bin/env python3
"""Generate the deterministic human-readable K01 Kaggle calibration notebook and provenance."""

from __future__ import annotations

from pathlib import Path

from novartis_pfs.deployment.k01_notebook import build_k01_notebook


def main() -> int:
    root = Path(__file__).resolve().parents[1]
    provenance = build_k01_notebook(
        repo_root=root,
        config_path="configs/k01_calibration.json",
        notebook_path="notebooks/k01_ecog_calibration.ipynb",
        provenance_path="reports/k01_notebook_provenance.json",
    )
    source_info = provenance["source_provenance"]
    print(
        "K01.2 readable notebook generated: "
        f"path={provenance['notebook_path']}; sha256={provenance['notebook_sha256']}; "
        f"bytes={provenance['notebook_size_bytes']}; cells={provenance['cell_counts']}; "
        f"source_definitions={source_info['source_definition_count']}; "
        f"source_files={source_info['source_file_count']}; "
        f"source_lines={source_info['exported_source_line_count']}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

#!/usr/bin/env python3
"""Generate the deterministic human-readable K04 full-data Kaggle notebook and provenance."""

from __future__ import annotations

from pathlib import Path

from novartis_pfs.deployment.k04_notebook import build_k04_notebook
from novartis_pfs.modeling.m4_runner import _atomic_write_json


def main() -> int:
    root = Path(__file__).resolve().parents[1]
    provenance = build_k04_notebook(
        repo_root=root,
        config_path="configs/k04_full_data_refit.json",
        notebook_path="notebooks/k04_full_data_three_family_ensemble.ipynb",
        provenance_path=None,
    )
    _atomic_write_json(root / "reports" / "k04_notebook_provenance.json", provenance)
    source_info = provenance["source_provenance"]
    print(
        "K04 readable notebook generated: "
        f"path={provenance['notebook_path']}; sha256={provenance['notebook_sha256']}; "
        f"bytes={provenance['notebook_size_bytes']}; cells={provenance['cell_counts']}; "
        f"source_definitions={source_info['source_definition_count']}; "
        f"source_files={source_info['source_file_count']}; "
        f"source_lines={source_info['exported_source_line_count']}; "
        f"size_limit={provenance['notebook_size_limit_bytes']}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

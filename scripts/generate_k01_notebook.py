#!/usr/bin/env python3
"""Generate the deterministic code-only K01 Kaggle calibration notebook and provenance."""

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
    print(
        "K01 notebook generated: "
        f"path={provenance['notebook_path']}; sha256={provenance['notebook_sha256']}; "
        f"bytes={provenance['notebook_size_bytes']}; cells={provenance['cell_counts']}; "
        f"embedded_modules={provenance['embedded_module_count']}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

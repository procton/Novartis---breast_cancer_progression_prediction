#!/usr/bin/env python3
"""Reproducible M3 validation-freeze wrapper.

Runs the same local CLI used for M3 evidence:

    .venv/bin/python scripts/run_m3_freeze.py
"""

from __future__ import annotations

from novartis_pfs.cli import main


if __name__ == "__main__":
    raise SystemExit(
        main(
            [
                "m3-freeze",
                "--data-root",
                "data",
                "--reports-dir",
                "reports",
                "--config",
                "configs/m3_validation.json",
                "--m2-manifest",
                "reports/m2_feature_space_manifest.json",
            ]
        )
    )

#!/usr/bin/env python3
"""Reproducible M6 advanced survival modeling campaign wrapper."""

from __future__ import annotations

from novartis_pfs.cli import main


if __name__ == "__main__":
    raise SystemExit(
        main(
            [
                "m6-campaign",
                "--data-root",
                "data",
                "--reports-dir",
                "reports",
                "--config",
                "configs/m6_advanced_survival_modeling.json",
            ]
        )
    )

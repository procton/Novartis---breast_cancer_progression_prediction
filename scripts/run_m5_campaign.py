#!/usr/bin/env python3
"""Reproducible M5 staged feature-engineering campaign wrapper."""

from __future__ import annotations

from novartis_pfs.cli import main


if __name__ == "__main__":
    raise SystemExit(
        main(
            [
                "m5-campaign",
                "--data-root",
                "data",
                "--reports-dir",
                "reports",
                "--config",
                "configs/m5_feature_engineering.json",
            ]
        )
    )

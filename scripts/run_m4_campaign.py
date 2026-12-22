#!/usr/bin/env python3
"""Reproducible M4 baseline campaign wrapper.

Runs the same local CLI used for M4 evidence:

    .venv/bin/python scripts/run_m4_campaign.py
"""

from __future__ import annotations

from novartis_pfs.cli import main


if __name__ == "__main__":
    raise SystemExit(
        main(
            [
                "m4-campaign",
                "--data-root",
                "data",
                "--reports-dir",
                "reports",
                "--config",
                "configs/m4_baselines.json",
            ]
        )
    )

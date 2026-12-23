#!/usr/bin/env python3
"""Run the M7 domain-generalization and robust survival learning campaign."""

from __future__ import annotations

from novartis_pfs.cli import main


if __name__ == "__main__":
    raise SystemExit(
        main(
            [
                "m7-campaign",
                "--data-root",
                "data",
                "--reports-dir",
                "reports",
                "--config",
                "configs/m7_domain_generalization.json",
            ]
        )
    )

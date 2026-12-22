#!/usr/bin/env python3
"""Reproducible M2 data-intelligence audit wrapper.

Runs the same local CLI used for M2 evidence:

    .venv/bin/python scripts/run_m2_audit.py
"""

from __future__ import annotations

from novartis_pfs.cli import main


if __name__ == "__main__":
    raise SystemExit(main(["audit-m2", "--data-root", "data", "--reports-dir", "reports"]))

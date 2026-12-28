#!/usr/bin/env python3
"""Run the M24B trial-oriented distributionally robust survival learning campaign."""
from __future__ import annotations

import os
import sys

for key in (
    "OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS",
    "NUMEXPR_NUM_THREADS", "VECLIB_MAXIMUM_THREADS",
):
    os.environ.setdefault(key, "1")

from novartis_pfs.m24b.runner import main

if __name__ == "__main__":
    raise SystemExit(main())

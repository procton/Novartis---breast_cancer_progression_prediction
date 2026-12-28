#!/usr/bin/env python3
"""Run the M23.1 leaderboard plausibility, temporal integrity and domain-shift audit."""
from __future__ import annotations

import os
import sys

# Keep CPU threads bounded per M23.1 resource policy before numeric imports.
for key in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "NUMEXPR_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
    os.environ.setdefault(key, "1")

from novartis_pfs.m23_1.runner import main

if __name__ == "__main__":
    raise SystemExit(main())

#!/usr/bin/env python3
"""Run K01 fixed-configuration CV and B_ECOG robustness verification evidence."""

from __future__ import annotations

from pathlib import Path

from novartis_pfs.modeling.m5_runner import _atomic_write_json

from novartis_pfs.deployment.k01_verification import (
    run_k01_fixed_config_cv,
    run_k01_robustness,
)


def main() -> int:
    root = Path(__file__).resolve().parents[1]
    reports = root / "reports"
    reports.mkdir(parents=True, exist_ok=True)
    fixed = run_k01_fixed_config_cv()
    _atomic_write_json(reports / "k01_fixed_config_cv.json", fixed)
    robustness = run_k01_robustness()
    _atomic_write_json(reports / "k01_robustness_results.json", robustness)
    print(
        "K01 verification complete: "
        f"fixed_primary={fixed['fixed_config_primary_c_index']:.6f}; "
        f"fixed_readiness={fixed['fixed_config_readiness']['status']}; "
        f"robustness_guardrail={robustness['guardrail']['status']}; "
        f"breached={robustness['guardrail']['breached_scenarios']}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

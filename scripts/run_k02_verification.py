#!/usr/bin/env python3
"""Run K02 fixed-configuration CV and robustness verification evidence."""

from __future__ import annotations

from pathlib import Path

from novartis_pfs.modeling.m5_runner import _atomic_write_json

from novartis_pfs.deployment.k02_verification import (
    run_k02_fixed_config_cv,
    run_k02_robustness,
)


def main() -> int:
    root = Path(__file__).resolve().parents[1]
    reports = root / "reports"
    reports.mkdir(parents=True, exist_ok=True)
    fixed = run_k02_fixed_config_cv()
    _atomic_write_json(reports / "k02_fixed_config_cv.json", fixed)
    robustness = run_k02_robustness()
    _atomic_write_json(reports / "k02_robustness_results.json", robustness)
    print(
        "K02 verification complete: "
        f"fixed_primary={fixed['fixed_config_primary_c_index']:.6f}; "
        f"fixed_readiness={fixed['fixed_configuration_readiness']['status']}; "
        f"robustness_guardrail={robustness['guardrails']['status']}; "
        f"worst_stressed={robustness['guardrails']['k02_worst_stressed_primary']:.6f} "
        f"({robustness['guardrails']['k02_worst_stressed_scenario']}); "
        f"adverse_scenarios={robustness['scenario_tradeoff_investigation']['adverse_scenarios_any_negative']}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

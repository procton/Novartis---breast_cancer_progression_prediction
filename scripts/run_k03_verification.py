#!/usr/bin/env python3
"""Run K03 frozen M7 reproduction verification and write aggregate evidence reports."""

from __future__ import annotations

from pathlib import Path

from novartis_pfs.deployment.k03_verification import run_k03_frozen_verification
from novartis_pfs.modeling.m4_runner import _atomic_write_json


def main() -> int:
    root = Path(__file__).resolve().parents[1]
    reports = root / "reports"
    reports.mkdir(parents=True, exist_ok=True)
    result = run_k03_frozen_verification(
        data_root=root / "data",
        k03_config_path=root / "configs" / "k03_calibration.json",
        m7_config_path=root / "configs" / "m7_domain_generalization.json",
        m3_config_path=root / "configs" / "m3_validation.json",
        m3_manifest_path=root / "reports" / "m3_fold_manifest.json",
    )
    fixed = result["fixed_config_cv"]
    robustness = result["robustness_results"]
    _atomic_write_json(reports / "k03_fixed_config_cv.json", fixed)
    _atomic_write_json(reports / "k03_robustness_results.json", robustness)
    ens = fixed["reproduced_ensemble"]
    rob_ens = robustness["ensemble_robustness"]
    print(
        "K03 frozen verification complete: "
        f"status={fixed['status']}/{robustness['status']}; "
        f"clean_primary={ens['clean_primary_c_index']:.12f}; "
        f"delta_vs_fixed_k02={ens['delta_versus_fixed_k02']:+.12f}; "
        f"worst_stress={rob_ens['worst_stress_primary']:.12f} "
        f"({rob_ens['worst_stress_scenario']}); "
        f"mean_stress={rob_ens['mean_stressed_primary']:.12f}; "
        f"folds={ens['fold_count']}; "
        f"scenarios={len(robustness['scenarios_evaluated'])}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

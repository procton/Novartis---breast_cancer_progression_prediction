from __future__ import annotations

import csv
import json
import re
from pathlib import Path

import pytest

from novartis_pfs.m16.config import (
    ALLOWED_STOP_CONDITIONS,
    CHANNELS,
    EXPECTED_DELIVERABLES,
    PANEL_ORDER,
    load_m16_config,
    sha256_file,
)
from novartis_pfs.m16.runner import verify_protected_evidence

REPO_ROOT = Path(__file__).resolve().parents[1]
CONFIG_PATH = REPO_ROOT / "configs" / "m16_joint_longitudinal_modeling.json"

EXPECTED_HASHES = {
    "configs/m16_joint_longitudinal_modeling.json": "f6ff1fb6e4e6b71fafa0153913d4e31824ad95143947263909c7799010760a50",
    "reports/m16_longitudinal_support_audit.json": "6d70e78f8344fd259fe9b5154ddbdd79eb8e265b35d9bf7028e82e0a23e432bf",
    "reports/m16_latent_model_specification.json": "fce05f9c4feebd00136811d7140a8d6cdc4b1051c5475353719e5e352ec0dd46",
    "reports/m16_numerical_verification.json": "5aaad51a119e262772ed4e9fa90777110860dae6ec696da69d53fba4d71a23d1",
    "reports/m16_measurement_reconstruction.json": "6ec03cb9b1727817b1b5a3a09a333e685a82646c644546aa30b6e123bcf99864",
    "reports/m16_stage_c_gate.json": "65c51b73b15eddd20bb18a5422c22db317a56c682a6174f0b34fa00c47e5e91d",
    "reports/m16_stage_e1_screening.json": "d5453965fc5cdfe1d636da34ad0f1d915c2c02e686973fb2f6f8a6f099b0485c",
    "reports/m16_cv_results.json": "43ab4cd5d1a531af9903d46bb675bce3375abed743d3969077c3df4b0848b8e6",
    "reports/m16_paired_comparisons.json": "a765e38b5469d86958757493d39cdef7c9ecb69cbdd4359946f12faf9912221e",
    "reports/m16_robustness_results.json": "5c278a8e02d76b476e1337ba8dbaf566904d46a221da4933d2d7079589352e5e",
    "reports/m16_latent_feature_stability.json": "bf725e525e6b7d6ac57d801208dac9f22e77d4fdec52ff27b427c4b21b1ea033",
    "reports/m16_runtime_resources.json": "ad9b1c847fd692b1d27ce638737af6769a9e6c5d35fa34f03c1053bd04e7ae79",
    "reports/M16_joint_longitudinal_health_state.md": "10ffba01c4a8c26d4542c458d958f853b329c1eeb8950b94e18dff4e92f4858f",
}
JSON_REPORTS = tuple(k for k in EXPECTED_HASHES if k.endswith(".json"))


def _load(rel: str) -> dict:
    return json.loads((REPO_ROOT / rel).read_text(encoding="utf-8"))


def test_m16_deliverables_hashes_canonical_and_environment_preserved() -> None:
    assert set(EXPECTED_HASHES) == set(EXPECTED_DELIVERABLES)
    for rel, expected in EXPECTED_HASHES.items():
        p = REPO_ROOT / rel
        assert p.is_file(), rel
        assert sha256_file(p) == expected, rel
    config, sha = load_m16_config(CONFIG_PATH)
    assert sha == EXPECTED_HASHES["configs/m16_joint_longitudinal_modeling.json"]
    for rel in JSON_REPORTS:
        raw = (REPO_ROOT / rel).read_text(encoding="utf-8")
        canonical = json.dumps(json.loads(raw), indent=2, sort_keys=True, allow_nan=False) + "\n"
        assert raw == canonical, rel
    assert not (REPO_ROOT / "submission.csv").exists()
    assert sorted(p.name for p in (REPO_ROOT / "notebooks").glob("*.ipynb")) == [
        "k01_ecog_calibration.ipynb",
        "k02_xgb_aft_ecog.ipynb",
        "k03_three_family_ensemble.ipynb",
        "k04_1_native_runtime_ensemble.ipynb",
        "k04_1a_native_runtime_ensemble.ipynb",
        "k04_full_data_three_family_ensemble.ipynb",
        "k05_enhanced_three_family_ensemble.ipynb",
    ]
    assert sorted(p.name for p in (REPO_ROOT / "notebooks/research").glob("*.ipynb")) == [
        "m8b_gpu_foundation_screening.ipynb",
        "m8b_gpu_preflight.ipynb",
        "m8b_gpu_stage_c_validation.ipynb",
        "m8b_gpu_stage_d_robustness.ipynb",
    ]
    # Config protected evidence sections required by contract.
    integ = config["integrity_requirements"]
    assert len(integ["preserved_tracked_files_sha256"]) == 632
    assert len(integ["raw_csv_files_sha256"]) == 19
    assert len(integ["m15_reports_sha256"]) == 13


def test_m16_reports_aggregate_only_no_patient_ids() -> None:
    train_ids = set()
    with (REPO_ROOT / "data/train.csv").open(encoding="utf-8", newline="") as handle:
        for row in csv.DictReader(handle):
            train_ids.add(str(row["USUBJID"]))
    assert len(train_ids) == 1146
    for rel in EXPECTED_HASHES:
        text = (REPO_ROOT / rel).read_text(encoding="utf-8")
        if rel != "configs/m16_joint_longitudinal_modeling.json":
            assert '"USUBJID":' not in text, rel
            assert '"PROGRESSDAY":' not in text, rel
        toks = set(re.findall(r"(?<![0-9a-fA-F])[0-9a-f]{16}(?![0-9a-fA-F])", text))
        assert sorted(toks & train_ids) == [], rel
        if rel != "configs/m16_joint_longitudinal_modeling.json":
            assert not re.search(r"\bCDK\d{2,}\b", text), rel


def test_m16_stage_a_audit_and_stage_b_spec() -> None:
    au = _load("reports/m16_longitudinal_support_audit.json")
    assert au["status"] == "COMPLETE"
    assert au["development_patients"] == 974
    assert au["no_survival_outcomes_used"] is True
    assert au["authorized_pre_landmark_records_only"] is True
    assert au["scope"]["confirmation_partition_accessed"] is False
    assert au["conflict_and_missing_handling"]["conflicting_ecog_patient_days_excluded"] == 1
    assert au["conflict_and_missing_handling"]["qsv_same_day_median_applied_groups"] == 0
    assert au["conflict_and_missing_handling"]["records_outside_window_excluded"]["SCORE4"] == 1
    assert au["conflict_and_missing_handling"]["records_outside_window_excluded"]["SCORE5"] == 1
    assert au["modality_coverage"]["ECOG"]["patients_with_any_valid_observation"] == 891
    assert au["modality_coverage"]["ECOG"]["distinct_observation_days_per_patient"]["patients_ge2_distinct_days"] == 784
    assert au["modality_coverage"]["QS1"]["patients_with_any_valid_observation"] == 763
    assert au["modality_coverage"]["QS1"]["distinct_observation_days_per_patient"]["patients_ge2_distinct_days"] == 381
    assert au["modality_coverage"]["QS2"]["patients_with_any_valid_observation"] == 761
    assert au["channel_support"]["ECOG"]["patients_with_any_observation"] == 891
    assert au["channel_support"]["ECOG"]["valid_observations"] == 3671
    assert "within_patient_variability" in au["channel_support"]["ECOG"]
    overlap = au["cross_modality_temporal_overlap"]["ECOG__vs__QS1"]
    assert overlap["patients_with_any_both_modalities"] > 0
    assert "same_day_observation_pairs" in au["cross_channel_correlations"]
    assert au["primary_model_policy"]["orientation"]["SCORE1"] == "reversed_100_minus_score_higher_worse"
    assert au["primary_model_policy"]["orientation"]["SCORE3"] == "original_0_to_100_higher_worse"
    assert au["primary_model_policy"]["no_moved_fabricated_or_extrapolated_records"] is True
    assert set(au["primary_model_policy"]["channels"]) == set(CHANNELS)

    spec = _load("reports/m16_latent_model_specification.json")
    assert spec["status"] == "LOCKED_BEFORE_SURVIVAL_EVALUATION"
    assert spec["stage_c_outcomes_used"] is False
    assert spec["spectrum"]["primary_channels"] == list(CHANNELS)
    assert spec["spectrum"]["day_window_inclusive"] == [-28.0, 99.0]
    assert spec["models"]["B1_independent_empirical_bayes"]["downstream_independent_basis"] == ["indep_day0_level", "indep_change_through_day99"]
    assert spec["models"]["B2_joint_empirical_bayes"]["downstream_independent_basis"] == ["joint_day0_level", "joint_change_through_day99"]
    assert spec["models"]["B2_joint_empirical_bayes"]["fixed_unit_loadings_after_channel_standardization"] is True
    assert spec["downstream_usage_contract"]["posterior_uncertainty_diagnostic_only"] is True
    assert spec["downstream_usage_contract"]["observation_counts_not_primary_predictors"] is True
    assert spec["stage_d_locked_panel_if_gate_passes"]["panel_order"] == list(PANEL_ORDER)
    assert spec["regularization_and_convergence"]["cov_shrinkage"] == 0.30


def test_m16_numerical_verification_evidence() -> None:
    nv = _load("reports/m16_numerical_verification.json")
    assert nv["all_checks_passed"] is True
    checks = nv["checks"]
    assert checks["determinism_and_row_order"]
    assert all(bool(v) for v in checks["determinism_and_row_order"].values())
    for key in (
        "synthetic_random_effect_recovery",
        "covariance_positive_definite",
        "training_only_target_independent",
        "actual_day_semantics",
        "sparse_and_empty_histories",
        "no_observations_after_day99_window",
        "numerical_convergence",
    ):
        assert checks[key]["passed"] is True, key
    assert "passed" not in checks["determinism_and_row_order"]
    assert checks["batch_composition_and_id_invariance"]["joint_id_label_invariant"] is True
    assert checks["batch_composition_and_id_invariance"]["independent_id_label_invariant"] is True
    rec = checks["synthetic_random_effect_recovery"]
    assert rec["joint_posterior_b0_correlation_with_truth"] > 0.9
    assert rec["joint_posterior_b1_correlation_with_truth"] > 0.6
    assert rec["joint_posterior_b0_rmse"] < rec["joint_zero_prior_b0_rmse"]
    assert rec["joint_posterior_b1_rmse"] < rec["joint_zero_prior_b1_rmse"]
    assert checks["covariance_positive_definite"]["all_covariances_positive_definite"] is True
    assert checks["covariance_positive_definite"]["all_sigma2_positive_finite"] is True
    assert checks["training_only_target_independent"]["extra_non_training_rows_ignored_joint"] is True
    assert checks["no_observations_after_day99_window"]["reject_day_gt_99_at_fit"] is True
    assert checks["no_observations_after_day99_window"]["reject_day_lt_minus28_at_fit"] is True
    assert checks["numerical_convergence"]["independent_converged"] is True
    assert checks["numerical_convergence"]["joint_converged"] is True
    assert checks["numerical_convergence"]["bounded_by_predeclared_max_iterations"] is True


def test_m16_stage_c_failed_gate_and_conditional_stages_not_activated() -> None:
    rec = _load("reports/m16_measurement_reconstruction.json")
    gate = _load("reports/m16_stage_c_gate.json")
    assert rec["status"] == "COMPLETE"
    assert rec["outcomes_used"] is False
    assert rec["aggregate_only_no_patient_identifiers"] is True
    assert gate["status"] == "FAIL"
    assert gate["gate_passed"] is False
    assert gate["decision"] == "STAGE_C_GATE_FAILED_STOP_NO_SURVIVAL_EXPERIMENTS"
    assert gate["if_failed_stop_condition"] == "M16_NEGATIVE_MEASUREMENT_RECONSTRUCTION"
    assert gate["predeclared_thresholds"]["joint_improvement_vs_best_fixed_simple_min_relative"] == 0.02
    checks = gate["checks"]
    assert checks["minimum_eligible_forecasts_met"] is True
    assert checks["ecog_forecast_support_met"] is True
    assert checks["qol_forecast_support_met"] is True
    assert checks["joint_improvement_threshold_met"] is False
    assert checks["joint_improves_required_folds_met"] is False
    assert checks["ecog_standardized_rmse_guardrail_met"] is False
    assert checks["ecog_ordinal_rmse_guardrail_met"] is False
    assert checks["isolation_checks_met"] is True
    assert checks["numerical_and_convergence_checks_met"] is True
    assert checks["all_forecast_predictions_finite"] is True
    calc = gate["calculated"]
    assert gate["support"]["total_eligible_forecasts"] == 2670
    assert gate["support"]["ecog_forecasts"] == 784
    assert gate["support"]["qol_channels_with_support"] == ["SCORE1", "SCORE2", "SCORE3", "SCORE4", "SCORE5"]
    assert calc["best_fixed_simple_comparator_pooled"] == "last_available_earlier_measurement"
    assert calc["best_fixed_simple_patient_balanced_standardized_rmse"] == pytest.approx(0.746138121138834, abs=1e-12)
    assert calc["joint_patient_balanced_standardized_rmse"] == pytest.approx(0.7740787870460115, abs=1e-12)
    assert calc["independent_eb_patient_balanced_standardized_rmse"] == pytest.approx(0.685343669399432, abs=1e-12)
    assert calc["joint_relative_improvement_vs_best_simple"] == pytest.approx(-0.0374470424651826, abs=1e-12)
    assert calc["joint_relative_improvement_vs_independent_eb"] == pytest.approx(-0.12947535901854648, abs=1e-12)
    assert calc["folds_joint_better_than_best_simple"] == 2
    assert calc["ecog_standardized_rmse_relative_degradation"] == pytest.approx(0.13009486892189417, abs=1e-12)
    assert calc["ecog_ordinal_rmse_relative_degradation"] == pytest.approx(0.22305673155215555, abs=1e-12)
    # All folds present with support and isolation checks passed.
    assert len(rec["folds"]) == 5
    assert [f["outer_fold"] for f in rec["folds"]] == [0, 1, 2, 3, 4]
    assert sum(f["n_eligible_forecasts"] for f in rec["folds"]) == 2670
    for f in rec["folds"]:
        assert f["isolation_checks_passed"] is True
        assert f["fit_converged"] is True
        for m in ("population_trend", "last_available_earlier_measurement", "independent_eb", "joint_eb"):
            assert f["models"][m]["patient_balanced_standardized_rmse"] > 0
            assert "ecog_ordinal_metrics" in f["models"][m]
    assert rec["ecog_guardrail_reference"]["joint_relative_degradation_standardized_rmse"] > 0.02
    assert rec["ecog_guardrail_reference"]["joint_relative_degradation_ordinal_rmse"] > 0.05
    # Conditional stages explicitly NOT_ACTIVATED and linked to gate.
    for rel in (
        "reports/m16_stage_e1_screening.json",
        "reports/m16_cv_results.json",
        "reports/m16_paired_comparisons.json",
        "reports/m16_robustness_results.json",
        "reports/m16_latent_feature_stability.json",
    ):
        p = _load(rel)
        assert p["status"] == "NOT_ACTIVATED", rel
        assert p["activated"] is False, rel
        assert p["survival_experiments_run"] is False, rel
        assert p["stop_condition"] == "M16_NEGATIVE_MEASUREMENT_RECONSTRUCTION", rel
        assert p["rows"] == [] and p["candidates_evaluated"] == [], rel
        assert p["stage_c_gate_report_path"] == "reports/m16_stage_c_gate.json", rel


def test_m16_runtime_markdown_and_protected_evidence() -> None:
    rt = _load("reports/m16_runtime_resources.json")
    assert rt["status"] == "M16_NEGATIVE_MEASUREMENT_RECONSTRUCTION"
    assert rt["stop_condition"] == "M16_NEGATIVE_MEASUREMENT_RECONSTRUCTION"
    assert rt["cpu_only"] is True
    assert rt["gpu_or_cuda_used"] is False
    assert rt["peak_rss_gib"] < 2.0
    assert rt["memory_targets_satisfied"] is True
    assert rt["hard_memory_ceiling_satisfied"] is True
    assert rt["wall_budget_seconds"] == 3600.0
    assert rt["wall_budget_satisfied"] is True
    assert rt["timings_seconds"]["total_campaign_wall_seconds"] > 0.0
    assert rt["stage_c"]["first_fold_runtime_seconds"] is not None
    assert rt["stage_c"]["first_fold_runtime_seconds"] > 0.0
    assert rt["cache_misses_folds"] == ["2027:0", "2027:1", "2027:2", "2027:3", "2027:4"]
    assert rt["cache_hits_folds"] == []
    assert rt["fresh_fold_count"] == 5
    assert rt["conditional_stages_not_activated"] is True
    assert rt["no_survival_experiments_run"] is True
    assert rt["protected_evidence"] == {
        "protected_tracked_files_verified": 632,
        "raw_csv_files_verified": 19,
        "m15_reports_verified": 13,
        "m14b_reports_verified": 1,
        "private_reference_artifacts_verified": 4,
    }
    assert set(rt["deliverables_written"]) == set(EXPECTED_DELIVERABLES)
    md = (REPO_ROOT / "reports/M16_joint_longitudinal_health_state.md").read_text(encoding="utf-8")
    assert "M16_NEGATIVE_MEASUREMENT_RECONSTRUCTION" in md
    assert "NOT ACTIVATED" in md
    assert "Gate: **FAILED**" in md
    assert "2670" in md
    assert "Stage D / Stage E1 / Stage E2: **NOT ACTIVATED**" in md
    # Protected evidence verification must still pass and stop condition is allowed.
    config, _ = load_m16_config(CONFIG_PATH)
    counts = verify_protected_evidence(REPO_ROOT, config)
    assert counts["protected_tracked_files_verified"] == 632
    assert counts["raw_csv_files_verified"] == 19
    assert counts["m15_reports_verified"] == 13
    assert counts["m14b_reports_verified"] == 1
    assert counts["private_reference_artifacts_verified"] == 4
    assert "M16_NEGATIVE_MEASUREMENT_RECONSTRUCTION" in ALLOWED_STOP_CONDITIONS

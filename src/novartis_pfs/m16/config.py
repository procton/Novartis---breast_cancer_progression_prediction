"""Locked configuration contract and constants for M16 joint longitudinal modeling."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any, Mapping

M16_CONFIG_SCHEMA = "m16-joint-longitudinal-modeling-config-v1"
M16_CONFIG_VERSION = "1"
M16_MILESTONE = "M16"
M16_STARTING_CHECKPOINT = "52a93d873d431906fd984bf7f8c963898be373c7"
M16_IMPLEMENTATION_VERSION = "m16-longitudinal-v1"
M16_REPORT_SCHEMA = "m16-report-v1"
REPORT_DATE = "2026-12-28"

# Six primary longitudinal measurement channels and fixed directional orientation.
CHANNELS = ("ECOG", "SCORE1", "SCORE2", "SCORE3", "SCORE4", "SCORE5")
QOL_CHANNELS = ("SCORE1", "SCORE2", "SCORE3", "SCORE4", "SCORE5")
CHANNEL_ORIENTATION = {
    "ECOG": "original_0_to_4_higher_worse",
    "SCORE1": "reversed_100_minus_score_higher_worse",
    "SCORE2": "reversed_100_minus_score_higher_worse",
    "SCORE3": "original_0_to_100_higher_worse",
    "SCORE4": "original_0_to_100_higher_worse",
    "SCORE5": "reversed_100_minus_score_higher_worse",
}
REVERSED_QOL_CHANNELS = ("SCORE1", "SCORE2", "SCORE5")
DAY_MIN = -28.0
DAY_MAX = 99.0
DAY_SCALE = 99.0

# Longitudinal EB model regularization/convergence constants (predeclared).
COV_PRIOR_DIAG = (0.5, 0.05)
COV_SHRINKAGE = 0.30
COV_MIN_EIGENVALUE = 0.002
SIGMA2_PRIOR_INIT = 0.5
SIGMA2_FLOOR = 0.05
FIXED_EFFECT_RIDGE = 1e-6
MAX_EM_ITERATIONS = 300
EM_CONVERGENCE_TOLERANCE = 1e-3
EM_LOGLIK_TOLERANCE = 1e-5
FIXED_STANDARDIZATION_FLOOR = 1e-8

# Downstream independent-basis definitions.
INDEPENDENT_SUMMARIES = (
    "indep_day0_level",
    "indep_change_through_day99",
    "indep_day99_level",
)
INDEPENDENT_BASIS = ("indep_day0_level", "indep_change_through_day99")
JOINT_SUMMARIES = (
    "joint_day0_level",
    "joint_change_through_day99",
    "joint_day99_level",
)
JOINT_BASIS = ("joint_day0_level", "joint_change_through_day99")

# Stage C measurement reconstruction gate.
STAGE_C_FOLDS = ((2027, 0), (2027, 1), (2027, 2), (2027, 3), (2027, 4))
MIN_TOTAL_ELIGIBLE_FORECASTS = 100
MIN_QOL_CHANNELS_WITH_SUPPORT = 1
REQUIRE_ECOG_FORECAST_SUPPORT = True
JOINT_IMPROVEMENT_MIN_RELATIVE = 0.02
MIN_FOLDS_JOINT_BETTER_THAN_BEST_SIMPLE = 3
ECOG_STANDARDIZED_RMSE_MAX_RELATIVE_DEGRADATION = 0.02
ECOG_ORDINAL_RMSE_MAX_RELATIVE_DEGRADATION = 0.05

# Stage D locked survival panel.
PANEL_ORDER = (
    "REF_K03",
    "M16_LEGACY_QOL_CONTROL",
    "M16_INDEPENDENT_EB",
    "M16_JOINT_EB",
    "M16_JOINT_REPLACE_ECOG",
)
PROBABILISTIC_CANDIDATES = (
    "M16_INDEPENDENT_EB",
    "M16_JOINT_EB",
    "M16_JOINT_REPLACE_ECOG",
)
CANDIDATE_MATCHED_CONTROL = {
    "M16_LEGACY_QOL_CONTROL": "REF_K03",
    "M16_INDEPENDENT_EB": "M16_LEGACY_QOL_CONTROL",
    "M16_JOINT_EB": "M16_INDEPENDENT_EB",
    "M16_JOINT_REPLACE_ECOG": "M16_JOINT_EB",
}

K03_COMPONENTS = (
    "component_a_aft_ecog",
    "component_b_xgbcox_ecog",
    "component_c_rank_transfer",
)
K03_COMPONENT_M7_IDS = {
    "component_a_aft_ecog": "REF_K02_AFT_ECOG_CLEAN",
    "component_b_xgbcox_ecog": "M7_XGBCOX_ECOG_CLEAN",
    "component_c_rank_transfer": "M7_RANK_TRANSFER_CLEAN",
}

FROZEN_ROBUSTNESS_SCENARIOS = (
    "S01", "S02_75pct", "S02_50pct", "S04", "S05a_ecg_absent",
    "S05b_qol_absent", "S05c_ecg_and_qol_absent", "S05d_longitudinal_absent",
    "S05e_prior_history_absent", "S03_input_ablation",
    "K01_S_ECOG_DROPOUT", "K01_S_ECOG_BASELINE_ONLY", "K01_S_ECOG_FOLLOWUP_ONLY",
)
FROZEN_SCHEDULE_SCENARIOS = (
    "SCHED_28D_CADENCE", "SCHED_56D_CADENCE", "SCHED_EARLY_FOLLOWUP_RETAINED",
    "SCHED_LATE_FOLLOWUP_RETAINED", "SCHED_ONE_FOLLOWUP_PER_TABLE_MODALITY",
    "SCHED_MISSING_LATE_FOLLOWUP", "SCHED_COMPLETE_QOL_DROPOUT",
)
FEATURE_BLOCK_DROPOUT_STRESSES = (
    "M12C_S_TOX_DETAIL_UNAVAILABLE", "M12C_S_TOXICITY_ABSENT",
    "M12C_S_MH_DETAIL_ABSENT", "M12C_S_CM_DETAIL_ABSENT",
    "M12C_S_PRIOR_SEQUENCE_DEGRADED", "M12C_S_PRIOR_MODALITIES_UNAVAILABLE",
)
ALL_ROBUSTNESS_SCENARIOS = FROZEN_ROBUSTNESS_SCENARIOS + FEATURE_BLOCK_DROPOUT_STRESSES
ALL_SCENARIOS = ALL_ROBUSTNESS_SCENARIOS + FROZEN_SCHEDULE_SCENARIOS

EXPECTED_K03_REFERENCE = {
    "clean_primary": 0.649927529242,
    "repeat_2027_primary": 0.656512461210,
    "worst_frozen_scenario": "S05d_longitudinal_absent",
    "worst_frozen_primary": 0.642222758886,
    "mean_frozen_primary": 0.647185483631,
    "worst_schedule_scenario": "SCHED_EARLY_FOLLOWUP_RETAINED",
    "worst_schedule_primary": 0.645894920163,
    "mean_schedule_primary": 0.648129485001,
}

BOOTSTRAP_RESAMPLES = 2000
BOOTSTRAP_SEED = 3201

ALLOWED_STOP_CONDITIONS = (
    "M16_BLOCKED_LONGITUDINAL_SUPPORT",
    "M16_PARTIAL_RESUMABLE",
    "M16_NEGATIVE_MEASUREMENT_RECONSTRUCTION",
    "M16_NEGATIVE_SURVIVAL_SCREENING",
    "M16_NO_CANDIDATE_MEETS_RESEARCH_ROUTE",
    "M16_LONGITUDINAL_CANDIDATE_IDENTIFIED_PENDING_ARCHITECT_REVIEW",
)
STOP_CONDITION_MAPPING = {
    "longitudinal_support_or_numerical_integrity_failure": "M16_BLOCKED_LONGITUDINAL_SUPPORT",
    "budget_or_incomplete_resumable": "M16_PARTIAL_RESUMABLE",
    "stage_c_measurement_reconstruction_gate_fails": "M16_NEGATIVE_MEASUREMENT_RECONSTRUCTION",
    "stage_e1_no_qualified_candidate": "M16_NEGATIVE_SURVIVAL_SCREENING",
    "stage_e2_activated_no_candidate_meets_route": "M16_NO_CANDIDATE_MEETS_RESEARCH_ROUTE",
    "stage_e2_candidate_meets_route": "M16_LONGITUDINAL_CANDIDATE_IDENTIFIED_PENDING_ARCHITECT_REVIEW",
}

EXPECTED_DELIVERABLES = (
    "configs/m16_joint_longitudinal_modeling.json",
    "reports/m16_longitudinal_support_audit.json",
    "reports/m16_latent_model_specification.json",
    "reports/m16_numerical_verification.json",
    "reports/m16_measurement_reconstruction.json",
    "reports/m16_stage_c_gate.json",
    "reports/m16_stage_e1_screening.json",
    "reports/m16_cv_results.json",
    "reports/m16_paired_comparisons.json",
    "reports/m16_robustness_results.json",
    "reports/m16_latent_feature_stability.json",
    "reports/m16_runtime_resources.json",
    "reports/M16_joint_longitudinal_health_state.md",
)


class M16ConfigError(ValueError):
    """Raised when locked M16 configuration violates its contract."""


def sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def sha256_text(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def sha256_file(path: Path | str) -> str:
    h = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def canonical_json(payload: Mapping[str, Any]) -> str:
    return json.dumps(payload, indent=2, sort_keys=True, allow_nan=False) + "\n"


def compact_canonical_json(payload: Any) -> str:
    return json.dumps(payload, sort_keys=True, separators=(",", ":"), allow_nan=False)


def _require(mapping: Mapping[str, Any], key: str, where: str) -> Any:
    if key not in mapping:
        raise M16ConfigError(f"Missing {key!r} in {where}")
    return mapping[key]


def _require_true(mapping: Mapping[str, Any], key: str, where: str) -> None:
    if mapping.get(key) is not True:
        raise M16ConfigError(f"{where} flag must be true: {key}")


def validate_m16_config(config: Mapping[str, Any]) -> None:
    if not isinstance(config, Mapping):
        raise M16ConfigError("M16 config must be a JSON object")
    for key, value in (
        ("schema_version", M16_CONFIG_SCHEMA),
        ("config_version", M16_CONFIG_VERSION),
        ("milestone", M16_MILESTONE),
        ("starting_checkpoint", M16_STARTING_CHECKPOINT),
    ):
        if config.get(key) != value:
            raise M16ConfigError(f"Invalid M16 {key}")
    if not isinstance(config.get("title"), str) or not config["title"]:
        raise M16ConfigError("Missing M16 title")
    if not isinstance(config.get("objective"), str) or not config["objective"]:
        raise M16ConfigError("Missing M16 objective")

    scope = _require(config, "scope_and_constraints", "config")
    for flag in (
        "cpu_only", "no_gpu_or_cuda", "no_new_dependencies", "preserve_local_environments",
        "preserve_kaggle_native_runtime_first_policy", "accept_m15_negative_screening",
        "close_global_and_conditional_stacking_research", "preserve_k03_and_k04_1a",
        "frozen_974_development_partition_only", "no_confirmation_partition_access",
        "no_hidden_test_access", "no_external_acquisition", "no_notebook_generation_or_execution",
        "no_kaggle_submission", "no_full_data_refit", "no_public_leaderboard_optimization",
        "no_automatic_promotion", "no_model_panel_expansion", "no_reopen_historical_branches",
        "no_new_standalone_models", "no_new_raw_longitudinal_channels",
        "no_posterior_uncertainty_counts_visit_frequency_missingness_flags_or_day_summaries_as_primary_predictors",
        "no_patient_identifiers_or_technical_proxies_as_predictors",
        "training_only_population_parameters_and_standardization",
        "target_independent_longitudinal_model_fitting",
        "private_patient_level_artifacts_ignored", "aggregate_only_committed_evidence",
        "preserve_all_historical_reports_raw_csvs_configs_partitions_notebooks",
    ):
        _require_true(scope, flag, "scope_and_constraints")
    if scope.get("kaggle_install_dependencies") != []:
        raise M16ConfigError("M16 Kaggle Install dependencies must be empty")
    if scope.get("allowed_packages") != ["python_stdlib", "numpy", "pandas", "scipy", "xgboost"]:
        raise M16ConfigError("M16 allowed-package contract mismatch")

    runtime = _require(config, "runtime_policy", "config")
    for pid in ("ADR-057", "ADR-058", "ADR-063", "ADR-065", "ADR-066"):
        if pid not in runtime.get("policy_ids", []):
            raise M16ConfigError(f"M16 runtime policy missing {pid}")
    _require_true(runtime, "new_dependencies_prohibited", "runtime_policy")
    _require_true(runtime, "kaggle_install_dependencies_empty", "runtime_policy")

    resources = _require(config, "resource_policy", "config")
    for flag in ("cpu_only", "measure_first_fold_runtime", "low_dimensional_sufficient_statistics",
                 "resumable_checksum_verified_checkpoints", "budget_stop_safe_resumable_progress"):
        _require_true(resources, flag, "resource_policy")
    if resources.get("no_gpu") is not True:
        raise M16ConfigError("M16 resource policy no_gpu mismatch")
    if int(resources.get("initial_campaign_wall_budget_seconds", -1)) != 3600:
        raise M16ConfigError("M16 wall budget must be 3600 seconds")
    if int(resources.get("max_total_compute_threads", 99)) != 4:
        raise M16ConfigError("M16 threads must be 4")
    if int(resources.get("max_workers", 99)) != 1:
        raise M16ConfigError("M16 max workers must be 1")
    if float(resources.get("process_tree_memory_target_gib", 99)) != 2.0:
        raise M16ConfigError("M16 memory target must be 2.0 GiB")
    if float(resources.get("hard_process_tree_ceiling_gib", 99)) != 10.0:
        raise M16ConfigError("M16 memory ceiling must be 10.0 GiB")
    if resources.get("private_artifacts_root") != "artifacts/m16":
        raise M16ConfigError("M16 private artifacts root mismatch")

    validation = _require(config, "validation", "config")
    if validation.get("m3_config_path") != "configs/m3_validation.json" or validation.get("m3_config_sha256") != "7b0e2f79eb3ceeebfeaad227ed06817479c293e5b1e790fb7838584951f40502":
        raise M16ConfigError("M16 M3 config pin mismatch")
    if validation.get("m3_fold_manifest_path") != "reports/m3_fold_manifest.json" or validation.get("m3_fold_manifest_sha256") != "a6828e4b6e7dd459703a67a914c08bbad2db87dccfc9e49697cecbaac672b210":
        raise M16ConfigError("M16 M3 manifest pin mismatch")
    if validation.get("m3_robustness_protocol_path") != "reports/m3_robustness_protocol.json" or validation.get("m3_robustness_protocol_sha256") != "ecfa32151c4813d6ca585758add7666205b833f9f6e9ae281c9b71b43410ed2d":
        raise M16ConfigError("M16 M3 robustness protocol pin mismatch")
    if int(validation.get("development_partition_size", -1)) != 974 or int(validation.get("confirmation_partition_size", -1)) != 172:
        raise M16ConfigError("M16 partition sizes mismatch")
    if validation.get("confirmation_partition_access") != "PROHIBITED_ALREADY_CONSUMED" or validation.get("confirmation_partition_used_for_modeling") is not False:
        raise M16ConfigError("M16 confirmation access contract mismatch")
    if validation.get("stage_c_folds") != [[2027, i] for i in range(5)]:
        raise M16ConfigError("M16 Stage C fold contract mismatch")
    if validation.get("stage_c1") != {"repeat_seed": 2027, "outer_folds": 5}:
        raise M16ConfigError("M16 Stage E1 contract mismatch")
    if validation.get("stage_c2") != {"repeat_seeds": [2027, 2028, 2029], "outer_folds_per_repeat": 5}:
        raise M16ConfigError("M16 Stage E2 contract mismatch")
    if validation.get("stage_d_activation_rule") != "Stage D activated only if Stage C measurement reconstruction gate passes":
        raise M16ConfigError("M16 Stage D activation rule mismatch")

    measurements = _require(config, "measurement_contract", "config")
    if tuple(measurements.get("channels", [])) != CHANNELS:
        raise M16ConfigError("M16 channels mismatch")
    if tuple(measurements.get("qol_channels", [])) != QOL_CHANNELS:
        raise M16ConfigError("M16 QoL channels mismatch")
    if tuple(measurements.get("channel_orientation", [])) != CHANNELS:
        raise M16ConfigError("M16 orientation keys mismatch")
    if measurements.get("orientation_map") != CHANNEL_ORIENTATION:
        raise M16ConfigError("M16 orientation map mismatch")
    if float(measurements.get("day_min", 0)) != DAY_MIN or float(measurements.get("day_max", 0)) != DAY_MAX:
        raise M16ConfigError("M16 day window mismatch")
    if measurements.get("day_scale") != DAY_SCALE:
        raise M16ConfigError("M16 day scale mismatch")
    if measurements.get("orientation_not_clinical_equivalence_or_causality") is not True:
        raise M16ConfigError("M16 orientation caveat missing")
    if measurements.get("ECOAGT_ordinal_approximation_explicit") is not True and measurements.get("ECOG_ordinal_approximation_explicit") is not True:
        raise M16ConfigError("M16 ordinal approximation caveat missing")
    if measurements.get("no_moved_fabricated_or_extrapolated_records") is not True:
        raise M16ConfigError("M16 no fabrication contract missing")
    if measurements.get("conflict_handling") != "ECOG ordinal same-day conflicts excluded/missing; QoL continuous same-day median; raw missing measurements ignored; Day -28..99 inclusive; actual observation days preserved":
        raise M16ConfigError("M16 conflict handling contract mismatch")
    if measurements.get("primary_predictor_channels_only") != list(CHANNELS):
        raise M16ConfigError("M16 primary predictor channels mismatch")

    eb = _require(config, "eb_models", "config")
    expected_reg = {
        "cov_prior_diag": list(COV_PRIOR_DIAG),
        "cov_shrinkage": COV_SHRINKAGE,
        "cov_min_eigenvalue": COV_MIN_EIGENVALUE,
        "sigma2_prior_init": SIGMA2_PRIOR_INIT,
        "sigma2_floor": SIGMA2_FLOOR,
        "fixed_effect_ridge": FIXED_EFFECT_RIDGE,
        "max_em_iterations": MAX_EM_ITERATIONS,
        "convergence_tolerance": EM_CONVERGENCE_TOLERANCE,
        "loglik_tolerance": EM_LOGLIK_TOLERANCE,
    }
    if eb.get("regularization") != expected_reg:
        raise M16ConfigError("M16 EB regularization contract mismatch")
    for key, val in (
        ("independent_model_formula", "per-channel y_imj = alpha_m + beta_m*t_ij + b_im0 + b_im1*t_ij + eps_imj; b_im ~ N(0,D_m); eps ~ N(0,sigma_m^2)"),
        ("joint_model_formula", "y_imj = alpha_m + beta_m*t_ij + b_i0 + b_i1*t_ij + eps_imj; (b_i0,b_i1) shared across channels ~ N(0,D); channel-specific residual sigma_m^2; fixed unit loadings after channel standardization"),
        ("fit_method", "deterministic regularized EM/marginal-likelihood per patient using actual observation times, training patients only"),
        ("independent_summaries", list(INDEPENDENT_SUMMARIES)),
        ("independent_downstream_basis", list(INDEPENDENT_BASIS)),
        ("joint_summaries", list(JOINT_SUMMARIES)),
        ("joint_downstream_basis", list(JOINT_BASIS)),
        ("equal_channel_convention", "independent channel expected trajectories combined as equal-weight mean over all six channels; channels without observations use fitted population expectation (random effect posterior mean zero), never treated as observed normal values"),
        ("joint_shared_dimensions", 2),
        ("fixed_unit_loadings", True),
        ("posterior_uncertainty_diagnostic_only_not_primary_predictor", True),
        ("no_redundant_exact_linear_combinations_in_downstream_input", True),
        ("independent_and_joint_are_matched_probabilistic_representations", True),
    ):
        if eb.get(key) != val:
            raise M16ConfigError(f"M16 EB contract mismatch: {key}")
    for flag in ("training_only_standardization_population_parameters_covariance_noise",
                 "deterministic_posterior_from_patient_available_observations_only",
                 "no_posterior_uncertainty_or_counts_as_primary_predictors",
                 "sparse_or_empty_history_uses_population_expectation"):
        _require_true(eb, flag, "eb_models")

    stage_c = _require(config, "stage_c_measurement_gate", "config")
    expected_c = {
        "forecast_folds": [[2027, i] for i in range(5)],
        "min_total_eligible_forecasts": MIN_TOTAL_ELIGIBLE_FORECASTS,
        "min_qol_channels_with_support": MIN_QOL_CHANNELS_WITH_SUPPORT,
        "require_ecog_forecast_support": REQUIRE_ECOG_FORECAST_SUPPORT,
        "primary_aggregate_error_metric": "patient_balanced_standardized_rmse",
        "joint_improvement_vs_best_fixed_simple_min_relative": JOINT_IMPROVEMENT_MIN_RELATIVE,
        "min_folds_joint_better_than_best_fixed_simple": MIN_FOLDS_JOINT_BETTER_THAN_BEST_SIMPLE,
        "ecog_standardized_rmse_max_relative_degradation": ECOG_STANDARDIZED_RMSE_MAX_RELATIVE_DEGRADATION,
        "ecog_ordinal_rmse_max_relative_degradation": ECOG_ORDINAL_RMSE_MAX_RELATIVE_DEGRADATION,
        "comparators": ["population_trend", "last_available_earlier_measurement"],
        "models_compared": ["population_trend", "last_available_earlier_measurement", "independent_eb", "joint_eb"],
        "holdout_rule": "for each validation patient-channel with >=2 distinct valid observation days in -28..99, withhold the latest distinct-day measurement; forecast strictly earlier observations only; all observations at the held-out day or later across all channels excluded from patient posterior inference",
        "if_gate_fails": "stop without launching survival-model experiments; stop condition M16_NEGATIVE_MEASUREMENT_RECONSTRUCTION",
        "posterior_uncertainty_diagnostic_only": True,
        "outcomes_used_for_audit_or_gate": False,
    }
    if stage_c != expected_c:
        raise M16ConfigError("M16 Stage C gate contract mismatch")

    audit = _require(config, "stage_a_audit", "config")
    for flag in ("development_patients_only", "no_survival_outcomes_used", "authorized_pre_landmark_records_only"):
        _require_true(audit, flag, "stage_a_audit")
    if audit.get("required_report_sections") != [
        "distinct_observation_days_per_patient_and_modality",
        "repeated_measurement_support",
        "cross_modality_temporal_overlap",
        "baseline_and_followup_availability",
        "interval_distributions",
        "duplicate_and_conflict_handling",
        "missing_and_unsupported_patterns",
        "within_patient_variability",
        "cross_modality_correlations",
    ]:
        raise M16ConfigError("M16 Stage A report sections mismatch")

    panel = _require(config, "candidate_panel", "config")
    if not isinstance(panel, list) or tuple(p.get("candidate_id") for p in panel) != PANEL_ORDER:
        raise M16ConfigError("M16 candidate panel order/IDs mismatch")
    for row in panel:
        cid = row["candidate_id"]
        if cid == "REF_K03":
            if row.get("role") != "reference" or row.get("matched_control") is not None:
                raise M16ConfigError("M16 REF_K03 row mismatch")
        else:
            if row.get("role") != "candidate":
                raise M16ConfigError(f"M16 candidate role mismatch: {cid}")
            if row.get("matched_control") != CANDIDATE_MATCHED_CONTROL[cid]:
                raise M16ConfigError(f"M16 matched control mismatch: {cid}")

    survival = _require(config, "survival_modeling", "config")
    if survival.get("component_order") != list(K03_COMPONENTS):
        raise M16ConfigError("M16 survival component order mismatch")
    if survival.get("component_c_policy") != "unchanged accepted K03 component C predictions" or survival.get("equal_component_weights") != [1.0 / 3.0] * 3:
        raise M16ConfigError("M16 survival ensemble contract mismatch")
    for key in ("component_a_params", "component_b_params"):
        if not isinstance(survival.get(key), dict) or not survival[key]:
            raise M16ConfigError(f"M16 missing survival spec: {key}")
    if survival.get("component_a_params") != {
        "aft_loss_distribution": "normal", "aft_loss_distribution_scale": 1.0, "max_depth": 2,
        "eta": 0.05, "num_boost_round": 100, "min_child_weight": 5.0, "subsample": 0.8,
        "colsample_bytree": 0.8, "reg_lambda": 1.0, "reg_alpha": 0.0, "tree_method": "hist",
        "device": "cpu", "seed": 0, "nthread": 2, "verbosity": 0,
    }:
        raise M16ConfigError("M16 component A params mismatch")
    if survival.get("component_b_params") != {
        "max_depth": 2, "eta": 0.05, "num_boost_round": 100, "min_child_weight": 10.0,
        "subsample": 0.8, "colsample_bytree": 0.8, "reg_lambda": 10.0, "reg_alpha": 0.0,
        "tree_method": "hist", "device": "cpu", "seed": 0, "nthread": 2, "verbosity": 0,
    }:
        raise M16ConfigError("M16 component B params mismatch")
    for flag in (
        "preserve_baseline_clinical_covariates", "no_hyperparameter_or_latent_dimension_search",
        "no_feature_or_covariance_or_loss_search", "fold_local_preprocessing_and_training_reference_ecdf",
        "clean_fitted_longitudinal_model_reused_for_stress", "posterior_recomputed_only_from_remaining_permitted_measurements",
        "never_refit_population_or_downstream_models_on_stressed_validation",
        "no_observation_counts_visit_frequency_missingness_or_day_summaries_as_primary_predictors",
    ):
        _require_true(survival, flag, "survival_modeling")
    if "legacy_qol_control_features" not in survival or "joint_replace_ecog_columns_replaced" not in survival or "joint_replace_ecog_columns_preserved" not in survival:
        raise M16ConfigError("M16 survival feature mapping metadata missing")

    ev = _require(config, "evaluation", "config")
    c1 = _require(ev, "stage_e1_rules", "evaluation")
    exp_c1 = {
        "repeat_seed": 2027, "outer_folds": 5,
        "clean_route": {
            "clean_delta_vs_k03_min": 0.001,
            "minimum_nonnegative_folds_vs_k03": 4,
            "matched_control_improvement_min": 0.001,
            "worst_robustness_delta_vs_k03_min": -0.003,
            "mean_robustness_delta_vs_k03_min": -0.001,
            "worst_schedule_delta_vs_k03_min": -0.004,
            "mean_schedule_delta_vs_k03_min": -0.001,
        },
        "robustness_route": {
            "worst_frozen_robustness_delta_vs_k03_min": 0.005,
            "clean_delta_vs_k03_min": -0.002,
            "worst_robustness_delta_vs_matched_control_min": 0.0,
            "worst_schedule_delta_vs_k03_min": -0.004,
            "mean_schedule_delta_vs_k03_min": -0.001,
        },
        "if_no_candidate_passes": "close after Stage E1; do not activate Stage E2",
    }
    if c1 != exp_c1:
        raise M16ConfigError("M16 Stage E1 route rules mismatch")
    c2 = _require(ev, "stage_e2_rules", "evaluation")
    exp_c2 = {
        "evaluated_rows": ["stage_e1_qualified_candidates", "their_matched_controls", "REF_K03"],
        "route_a": {
            "clean_delta_vs_k03_min": 0.003,
            "clean_delta_vs_matched_control_min": 0.0,
            "worst_robustness_delta_vs_k03_min": -0.003,
            "mean_robustness_delta_vs_k03_min": -0.001,
            "worst_schedule_delta_vs_k03_min": -0.004,
            "mean_schedule_delta_vs_k03_min": -0.001,
        },
        "route_b": {
            "worst_frozen_robustness_delta_vs_k03_min": 0.005,
            "clean_delta_vs_k03_min": -0.002,
            "clean_delta_vs_matched_control_min": 0.0,
            "worst_frozen_robustness_delta_vs_matched_control_min": 0.002,
            "worst_schedule_delta_vs_k03_min": -0.004,
            "mean_schedule_delta_vs_k03_min": -0.001,
        },
        "no_automatic_promotion": True, "qualified_candidates_only": True,
    }
    if c2 != exp_c2:
        raise M16ConfigError("M16 Stage E2 route rules mismatch")
    boot = _require(ev, "bootstrap", "config")
    if boot.get("n_resamples") != BOOTSTRAP_RESAMPLES or boot.get("seed") != BOOTSTRAP_SEED:
        raise M16ConfigError("M16 bootstrap contract mismatch")
    for flag in ("fixed_oof_predictions", "common_patient_weights", "frequencies_not_posterior_probabilities"):
        _require_true(boot, flag, "evaluation.bootstrap")
    if boot.get("comparators") != ["REF_K03", "matched_control"]:
        raise M16ConfigError("M16 bootstrap comparator mismatch")
    _require_true(ev, "disclose_accumulated_development_selection_uncertainty", "evaluation")

    scenarios = _require(config, "scenarios", "config")
    if tuple(scenarios.get("frozen_robustness", [])) != FROZEN_ROBUSTNESS_SCENARIOS:
        raise M16ConfigError("M16 frozen scenario list mismatch")
    if tuple(scenarios.get("schedule", [])) != FROZEN_SCHEDULE_SCENARIOS:
        raise M16ConfigError("M16 schedule scenario list mismatch")
    if tuple(scenarios.get("feature_block_dropout", [])) != FEATURE_BLOCK_DROPOUT_STRESSES:
        raise M16ConfigError("M16 feature-block scenario list mismatch")
    for flag in ("outcomes_unchanged", "clean_fitted_state_reused_for_stress", "validation_only_stress_evaluation", "no_fabricated_observations"):
        _require_true(scenarios, flag, "scenarios")

    decision = _require(config, "decision_contract", "config")
    if tuple(decision.get("allowed_stop_conditions", [])) != ALLOWED_STOP_CONDITIONS:
        raise M16ConfigError("M16 allowed stop conditions mismatch")
    if decision.get("stop_condition_mapping") != STOP_CONDITION_MAPPING:
        raise M16ConfigError("M16 stop condition mapping mismatch")
    for flag in ("no_automatic_promotion", "no_notebook_submission_confirmation_refit_expansion_or_next_milestone"):
        _require_true(decision, flag, "decision_contract")

    if tuple(config.get("expected_deliverables", [])) != EXPECTED_DELIVERABLES:
        raise M16ConfigError("M16 expected deliverables mismatch")

    integ = _require(config, "integrity_requirements", "config")
    if not isinstance(integ.get("preserved_tracked_files_sha256"), dict) or len(integ["preserved_tracked_files_sha256"]) < 600:
        raise M16ConfigError("M16 protected tracked-file baseline incomplete")
    if not isinstance(integ.get("raw_csv_files_sha256"), dict) or len(integ["raw_csv_files_sha256"]) != 19:
        raise M16ConfigError("M16 raw CSV baseline incomplete")
    if not isinstance(integ.get("m15_reports_sha256"), dict) or len(integ["m15_reports_sha256"]) < 13:
        raise M16ConfigError("M16 M15 report baseline incomplete")


def load_m16_config(config_or_path: str | Path | Mapping[str, Any]) -> tuple[dict[str, Any], str]:
    if isinstance(config_or_path, Mapping):
        config = dict(config_or_path)
        config_sha = sha256_text(compact_canonical_json(config))
    else:
        path = Path(config_or_path)
        if not path.is_file():
            raise M16ConfigError(f"M16 configuration not found: {path}")
        raw = path.read_bytes()
        config_sha = sha256_bytes(raw)
        try:
            config = json.loads(raw.decode("utf-8"))
        except json.JSONDecodeError as exc:
            raise M16ConfigError("M16 configuration is not valid JSON") from exc
    validate_m16_config(config)
    return config, config_sha

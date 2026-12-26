"""Locked configuration contract and constants for M16.1 independent EB survival screening."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any, Mapping

from novartis_pfs.m16.config import (
    CHANNELS,
    CHANNEL_ORIENTATION,
    COV_MIN_EIGENVALUE,
    COV_PRIOR_DIAG,
    COV_SHRINKAGE,
    DAY_MAX,
    DAY_MIN,
    DAY_SCALE,
    EM_CONVERGENCE_TOLERANCE,
    EM_LOGLIK_TOLERANCE,
    FIXED_EFFECT_RIDGE,
    FROZEN_ROBUSTNESS_SCENARIOS,
    FROZEN_SCHEDULE_SCENARIOS,
    FEATURE_BLOCK_DROPOUT_STRESSES,
    INDEPENDENT_BASIS,
    INDEPENDENT_SUMMARIES,
    K03_COMPONENT_M7_IDS,
    K03_COMPONENTS,
    MAX_EM_ITERATIONS,
    PANEL_ORDER as M16_PANEL_ORDER,
    QOL_CHANNELS,
    SIGMA2_FLOOR,
    SIGMA2_PRIOR_INIT,
)

M16_1_CONFIG_SCHEMA = "m16-1-independent-eb-survival-config-v1"
M16_1_CONFIG_VERSION = "1"
M16_1_MILESTONE = "M16.1"
M16_1_STARTING_CHECKPOINT = "ba7423e9ba8f3afbbeda2bc040775c139d54dd67"
M16_1_IMPLEMENTATION_VERSION = "m16-1-independent-eb-v1"
M16_1_REPORT_SCHEMA = "m16-1-report-v1"
REPORT_DATE = "2026-12-28"

M16_STARTING_CHECKPOINT = "52a93d873d431906fd984bf7f8c963898be373c7"
M16_NEGATIVE_STOP = "M16_NEGATIVE_MEASUREMENT_RECONSTRUCTION"

PANEL_ORDER = (
    "REF_K03",
    "M16_1_LEGACY_QOL_CONTROL",
    "M16_1_INDEPENDENT_EB",
)
CANDIDATE_MATCHED_CONTROL = {
    "M16_1_LEGACY_QOL_CONTROL": "REF_K03",
    "M16_1_INDEPENDENT_EB": "M16_1_LEGACY_QOL_CONTROL",
}
INDEPENDENT_CANDIDATE = "M16_1_INDEPENDENT_EB"
LEGACY_CONTROL_CANDIDATE = "M16_1_LEGACY_QOL_CONTROL"
REFERENCE_CANDIDATE = "REF_K03"

FROZEN_ROBUSTNESS = tuple(FROZEN_ROBUSTNESS_SCENARIOS)
FEATURE_BLOCK_STRESSES = tuple(FEATURE_BLOCK_DROPOUT_STRESSES)
SCHEDULE_STRESSES = tuple(FROZEN_SCHEDULE_SCENARIOS)
ALL_ROBUSTNESS_SCENARIOS = FROZEN_ROBUSTNESS + FEATURE_BLOCK_STRESSES
ALL_SCENARIOS = ALL_ROBUSTNESS_SCENARIOS + SCHEDULE_STRESSES
PRIOR_STRESSES = ("M12C_S_PRIOR_SEQUENCE_DEGRADED", "M12C_S_PRIOR_MODALITIES_UNAVAILABLE")
COMPONENT_C_SCENARIOS = tuple(SCHEDULE_STRESSES) + PRIOR_STRESSES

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
    "M16_1_BLOCKED_QUALIFICATION",
    "M16_1_NEGATIVE_SURVIVAL_SCREENING",
    "M16_1_NO_CANDIDATE_MEETS_RESEARCH_ROUTE",
    "M16_1_CANDIDATE_IDENTIFIED_PENDING_ARCHITECT_REVIEW",
    "M16_1_PARTIAL_RESUMABLE",
)
STOP_CONDITION_MAPPING = {
    "qualification_verification_failure": "M16_1_BLOCKED_QUALIFICATION",
    "stage_b_no_qualified_candidate": "M16_1_NEGATIVE_SURVIVAL_SCREENING",
    "stage_c_activated_no_route": "M16_1_NO_CANDIDATE_MEETS_RESEARCH_ROUTE",
    "stage_c_candidate_meets_route": "M16_1_CANDIDATE_IDENTIFIED_PENDING_ARCHITECT_REVIEW",
    "budget_or_incomplete_resumable": "M16_1_PARTIAL_RESUMABLE",
}

EXPECTED_DELIVERABLES = (
    "configs/m16_1_independent_eb_survival.json",
    "reports/m16_1_measurement_gate.json",
    "reports/m16_1_feature_manifest.json",
    "reports/m16_1_screening_results.json",
    "reports/m16_1_cv_results.json",
    "reports/m16_1_paired_comparisons.json",
    "reports/m16_1_robustness_results.json",
    "reports/m16_1_runtime_resources.json",
    "reports/M16_1_independent_eb_survival_screening.md",
)


class M16_1ConfigError(ValueError):
    """Raised when locked M16.1 configuration violates its contract."""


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
        raise M16_1ConfigError(f"Missing {key!r} in {where}")
    return mapping[key]


def _require_true(mapping: Mapping[str, Any], key: str, where: str) -> None:
    if mapping.get(key) is not True:
        raise M16_1ConfigError(f"{where} flag must be true: {key}")


def _require_eq(mapping: Mapping[str, Any], key: str, value: Any, where: str) -> None:
    if mapping.get(key) != value:
        raise M16_1ConfigError(f"{where} mismatch: {key}")


def validate_m16_1_config(config: Mapping[str, Any]) -> None:
    if not isinstance(config, Mapping):
        raise M16_1ConfigError("M16.1 config must be a JSON object")
    for key, value in (
        ("schema_version", M16_1_CONFIG_SCHEMA),
        ("config_version", M16_1_CONFIG_VERSION),
        ("milestone", M16_1_MILESTONE),
        ("starting_checkpoint", M16_1_STARTING_CHECKPOINT),
    ):
        _require_eq(config, key, value, "config")
    if not isinstance(config.get("title"), str) or not config["title"]:
        raise M16_1ConfigError("Missing M16.1 title")
    if not isinstance(config.get("objective"), str) or not config["objective"]:
        raise M16_1ConfigError("Missing M16.1 objective")

    scope = _require(config, "scope_and_constraints", "config")
    for flag in (
        "cpu_only", "no_gpu_or_cuda", "no_new_dependencies", "preserve_local_environments",
        "preserve_kaggle_native_runtime_first_policy", "preserve_m16_negative_gate",
        "joint_empirical_bayes_branch_remains_closed", "preserve_k03_and_k04_1a",
        "frozen_974_development_partition_only", "no_confirmation_partition_access",
        "no_hidden_test_access", "no_external_acquisition", "no_notebook_generation_or_execution",
        "no_kaggle_submission", "no_full_data_refit", "no_public_leaderboard_optimization",
        "no_automatic_promotion", "no_model_panel_expansion", "no_parameter_search",
        "no_reopen_historical_branches", "no_additional_latent_dimensions",
        "no_channel_subsets", "no_new_aggregation_methods",
        "no_posterior_uncertainty_visit_frequency_or_missingness_predictors",
        "no_patient_identifiers_or_technical_proxies_as_predictors",
        "training_only_standardization_population_fitting_and_preprocessing",
        "private_patient_level_artifacts_ignored", "aggregate_only_committed_evidence",
        "preserve_all_historical_reports_raw_csvs_configs_partitions_notebooks",
        "qualification_rule_applied_after_m16_measurement_evidence_before_survival_outcomes",
        "no_survival_outcomes_used_to_select_or_evaluate_independent_representation",
    ):
        _require_true(scope, flag, "scope_and_constraints")
    _require_eq(scope, "kaggle_install_dependencies", [], "scope_and_constraints")
    _require_eq(scope, "allowed_packages", ["python_stdlib", "numpy", "pandas", "scipy", "xgboost"], "scope_and_constraints")

    runtime = _require(config, "runtime_policy", "config")
    _require_eq(runtime, "policy_ids", ["ADR-057", "ADR-058", "ADR-063", "ADR-067", "ADR-068"], "runtime_policy")
    _require_true(runtime, "new_dependencies_prohibited", "runtime_policy")
    _require_true(runtime, "kaggle_install_dependencies_empty", "runtime_policy")

    resources = _require(config, "resource_policy", "config")
    for flag in ("cpu_only", "measure_first_fold_runtime", "resumable_checksum_verified_checkpoints",
                 "budget_stop_safe_resumable_progress"):
        _require_true(resources, flag, "resource_policy")
    _require_eq(resources, "no_gpu", True, "resource_policy")
    if int(resources.get("initial_campaign_wall_budget_seconds", -1)) != 1800:
        raise M16_1ConfigError("M16.1 wall budget must be 1800 seconds")
    if int(resources.get("max_total_compute_threads", 99)) != 4:
        raise M16_1ConfigError("M16.1 threads must be 4")
    if int(resources.get("max_workers", 99)) != 1:
        raise M16_1ConfigError("M16.1 max workers must be 1")
    if float(resources.get("process_tree_memory_target_gib", 99)) != 2.0:
        raise M16_1ConfigError("M16.1 memory target must be 2.0 GiB")
    if float(resources.get("hard_process_tree_ceiling_gib", 99)) != 10.0:
        raise M16_1ConfigError("M16.1 memory ceiling must be 10.0 GiB")
    _require_eq(resources, "private_artifacts_root", "artifacts/m16_1", "resource_policy")

    val = _require(config, "validation", "config")
    _require_eq(val, "m3_config_path", "configs/m3_validation.json", "validation")
    _require_eq(val, "m3_config_sha256", "7b0e2f79eb3ceeebfeaad227ed06817479c293e5b1e790fb7838584951f40502", "validation")
    _require_eq(val, "m3_fold_manifest_path", "reports/m3_fold_manifest.json", "validation")
    _require_eq(val, "m3_fold_manifest_sha256", "a6828e4b6e7dd459703a67a914c08bbad2db87dccfc9e49697cecbaac672b210", "validation")
    _require_eq(val, "m3_robustness_protocol_path", "reports/m3_robustness_protocol.json", "validation")
    _require_eq(val, "m3_robustness_protocol_sha256", "ecfa32151c4813d6ca585758add7666205b833f9f6e9ae281c9b71b43410ed2d", "validation")
    if int(val.get("development_partition_size", -1)) != 974 or int(val.get("confirmation_partition_size", -1)) != 172:
        raise M16_1ConfigError("M16.1 partition sizes mismatch")
    _require_eq(val, "development_membership_sha256", "f99c6515f5000e2e1153e25591063e1bb707816d609e7ea617552d9610cfa122", "validation")
    _require_eq(val, "confirmation_partition_access", "PROHIBITED_ALREADY_CONSUMED", "validation")
    _require_eq(val, "confirmation_partition_used_for_modeling", False, "validation")
    _require_eq(val, "stage_b", {"repeat_seed": 2027, "outer_folds": 5}, "validation")
    _require_eq(val, "stage_c", {"repeat_seeds": [2027, 2028, 2029], "outer_folds_per_repeat": 5}, "validation")
    _require_eq(val, "stage_c_activation_rule", "Stage C activated only if M16_1_INDEPENDENT_EB passes Stage B screening", "validation")
    _require_true(val, "m16_measurement_evidence_reviewed_before_survival_outcomes", "validation")

    qual = _require(config, "measurement_qualification", "config")
    _require_eq(qual, "source_m16_config_path", "configs/m16_joint_longitudinal_modeling.json", "measurement_qualification")
    _require_eq(qual, "source_m16_config_sha256", "f6ff1fb6e4e6b71fafa0153913d4e31824ad95143947263909c7799010760a50", "measurement_qualification")
    _require_eq(qual, "source_m16_reconstruction_report_path", "reports/m16_measurement_reconstruction.json", "measurement_qualification")
    _require_eq(qual, "source_m16_gate_report_path", "reports/m16_stage_c_gate.json", "measurement_qualification")
    _require_eq(qual, "source_m16_starting_checkpoint", M16_STARTING_CHECKPOINT, "measurement_qualification")
    _require_eq(qual, "independent_model", "M16 B1 independent per-channel empirical Bayes representation", "measurement_qualification")
    _require_eq(qual, "comparator_definition", "best fixed simple comparator = lower pooled patient-balanced standardized RMSE among population_trend and last_available_earlier_measurement", "measurement_qualification")
    _require_eq(qual, "primary_metric", "patient_balanced_standardized_rmse", "measurement_qualification")
    _require_eq(qual, "min_relative_rmse_improvement", 0.02, "measurement_qualification")
    _require_eq(qual, "min_improved_folds", 3, "measurement_qualification")
    _require_eq(qual, "max_ecog_standardized_rmse_degradation", 0.02, "measurement_qualification")
    _require_eq(qual, "max_ecog_ordinal_rmse_degradation", 0.05, "measurement_qualification")
    _require_eq(qual, "min_total_eligible_forecasts", 100, "measurement_qualification")
    _require_eq(qual, "require_ecog_support", True, "measurement_qualification")
    _require_eq(qual, "min_qol_channels_with_support", 1, "measurement_qualification")
    _require_eq(qual, "require_all_six_channels_improved_recorded", True, "measurement_qualification")
    _require_eq(qual, "secondary_mae_degradation_recorded_as_contradictory_evidence_not_threshold", True, "measurement_qualification")
    _require_eq(qual, "outcomes_used_for_qualification", False, "measurement_qualification")
    _require_eq(qual, "qualification_basis", "Independent representation qualification rule was applied after reviewing M16 measurement evidence and before evaluating any survival outcomes; M16 negative joint-model gate remains unchanged and joint branch remains closed.", "measurement_qualification")

    rep = _require(config, "independent_representation", "config")
    _require_eq(rep, "channels", list(CHANNELS), "independent_representation")
    _require_eq(rep, "qol_channels", list(QOL_CHANNELS), "independent_representation")
    _require_eq(rep, "orientation_map", CHANNEL_ORIENTATION, "independent_representation")
    _require_eq(rep, "day_min", DAY_MIN, "independent_representation")
    _require_eq(rep, "day_max", DAY_MAX, "independent_representation")
    _require_eq(rep, "day_scale", DAY_SCALE, "independent_representation")
    _require_eq(rep, "conflict_handling", "ECOG ordinal same-day conflicts excluded/missing; QoL continuous same-day median; raw missing measurements ignored; Day -28..99 inclusive; actual observation days preserved", "independent_representation")
    _require_eq(rep, "model_formula", "per-channel y_imj = alpha_m + beta_m*t_ij + b_im0 + b_im1*t_ij + eps_imj; b_im ~ N(0,D_m); eps ~ N(0,sigma_m^2); t_ij = actual_observation_day / 99", "independent_representation")
    _require_eq(rep, "summaries_recorded", list(INDEPENDENT_SUMMARIES), "independent_representation")
    _require_eq(rep, "downstream_basis", list(INDEPENDENT_BASIS), "independent_representation")
    _require_eq(rep, "redundant_day99_linear_combination_excluded", True, "independent_representation")
    _require_eq(rep, "equal_channel_aggregation", "equal-weight mean over all six channels; missing channels use fitted population expectation (random effect posterior mean zero)", "independent_representation")
    _require_eq(rep, "regularization", {
        "cov_prior_diag": list(COV_PRIOR_DIAG), "cov_shrinkage": COV_SHRINKAGE,
        "cov_min_eigenvalue": COV_MIN_EIGENVALUE, "sigma2_prior_init": SIGMA2_PRIOR_INIT,
        "sigma2_floor": SIGMA2_FLOOR, "fixed_effect_ridge": FIXED_EFFECT_RIDGE,
        "max_em_iterations": MAX_EM_ITERATIONS,
        "convergence_tolerance": EM_CONVERGENCE_TOLERANCE,
        "loglik_tolerance": EM_LOGLIK_TOLERANCE,
    }, "independent_representation")
    for flag in ("training_only_standardization_population_and_em", "target_independent_fitting",
                 "actual_observation_days_preserved", "no_moved_fabricated_or_extrapolated_records",
                 "no_observation_after_day99", "no_individual_channel_subsets",
                 "no_additional_latent_dimensions", "no_posterior_uncertainty_or_visit_frequency_or_missingness_predictors",
                 "reuse_verified_m16_fitted_state_when_complete_compatible_checksum_valid",
                 "otherwise_reproduce_deterministically"):
        _require_true(rep, flag, "independent_representation")

    panel = _require(config, "candidate_panel", "config")
    if not isinstance(panel, list) or tuple(p.get("candidate_id") for p in panel) != PANEL_ORDER:
        raise M16_1ConfigError("M16.1 candidate panel order/IDs mismatch")
    for row in panel:
        cid = row["candidate_id"]
        if cid == "REF_K03":
            if row.get("role") != "reference" or row.get("matched_control") is not None:
                raise M16_1ConfigError("M16.1 REF_K03 row mismatch")
        else:
            if row.get("role") != "candidate" or row.get("matched_control") != CANDIDATE_MATCHED_CONTROL[cid]:
                raise M16_1ConfigError(f"M16.1 candidate row mismatch: {cid}")

    surv = _require(config, "survival_modeling", "config")
    _require_eq(surv, "component_order", list(K03_COMPONENTS), "survival_modeling")
    _require_eq(surv, "component_c_policy", "unchanged accepted K03 component C predictions", "survival_modeling")
    _require_eq(surv, "equal_component_weights", [1.0 / 3.0] * 3, "survival_modeling")
    _require_eq(surv, "component_a_params", {
        "aft_loss_distribution": "normal", "aft_loss_distribution_scale": 1.0, "max_depth": 2,
        "eta": 0.05, "num_boost_round": 100, "min_child_weight": 5.0, "subsample": 0.8,
        "colsample_bytree": 0.8, "reg_lambda": 1.0, "reg_alpha": 0.0, "tree_method": "hist",
        "device": "cpu", "seed": 0, "nthread": 2, "verbosity": 0,
    }, "survival_modeling")
    _require_eq(surv, "component_b_params", {
        "max_depth": 2, "eta": 0.05, "num_boost_round": 100, "min_child_weight": 10.0,
        "subsample": 0.8, "colsample_bytree": 0.8, "reg_lambda": 10.0, "reg_alpha": 0.0,
        "tree_method": "hist", "device": "cpu", "seed": 0, "nthread": 2, "verbosity": 0,
    }, "survival_modeling")
    _require_eq(surv, "legacy_qol_control_features", [
        "qs1_global_health_baseline", "qs1_global_health_latest", "qs1_global_health_change",
        "qs1_function_baseline", "qs1_function_latest", "qs1_function_change",
        "qs1_symptom_burden_baseline", "qs1_symptom_burden_latest", "qs1_symptom_burden_change",
        "qs1_global_health_worst", "qs1_global_health_best",
        "qs1_function_worst", "qs1_function_best",
        "qs1_symptom_burden_worst", "qs1_symptom_burden_best",
        "qs2_symptoms_baseline", "qs2_symptoms_latest", "qs2_symptoms_change",
        "qs2_function_baseline", "qs2_function_latest", "qs2_function_change",
        "qs2_symptoms_worst", "qs2_symptoms_best",
        "qs2_function_worst", "qs2_function_best",
    ], "survival_modeling")
    _require_eq(surv, "independent_eb_feature_names", list(INDEPENDENT_BASIS), "survival_modeling")
    for flag in (
        "preserve_all_original_k03_baseline_clinical_and_ecog_features",
        "legacy_control_distinguishes_longitudinal_representation_from_simple_qol_addition",
        "fold_local_preprocessing_fitted_only_on_outer_training",
        "training_reference_ecdf_fit_on_outer_training_predictions",
        "no_hyperparameter_feature_latent_dimension_or_weight_search",
        "clean_fitted_longitudinal_and_survival_states_reused_for_stress",
        "posterior_recomputed_only_from_remaining_permitted_observations",
        "never_refit_models_on_stressed_validation",
        "s03_input_ablation_applied_to_clean_encoded_validation_matrix",
        "accepted_k03_schedule_cache_reference_and_clean_fitted_component_c_refit_for_schedule_prior_stresses",
        "no_observation_counts_visit_frequency_missingness_or_day_summaries_as_primary_predictors",
        "predeclare_exact_guardrail_formulas_before_survival_evaluation",
    ):
        _require_true(surv, flag, "survival_modeling")

    ev = _require(config, "evaluation", "config")
    b = _require(ev, "stage_b_rules", "evaluation")
    _require_eq(b, "repeat_seed", 2027, "stage_b_rules")
    _require_eq(b, "outer_folds", 5, "stage_b_rules")
    _require_eq(b, "nonnegative_fold_delta_tolerance", 1e-12, "stage_b_rules")
    _require_eq(b, "clean_route", {
        "clean_delta_vs_k03_min": 0.001,
        "minimum_nonnegative_folds_vs_k03": 4,
        "clean_delta_vs_matched_control_min_exclusive": 0.0,
        "worst_robustness_delta_vs_k03_min": -0.003,
        "mean_robustness_delta_vs_k03_min": -0.001,
        "worst_schedule_delta_vs_k03_min": -0.004,
        "mean_schedule_delta_vs_k03_min": -0.001,
    }, "stage_b_rules.clean_route")
    _require_eq(b, "robustness_route", {
        "worst_frozen_robustness_delta_vs_k03_min": 0.005,
        "clean_delta_vs_k03_min": -0.002,
        "worst_frozen_robustness_delta_vs_matched_control_min_exclusive": 0.0,
        "worst_schedule_delta_vs_k03_min": -0.004,
        "mean_schedule_delta_vs_k03_min": -0.001,
    }, "stage_b_rules.robustness_route")
    _require_eq(b, "guardrail_robustness_scenarios", list(ALL_ROBUSTNESS_SCENARIOS), "stage_b_rules")
    _require_eq(b, "guardrail_frozen_scenarios", list(FROZEN_ROBUSTNESS), "stage_b_rules")
    _require_eq(b, "guardrail_schedule_scenarios", list(SCHEDULE_STRESSES), "stage_b_rules")
    _require_eq(b, "if_no_candidate_passes", "close after Stage B; do not activate Stage C", "stage_b_rules")
    c = _require(ev, "stage_c_rules", "evaluation")
    _require_eq(c, "evaluated_rows", ["stage_b_qualified_candidates", "their_matched_controls", "REF_K03"], "stage_c_rules")
    _require_eq(c, "route_a", {
        "clean_delta_vs_k03_min": 0.003,
        "clean_delta_vs_matched_control_min_exclusive": 0.0,
        "worst_robustness_delta_vs_k03_min": -0.003,
        "mean_robustness_delta_vs_k03_min": -0.001,
        "worst_schedule_delta_vs_k03_min": -0.004,
        "mean_schedule_delta_vs_k03_min": -0.001,
    }, "stage_c_rules.route_a")
    _require_eq(c, "route_b", {
        "worst_frozen_robustness_delta_vs_k03_min": 0.005,
        "clean_delta_vs_k03_min": -0.002,
        "worst_frozen_robustness_delta_vs_matched_control_min_exclusive": 0.0,
        "worst_schedule_delta_vs_k03_min": -0.004,
        "mean_schedule_delta_vs_k03_min": -0.001,
    }, "stage_c_rules.route_b")
    _require_true(c, "no_automatic_promotion", "stage_c_rules")
    _require_true(c, "qualified_candidates_only", "stage_c_rules")
    boot = _require(ev, "bootstrap", "evaluation")
    _require_eq(boot, "n_resamples", BOOTSTRAP_RESAMPLES, "evaluation.bootstrap")
    _require_eq(boot, "seed", BOOTSTRAP_SEED, "evaluation.bootstrap")
    _require_eq(boot, "comparators", ["REF_K03", "matched_control"], "evaluation.bootstrap")
    for flag in ("fixed_oof_predictions", "common_patient_weights", "frequencies_not_posterior_probabilities"):
        _require_true(boot, flag, "evaluation.bootstrap")
    for flag in ("disclose_accumulated_development_selection_uncertainty",
                 "repeated_development_cv_is_exploratory_not_independent_confirmation",
                 "no_trial_performance_clinical_effectiveness_or_official_combined_score_claim"):
        _require_true(ev, flag, "evaluation")

    sc = _require(config, "scenarios", "config")
    _require_eq(sc, "frozen_robustness", list(FROZEN_ROBUSTNESS), "scenarios")
    _require_eq(sc, "schedule", list(SCHEDULE_STRESSES), "scenarios")
    _require_eq(sc, "feature_block_dropout", list(FEATURE_BLOCK_STRESSES), "scenarios")
    for flag in ("outcomes_unchanged", "clean_fitted_state_reused_for_stress",
                 "validation_only_stress_evaluation", "no_fabricated_observations",
                 "latent_features_recomputed_from_remaining_observations_only"):
        _require_true(sc, flag, "scenarios")

    dec = _require(config, "decision_contract", "config")
    _require_eq(dec, "allowed_stop_conditions", list(ALLOWED_STOP_CONDITIONS), "decision_contract")
    _require_eq(dec, "stop_condition_mapping", STOP_CONDITION_MAPPING, "decision_contract")
    for flag in ("no_automatic_promotion", "no_notebook_submission_confirmation_refit_expansion_or_next_milestone"):
        _require_true(dec, flag, "decision_contract")

    _require_eq(config, "expected_k03_reference", EXPECTED_K03_REFERENCE, "config")
    _require_eq(config, "expected_deliverables", list(EXPECTED_DELIVERABLES), "config")

    ref = _require(config, "reference_k03", "config")
    _require_eq(ref, "config_path", "configs/k03_calibration.json", "reference_k03")
    _require_eq(ref, "config_sha256", "70aac62b4a7507f532947a57d4e9ef21f437fa6961eee663ba447368ba091ff4", "reference_k03")
    _require_eq(ref, "component_order", list(K03_COMPONENTS), "reference_k03")
    _require_eq(ref, "component_m7_candidate_ids", K03_COMPONENT_M7_IDS, "reference_k03")
    _require_eq(ref, "m7_checkpoint_root", "artifacts/m7/m7-33d263d3d59c027d", "reference_k03")
    _require_eq(ref, "m7_experiment_fingerprint", "33d263d3d59c027dbdb6e7a5fbdfab517ceeae0d5851f2de7a85a1807dbe2fb5", "reference_k03")
    _require_eq(ref, "m7_checkpoint_schema", "m7-fold-checkpoint-v1", "reference_k03")
    _require_eq(ref, "expected_component_checkpoints", 45, "reference_k03")
    _require_eq(ref, "expected_schedule_caches", 15, "reference_k03")
    _require_eq(ref, "k03_schedule_cache_root", "artifacts/m9_1/k03_schedule", "reference_k03")
    _require_eq(ref, "k03_schedule_schema", "m9-k03-schedule-fold-v1", "reference_k03")
    _require_eq(ref, "m9_reference_config_sha256", "1c78a554e059989dff8b347e7c3f1f2d4dadef93f2552b11383de70b12ce4de4", "reference_k03")

    integ = _require(config, "integrity_requirements", "config")
    if not isinstance(integ.get("preserved_tracked_files_sha256"), dict) or len(integ["preserved_tracked_files_sha256"]) < 650:
        raise M16_1ConfigError("M16.1 protected tracked-file baseline incomplete")
    if not isinstance(integ.get("raw_csv_files_sha256"), dict) or len(integ["raw_csv_files_sha256"]) != 19:
        raise M16_1ConfigError("M16.1 raw CSV baseline incomplete")
    if not isinstance(integ.get("m16_reports_sha256"), dict) or len(integ["m16_reports_sha256"]) < 13:
        raise M16_1ConfigError("M16.1 M16 report baseline incomplete")
    if integ.get("m16_config_sha256") != "f6ff1fb6e4e6b71fafa0153913d4e31824ad95143947263909c7799010760a50":
        raise M16_1ConfigError("M16 config pin mismatch")


def load_m16_1_config(config_or_path: str | Path | Mapping[str, Any]) -> tuple[dict[str, Any], str]:
    if isinstance(config_or_path, Mapping):
        config = dict(config_or_path)
        config_sha = sha256_text(compact_canonical_json(config))
    else:
        path = Path(config_or_path)
        if not path.is_file():
            raise M16_1ConfigError(f"M16.1 configuration not found: {path}")
        raw = path.read_bytes()
        config_sha = sha256_bytes(raw)
        try:
            config = json.loads(raw.decode("utf-8"))
        except json.JSONDecodeError as exc:
            raise M16_1ConfigError("M16.1 configuration is not valid JSON") from exc
    validate_m16_1_config(config)
    return config, config_sha

"""M13 locked configuration and fail-closed contract validation."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any, Mapping

from novartis_pfs.m13.methods import HORIZONS, INTERVAL_BOUNDARIES, LANDMARK_OFFSET_DAYS

M13_CONFIG_SCHEMA = "m13-multihorizon-survival-config-v1"
M13_CONFIG_VERSION = "1"
M13_MILESTONE = "M13"
M13_STARTING_CHECKPOINT = "731ba81d1a71477bfbb7bd0f112d467f59b7683f"
M13_RUNNER_VERSION = "m13-campaign-v1"
M13_CHECKPOINT_SCHEMA = "m13-fold-checkpoint-v1"
M13_REPORT_SCHEMA = "m13-report-v1"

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
    "M12C_S_TOX_DETAIL_UNAVAILABLE",
    "M12C_S_TOXICITY_ABSENT",
    "M12C_S_MH_DETAIL_ABSENT",
    "M12C_S_CM_DETAIL_ABSENT",
    "M12C_S_PRIOR_SEQUENCE_DEGRADED",
    "M12C_S_PRIOR_MODALITIES_UNAVAILABLE",
)
ALL_ROBUSTNESS_SCENARIOS = FROZEN_ROBUSTNESS_SCENARIOS + FEATURE_BLOCK_DROPOUT_STRESSES
ALL_SCENARIOS = ALL_ROBUSTNESS_SCENARIOS + FROZEN_SCHEDULE_SCENARIOS

REFERENCE_ID = "REF_K03_CLEAN"
STANDALONE_CANDIDATES = (
    "M13_IPCW_XGB_COMPACT",
    "M13_IPCW_XGB_TRANSFER",
    "M13_PWE_XGB_COMPACT",
    "M13_PWE_XGB_TRANSFER",
    "M13_PSEUDO_RMST730_XGB_COMPACT",
)
ENSEMBLE_BY_STANDALONE = {
    "M13_IPCW_XGB_COMPACT": "M13_ENS_K03_IPCW_XGB_COMPACT",
    "M13_IPCW_XGB_TRANSFER": "M13_ENS_K03_IPCW_XGB_TRANSFER",
    "M13_PWE_XGB_COMPACT": "M13_ENS_K03_PWE_XGB_COMPACT",
    "M13_PWE_XGB_TRANSFER": "M13_ENS_K03_PWE_XGB_TRANSFER",
    "M13_PSEUDO_RMST730_XGB_COMPACT": "M13_ENS_K03_PSEUDO_RMST730_XGB_COMPACT",
}
ENSEMBLE_CANDIDATES = tuple(ENSEMBLE_BY_STANDALONE[c] for c in STANDALONE_CANDIDATES)
PANEL_ORDER = (REFERENCE_ID,) + STANDALONE_CANDIDATES + ENSEMBLE_CANDIDATES
ENSEMBLE_WEIGHTS = {"k03_reference": 2.0 / 3.0, "new_component": 1.0 / 3.0}

EXPECTED_K03_REFERENCE = {
    "clean_primary": 0.649927529242,
    "repeat_2027_primary": 0.656512461210,
    "worst_frozen_scenario": "S05d_longitudinal_absent",
    "worst_frozen_primary": 0.642222758886,
    "mean_frozen_primary": 0.647185483631,
    "worst_schedule_scenario": "SCHED_EARLY_FOLLOWUP_RETAINED",
    "worst_schedule_primary": 0.645894920163,
    "mean_schedule_primary": 0.6481294850005804,
}
ALLOWED_STOP_CONDITIONS = (
    "M13_EXPLORATORY_IMPROVEMENT_FOUND",
    "M13_NEGATIVE_SCREENING_RESULT",
    "M13_NO_CANDIDATE_MEETS_RESEARCH_ROUTE",
    "M13_BLOCKED_VALIDATION_OR_RESOURCE_FAILURE",
)
EXPECTED_DELIVERABLES = (
    "configs/m13_multihorizon_survival.json",
    "reports/m13_novelty_audit.json",
    "reports/m13_objective_verification.json",
    "reports/m13_horizon_support.json",
    "reports/m13_stage_b_screening.json",
    "reports/m13_cv_results.json",
    "reports/m13_robustness_results.json",
    "reports/m13_survival_curve_diagnostics.json",
    "reports/m13_complementarity.json",
    "reports/m13_candidate_comparison.csv",
    "reports/m13_runtime_resources.json",
    "reports/M13_multihorizon_survival_learning.md",
)


class M13ConfigError(ValueError):
    """Raised when locked M13 configuration violates its contract."""


def sha256_file(path: Path | str) -> str:
    h = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def canonical_json(payload: Mapping[str, Any]) -> str:
    return json.dumps(payload, indent=2, sort_keys=True, allow_nan=False) + "\n"


def _require(mapping: Mapping[str, Any], key: str, where: str) -> Any:
    if key not in mapping:
        raise M13ConfigError(f"Missing {key!r} in {where}")
    return mapping[key]


def validate_m13_config(config: Mapping[str, Any]) -> None:
    if config.get("schema_version") != M13_CONFIG_SCHEMA:
        raise M13ConfigError("Invalid M13 schema_version")
    if config.get("config_version") != M13_CONFIG_VERSION:
        raise M13ConfigError("Invalid M13 config_version")
    if config.get("milestone") != M13_MILESTONE:
        raise M13ConfigError("Invalid M13 milestone")
    if config.get("starting_checkpoint") != M13_STARTING_CHECKPOINT:
        raise M13ConfigError("Invalid M13 starting checkpoint")
    scope = _require(config, "scope_and_constraints", "config")
    for flag in (
        "cpu_only", "no_gpu_or_cuda", "no_new_dependencies", "preserve_local_environments",
        "no_external_data_acquisition_or_training", "no_hidden_test_access",
        "no_confirmation_partition_inference_scoring_or_selection", "no_full_data_refit",
        "no_public_leaderboard_optimization", "no_notebook_generation_or_submission",
        "preserve_historical_artifacts_configs_notebooks_raw_csv",
        "patient_level_artifacts_private_ignored", "aggregate_only_committed_evidence",
    ):
        if scope.get(flag) is not True:
            raise M13ConfigError(f"Scope constraint must be true: {flag}")
    if scope.get("allowed_packages") != ["python_stdlib", "numpy", "pandas", "scipy", "xgboost"]:
        raise M13ConfigError("M13 allowed packages contract mismatch")
    runtime = _require(config, "runtime_policy", "config")
    for policy_id in ("ADR-057", "ADR-058", "ADR-060"):
        if policy_id not in runtime.get("policy_ids", []):
            raise M13ConfigError(f"Missing runtime policy {policy_id}")
    if runtime.get("kaggle_install_dependencies") != [] or runtime.get("new_dependencies_prohibited") is not True:
        raise M13ConfigError("M13 native runtime/new dependency contract mismatch")
    if runtime.get("verified_native_kaggle_cpu_runtime") != {
        "python": "3.13.18", "numpy": "2.1.3", "pandas": "2.3.3",
        "scipy": "1.16.3", "xgboost": "3.4.1",
    }:
        raise M13ConfigError("Verified native runtime mismatch")
    res = _require(config, "resource_policy", "config")
    if res.get("cpu_only") is not True or int(res.get("max_total_compute_threads", 99)) > 4:
        raise M13ConfigError("M13 resource thread policy mismatch")
    if int(res.get("initial_campaign_wall_budget_seconds", -1)) != 2700:
        raise M13ConfigError("M13 initial wall-time budget must be 2700 seconds")
    if float(res.get("process_tree_memory_target_gib", 99)) != 2.0 or float(res.get("hard_process_tree_ceiling_gib", 99)) != 10.0:
        raise M13ConfigError("M13 memory policy mismatch")
    for flag in ("incremental_fold_checkpoints", "checksum_verified_compatible_artifacts_only", "budget_stop_safe_resumable_progress"):
        if res.get(flag) is not True:
            raise M13ConfigError(f"Resource policy flag must be true: {flag}")
    horizons = [float(x) for x in config.get("horizons_days", [])]
    if tuple(horizons) != tuple(HORIZONS):
        raise M13ConfigError("M13 horizon grid mismatch")
    bounds = [float(x) for x in config.get("interval_boundaries_days", [])]
    if tuple(bounds) != tuple(INTERVAL_BOUNDARIES):
        raise M13ConfigError("M13 interval boundary mismatch")
    if float(config.get("landmark_offset_days", -1)) != float(LANDMARK_OFFSET_DAYS):
        raise M13ConfigError("Landmark offset must be 99 days")
    if config.get("landmark_relative_time") != "tau = PROGRESSDAY - 99":
        raise M13ConfigError("Landmark relative time definition mismatch")
    val = _require(config, "validation", "config")
    if int(val.get("development_partition_size", -1)) != 974 or int(val.get("confirmation_partition_size", -1)) != 172:
        raise M13ConfigError("Frozen partition size mismatch")
    if val.get("confirmation_partition_used_for_modeling") is not False:
        raise M13ConfigError("Confirmation partition must not be used")
    reps = _require(config, "feature_representations", "config")
    if reps.get("COMPACT", {}).get("blocks") != ["clinical_baseline", "ecog"]:
        raise M13ConfigError("COMPACT representation mismatch")
    if reps.get("TRANSFER", {}).get("feature_space") != "F_SHARED_TRANSFER_V2":
        raise M13ConfigError("TRANSFER representation mismatch")
    for rep in ("COMPACT", "TRANSFER"):
        if reps[rep].get("acquisition_restricted") is not True or reps[rep].get("fold_local_preprocessing_only") is not True:
            raise M13ConfigError(f"Representation restriction contract mismatch: {rep}")
    panel = _require(config, "candidate_panel", "config")
    if not isinstance(panel, list) or tuple(p["candidate_id"] for p in panel) != PANEL_ORDER:
        raise M13ConfigError("M13 candidate panel order/IDs mismatch")
    if len(panel) != 11:
        raise M13ConfigError("M13 candidate panel must contain 11 rows")
    seen_roles = {}
    for row in panel:
        cid = row["candidate_id"]
        role = row["role"]
        if cid == REFERENCE_ID:
            if role != "reference":
                raise M13ConfigError("REF_K03_CLEAN must be reference")
        elif cid in STANDALONE_CANDIDATES:
            if role != "standalone_candidate":
                raise M13ConfigError(f"Standalone role mismatch: {cid}")
            if row.get("representation") not in {"COMPACT", "TRANSFER"}:
                raise M13ConfigError(f"Standalone representation mismatch: {cid}")
        elif cid in ENSEMBLE_CANDIDATES:
            if role != "complementary_ensemble":
                raise M13ConfigError(f"Ensemble role mismatch: {cid}")
            comp = row.get("new_component_candidate")
            if comp not in STANDALONE_CANDIDATES or ENSEMBLE_BY_STANDALONE[comp] != cid:
                raise M13ConfigError(f"Ensemble component mapping mismatch: {cid}")
            if row.get("ensemble_weights") != {"k03_reference": 2.0 / 3.0, "new_component": 1.0 / 3.0}:
                raise M13ConfigError(f"Ensemble weights mismatch: {cid}")
        else:
            raise M13ConfigError(f"Unknown panel candidate: {cid}")
        seen_roles[role] = seen_roles.get(role, 0) + 1
    if seen_roles != {"reference": 1, "standalone_candidate": 5, "complementary_ensemble": 5}:
        raise M13ConfigError("Panel role counts mismatch")
    methods = _require(config, "methods", "config")
    ipcw = _require(methods, "ipcw_multi_horizon", "methods")
    if ipcw.get("objective") != "binary:logistic" or ipcw.get("primary_risk_conversion") != "negative_trapezoidal_rmst_through_1095":
        raise M13ConfigError("IPCW objective/risk conversion mismatch")
    if ipcw.get("projection") != "clip_0_1_then_cumulative_maximum_across_horizon_order":
        raise M13ConfigError("IPCW monotone projection mismatch")
    if ipcw.get("integration") != "trapezoidal_with_S0_1_over_fixed_horizon_grid":
        raise M13ConfigError("IPCW RMST integration mismatch")
    for key, expected in {
        "min_positive_events": 20, "min_negative_events": 20, "min_at_risk_at_horizon": 50,
        "min_censoring_survival": 0.05, "max_ipcw_weight": 10.0, "min_effective_sample_size": 30.0,
    }.items():
        if ipcw["support_policy"].get(key) != expected:
            raise M13ConfigError(f"IPCW support threshold mismatch: {key}")
    if ipcw["support_policy"].get("unsupported_policy") != "fail_closed_candidate_fold_invalid_no_grid_change":
        raise M13ConfigError("IPCW unsupported policy mismatch")
    if ipcw.get("tie_conventions") != "event_at_H_positive_censor_at_or_before_H_excluded_and_used_only_for_censoring_km;event_weight_G_left_tau;negative_weight_G_at_H":
        raise M13ConfigError("IPCW tie convention mismatch")
    expected_ipcw_params = {
        "objective": "binary:logistic", "eval_metric": "logloss", "max_depth": 2,
        "eta": 0.05, "min_child_weight": 5.0, "subsample": 0.8,
        "colsample_bytree": 0.8, "reg_lambda": 1.0, "reg_alpha": 0.0,
        "num_boost_round": 100, "seed": 0, "nthread": 2,
        "tree_method": "hist", "device": "cpu", "verbosity": 0,
    }
    if ipcw.get("model_params") != expected_ipcw_params:
        raise M13ConfigError("IPCW model_params mismatch")
    pwe = _require(methods, "piecewise_exponential_xgb", "methods")
    if pwe.get("objective") != "count:poisson" or pwe.get("exposure_units") != "days" or pwe.get("hazard_rate_units") != "events_per_day":
        raise M13ConfigError("PWE objective/exposure units mismatch")
    if pwe.get("poisson_formulation") != "label=event_indicator/exposure;weight=exposure;loss=sum(exposure*hazard-event*log(hazard))":
        raise M13ConfigError("PWE Poisson formulation mismatch")
    if pwe.get("survival_reconstruction") != "S(t)=exp(-cumulative_piecewise_constant_hazard_integral)" or pwe.get("rmst_integration") != "exact_piecewise_exponential_integral":
        raise M13ConfigError("PWE reconstruction/RMST mismatch")
    expected_pwe_params = {
        "objective": "count:poisson", "max_depth": 2, "eta": 0.05,
        "min_child_weight": 5.0, "subsample": 0.8, "colsample_bytree": 0.8,
        "reg_lambda": 1.0, "reg_alpha": 0.0, "max_delta_step": 0.7,
        "num_boost_round": 100, "seed": 0, "nthread": 2,
        "tree_method": "hist", "device": "cpu", "verbosity": 0,
    }
    if pwe.get("model_params") != expected_pwe_params:
        raise M13ConfigError("PWE model_params mismatch")
    if pwe["support_policy"].get("min_events_per_interval") != 10 or pwe["support_policy"].get("min_at_risk_at_interval_start") != 50 or pwe["support_policy"].get("zero_exposure_rejected") is not True:
        raise M13ConfigError("PWE support policy mismatch")
    if pwe["support_policy"].get("min_total_progression_events_by_terminal_horizon") != 20:
        raise M13ConfigError("PWE terminal support threshold mismatch")
    pseudo = _require(methods, "pseudo_rmst_xgb", "methods")
    if pseudo.get("objective") != "reg:squarederror" or float(pseudo.get("horizon_days", -1)) != 730.0:
        raise M13ConfigError("Pseudo-RMST objective/horizon mismatch")
    if pseudo.get("primary_risk") != "negative_predicted_pseudo_rmst" or pseudo.get("target_implementation") != "accepted_m8a_kaplan_meier_jackknife_pseudo_observation_no_clipping":
        raise M13ConfigError("Pseudo-RMST risk/target mismatch")
    expected_pseudo_params = {
        "objective": "reg:squarederror", "max_depth": 2, "eta": 0.05,
        "min_child_weight": 5.0, "subsample": 0.8, "colsample_bytree": 0.8,
        "reg_lambda": 1.0, "reg_alpha": 0.0, "num_boost_round": 100,
        "seed": 0, "nthread": 2, "tree_method": "hist", "device": "cpu",
        "verbosity": 0,
    }
    if pseudo.get("model_params") != expected_pseudo_params:
        raise M13ConfigError("Pseudo-RMST model_params mismatch")
    if pseudo["support_policy"] != {"min_at_risk_at_horizon": 50, "min_observed_events_at_or_before_horizon": 20, "horizon_must_be_strictly_positive": True}:
        raise M13ConfigError("Pseudo-RMST support policy mismatch")
    stress = _require(config, "stress_protocol", "config")
    if tuple(stress.get("existing_frozen_scenarios", [])) != FROZEN_ROBUSTNESS_SCENARIOS:
        raise M13ConfigError("Frozen scenario list mismatch")
    if tuple(stress.get("existing_schedule_scenarios", [])) != FROZEN_SCHEDULE_SCENARIOS:
        raise M13ConfigError("Schedule scenario list mismatch")
    if tuple(stress.get("feature_block_dropout_stresses", [])) != FEATURE_BLOCK_DROPOUT_STRESSES:
        raise M13ConfigError("Feature-block dropout stress list mismatch")
    if tuple(stress.get("all_scenarios", [])) != ALL_SCENARIOS:
        raise M13ConfigError("All scenario list mismatch")
    for flag in ("outcomes_unchanged", "clean_fitted_state_reused_for_stress", "validation_only_stress_evaluation", "no_fabricated_observations"):
        if stress.get(flag) is not True:
            raise M13ConfigError(f"Stress constraint must be true: {flag}")
    sb = _require(config, "stage_b_rules", "config")
    if int(sb.get("repeat_seed", -1)) != 2027 or int(sb.get("outer_folds", -1)) != 5:
        raise M13ConfigError("Stage B fold contract mismatch")
    cr = _require(sb, "clean_route", "stage_b_rules")
    if cr.get("clean_delta_min") != 0.001 or int(cr.get("minimum_nonnegative_folds", -1)) != 4 or cr.get("worst_robustness_delta_min") != -0.003 or cr.get("mean_robustness_delta_min") != -0.001 or cr.get("worst_schedule_delta_min") != -0.004 or cr.get("mean_schedule_delta_min") != -0.001:
        raise M13ConfigError("Stage B clean route thresholds mismatch")
    rr = _require(sb, "robustness_route", "stage_b_rules")
    if rr.get("worst_robustness_delta_min") != 0.005 or rr.get("clean_delta_min") != -0.002 or rr.get("mean_robustness_delta_min") != -0.002 or rr.get("mean_schedule_delta_min") != -0.003 or rr.get("worst_schedule_delta_min") != -0.005:
        raise M13ConfigError("Stage B robustness route thresholds mismatch")
    if sb.get("if_no_candidate_passes") != "close after Stage B; do not activate Stage C":
        raise M13ConfigError("Stage B closure rule mismatch")
    sc = _require(config, "stage_c_rules", "config")
    if sc.get("route_a_clean_delta_min") != 0.003 or sc.get("route_a_worst_robustness_delta_min") != -0.002 or sc.get("route_a_mean_robustness_delta_min") != -0.002:
        raise M13ConfigError("Stage C Route A thresholds mismatch")
    if sc.get("route_b_worst_robustness_delta_min") != 0.005 or sc.get("route_b_clean_delta_min") != -0.002 or sc.get("route_b_mean_schedule_delta_min") != -0.002 or sc.get("route_b_worst_schedule_delta_min") != -0.003:
        raise M13ConfigError("Stage C Route B thresholds mismatch")
    if sc.get("no_automatic_promotion") is not True or sc.get("qualified_panel_rows_only") is not True:
        raise M13ConfigError("Stage C promotion/eligibility rule mismatch")
    boot = _require(sc, "bootstrap", "stage_c_rules")
    if int(boot.get("n_resamples", -1)) != 2000 or int(boot.get("seed", -1)) != 3201:
        raise M13ConfigError("Bootstrap contract mismatch")
    dom = _require(config, "domain_specialization_assessment", "config")
    for flag in (
        "evaluate_future_registry_specific_architecture_hypothesis",
        "k03_remains_unchanged_for_interventional_trial_patients",
        "studietype_routing_metadata_only_never_predictor",
        "no_deployment_routing_implemented_in_m13",
        "no_public_leaderboard_subscore_inference",
        "no_trial_performance_claim_from_registry_validation",
    ):
        if dom.get(flag) is not True:
            raise M13ConfigError(f"Domain specialization constraint must be true: {flag}")
    if dom.get("studietype_policy") != "routing_metadata_only_never_predictor":
        raise M13ConfigError("STUDYTYPE routing-only policy mismatch")
    diag = _require(config, "survival_curve_diagnostics", "config")
    for flag in ("horizon_specific_discrimination", "censoring_weight_diagnostics", "survival_curve_crossing_frequency", "risk_separation_between_comparable_pairs", "recovered_lost_k03_disagreement_pairs", "within_fold_rank_correlation"):
        if diag.get(flag) is not True:
            raise M13ConfigError(f"Missing survival diagnostic contract: {flag}")
    if diag.get("horizon_discrimination_censoring_handling") != "validation_only_ipcw_weights_from_validation_censoring_km_descriptive_not_selection":
        raise M13ConfigError("Horizon discrimination censoring handling mismatch")
    rep = _require(config, "reporting_contract", "config")
    if rep.get("aggregate_only") is not True or rep.get("no_patient_identifiers") is not True:
        raise M13ConfigError("Reporting privacy contract mismatch")
    decision = _require(config, "decision_contract", "config")
    if decision.get("allowed_stop_conditions") != list(ALLOWED_STOP_CONDITIONS):
        raise M13ConfigError("Allowed stop conditions mismatch")
    if decision.get("no_automatic_promotion_notebook_refit_confirmation_advance") is not True:
        raise M13ConfigError("Decision scope mismatch")
    integ = _require(config, "integrity_requirements", "config")
    preserved = _require(integ, "preserved_tracked_files_sha256", "integrity")
    raw = _require(integ, "raw_csv_files_sha256", "integrity")
    if len(preserved) < 500 or len(raw) != 19:
        raise M13ConfigError("Protected artifact hash lists incomplete")
    for p, h in raw.items():
        if preserved.get(p) != h:
            raise M13ConfigError(f"Raw CSV hash missing/inconsistent: {p}")
    if integ.get("semantic_erratum_sha256") != "9e690c4c4a7fcdbad979c13990f01210b2dcabc8c790f67cf7f658d680c07397":
        raise M13ConfigError("M12A.1 erratum hash mismatch")
    if len(config.get("expected_deliverables", [])) != len(EXPECTED_DELIVERABLES):
        raise M13ConfigError("Expected deliverables count mismatch")
    if tuple(config.get("expected_deliverables", [])) != EXPECTED_DELIVERABLES:
        raise M13ConfigError("Expected deliverables mismatch")


def load_m13_config(path: Path | str) -> tuple[dict[str, Any], str]:
    p = Path(path)
    raw_text = p.read_text(encoding="utf-8")
    data = json.loads(raw_text)
    if raw_text != canonical_json(data):
        raise M13ConfigError("M13 config is not canonically serialized")
    validate_m13_config(data)
    return data, sha256_file(p)

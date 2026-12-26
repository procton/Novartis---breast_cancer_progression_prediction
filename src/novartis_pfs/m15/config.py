"""Locked configuration contract and constants for M15 concordance stacking.

M15 starts from accepted M14B checkpoint (negative PHILA transfer screening) and
evaluates nested cross-fitted censoring-aware stacking of the three accepted K03
components, plus prospective registry-specialization feasibility. CPU-only,
no external acquisition, no confirmation/hidden-test access, no deployment.
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any, Mapping

M15_CONFIG_SCHEMA = "m15-concordance-stacking-config-v1"
M15_CONFIG_VERSION = "1"
M15_MILESTONE = "M15"
M15_STARTING_CHECKPOINT = "6d5304b984184a14af01198cbf8328833782c006"
M15_IMPLEMENTATION_VERSION = "m15-stacking-v1"
M15_REPORT_SCHEMA = "m15-report-v1"
REPORT_DATE = "2026-12-27"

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

PANEL_ORDER = (
    "REF_K03",
    "M15_GLOBAL_STACK",
    "M15_GLOBAL_ROBUST_STACK",
    "M15_CONDITIONAL_STACK",
    "M15_CONDITIONAL_ROBUST_STACK",
)
LEARNED_CANDIDATES = PANEL_ORDER[1:]
CONDITIONAL_CANDIDATES = (
    "M15_CONDITIONAL_STACK",
    "M15_CONDITIONAL_ROBUST_STACK",
)
ROBUST_CANDIDATES = (
    "M15_GLOBAL_ROBUST_STACK",
    "M15_CONDITIONAL_ROBUST_STACK",
)

TEMPERATURE = 0.1
L2_SHRINKAGE = 0.1
PROFILE_SHRINKAGE = 0.1
WEIGHT_LOWER_BOUND = 1.0 / 6.0
WEIGHT_UPPER_BOUND = 0.5
WEIGHT_SUM_TARGET = 1.0
EQUAL_WEIGHTS = (1.0 / 3.0, 1.0 / 3.0, 1.0 / 3.0)
ROBUST_CLEAN_WEIGHT = 0.75
ROBUST_STRESS_WEIGHT_TOTAL = 0.25
ROBUST_STRESS_SCENARIOS = (
    "K01_S_ECOG_BASELINE_ONLY",
    "K01_S_ECOG_DROPOUT",
    "S05d_longitudinal_absent",
    "S05e_prior_history_absent",
)
OPTIMIZER_METHOD = "SLSQP"
OPTIMIZER_MAXITER = 600
OPTIMIZER_FTOL = 1e-12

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
    "M15_BLOCKED_REFERENCE_OR_CROSSFIT_INTEGRITY",
    "M15_PARTIAL_RESUMABLE",
    "M15_NEGATIVE_SCREENING_RESULT",
    "M15_NO_CANDIDATE_MEETS_RESEARCH_ROUTE",
    "M15_REGISTRY_SPECIALIST_IDENTIFIED_PENDING_ARCHITECT_REVIEW",
)
STOP_CONDITION_MAPPING = {
    "reference_or_crossfit_integrity_failure": "M15_BLOCKED_REFERENCE_OR_CROSSFIT_INTEGRITY",
    "budget_or_incomplete_resumable": "M15_PARTIAL_RESUMABLE",
    "stage_c1_no_learned_candidate_passes": "M15_NEGATIVE_SCREENING_RESULT",
    "stage_c2_activated_no_candidate_meets_route": "M15_NO_CANDIDATE_MEETS_RESEARCH_ROUTE",
    "stage_c2_candidate_meets_route": "M15_REGISTRY_SPECIALIST_IDENTIFIED_PENDING_ARCHITECT_REVIEW",
}

EXPECTED_DELIVERABLES = (
    "configs/m15_concordance_stacking.json",
    "reports/M14B_1_reporting_erratum.md",
    "reports/m15_ensemble_opportunity_audit.json",
    "reports/m15_crossfit_integrity.json",
    "reports/m15_objective_verification.json",
    "reports/m15_stage_c1_screening.json",
    "reports/m15_cv_results.json",
    "reports/m15_paired_comparisons.json",
    "reports/m15_robustness_results.json",
    "reports/m15_weight_stability.json",
    "reports/m15_registry_specialization_assessment.json",
    "reports/m15_runtime_resources.json",
    "reports/M15_cross_fitted_concordance_stacking.md",
)


class M15ConfigError(ValueError):
    """Raised when locked M15 configuration violates its contract."""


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
        raise M15ConfigError(f"Missing {key!r} in {where}")
    return mapping[key]


def _require_true(mapping: Mapping[str, Any], key: str, where: str) -> None:
    if mapping.get(key) is not True:
        raise M15ConfigError(f"{where} flag must be true: {key}")


def _require_false(mapping: Mapping[str, Any], key: str, where: str) -> None:
    if mapping.get(key) is not False:
        raise M15ConfigError(f"{where} flag must be false: {key}")


def validate_m15_config(config: Mapping[str, Any]) -> None:
    if not isinstance(config, Mapping):
        raise M15ConfigError("M15 config must be a JSON object")
    if config.get("schema_version") != M15_CONFIG_SCHEMA:
        raise M15ConfigError("Invalid M15 schema_version")
    if config.get("config_version") != M15_CONFIG_VERSION:
        raise M15ConfigError("Invalid M15 config_version")
    if config.get("milestone") != M15_MILESTONE:
        raise M15ConfigError("Invalid M15 milestone")
    if config.get("starting_checkpoint") != M15_STARTING_CHECKPOINT:
        raise M15ConfigError("Invalid M15 starting checkpoint")
    if not isinstance(config.get("title"), str) or not config["title"]:
        raise M15ConfigError("Missing M15 title")
    if not isinstance(config.get("objective"), str) or not config["objective"]:
        raise M15ConfigError("Missing M15 objective")

    scope = _require(config, "scope_and_constraints", "config")
    for flag in (
        "cpu_only", "no_gpu_or_cuda", "no_new_dependencies", "preserve_local_environments",
        "preserve_kaggle_native_runtime_first_policy", "accept_m14b_negative_screening",
        "close_phila_transfer_optimization", "defer_e11_e12",
        "no_additional_external_acquisition", "no_provider_or_organizer_contact",
        "no_public_disclosure", "no_confirmation_partition_access", "no_hidden_test_access",
        "no_full_data_refit", "no_public_leaderboard_optimization",
        "no_notebook_generation_or_execution", "no_kaggle_submission",
        "no_production_routing_implementation", "no_automatic_promotion",
        "no_leaderboard_or_outcome_feedback_weights",
        "no_patient_identifiers_or_row_order_or_technical_metadata_as_meta_features",
        "no_new_standalone_models", "do_not_reopen_previously_rejected_candidates",
        "private_external_raw_patient_files_ignored_local_only",
        "patient_level_artifacts_private_ignored", "aggregate_only_committed_evidence",
        "preserve_k03_and_k04_1a", "preserve_all_historical_evidence_raw_data_notebooks_partitions",
    ):
        _require_true(scope, flag, "scope_and_constraints")
    if scope.get("kaggle_install_dependencies") != []:
        raise M15ConfigError("M15 Kaggle Install dependencies must be empty")
    if scope.get("allowed_packages") != ["python_stdlib", "numpy", "pandas", "scipy", "xgboost"]:
        raise M15ConfigError("M15 allowed-package contract mismatch")

    runtime = _require(config, "runtime_policy", "config")
    for pid in ("ADR-057", "ADR-058", "ADR-060", "ADR-063", "ADR-064", "ADR-065"):
        if pid not in runtime.get("policy_ids", []):
            raise M15ConfigError(f"M15 runtime policy missing {pid}")
    _require_true(runtime, "new_dependencies_prohibited", "runtime_policy")
    _require_true(runtime, "kaggle_install_dependencies_empty", "runtime_policy")

    resources = _require(config, "resource_policy", "config")
    _require_true(resources, "cpu_only", "resource_policy")
    _require_true(resources, "no_gpu", "resource_policy")
    if int(resources.get("initial_campaign_wall_budget_seconds", -1)) != 3600:
        raise M15ConfigError("M15 wall budget must be 3600 seconds")
    if int(resources.get("max_total_compute_threads", 99)) != 4:
        raise M15ConfigError("M15 max total compute threads must be 4")
    if int(resources.get("max_workers", 99)) != 1:
        raise M15ConfigError("M15 max workers must be 1")
    if float(resources.get("process_tree_memory_target_gib", 99)) != 2.0:
        raise M15ConfigError("M15 memory target must be 2.0 GiB")
    if float(resources.get("hard_process_tree_ceiling_gib", 99)) != 10.0:
        raise M15ConfigError("M15 memory ceiling must be 10.0 GiB")
    for flag in (
        "measure_first_fold_runtime", "resumable_checksum_verified_checkpoints",
        "reuse_inner_fold_score_artifacts_across_candidates", "budget_stop_safe_resumable_progress",
    ):
        _require_true(resources, flag, "resource_policy")
    if resources.get("private_artifacts_root") != "artifacts/m15":
        raise M15ConfigError("M15 private artifacts root mismatch")

    validation = _require(config, "validation", "config")
    if validation.get("m3_config_path") != "configs/m3_validation.json":
        raise M15ConfigError("M15 M3 config path mismatch")
    if validation.get("m3_config_sha256") != "7b0e2f79eb3ceeebfeaad227ed06817479c293e5b1e790fb7838584951f40502":
        raise M15ConfigError("M15 M3 config SHA mismatch")
    if validation.get("m3_fold_manifest_path") != "reports/m3_fold_manifest.json":
        raise M15ConfigError("M15 M3 manifest path mismatch")
    if validation.get("m3_fold_manifest_sha256") != "a6828e4b6e7dd459703a67a914c08bbad2db87dccfc9e49697cecbaac672b210":
        raise M15ConfigError("M15 M3 manifest SHA mismatch")
    if validation.get("m3_robustness_protocol_path") != "reports/m3_robustness_protocol.json":
        raise M15ConfigError("M15 M3 protocol path mismatch")
    if validation.get("m3_robustness_protocol_sha256") != "ecfa32151c4813d6ca585758add7666205b833f9f6e9ae281c9b71b43410ed2d":
        raise M15ConfigError("M15 M3 protocol SHA mismatch")
    if int(validation.get("development_partition_size", -1)) != 974:
        raise M15ConfigError("M15 development partition size must be 974")
    if int(validation.get("confirmation_partition_size", -1)) != 172:
        raise M15ConfigError("M15 confirmation partition size must be 172")
    if validation.get("confirmation_partition_access") != "PROHIBITED_ALREADY_CONSUMED":
        raise M15ConfigError("M15 confirmation access contract mismatch")
    if validation.get("confirmation_partition_used_for_modeling") is not False:
        raise M15ConfigError("M15 confirmation must not be used for modeling")
    if validation.get("stage_c1") != {"repeat_seed": 2027, "outer_folds": 5}:
        raise M15ConfigError("M15 Stage C1 fold contract mismatch")
    if validation.get("stage_c2") != {"repeat_seeds": [2027, 2028, 2029], "outer_folds_per_repeat": 5}:
        raise M15ConfigError("M15 Stage C2 fold contract mismatch")
    if validation.get("inner_folds_per_outer_fold") != 3:
        raise M15ConfigError("M15 inner fold count must be 3")

    stacking = _require(config, "stacking", "config")
    if tuple(stacking.get("components", [])) != K03_COMPONENTS:
        raise M15ConfigError("M15 component order mismatch")
    if float(stacking.get("temperature", -1)) != TEMPERATURE:
        raise M15ConfigError("M15 temperature must be 0.1")
    if float(stacking.get("l2_shrinkage_to_equal_weights", -1)) != L2_SHRINKAGE:
        raise M15ConfigError("M15 L2 shrinkage must be 0.1")
    if float(stacking.get("profile_between_l2_shrinkage", -1)) != PROFILE_SHRINKAGE:
        raise M15ConfigError("M15 profile shrinkage must be 0.1")
    if list(stacking.get("weight_bounds", [])) != [WEIGHT_LOWER_BOUND, WEIGHT_UPPER_BOUND]:
        raise M15ConfigError("M15 weight bounds mismatch")
    if float(stacking.get("weight_sum", -1)) != WEIGHT_SUM_TARGET:
        raise M15ConfigError("M15 weight sum mismatch")
    if [float(v) for v in stacking.get("equal_reference_weights", [])] != [1.0 / 3.0] * 3:
        raise M15ConfigError("M15 equal reference weights mismatch")
    if float(stacking.get("robust_clean_weight", -1)) != ROBUST_CLEAN_WEIGHT:
        raise M15ConfigError("M15 robust clean weight must be 0.75")
    if float(stacking.get("robust_stressed_weight_total", -1)) != ROBUST_STRESS_WEIGHT_TOTAL:
        raise M15ConfigError("M15 robust stressed total weight must be 0.25")
    if tuple(stacking.get("robust_inner_validation_stresses", [])) != ROBUST_STRESS_SCENARIOS:
        raise M15ConfigError("M15 robust stress scenario list mismatch")
    if stacking.get("optimizer_method") != OPTIMIZER_METHOD:
        raise M15ConfigError("M15 optimizer method mismatch")
    for flag in (
        "cross_fitted_only_meta_training", "no_insample_base_predictions_as_meta_training",
        "no_outer_validation_outcomes_in_weights", "no_validation_rank_normalization",
        "no_ids_row_order_or_technical_metadata_as_meta_features",
        "inner_validation_only_perturbations_with_clean_fitted_inner_models",
        "no_refit_on_stressed_validation_inputs",
        "conditional_gating_only_by_observed_baseline_ecog",
        "ecog_unavailable_or_unsupported_uses_arithmetic_mean_profile_fallback",
        "conditional_uses_all_pairs_including_cross_ecog_group_pairs",
        "no_independent_subgroup_cindex_optimization",
        "ecog_availability_not_learned_risk_predictor",
        "no_temperature_regularization_or_bound_search",
        "no_additional_gating_variables_or_subgroup_search",
    ):
        _require_true(stacking, flag, "stacking")
    if stacking.get("profile_update_rule") != "sum_weights_equals_one_and_each_weight_between_1_6_and_1_2":
        raise M15ConfigError("M15 profile update rule mismatch")

    panel = _require(config, "candidate_panel", "config")
    if not isinstance(panel, list) or tuple(p.get("candidate_id") for p in panel) != PANEL_ORDER:
        raise M15ConfigError("M15 candidate panel order/IDs mismatch")
    for row in panel:
        cid = row["candidate_id"]
        if cid == "REF_K03":
            if row.get("role") != "reference" or row.get("conditional") is not False or row.get("robust") is not False:
                raise M15ConfigError("REF_K03 panel row mismatch")
        else:
            expected_cond = cid in CONDITIONAL_CANDIDATES
            expected_rob = cid in ROBUST_CANDIDATES
            if row.get("role") != "learned_stack" or row.get("conditional") is not expected_cond or row.get("robust") is not expected_rob:
                raise M15ConfigError(f"Panel row mismatch: {cid}")

    ev = _require(config, "evaluation", "config")
    c1 = _require(ev, "stage_c1_rules", "evaluation")
    cr = _require(c1, "clean_route", "stage_c1_rules")
    expected_cr = {
        "clean_delta_vs_k03_min": 0.001,
        "minimum_nonnegative_folds": 4,
        "worst_robustness_delta_vs_k03_min": -0.003,
        "mean_robustness_delta_vs_k03_min": -0.001,
        "worst_schedule_delta_vs_k03_min": -0.004,
        "mean_schedule_delta_vs_k03_min": -0.001,
    }
    if cr != expected_cr:
        raise M15ConfigError("M15 Stage C1 clean route thresholds mismatch")
    rr = _require(c1, "robustness_route", "stage_c1_rules")
    expected_rr = {
        "worst_frozen_robustness_delta_vs_k03_min": 0.005,
        "clean_delta_vs_k03_min": -0.002,
        "worst_schedule_delta_vs_k03_min": -0.004,
        "mean_schedule_delta_vs_k03_min": -0.001,
    }
    if rr != expected_rr:
        raise M15ConfigError("M15 Stage C1 robustness route thresholds mismatch")
    if c1.get("if_no_learned_candidate_passes") != "close after Stage C1; do not activate Stage C2":
        raise M15ConfigError("M15 Stage C1 closure rule mismatch")
    c2 = _require(ev, "stage_c2_rules", "evaluation")
    ra = _require(c2, "route_a", "stage_c2_rules")
    expected_ra = {
        "clean_delta_vs_k03_min": 0.003,
        "worst_robustness_delta_vs_k03_min": -0.003,
        "mean_robustness_delta_vs_k03_min": -0.001,
        "worst_schedule_delta_vs_k03_min": -0.004,
        "mean_schedule_delta_vs_k03_min": -0.001,
    }
    if ra != expected_ra:
        raise M15ConfigError("M15 Stage C2 Route A thresholds mismatch")
    rb = _require(c2, "route_b", "stage_c2_rules")
    expected_rb = {
        "worst_frozen_robustness_delta_vs_k03_min": 0.005,
        "clean_delta_vs_k03_min": -0.002,
        "worst_schedule_delta_vs_k03_min": -0.004,
        "mean_schedule_delta_vs_k03_min": -0.001,
    }
    if rb != expected_rb:
        raise M15ConfigError("M15 Stage C2 Route B thresholds mismatch")
    if c2.get("evaluated_rows") != ["stage_c1_qualified_learned_candidates", "REF_K03"]:
        raise M15ConfigError("M15 Stage C2 eligible rows mismatch")
    boot = _require(ev, "bootstrap", "config")
    if int(boot.get("n_resamples", -1)) != BOOTSTRAP_RESAMPLES or int(boot.get("seed", -1)) != BOOTSTRAP_SEED:
        raise M15ConfigError("M15 bootstrap contract mismatch")
    for flag in ("fixed_oof_predictions", "common_patient_weights", "frequencies_not_posterior_probabilities"):
        _require_true(boot, flag, "evaluation.bootstrap")
    if boot.get("comparators") != ["REF_K03"]:
        raise M15ConfigError("M15 bootstrap comparator mismatch")
    _require_true(ev, "disclose_accumulated_development_selection_uncertainty", "evaluation")

    scenarios = _require(config, "scenarios", "config")
    if tuple(scenarios.get("frozen_robustness", [])) != FROZEN_ROBUSTNESS_SCENARIOS:
        raise M15ConfigError("M15 frozen scenario list mismatch")
    if tuple(scenarios.get("schedule", [])) != FROZEN_SCHEDULE_SCENARIOS:
        raise M15ConfigError("M15 schedule scenario list mismatch")
    if tuple(scenarios.get("feature_block_dropout", [])) != FEATURE_BLOCK_DROPOUT_STRESSES:
        raise M15ConfigError("M15 feature-block scenario list mismatch")
    for flag in ("outcomes_unchanged", "clean_fitted_state_reused_for_stress", "validation_only_stress_evaluation", "no_fabricated_observations"):
        _require_true(scenarios, flag, "scenarios")

    stage_a = _require(config, "stage_a_audit", "config")
    for flag in (
        "descriptive_oracle_disagreement_only_never_inference_rule",
        "oracle_uses_outcomes_descriptive_only",
        "predeclared_m3_s06_clinical_subgroups",
        "confirm_material_difference_from_previous_ensembles_and_campaigns",
    ):
        _require_true(stage_a, flag, "stage_a_audit")

    stage_d = _require(config, "registry_specialization", "config")
    if stage_d.get("mode") != "PROSPECTIVE_ASSESSMENT_ONLY_NO_PRODUCTION_ROUTING":
        raise M15ConfigError("M15 Stage D mode mismatch")
    if stage_d.get("routing_metadata_column") != "STUDYTYPE":
        raise M15ConfigError("M15 routing metadata mismatch")
    if stage_d.get("registry_study_type") != "2" or stage_d.get("trial_study_type") != "1":
        raise M15ConfigError("M15 study-type routing codes mismatch")
    for flag in (
        "studytype_never_predictor_or_preprocessing_or_objective_input",
        "trial_branch_unchanged_k03_k04_path",
        "no_combined_score_estimation_from_local_outcomes",
        "registry_improvement_delta_contributes_delta_over_2_only_if_trial_unchanged",
    ):
        _require_true(stage_d, flag, "registry_specialization")

    decision = _require(config, "decision_contract", "config")
    if tuple(decision.get("allowed_stop_conditions", [])) != ALLOWED_STOP_CONDITIONS:
        raise M15ConfigError("M15 allowed stop conditions mismatch")
    if decision.get("stop_condition_mapping") != STOP_CONDITION_MAPPING:
        raise M15ConfigError("M15 stop condition mapping mismatch")
    for flag in ("no_automatic_promotion", "no_notebook_submission_confirmation_refit_or_next_milestone"):
        _require_true(decision, flag, "decision_contract")

    if tuple(config.get("expected_deliverables", [])) != EXPECTED_DELIVERABLES:
        raise M15ConfigError("M15 expected deliverables mismatch")

    integ = _require(config, "integrity_requirements", "config")
    if not isinstance(integ.get("preserved_tracked_files_sha256"), dict) or len(integ["preserved_tracked_files_sha256"]) < 500:
        raise M15ConfigError("M15 protected tracked-file baseline incomplete")
    if not isinstance(integ.get("raw_csv_files_sha256"), dict) or len(integ["raw_csv_files_sha256"]) != 19:
        raise M15ConfigError("M15 raw CSV baseline incomplete")
    if len(str(integ.get("m14b_runner_pre_fix_sha256", ""))) != 64:
        raise M15ConfigError("M15 M14B runner pre-fix hash missing")
    if not isinstance(integ.get("m14b_reports_sha256"), dict) or len(integ["m14b_reports_sha256"]) < 13:
        raise M15ConfigError("M15 M14B report hash baseline incomplete")


def load_m15_config(config_or_path: str | Path | Mapping[str, Any]) -> tuple[dict[str, Any], str]:
    if isinstance(config_or_path, Mapping):
        config = dict(config_or_path)
        config_sha = sha256_text(compact_canonical_json(config))
    else:
        path = Path(config_or_path)
        if not path.is_file():
            raise M15ConfigError(f"M15 configuration not found: {path}")
        raw = path.read_bytes()
        config_sha = sha256_bytes(raw)
        try:
            config = json.loads(raw.decode("utf-8"))
        except json.JSONDecodeError as exc:
            raise M15ConfigError("M15 configuration is not valid JSON") from exc
    validate_m15_config(config)
    return config, config_sha

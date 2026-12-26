"""Locked configuration contract and constants for M14B external survival transfer.

Starting from accepted M14A, M14B evaluates whether the independently qualified
PHILA cohort (E10) adds genuine transferable prognostic information to K03.
This module only loads/validates the locked configuration; no outcomes from the
confirmation partition or hidden test set are ever accessed.
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any, Mapping, Sequence

M14B_CONFIG_SCHEMA = "m14b-external-survival-transfer-config-v1"
M14B_CONFIG_VERSION = "1"
M14B_MILESTONE = "M14B"
M14B_REPORT_SCHEMA = "m14b-report-v1"
M14B_STARTING_CHECKPOINT = "50fa687934c8d3f3f1b021e69ff56a07c123691b"
M14B_IMPLEMENTATION_VERSION = "m14b-transfer-v1"
REPORT_DATE = "2026-12-26"

ALLOWED_STOP_CONDITIONS = (
    "M14B_BLOCKED_SEMANTIC_OR_ENDPOINT_COMPATIBILITY",
    "M14B_PARTIAL_RESUMABLE",
    "M14B_NEGATIVE_SCREENING_RESULT",
    "M14B_NO_CANDIDATE_MEETS_RESEARCH_ROUTE",
    "M14B_TRANSFER_CANDIDATE_IDENTIFIED_PENDING_ARCHITECT_REVIEW",
)

# Strict primary common representation, in locked column order.
COMMON_FEATURES = (
    "age_group_common",
    "ecog_impaired_common",
    "grade_ordinal_common",
    "grade_unknown_common",
    "bmi_common",
)
COMMON_FEATURE_ORDER = COMMON_FEATURES
BMI_CLIP_BOUNDS = (15.06, 43.26)

# Frozen accepted M3 robustness and schedule scenarios (identical to M13).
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
TRANSFER_DIAGNOSTIC_SCENARIOS = ("TRANSFER_DIAG_UNSUPPORTED_AS_MISSING",)
ALL_SCENARIOS = ALL_ROBUSTNESS_SCENARIOS + FROZEN_SCHEDULE_SCENARIOS

# Locked 13-row panel, exact prompt order.
PANEL_ORDER = (
    "REF_K03",
    "R_CTRL_COX",
    "R_CTRL_XGB",
    "E_COX_ONLY",
    "E_XGB_ONLY",
    "R_PRIOR_COX",
    "ENS_R_CTRL_COX20",
    "ENS_R_CTRL_XGB20",
    "ENS_E_COX20",
    "ENS_E_XGB20",
    "ENS_R_PRIOR_COX20",
    "K03_AUX_REGISTRY",
    "K03_AUX_E10",
)
TRANSFER_TO_CONTROL = {
    "E_COX_ONLY": "R_CTRL_COX",
    "E_XGB_ONLY": "R_CTRL_XGB",
    "ENS_E_COX20": "ENS_R_CTRL_COX20",
    "ENS_E_XGB20": "ENS_R_CTRL_XGB20",
    "R_PRIOR_COX": "R_CTRL_COX",
    "ENS_R_PRIOR_COX20": "ENS_R_CTRL_COX20",
    "K03_AUX_E10": "K03_AUX_REGISTRY",
}
TRANSFER_CANDIDATES = tuple(TRANSFER_TO_CONTROL.keys())
CONTROL_OR_REFERENCE = tuple(
    c for c in PANEL_ORDER if c not in set(TRANSFER_CANDIDATES)
)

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

E_COX_PENALIZER = 0.1
PRIOR_CENTER_FACTOR = 0.5
EXTERNAL_COMBINE_WEIGHT = 0.2
PRIOR_WEIGHT_E10 = 0.5
BOOTSTRAP_RESAMPLES = 2000
BOOTSTRAP_SEED = 3201
SOURCE_CV_SPLITS = 5
SOURCE_CV_SEED = 4201
SITE_HOLDOUT_FRACTION = 0.20
SITE_HASH_SEED = 4301

# Exact accepted K03 component B XGBoost Cox configuration, reused for E_XGB and R_CTRL_XGB.
XGBOOST_COX_PARAMS = {
    "max_depth": 2,
    "eta": 0.05,
    "num_boost_round": 100,
    "min_child_weight": 10.0,
    "subsample": 0.8,
    "colsample_bytree": 0.8,
    "reg_lambda": 10.0,
    "reg_alpha": 0.0,
    "tree_method": "hist",
    "device": "cpu",
    "seed": 0,
    "nthread": 2,
    "verbosity": 0,
}

EXPECTED_DELIVERABLES = (
    "configs/m14b_external_survival_transfer.json",
    "reports/M14A_1_semantic_temporal_erratum.md",
    "reports/m14b_shared_feature_manifest.json",
    "reports/m14b_external_endpoint_verification.json",
    "reports/m14b_external_model_validation.json",
    "reports/m14b_common_support_diagnostics.json",
    "reports/m14b_stage_c1_screening.json",
    "reports/m14b_cv_results.json",
    "reports/m14b_paired_comparisons.json",
    "reports/m14b_robustness_results.json",
    "reports/m14b_complementarity.json",
    "reports/m14b_candidate_comparison.csv",
    "reports/m14b_runtime_resources.json",
    "reports/M14B_external_supervised_survival_transfer.md",
)

STOP_CONDITION_MAPPING = {
    "semantic_or_endpoint_or_stage_a_failure": "M14B_BLOCKED_SEMANTIC_OR_ENDPOINT_COMPATIBILITY",
    "budget_or_incomplete_resumable": "M14B_PARTIAL_RESUMABLE",
    "stage_c1_no_transfer_candidate_passes": "M14B_NEGATIVE_SCREENING_RESULT",
    "stage_c2_activated_no_candidate_meets_route": "M14B_NO_CANDIDATE_MEETS_RESEARCH_ROUTE",
    "stage_c2_candidate_meets_route": "M14B_TRANSFER_CANDIDATE_IDENTIFIED_PENDING_ARCHITECT_REVIEW",
}


class M14BConfigError(ValueError):
    """Raised when locked M14B configuration violates its contract."""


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
        raise M14BConfigError(f"Missing {key!r} in {where}")
    return mapping[key]


def _require_true(mapping: Mapping[str, Any], key: str, where: str) -> None:
    if mapping.get(key) is not True:
        raise M14BConfigError(f"{where} flag must be true: {key}")


def _require_false(mapping: Mapping[str, Any], key: str, where: str) -> None:
    if mapping.get(key) is not False:
        raise M14BConfigError(f"{where} flag must be false: {key}")


def validate_m14b_config(config: Mapping[str, Any]) -> None:
    if not isinstance(config, Mapping):
        raise M14BConfigError("M14B config must be a JSON object")
    if config.get("schema_version") != M14B_CONFIG_SCHEMA:
        raise M14BConfigError("Invalid M14B schema_version")
    if config.get("config_version") != M14B_CONFIG_VERSION:
        raise M14BConfigError("Invalid M14B config_version")
    if config.get("milestone") != M14B_MILESTONE:
        raise M14BConfigError("Invalid M14B milestone")
    if config.get("starting_checkpoint") != M14B_STARTING_CHECKPOINT:
        raise M14BConfigError("Invalid M14B starting checkpoint")
    if not isinstance(config.get("title"), str) or not config["title"]:
        raise M14BConfigError("Missing M14B title")
    if not isinstance(config.get("objective"), str) or not config["objective"]:
        raise M14BConfigError("Missing M14B objective")

    scope = _require(config, "scope_and_constraints", "config")
    for flag in (
        "cpu_only", "no_gpu_or_cuda", "no_new_dependencies", "preserve_local_environments",
        "preserve_kaggle_native_runtime_first_policy", "use_e10_only", "defer_e11_e12",
        "no_additional_external_acquisition", "no_provider_or_organizer_contact",
        "no_public_disclosure", "no_confirmation_partition_access",
        "no_hidden_test_access", "no_full_data_refit", "no_public_leaderboard_optimization",
        "no_notebook_generation_or_execution", "no_kaggle_submission",
        "no_automatic_promotion", "no_patient_identification_or_cross_source_linkage",
        "no_masked_code_identity_inference", "no_treatment_effect_causal_claim",
        "private_external_raw_patient_files_ignored_local_only",
        "patient_level_artifacts_private_ignored", "aggregate_only_committed_evidence",
        "preserve_k03_and_k04_1a", "preserve_all_historical_artifacts_configs_notebooks_raw_csvs",
        "preserve_frozen_m3_partitions_and_confirmation_artifacts",
    ):
        _require_true(scope, flag, "scope_and_constraints")
    if scope.get("kaggle_install_dependencies") != []:
        raise M14BConfigError("M14B Kaggle Install dependencies must be empty")
    if scope.get("allowed_packages") != ["python_stdlib", "numpy", "pandas", "scipy", "xgboost"]:
        raise M14BConfigError("M14B allowed-package contract mismatch")

    runtime = _require(config, "runtime_policy", "config")
    for pid in ("ADR-057", "ADR-058", "ADR-060", "ADR-063", "ADR-064"):
        if pid not in runtime.get("policy_ids", []):
            raise M14BConfigError(f"M14B runtime policy missing {pid}")
    _require_true(runtime, "new_dependencies_prohibited", "runtime_policy")
    _require_true(runtime, "kaggle_install_dependencies_empty", "runtime_policy")
    if not runtime.get("accepted_native_cpu_profiles"):
        raise M14BConfigError("M14B must reference accepted native CPU runtime profiles")

    resources = _require(config, "resource_policy", "config")
    _require_true(resources, "cpu_only", "resource_policy")
    _require_true(resources, "no_gpu", "resource_policy")
    if int(resources.get("initial_campaign_wall_budget_seconds", -1)) != 3600:
        raise M14BConfigError("M14B campaign wall budget must be 3600 seconds")
    if int(resources.get("max_total_compute_threads", 99)) != 4:
        raise M14BConfigError("M14B max total compute threads must be 4")
    if int(resources.get("max_workers", 99)) != 1:
        raise M14BConfigError("M14B max workers must be 1")
    if float(resources.get("process_tree_memory_target_gib", 99)) != 2.0:
        raise M14BConfigError("M14B memory target must be 2.0 GiB")
    if float(resources.get("hard_process_tree_ceiling_gib", 99)) != 10.0:
        raise M14BConfigError("M14B hard memory ceiling must be 10.0 GiB")
    for flag in (
        "measure_first_complete_outer_fold_before_scaling",
        "incremental_fold_checkpoints", "checksum_verified_checkpoints",
        "budget_stop_safe_resumable_progress",
    ):
        _require_true(resources, flag, "resource_policy")
    if resources.get("private_artifacts_root") != "artifacts/m14b":
        raise M14BConfigError("M14B private artifacts root mismatch")

    validation = _require(config, "validation", "config")
    if validation.get("m3_config_path") != "configs/m3_validation.json":
        raise M14BConfigError("M14B M3 config path mismatch")
    if validation.get("m3_config_sha256") != "7b0e2f79eb3ceeebfeaad227ed06817479c293e5b1e790fb7838584951f40502":
        raise M14BConfigError("M14B M3 config SHA mismatch")
    if validation.get("m3_fold_manifest_path") != "reports/m3_fold_manifest.json":
        raise M14BConfigError("M14B M3 manifest path mismatch")
    if validation.get("m3_fold_manifest_sha256") != "a6828e4b6e7dd459703a67a914c08bbad2db87dccfc9e49697cecbaac672b210":
        raise M14BConfigError("M14B M3 manifest SHA mismatch")
    if int(validation.get("development_partition_size", -1)) != 974:
        raise M14BConfigError("M14B development partition size must be 974")
    if int(validation.get("confirmation_partition_size", -1)) != 172:
        raise M14BConfigError("M14B confirmation partition size must be 172")
    if validation.get("confirmation_partition_access") != "PROHIBITED_ALREADY_CONSUMED":
        raise M14BConfigError("M14B confirmation access rule mismatch")
    if validation.get("confirmation_partition_used_for_modeling") is not False:
        raise M14BConfigError("M14B confirmation partition must not be used for modeling")
    if validation.get("stage_c1") != {"repeat_seed": 2027, "outer_folds": 5}:
        raise M14BConfigError("M14B Stage C1 fold contract mismatch")
    if validation.get("stage_c2") != {"repeat_seeds": [2027, 2028, 2029], "outer_folds_per_repeat": 5}:
        raise M14BConfigError("M14B Stage C2 fold contract mismatch")

    common = _require(config, "shared_representation", "config")
    if common.get("name") != "M14B_STRICT_COMMON_V1":
        raise M14BConfigError("M14B shared representation name mismatch")
    if tuple(common.get("features", [])) != COMMON_FEATURES:
        raise M14BConfigError("M14B shared representation feature order mismatch")
    if list(common.get("bmi_clipping_bounds", [])) != list(BMI_CLIP_BOUNDS):
        raise M14BConfigError("M14B BMI clipping bounds mismatch")
    if common.get("extended_representation_admitted") is not False:
        raise M14BConfigError("M14B extended representation must not be admitted")
    _require_true(common, "fold_local_training_only_preprocessing", "shared_representation")
    _require_true(common, "no_missingness_indicator_as_predictor", "shared_representation")
    _require_true(common, "no_acquisition_proxies", "shared_representation")
    _require_true(common, "no_treatment_specific_variables", "shared_representation")

    source = _require(config, "e10_source", "config")
    if source.get("dataset_id") != "E10_PHILA_PYROTINIB_HER2_MBC":
        raise M14BConfigError("M14B E10 dataset id mismatch")
    if source.get("doi") != "10.17632/62224ppy2z.1":
        raise M14BConfigError("M14B E10 DOI mismatch")
    if source.get("license") != "CC BY 4.0":
        raise M14BConfigError("M14B E10 license mismatch")
    if source.get("private_root") != "experiments/local/m14a/e10":
        raise M14BConfigError("M14B E10 private root mismatch")
    if source.get("primary_cutoff") != "20250530" or source.get("sensitivity_cutoff") != "20240330":
        raise M14BConfigError("M14B E10 cutoff contract mismatch")
    if source.get("origin") != "treatment_start" or int(source.get("landmark_day", -1)) != 99:
        raise M14BConfigError("M14B E10 landmark/origin contract mismatch")
    _require_true(source, "death_never_recoded_as_progression", "e10_source")
    _require_true(source, "documented_progression_only_primary_event", "e10_source")
    _require_true(source, "composite_pfs_and_os_kept_separate", "e10_source")

    ext = _require(config, "external_models", "config")
    ecox = _require(ext, "E_COX", "external_models")
    if ecox.get("penalizer") != E_COX_PENALIZER or ecox.get("l1_ratio") != 0.0:
        raise M14BConfigError("M14B E_COX regularization contract mismatch")
    if ecox.get("ties") != "efron" or ecox.get("strata") != "randomized_treatment_arm":
        raise M14BConfigError("M14B E_COX likelihood contract mismatch")
    exgb = _require(ext, "E_XGB", "external_models")
    if exgb.get("model_params") != XGBOOST_COX_PARAMS:
        raise M14BConfigError("M14B E_XGB model params mismatch")
    if exgb.get("num_boost_round") != 100 or exgb.get("arm_specific") is not True:
        raise M14BConfigError("M14B E_XGB arm contract mismatch")
    if exgb.get("arm_normalization") != "training_reference_ecdf_midrank" or exgb.get("arm_weights") != [0.5, 0.5]:
        raise M14BConfigError("M14B E_XGB normalization contract mismatch")
    _require_true(exgb, "prognostic_not_causal", "external_models.E_XGB")

    panel = _require(config, "candidate_panel", "config")
    if not isinstance(panel, list) or tuple(p.get("candidate_id") for p in panel) != PANEL_ORDER:
        raise M14BConfigError("M14B panel order/IDs mismatch")
    if len(panel) != 13:
        raise M14BConfigError("M14B panel must contain exactly 13 rows")
    for row in panel:
        cid = row["candidate_id"]
        if cid in TRANSFER_TO_CONTROL:
            if row.get("role") != "transfer_candidate":
                raise M14BConfigError(f"Transfer candidate role mismatch: {cid}")
            if row.get("matched_control") != TRANSFER_TO_CONTROL[cid]:
                raise M14BConfigError(f"Matched control mismatch: {cid}")
        else:
            if row.get("role") not in {"reference", "registry_only_control"}:
                raise M14BConfigError(f"Non-transfer panel role mismatch: {cid}")
            if row.get("matched_control") is not None:
                raise M14BConfigError(f"Non-transfer panel row must not have matched control: {cid}")
    if panel[0]["candidate_id"] != "REF_K03" or panel[0]["role"] != "reference":
        raise M14BConfigError("REF_K03 must be first reference row")

    mech = _require(config, "transfer_mechanisms", "config")
    if mech.get("external_ensemble_weight") != EXTERNAL_COMBINE_WEIGHT or mech.get("k03_ensemble_weight") != 0.8:
        raise M14BConfigError("M14B external ensemble weight mismatch")
    if mech.get("prior_center_factor") != PRIOR_CENTER_FACTOR:
        raise M14BConfigError("M14B prior center factor mismatch")
    if mech.get("k03_component_weights") != {
        "component_a_aft_ecog": 1.0 / 3.0,
        "component_b_xgbcox_ecog": 1.0 / 3.0,
        "component_c_rank_transfer": 1.0 / 3.0,
    }:
        raise M14BConfigError("M14B K03 auxiliary component weights mismatch")
    if mech.get("external_primary_score") != "0.5*E_COX_training_reference_ecdf_normalized + 0.5*E_XGB_arm_training_reference_ecdf_normalized_equal_arm_average":
        raise M14BConfigError("M14B external primary score definition mismatch")
    if mech.get("registry_auxiliary_score") != "0.5*inner_oof_R_CTRL_COX_normalized + 0.5*inner_oof_R_CTRL_XGB_normalized; outer_validation_from_complete_outer_training_fitted_models":
        raise M14BConfigError("M14B registry auxiliary score definition mismatch")
    for flag in (
        "outer_validation_from_complete_outer_training_fitted_model",
        "inner_oof_scores_use_strictly_inner_folds",
        "normalization_references_fit_on_training_only",
        "self_target_exposure_prohibited",
        "no_weight_horizon_seed_or_feature_search",
    ):
        _require_true(mech, flag, "transfer_mechanisms")

    eval_cfg = _require(config, "evaluation", "config")
    c1 = _require(eval_cfg, "stage_c1_rules", "evaluation")
    cr = _require(c1, "clean_route", "stage_c1_rules")
    expected_cr = {
        "clean_delta_vs_k03_min": 0.001,
        "clean_delta_vs_matched_control_min": 0.001,
        "minimum_nonnegative_folds_vs_each_comparator": 4,
        "worst_robustness_delta_vs_k03_min": -0.003,
        "mean_robustness_delta_vs_k03_min": -0.001,
        "worst_schedule_delta_vs_k03_min": -0.004,
        "mean_schedule_delta_vs_k03_min": -0.001,
    }
    if cr != expected_cr:
        raise M14BConfigError("M14B Stage C1 clean route thresholds mismatch")
    rr = _require(c1, "robustness_route", "stage_c1_rules")
    expected_rr = {
        "worst_robustness_delta_vs_k03_min": 0.005,
        "worst_robustness_delta_vs_matched_control_min_exclusive": 0.0,
        "clean_delta_vs_k03_min": -0.002,
        "clean_delta_vs_matched_control_min": -0.002,
        "worst_schedule_delta_vs_k03_min": -0.004,
        "mean_schedule_delta_vs_k03_min": -0.001,
    }
    if rr != expected_rr:
        raise M14BConfigError("M14B Stage C1 robustness route thresholds mismatch")
    if c1.get("if_no_transfer_candidate_passes") != "close after Stage C1; do not activate Stage C2":
        raise M14BConfigError("M14B Stage C1 closure rule mismatch")
    c2 = _require(eval_cfg, "stage_c2_rules", "evaluation")
    ra = _require(c2, "route_a", "stage_c2_rules")
    expected_ra = {
        "clean_delta_vs_k03_min": 0.003,
        "clean_delta_vs_matched_control_min": 0.001,
        "worst_robustness_delta_vs_k03_min": -0.003,
        "mean_robustness_delta_vs_k03_min": -0.001,
        "worst_schedule_delta_vs_k03_min": -0.004,
        "mean_schedule_delta_vs_k03_min": -0.001,
    }
    if ra != expected_ra:
        raise M14BConfigError("M14B Stage C2 Route A thresholds mismatch")
    rb = _require(c2, "route_b", "stage_c2_rules")
    expected_rb = {
        "worst_frozen_robustness_delta_vs_k03_min": 0.005,
        "worst_frozen_robustness_delta_vs_matched_control_min": 0.002,
        "clean_delta_vs_k03_min": -0.002,
        "clean_delta_vs_matched_control_min": -0.002,
        "worst_schedule_delta_vs_k03_min": -0.004,
        "mean_schedule_delta_vs_k03_min": -0.001,
    }
    if rb != expected_rb:
        raise M14BConfigError("M14B Stage C2 Route B thresholds mismatch")
    if c2.get("evaluated_rows") != ["passing_transfer_candidates", "their_matched_controls", "REF_K03"]:
        raise M14BConfigError("M14B Stage C2 eligible rows mismatch")
    boot = _require(eval_cfg, "bootstrap", "config")
    if int(boot.get("n_resamples", -1)) != BOOTSTRAP_RESAMPLES or int(boot.get("seed", -1)) != BOOTSTRAP_SEED:
        raise M14BConfigError("M14B bootstrap contract mismatch")
    for flag in ("fixed_oof_predictions", "common_patient_resampling_weights", "frequencies_not_posterior_probabilities"):
        _require_true(boot, flag, "evaluation.bootstrap")
    if boot.get("comparators") != ["K03", "matched_control"]:
        raise M14BConfigError("M14B bootstrap comparators mismatch")

    scenarios = _require(config, "scenarios", "config")
    if tuple(scenarios.get("frozen_robustness", [])) != FROZEN_ROBUSTNESS_SCENARIOS:
        raise M14BConfigError("M14B frozen robustness scenario list mismatch")
    if tuple(scenarios.get("schedule", [])) != FROZEN_SCHEDULE_SCENARIOS:
        raise M14BConfigError("M14B schedule scenario list mismatch")
    if tuple(scenarios.get("feature_block_dropout", [])) != FEATURE_BLOCK_DROPOUT_STRESSES:
        raise M14BConfigError("M14B feature-block dropout stress list mismatch")
    if tuple(scenarios.get("transfer_diagnostics", [])) != TRANSFER_DIAGNOSTIC_SCENARIOS:
        raise M14BConfigError("M14B transfer diagnostic scenario list mismatch")
    for flag in ("outcomes_unchanged", "clean_fitted_state_reused_for_stress", "validation_only_stress_evaluation", "no_fabricated_observations", "no_outcome_driven_selection"):
        _require_true(scenarios, flag, "scenarios")

    decision = _require(config, "decision_contract", "config")
    if tuple(decision.get("allowed_stop_conditions", [])) != ALLOWED_STOP_CONDITIONS:
        raise M14BConfigError("M14B allowed stop conditions mismatch")
    if decision.get("stop_condition_mapping") != STOP_CONDITION_MAPPING:
        raise M14BConfigError("M14B stop condition mapping mismatch")
    for flag in ("no_automatic_promotion", "no_notebook_submission_confirmation_refit_or_next_milestone"):
        _require_true(decision, flag, "decision_contract")

    if tuple(config.get("expected_deliverables", [])) != EXPECTED_DELIVERABLES:
        raise M14BConfigError("M14B expected deliverables mismatch")

    integ = _require(config, "integrity_requirements", "config")
    if not isinstance(integ.get("preserved_tracked_files_sha256"), dict) or len(integ["preserved_tracked_files_sha256"]) < 500:
        raise M14BConfigError("M14B protected tracked-file hash baseline incomplete")
    if not isinstance(integ.get("raw_csv_files_sha256"), dict) or len(integ["raw_csv_files_sha256"]) != 19:
        raise M14BConfigError("M14B raw CSV hash baseline incomplete")
    if len(str(integ.get("m14a_config_sha256", ""))) != 64:
        raise M14BConfigError("M14B M14A config pin missing")
    if len(str(integ.get("m14a_asset_manifest_sha256", ""))) != 64:
        raise M14BConfigError("M14B M14A asset manifest pin missing")


def load_m14b_config(config_or_path: str | Path | Mapping[str, Any]) -> tuple[dict[str, Any], str]:
    if isinstance(config_or_path, Mapping):
        config = dict(config_or_path)
        config_sha = sha256_text(compact_canonical_json(config))
    else:
        path = Path(config_or_path)
        if not path.is_file():
            raise M14BConfigError(f"M14B configuration not found: {path}")
        raw = path.read_bytes()
        config_sha = sha256_bytes(raw)
        try:
            config = json.loads(raw.decode("utf-8"))
        except json.JSONDecodeError as exc:
            raise M14BConfigError("M14B configuration is not valid JSON") from exc
    validate_m14b_config(config)
    return config, config_sha

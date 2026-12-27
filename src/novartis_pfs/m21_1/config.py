"""Locked M21.1 configuration contract and shared constants."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any, Mapping

M21_1_CONFIG_SCHEMA = "m21-1-regularization-decomposition-config-v1"
M21_1_CONFIG_VERSION = "1"
M21_1_MILESTONE = "M21.1"
M21_1_STARTING_CHECKPOINT = "114652cddaf28df54a8d5b2046d36a03562301e8"
M21_1_PREVIOUS_STATUS = "M21_NEGATIVE_SCREENING_RESULT"
M21_1_IMPLEMENTATION_VERSION = "m21-1-regularization-decomposition-v1"
M21_1_CHECKPOINT_SCHEMA = "m21-1-fold-checkpoint-v1"
M21_1_REPORT_SCHEMA = "m21-1-report-v1"
REPORT_DATE = "2026-12-27"

M21_1_CONFIG_PATH = "configs/m21_1_regularization_decomposition.json"
M21_CONFIG_PATH = "configs/m21_anonymous_phenotype_learning.json"
M21_EXPECTED_CONFIG_SHA256 = "3de769e135401355dfd6a63c2677ee9b9c6f7f0ceffb988dc9757b60aeb0c96a"
M21_EXPECTED_FINGERPRINT = "99d691517abb7aed30a0b9e2fc0f1b32dad546b32e7679fe71d8174d5dad6da0"
M21_CHECKPOINT_ROOT = "artifacts/m21/m21-99d691517abb7aed"
PRIVATE_ARTIFACTS_ROOT = "artifacts/m21_1"

RANKER_IDS = (
    "R00_ORIGINAL",
    "R01_CATEGORICAL_FULL",
    "R02_EXACT_DEDUPLICATED",
    "R03_DUPLICATION_ONLY",
    "R04_RANK_COMPRESSED_EQUIVALENT",
    "R05_GENERALIZED_RIDGE_EQUIVALENT",
    "R06_RESIDUAL_CATEGORICAL",
    "R07_PROJECTED_GEOMETRY_ONLY",
    "R08_CLINICAL_BLOCK_RIDGE",
)
ENSEMBLE_IDS = (
    "E00", "E01", "E02", "E03", "E04", "E05", "E06", "E07", "E08",
)
RANKER_TO_ENSEMBLE = dict(zip(RANKER_IDS, ENSEMBLE_IDS))
ENSEMBLE_TO_RANKER = {v: k for k, v in RANKER_TO_ENSEMBLE.items()}
ALL_MODEL_IDS = RANKER_IDS + ENSEMBLE_IDS

REFERENCE_RANKER_ID = "R00_ORIGINAL"
REFERENCE_ENSEMBLE_ID = "E00"
HISTORICAL_RANKER_ID = "R01_CATEGORICAL_FULL"
HISTORICAL_ENSEMBLE_ID = "E01"
EQUIVALENCE_CONTROL_RANKERS = ("R04_RANK_COMPRESSED_EQUIVALENT", "R05_GENERALIZED_RIDGE_EQUIVALENT")
EQUIVALENCE_CONTROL_ENSEMBLES = ("E04", "E05")
RESEARCH_MECHANISM_RANKERS = (
    "R02_EXACT_DEDUPLICATED",
    "R03_DUPLICATION_ONLY",
    "R06_RESIDUAL_CATEGORICAL",
    "R07_PROJECTED_GEOMETRY_ONLY",
    "R08_CLINICAL_BLOCK_RIDGE",
)
RESEARCH_ENSEMBLES = ("E02", "E03", "E06", "E07", "E08")

FROZEN_ROBUSTNESS_SCENARIOS = (
    "S01", "S02_75pct", "S02_50pct", "S04", "S05a_ecg_absent",
    "S05b_qol_absent", "S05c_ecg_and_qol_absent", "S05d_longitudinal_absent",
    "S05e_prior_history_absent", "S03_input_ablation", "K01_S_ECOG_DROPOUT",
    "K01_S_ECOG_BASELINE_ONLY", "K01_S_ECOG_FOLLOWUP_ONLY",
)
M12C_FEATURE_BLOCK_SCENARIOS = (
    "M12C_S_TOX_DETAIL_UNAVAILABLE", "M12C_S_TOXICITY_ABSENT",
    "M12C_S_MH_DETAIL_ABSENT", "M12C_S_CM_DETAIL_ABSENT",
    "M12C_S_PRIOR_SEQUENCE_DEGRADED", "M12C_S_PRIOR_MODALITIES_UNAVAILABLE",
)
FROZEN_SCHEDULE_SCENARIOS = (
    "SCHED_28D_CADENCE", "SCHED_56D_CADENCE", "SCHED_EARLY_FOLLOWUP_RETAINED",
    "SCHED_LATE_FOLLOWUP_RETAINED", "SCHED_ONE_FOLLOWUP_PER_TABLE_MODALITY",
    "SCHED_MISSING_LATE_FOLLOWUP", "SCHED_COMPLETE_QOL_DROPOUT",
)
M21_REPRESENTATION_STRESSES = (
    "M21_S_RECEPTOR_UNKNOWN", "M21_S_METASTATIC_UNKNOWN",
    "M21_S_THERAPY_UNKNOWN", "M21_S_STAGE_HISTORY_UNKNOWN",
)
EXTENDED_ROBUSTNESS_SCENARIOS = FROZEN_ROBUSTNESS_SCENARIOS + M12C_FEATURE_BLOCK_SCENARIOS
EXISTING_SCENARIOS = EXTENDED_ROBUSTNESS_SCENARIOS + FROZEN_SCHEDULE_SCENARIOS
ALL_SCENARIOS = EXISTING_SCENARIOS + M21_REPRESENTATION_STRESSES
SCENARIO_ORDER_ALL = ("clean",) + ALL_SCENARIOS

M21_INVARIANT_SCENARIOS_EXPECTED = (
    "S01", "S04", "M12C_S_TOX_DETAIL_UNAVAILABLE", "M12C_S_TOXICITY_ABSENT",
    "M12C_S_MH_DETAIL_ABSENT", "M12C_S_CM_DETAIL_ABSENT",
)

EXPECTED_REFERENCE = {
    "m21_c00_raw_primary": 0.6298508369705311,
    "m21_c00_normalized_primary": 0.6299027104698656,
    "m21_c01_raw_primary": 0.6360532698839201,
    "m21_c01_normalized_primary": 0.6361084832731003,
    "m21_c01_raw_delta_vs_c00": 0.0062024329133889555,
    "m21_c01_nonnegative_folds": 10,
    "m21_c01_positive_repeats": 3,
    "m21_c01_worst_frozen_score_delta": 0.007566763389390441,
    "m21_c01_mean_frozen_delta": 0.006344131516301976,
    "m21_c01_worst_schedule_delta": 0.006574803272603291,
    "m21_c01_bootstrap_ci_low": -0.001058262651,
    "m21_c01_bootstrap_ci_high": 0.013590261387,
    "m21_c01_bootstrap_positive_frequency": 0.9520,
    "m21_c01_net_equivalent_pairs": 1114.0,
    "m21_ens00_primary": 0.6499275292421289,
    "m21_ens01_primary": 0.6496608398759883,
    "m21_ens01_delta_vs_ens00": -0.00026668936614060446,
    "m21_ens01_net_equivalent_pairs": -58.0,
    "k03_clean_primary": 0.6499275292421289,
    "k03_repeat_2027_primary": 0.6565124612100831,
    "k03_repeat_2028_primary": 0.6509086630280919,
    "k03_repeat_2029_primary": 0.6423614634882118,
    "k03_worst_frozen_scenario": "S05d_longitudinal_absent",
    "k03_worst_frozen_primary": 0.6422227588859797,
    "k03_mean_frozen_primary": 0.6471854836313950,
    "k03_worst_schedule_scenario": "SCHED_EARLY_FOLLOWUP_RETAINED",
    "k03_worst_schedule_primary": 0.6458949201631937,
    "k03_mean_schedule_primary": 0.6481294850005804,
    "component_a_standalone_primary": 0.6428796863725658,
    "component_b_standalone_primary": 0.6411423820917677,
    "component_c_raw_standalone_primary": 0.6298508369705311,
    "component_c_standalone_primary": 0.6299027104698656,
    "pair_instances_15fold_total": 183536,
    "event_event_pair_instances": 78758,
    "event_censor_pair_instances": 104778,
    "within_initial_stage_iv_pairs": 22228,
    "within_initial_stage_below_iv_pairs": 67011,
    "cross_initial_stage_supported_pairs": 77541,
    "initial_stage_unclassified_pairs": 16756,
}

DIRECT_R08_RAW_FEATURES = (
    "age_group",
    "menopausal_status",
    "stage_initial",
    "stage_baseline",
    "metastatic_location_slot_1",
    "metastatic_location_slot_2",
    "metastatic_location_slot_3",
    "metastatic_location_slot_4",
    "metastatic_location_slot_5",
    "metastatic_location_slot_6",
    "receptor_status_slot_1",
    "receptor_status_slot_2",
    "receptor_status_slot_3",
    "histologic_grade_ordinal",
    "histologic_grade_unknown",
    "therapy_class_serd",
    "therapy_class_nsai",
    "therapy_class_sai",
    "therapy_class_chemotherapy",
    "ecog_baseline",
)

R08_EXCLUDED_AMBIGUOUS_OR_DERIVED_RAW = (
    "age_group_x_metastatic",
    "metastatic_site_count",
    "stage_initial_baseline_gap",
    "therapy_class_count",
    "time_since_initial_diagnosis_days",
    "ecog_latest",
    "ecog_change",
    "ecog_best",
    "ecog_worst",
    "ecog_improved",
    "ecog_worsened",
)

MANDATORY_STANDALONE_COMPARISONS = (
    ("R01_CATEGORICAL_FULL", "R00_ORIGINAL"),
    ("R02_EXACT_DEDUPLICATED", "R00_ORIGINAL"),
    ("R02_EXACT_DEDUPLICATED", "R01_CATEGORICAL_FULL"),
    ("R03_DUPLICATION_ONLY", "R00_ORIGINAL"),
    ("R03_DUPLICATION_ONLY", "R01_CATEGORICAL_FULL"),
    ("R06_RESIDUAL_CATEGORICAL", "R00_ORIGINAL"),
    ("R06_RESIDUAL_CATEGORICAL", "R01_CATEGORICAL_FULL"),
    ("R07_PROJECTED_GEOMETRY_ONLY", "R00_ORIGINAL"),
    ("R07_PROJECTED_GEOMETRY_ONLY", "R01_CATEGORICAL_FULL"),
    ("R06_RESIDUAL_CATEGORICAL", "R07_PROJECTED_GEOMETRY_ONLY"),
    ("R08_CLINICAL_BLOCK_RIDGE", "R00_ORIGINAL"),
    ("R08_CLINICAL_BLOCK_RIDGE", "R01_CATEGORICAL_FULL"),
    ("R08_CLINICAL_BLOCK_RIDGE", "R03_DUPLICATION_ONLY"),
)
MANDATORY_ENSEMBLE_COMPARISONS = (
    ("E01", "E00"),
    ("E02", "E00"),
    ("E03", "E00"),
    ("E06", "E00"),
    ("E07", "E00"),
    ("E08", "E00"),
    ("E02", "E01"),
    ("E03", "E01"),
    ("E06", "E01"),
    ("E07", "E01"),
    ("E08", "E01"),
)
EQUIVALENCE_SUPPLEMENTARY_COMPARISONS = (
    ("R04_RANK_COMPRESSED_EQUIVALENT", "R00_ORIGINAL"),
    ("R04_RANK_COMPRESSED_EQUIVALENT", "R01_CATEGORICAL_FULL"),
    ("R05_GENERALIZED_RIDGE_EQUIVALENT", "R00_ORIGINAL"),
    ("R05_GENERALIZED_RIDGE_EQUIVALENT", "R01_CATEGORICAL_FULL"),
    ("E04", "E00"),
    ("E04", "E01"),
    ("E05", "E00"),
    ("E05", "E01"),
)
ALL_MANDATORY_COMPARISONS = MANDATORY_STANDALONE_COMPARISONS + MANDATORY_ENSEMBLE_COMPARISONS
PRIMARY_SCIENTIFIC_CONTRASTS = (
    ("R03_DUPLICATION_ONLY", "R00_ORIGINAL"),
    ("R06_RESIDUAL_CATEGORICAL", "R00_ORIGINAL"),
    ("R07_PROJECTED_GEOMETRY_ONLY", "R00_ORIGINAL"),
)
PRIMARY_DEPLOYMENT_CONTRAST = ("E08", "E00")
MARGIN_BINS = (
    (0.0, 0.025, "[0,0.025)"),
    (0.025, 0.05, "[0.025,0.05)"),
    (0.05, 0.10, "[0.05,0.10)"),
    (0.10, 0.20, "[0.10,0.20)"),
    (0.20, 1.0, "[0.20,1.00]"),
)
BOOTSTRAP_RESAMPLES = 2000
BOOTSTRAP_SEED = 3201
BOOTSTRAP_CHUNK_SIZE = 100


class M21_1ConfigError(ValueError):
    """Invalid locked M21.1 configuration."""


def sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def sha256_text(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def sha256_file(path: str | Path) -> str:
    h = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def canonical_json(payload: Mapping[str, Any]) -> str:
    return json.dumps(payload, indent=2, sort_keys=True, allow_nan=False) + "\n"


def compact_canonical_json(payload: Any) -> str:
    return json.dumps(payload, sort_keys=True, separators=(",", ":"), allow_nan=False)


def _require(mapping: Mapping[str, Any], key: str, expected: Any, where: str) -> None:
    if mapping.get(key) != expected:
        raise M21_1ConfigError(f"{where}.{key} mismatch: {mapping.get(key)!r} != {expected!r}")


def validate_m21_1_config(config: Mapping[str, Any]) -> None:
    if not isinstance(config, Mapping):
        raise M21_1ConfigError("M21.1 config must be a JSON object")
    _require(config, "schema_version", M21_1_CONFIG_SCHEMA, "M21.1")
    _require(config, "config_version", M21_1_CONFIG_VERSION, "M21.1")
    _require(config, "milestone", M21_1_MILESTONE, "M21.1")
    _require(config, "starting_checkpoint", M21_1_STARTING_CHECKPOINT, "M21.1")
    _require(config, "accepted_previous_status", M21_1_PREVIOUS_STATUS, "M21.1")
    _require(config, "date", REPORT_DATE, "M21.1")
    scope = config["scope_and_constraints"]
    for key in (
        "cpu_only", "no_gpu_or_cuda", "no_torch_or_tensorflow", "no_new_dependencies",
        "allowed_packages_only_stdlib_numpy_pandas_scipy_xgboost", "preserve_existing_environments",
        "preserve_adr_057_adr_058_adr_075", "kaggle_install_dependencies_empty",
        "no_network_downloads", "no_external_datasets_or_pretrained_assets",
        "no_external_communications", "no_public_notebook_execution", "no_leaderboard_optimization",
        "no_additional_feature_acquisition", "no_new_clinical_variables",
        "frozen_development_partition_only", "confirmation_partition_unavailable",
        "no_full_1146_diagnostic_or_refit", "no_hidden_test_access", "no_notebook_generation",
        "no_kaggle_execution", "no_submission", "no_automatic_candidate_promotion",
        "no_changes_to_k03_or_k04_1a", "no_m20_pair_weighting",
        "no_m21_learned_representation_retraining", "no_hyperparameter_or_regularization_sweep",
        "no_seed_search", "no_ensemble_weight_search", "no_retrospective_threshold_modification",
        "no_mapping_of_masked_slots_to_named_identities", "no_target_encoding",
        "no_validation_derived_feature_support", "no_transductive_preprocessing",
        "no_changes_to_historical_artifacts", "committed_reports_aggregate_only_no_patient_identifiers",
        "patient_level_artifacts_only_in_ignored_artifacts_m21_1",
    ):
        if scope.get(key) is not True:
            raise M21_1ConfigError(f"scope_and_constraints flag must be true: {key}")
    if (int(scope.get("development_patients", -1)), int(scope.get("development_events", -1)), int(scope.get("development_censored", -1))) != (974, 515, 459):
        raise M21_1ConfigError("Development population counts mismatch")
    _require(scope, "development_membership_sha256", "f99c6515f5000e2e1153e25591063e1bb707816d609e7ea617552d9610cfa122", "scope_and_constraints")
    _require(config["m21_reference"], "config_path", M21_CONFIG_PATH, "m21_reference")
    _require(config["m21_reference"], "config_sha256", M21_EXPECTED_CONFIG_SHA256, "m21_reference")
    _require(config["m21_reference"], "experiment_fingerprint", M21_EXPECTED_FINGERPRINT, "m21_reference")
    _require(config["m21_reference"], "checkpoint_root", M21_CHECKPOINT_ROOT, "m21_reference")
    _require(config["m21_reference"], "expected_checkpoints", 15, "m21_reference")
    _require(config["m21_reference"], "expected_historical_invariant_scenario_count", 6, "m21_reference")

    validation = config["validation"]
    _require(validation, "development_partition_size", 974, "validation")
    _require(validation, "confirmation_partition_size", 172, "validation")
    _require(validation, "confirmation_partition_used_for_modeling", False, "validation")
    _require(validation, "outer_folds", 15, "validation")
    _require(validation, "repeat_seeds", [2027, 2028, 2029], "validation")

    panel = config["panel"]
    if tuple(panel["ranker_ids"]) != RANKER_IDS or len(RANKER_IDS) != 9:
        raise M21_1ConfigError("M21.1 ranker panel mismatch")
    if tuple(panel["ensemble_ids"]) != ENSEMBLE_IDS or len(ENSEMBLE_IDS) != 9:
        raise M21_1ConfigError("M21.1 ensemble panel mismatch")
    _require(panel, "total_evaluation_rows", 18, "panel")
    _require(panel, "ensemble_formula", "equal_thirds_training_reference_step_ecdf", "panel")
    if tuple(panel["reference_rankers"]) != (REFERENCE_RANKER_ID,):
        raise M21_1ConfigError("M21.1 reference ranker mismatch")
    _require(panel, "reference_ensemble", REFERENCE_ENSEMBLE_ID, "panel")
    if tuple(panel["research_mechanism_rankers"]) != RESEARCH_MECHANISM_RANKERS:
        raise M21_1ConfigError("M21.1 research mechanism list mismatch")
    if tuple(panel["research_ensembles"]) != RESEARCH_ENSEMBLES:
        raise M21_1ConfigError("M21.1 research ensemble list mismatch")

    if tuple(config["direct_r08_raw_features"]) != DIRECT_R08_RAW_FEATURES:
        raise M21_1ConfigError("M21.1 R08 direct feature mapping mismatch")
    _require(config["r08_group_penalty"], "lambda_clinical", 0.5, "r08_group_penalty")
    _require(config["r08_group_penalty"], "lambda_other", 1.0, "r08_group_penalty")
    _require(config["r08_group_penalty"], "no_penalty_optimization", True, "r08_group_penalty")

    tol = config["numerical_tolerances"]
    for key, val in {
        "numerical_identity_abs_tol": 1e-12,
        "signed_equivalence_abs_tol": 1e-12,
        "rank_abs_tol": 1e-10,
        "rank_rel_tol": 1e-10,
        "projection_orthogonality_abs_tol": 1e-8,
        "projection_orthogonality_rel_tol": 1e-10,
        "query_relationship_violation_abs_tol": 1e-10,
        "reference_numerical_tolerance": 1e-9,
        "synthetic_objective_abs_tol": 1e-9,
        "synthetic_raw_prediction_max_abs_tol": 1e-6,
        "gradient_fd_tol": 1e-6,
        "real_fold_equivalence_raw_prediction_tol": 1e-5,
        "real_fold_equivalence_objective_tol": 1e-8,
        "real_fold_equivalence_coef_l2_tol": 1e-4,
        "invariant_prediction_equality_tol": 1e-12,
    }.items():
        _require(tol, key, val, "numerical_tolerances")
    if tuple(tol["near_duplicate_corr_thresholds"]) != (0.95, 0.999, 0.9999):
        raise M21_1ConfigError("near_duplicate_corr_thresholds mismatch")

    ps = config["projection_rules"]
    _require(ps, "pinv_uses_training_only_X_svd", True, "projection_rules")
    _require(ps, "preserve_original_Z_scale_after_residualization", True, "projection_rules")
    _require(ps, "no_whitening", True, "projection_rules")
    _require(ps, "no_restandardization_of_compressed_controls", True, "projection_rules")
    _require(ps, "zero_residual_directions_discarded", True, "projection_rules")

    solver = config["solver"]
    _require(solver, "method", "L-BFGS-B", "solver")
    _require(solver, "initial_weights", "zeros", "solver")
    _require(solver, "max_iter", 400, "solver")
    _require(solver, "ftol", 1e-13, "solver")
    _require(solver, "gtol", 1e-8, "solver")
    _require(solver, "maxls", 50, "solver")
    _require(solver, "precondition_positive_definite_penalty", True, "solver")
    diag = config["diagnostic_solver"]
    _require(diag, "max_iter", 2000, "diagnostic_solver")
    _require(diag, "ftol", 1e-15, "diagnostic_solver")
    _require(diag, "gtol", 1e-12, "diagnostic_solver")

    boot = config["bootstrap"]
    _require(boot, "resamples", BOOTSTRAP_RESAMPLES, "bootstrap")
    _require(boot, "seed", BOOTSTRAP_SEED, "bootstrap")
    _require(boot, "fixed_oof", True, "bootstrap")
    if tuple(tuple(x) for x in boot["primary_scientific_contrasts"]) != PRIMARY_SCIENTIFIC_CONTRASTS:
        raise M21_1ConfigError("Primary scientific contrasts mismatch")
    if tuple(boot["primary_deployment_contrast"]) != PRIMARY_DEPLOYMENT_CONTRAST:
        raise M21_1ConfigError("Primary deployment contrast mismatch")

    lists = config["scenario_lists"]
    if tuple(lists["frozen_robustness_13"]) != FROZEN_ROBUSTNESS_SCENARIOS:
        raise M21_1ConfigError("Frozen robustness scenarios mismatch")
    if tuple(lists["m12c_feature_block_6"]) != M12C_FEATURE_BLOCK_SCENARIOS:
        raise M21_1ConfigError("M12C feature-block scenarios mismatch")
    if tuple(lists["schedule_7"]) != FROZEN_SCHEDULE_SCENARIOS:
        raise M21_1ConfigError("Schedule scenarios mismatch")
    if tuple(lists["m21_representation_4"]) != M21_REPRESENTATION_STRESSES:
        raise M21_1ConfigError("M21 representation stresses mismatch")
    if tuple(lists["all_30"]) != ALL_SCENARIOS:
        raise M21_1ConfigError("All 30 scenario list mismatch")

    rules = config["decision_rules"]
    _require(rules, "frozen_before_survival_evaluation", True, "decision_rules")
    _require(rules, "no_threshold_weakening_after_results", True, "decision_rules")
    _require(rules, "no_automatic_deployment_authorization", True, "decision_rules")
    mq = rules["mechanism_qualification"]
    for key, val in {
        "clean_raw_delta_min": 0.002,
        "minimum_nonnegative_folds": 9,
        "minimum_positive_repeat_deltas": 2,
        "worst_frozen_score_delta_min": -0.002,
        "mean_frozen_score_delta_min": -0.001,
        "mean_schedule_score_delta_min": -0.001,
    }.items():
        _require(mq, key, val, "mechanism_qualification")
    _require(rules["historical_r01_half_benchmark"], "fraction_of_r01_delta", 0.5, "historical_r01_half_benchmark")
    _require(rules["historical_r01_half_benchmark"], "descriptive_not_causal", True, "historical_r01_half_benchmark")
    ra = rules["ensemble_route_a"]
    for key, val in {
        "clean_primary_delta_min": 0.003,
        "minimum_nonnegative_folds": 9,
        "minimum_positive_repeat_deltas": 2,
        "worst_frozen_score_delta_min": -0.002,
        "mean_frozen_score_delta_min": -0.001,
        "worst_schedule_score_delta_min": -0.002,
        "mean_schedule_score_delta_min": -0.001,
        "worst_m21_stress_score_delta_min": -0.005,
    }.items():
        _require(ra, key, val, "ensemble_route_a")
    rb = rules["ensemble_route_b"]
    for key, val in {
        "worst_frozen_score_delta_min": 0.005,
        "clean_primary_delta_min": -0.001,
        "mean_frozen_score_delta_min": 0.0,
        "worst_schedule_score_delta_min": -0.002,
        "mean_schedule_score_delta_min": -0.001,
        "worst_m21_stress_score_delta_min": -0.005,
    }.items():
        _require(rb, key, val, "ensemble_route_b")
    if tuple(rules["principal_statuses"]) != (
        "M21_1_ENSEMBLE_RESEARCH_ROUTE_PASSED",
        "M21_1_REGULARIZATION_MECHANISM_PROMISING",
        "M21_1_CATEGORICAL_INFORMATION_PROMISING",
        "M21_1_DEDUPLICATION_SIGNAL_ONLY",
        "M21_1_NEGATIVE_SCREENING_RESULT",
    ):
        raise M21_1ConfigError("Principal status vocabulary mismatch")
    _require(rules, "blocked_status", "M21_1_BLOCKED_INTEGRITY_OR_NUMERICAL_FAILURE", "decision_rules")
    _require(rules, "incomplete_campaign_cannot_be_definitive_negative", True, "decision_rules")

    pe = config["protected_historical_evidence"]
    for key in (
        "m21_config_sha256", "m21_run_summary_sha256", "m21_experimental_files_sha256",
        "m21_protected_historical_config_sha256", "m19_integrity_config_sha256",
    ):
        if key not in pe or not pe[key]:
            raise M21_1ConfigError(f"protected_historical_evidence missing {key}")
    _require(pe, "raw_csv_files_count", 19, "protected_historical_evidence")
    _require(pe, "private_m9_4b_artifacts_verified_hash_only_expected", 4, "protected_historical_evidence")


def load_m21_1_config(path: str | Path = M21_1_CONFIG_PATH) -> tuple[dict[str, Any], str]:
    p = Path(path)
    if not p.is_file():
        raise M21_1ConfigError(f"M21.1 config not found: {p}")
    raw = p.read_bytes()
    try:
        config = json.loads(raw.decode("utf-8"))
    except json.JSONDecodeError as exc:
        raise M21_1ConfigError(f"M21.1 config is not valid JSON: {p}") from exc
    validate_m21_1_config(config)
    return config, sha256_bytes(raw)


def config_fingerprint(config_sha: str, starting_checkpoint: str = M21_1_STARTING_CHECKPOINT) -> str:
    return sha256_text(f"{config_sha}|{starting_checkpoint}")

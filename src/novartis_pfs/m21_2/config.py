"""Locked M21.2 configuration contract and shared constants."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any, Mapping

M21_2_CONFIG_PATH = "configs/m21_2_explicit_complementarity.json"
M21_2_MILESTONE = "M21.2"
M21_2_CONFIG_SCHEMA = "m21-2-explicit-complementarity-config-v1"
M21_2_CONFIG_VERSION = "1"
M21_2_STARTING_CHECKPOINT = "890adc5bde11cac33d956ec30726cb585d82b95e"
M21_2_IMPLEMENTATION_VERSION = "m21-2-explicit-complementarity-v1"
M21_2_CHECKPOINT_SCHEMA = "m21-2-fold-checkpoint-v1"
M21_2_REPORT_SCHEMA = "m21-2-report-v1"
REPORT_DATE = "2026-12-27"
PRIVATE_ARTIFACTS_ROOT = "artifacts/m21_2"

M21_1_CONFIG_PATH = "configs/m21_1_regularization_decomposition.json"
M21_1_CONFIG_SHA256 = "e9ce7aa5db030d7d75e082df95b9e81e2089999904ebdef83b5bf4b202712259"
M21_1_EXPECTED_FINGERPRINT = "acdf9e86ba6ad952caffdbc5532980f17fb8572c4ef7e5d1ed3730b441064d38"
M21_1_IMPLEMENTATION_SHA256 = "2ba698946956e67a9aaebe4e06c18880553abd67c16137a3e5382510d32bce31"
M21_1_CHECKPOINT_ROOT = "artifacts/m21_1/m21_1-acdf9e86ba6ad952"

M21_HISTORICAL_CONFIG_SHA256 = "3de769e135401355dfd6a63c2677ee9b9c6f7f0ceffb988dc9757b60aeb0c96a"
M21_HISTORICAL_FINGERPRINT = "99d691517abb7aed30a0b9e2fc0f1b32dad546b32e7679fe71d8174d5dad6da0"

M19_INNER_ROOT = "artifacts/m19/m19-00df68384f362e2f"
M19_CONFIG_SHA256 = "cacde515eed9012fef18b4c4e7d9804b5f2a8b84f4d17b2b3000ab09c66853ab"
M19_EXPECTED_FINGERPRINT = "00df68384f362e2feaa018667aaa2f9a2eb263090f039d1f272ec4b3066bbb58"

RANKER_IDS = (
    "F0_FULL_ORIGINAL", "F7_FULL_PROJECTED", "F8_FULL_CLINICAL",
    "M0_MATCHED_ORIGINAL", "M7_MATCHED_PROJECTED", "M8_MATCHED_CLINICAL",
    "C0_COMPLEMENTARY_ORIGINAL", "C7_COMPLEMENTARY_PROJECTED", "C8_COMPLEMENTARY_CLINICAL",
    "P0_PERMUTED_ORIGINAL", "P7_PERMUTED_PROJECTED", "P8_PERMUTED_CLINICAL",
)
ENSEMBLE_IDS = (
    "E_F0", "E_F7", "E_F8",
    "E_M0", "E_M7", "E_M8",
    "E_C0", "E_C7", "E_C8",
    "E_P0", "E_P7", "E_P8",
)
RANKER_TO_ENSEMBLE = dict(zip(RANKER_IDS, ENSEMBLE_IDS))
ENSEMBLE_TO_RANKER = {v: k for k, v in RANKER_TO_ENSEMBLE.items()}
ALL_MODEL_IDS = RANKER_IDS + ENSEMBLE_IDS
ELIGIBLE_RESEARCH_ENSEMBLES = ("E_C0", "E_C7", "E_C8")
PRIMARY_SCIENTIFIC_CONTRAST = ("E_C7", "E_M7")
PRIMARY_DEPLOYMENT_CONTRAST = ("E_C7", "E_F0")
SECONDARY_CONFIRMATORY_CONTRAST = ("E_C8", "E_M8")

RANKER_LABEL_TO_ID = {
    "F0": "F0_FULL_ORIGINAL", "F7": "F7_FULL_PROJECTED", "F8": "F8_FULL_CLINICAL",
    "M0": "M0_MATCHED_ORIGINAL", "M7": "M7_MATCHED_PROJECTED", "M8": "M8_MATCHED_CLINICAL",
    "C0": "C0_COMPLEMENTARY_ORIGINAL", "C7": "C7_COMPLEMENTARY_PROJECTED", "C8": "C8_COMPLEMENTARY_CLINICAL",
    "P0": "P0_PERMUTED_ORIGINAL", "P7": "P7_PERMUTED_PROJECTED", "P8": "P8_PERMUTED_CLINICAL",
}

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
ALL_SCENARIOS = EXTENDED_ROBUSTNESS_SCENARIOS + FROZEN_SCHEDULE_SCENARIOS + M21_REPRESENTATION_STRESSES
SCENARIO_ORDER_ALL = ("clean",) + ALL_SCENARIOS
M21_INVARIANT_SCENARIOS_EXPECTED = (
    "S01", "S04", "M12C_S_TOX_DETAIL_UNAVAILABLE", "M12C_S_TOXICITY_ABSENT",
    "M12C_S_MH_DETAIL_ABSENT", "M12C_S_CM_DETAIL_ABSENT",
)

BOOTSTRAP_RESAMPLES = 2000
BOOTSTRAP_SEED = 3201
BOOTSTRAP_CHUNK_SIZE = 100
MARGIN_BINS = (
    (0.0, 0.025, "[0,0.025)"),
    (0.025, 0.05, "[0.025,0.05)"),
    (0.05, 0.10, "[0.05,0.10)"),
    (0.10, 0.20, "[0.10,0.20)"),
    (0.20, 1.0, "[0.20,1.00]"),
)
DIRECT_R08_RAW_FEATURES = (
    "age_group", "menopausal_status", "stage_initial", "stage_baseline",
    "metastatic_location_slot_1", "metastatic_location_slot_2", "metastatic_location_slot_3",
    "metastatic_location_slot_4", "metastatic_location_slot_5", "metastatic_location_slot_6",
    "receptor_status_slot_1", "receptor_status_slot_2", "receptor_status_slot_3",
    "histologic_grade_ordinal", "histologic_grade_unknown", "therapy_class_serd",
    "therapy_class_nsai", "therapy_class_sai", "therapy_class_chemotherapy", "ecog_baseline",
)


class M21_2ConfigError(ValueError):
    """Invalid locked M21.2 configuration."""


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


def canonical_json(payload: Any) -> str:
    return json.dumps(payload, indent=2, sort_keys=True, allow_nan=False) + "\n"


def compact_canonical_json(payload: Any) -> str:
    return json.dumps(payload, sort_keys=True, separators=(",", ":"), allow_nan=False)


def config_fingerprint(config_sha: str, starting_checkpoint: str = M21_2_STARTING_CHECKPOINT) -> str:
    return sha256_text(f"{config_sha}|{starting_checkpoint}")


def validate_m21_2_config(config: Mapping[str, Any]) -> None:
    if not isinstance(config, Mapping):
        raise M21_2ConfigError("M21.2 config must be a JSON object")
    checks = {
        "schema_version": M21_2_CONFIG_SCHEMA,
        "config_version": M21_2_CONFIG_VERSION,
        "milestone": M21_2_MILESTONE,
        "starting_checkpoint": M21_2_STARTING_CHECKPOINT,
        "date": REPORT_DATE,
    }
    for k, expected in checks.items():
        if config.get(k) != expected:
            raise M21_2ConfigError(f"M21.2 config {k} mismatch: {config.get(k)!r} != {expected!r}")
    scope = config["scope_and_constraints"]
    for k in (
        "cpu_only", "no_gpu_or_cuda", "no_torch_or_tensorflow", "no_new_dependencies",
        "allowed_packages_only_stdlib_numpy_pandas_scipy_xgboost", "preserve_existing_environments",
        "preserve_adr_057_adr_058_adr_075", "kaggle_install_dependencies_empty",
        "no_network_downloads", "no_external_datasets_or_pretrained_models", "no_external_communications",
        "no_public_notebook_execution", "no_leaderboard_optimization", "no_new_clinical_features",
        "no_additional_feature_acquisition", "no_masked_clinical_identity_inference",
        "no_acquisition_sensitive_predictors", "no_transductive_preprocessing",
        "no_validation_derived_normalization", "frozen_development_partition_only",
        "confirmation_partition_access_prohibited_and_consumed", "no_confirmation_rescoring",
        "no_hidden_test_access", "no_full_1146_diagnostic_or_refit", "no_notebook_generation",
        "no_kaggle_notebook_execution", "no_kaggle_execution", "no_submission",
        "no_automatic_candidate_promotion", "no_changes_to_k03_or_k04_1a",
        "no_ensemble_weight_optimization", "no_hyperparameter_search", "no_seed_search",
        "no_temperature_search", "no_offset_scale_search", "no_adaptive_candidate_expansion",
        "no_retrospective_threshold_changes", "no_changes_to_historical_artifacts",
        "no_target_encoding", "committed_reports_aggregate_only_no_patient_identifiers",
        "preserve_hash_locked_readme_architecture_validation",
    ):
        if scope.get(k) is not True:
            raise M21_2ConfigError(f"M21.2 scope flag must be true: {k}")
    panel = config["panel"]
    if tuple(panel["ranker_ids"]) != RANKER_IDS:
        raise M21_2ConfigError("M21.2 ranker panel mismatch")
    if tuple(panel["ensemble_ids"]) != ENSEMBLE_IDS:
        raise M21_2ConfigError("M21.2 ensemble panel mismatch")
    if panel["ranker_to_ensemble"] != RANKER_TO_ENSEMBLE:
        raise M21_2ConfigError("M21.2 ranker-to-ensemble mapping mismatch")
    if int(panel["total_evaluation_rows"]) != 24:
        raise M21_2ConfigError("M21.2 total evaluation rows must be 24")
    if tuple(panel["eligible_research_ensembles"]) != ELIGIBLE_RESEARCH_ENSEMBLES:
        raise M21_2ConfigError("M21.2 eligible research ensembles mismatch")
    if tuple(panel["primary_scientific_contrast"]) != PRIMARY_SCIENTIFIC_CONTRAST:
        raise M21_2ConfigError("M21.2 primary scientific contrast mismatch")
    if tuple(panel["primary_deployment_contrast"]) != PRIMARY_DEPLOYMENT_CONTRAST:
        raise M21_2ConfigError("M21.2 primary deployment contrast mismatch")
    if tuple(panel["mandatory_comparisons"][0]) != ("C0_COMPLEMENTARY_ORIGINAL", "M0_MATCHED_ORIGINAL"):
        raise M21_2ConfigError("Mandatory comparisons malformed")
    solver = config["solver"]
    for k, v in {"method": "L-BFGS-B", "initial_weights": "zeros", "max_iter": 400,
                 "ftol": 1e-13, "gtol": 1e-8, "maxls": 50,
                 "offset_multiplier": 1.0, "temperature": 1.0}.items():
        if solver.get(k) != v:
            raise M21_2ConfigError(f"Solver {k} mismatch: {solver.get(k)!r}")
    if config["offset"]["permutation_seed"] != 20261228:
        raise M21_2ConfigError("Permutation seed mismatch")
    if config["regularization"]["G8"]["lambda_clinical"] != 0.5 or config["regularization"]["G8"]["lambda_other"] != 1.0:
        raise M21_2ConfigError("G8 penalty mismatch")
    for group, expected in (
        ("frozen_robustness_13", FROZEN_ROBUSTNESS_SCENARIOS),
        ("m12c_feature_block_6", M12C_FEATURE_BLOCK_SCENARIOS),
        ("schedule_7", FROZEN_SCHEDULE_SCENARIOS),
        ("m21_representation_4", M21_REPRESENTATION_STRESSES),
        ("all_30", ALL_SCENARIOS),
    ):
        if tuple(config["scenario_lists"][group]) != expected:
            raise M21_2ConfigError(f"Scenario list mismatch: {group}")
    rules = config["decision_rules"]
    if tuple(rules["principal_statuses"]) != (
        "M21_2_ENSEMBLE_RESEARCH_ROUTE_PASSED",
        "M21_2_COMPLEMENTARITY_MECHANISM_PROMISING",
        "M21_2_MATCHED_CONTROL_RECOVERY_ONLY",
        "M21_2_NEGATIVE_SCREENING_RESULT",
        "M21_2_BLOCKED_DUPLICATE_EXPERIMENT",
        "M21_2_BLOCKED_INTEGRITY_OR_NUMERICAL_FAILURE",
    ):
        raise M21_2ConfigError("Principal status vocabulary mismatch")
    mq = rules["mechanism_qualification"]
    for k, v in {
        "clean_delta_vs_matched_min": 0.001,
        "clean_delta_vs_permuted_min": 0.001,
        "minimum_nonnegative_folds_vs_matched": 9,
        "minimum_positive_repeats_vs_matched": 2,
        "clean_delta_vs_full_pair_min": 0.0,
        "worst_frozen_score_delta_vs_full_pair_min": -0.002,
        "mean_frozen_score_delta_vs_full_pair_min": -0.001,
        "mean_schedule_score_delta_vs_full_pair_min": -0.001,
    }.items():
        if mq.get(k) != v:
            raise M21_2ConfigError(f"Mechanism qualification threshold mismatch: {k}")
    ra = rules["route_a"]
    for k, v in {
        "clean_delta_vs_E_F0_min": 0.003, "minimum_nonnegative_folds": 9,
        "minimum_positive_repeats": 2, "worst_frozen_score_delta_vs_E_F0_min": -0.002,
        "mean_frozen_score_delta_vs_E_F0_min": -0.001,
        "worst_schedule_score_delta_vs_E_F0_min": -0.002,
        "mean_schedule_score_delta_vs_E_F0_min": -0.001,
        "worst_m21_stress_score_delta_vs_E_F0_min": -0.005,
    }.items():
        if ra.get(k) != v:
            raise M21_2ConfigError(f"Route A threshold mismatch: {k}")
    rb = rules["route_b"]
    for k, v in {
        "worst_frozen_score_delta_vs_E_F0_min": 0.005, "clean_delta_vs_E_F0_min": -0.001,
        "mean_frozen_score_delta_vs_E_F0_min": 0.0,
        "worst_schedule_score_delta_vs_E_F0_min": -0.002,
        "mean_schedule_score_delta_vs_E_F0_min": -0.001,
        "worst_m21_stress_score_delta_vs_E_F0_min": -0.005,
    }.items():
        if rb.get(k) != v:
            raise M21_2ConfigError(f"Route B threshold mismatch: {k}")


def load_m21_2_config(path: str | Path = M21_2_CONFIG_PATH) -> tuple[dict[str, Any], str]:
    p = Path(path)
    if not p.is_file():
        raise M21_2ConfigError(f"M21.2 config not found: {p}")
    raw = p.read_bytes()
    try:
        config = json.loads(raw.decode("utf-8"))
    except json.JSONDecodeError as exc:
        raise M21_2ConfigError(f"M21.2 config invalid JSON: {p}") from exc
    validate_m21_2_config(config)
    return config, sha256_bytes(raw)

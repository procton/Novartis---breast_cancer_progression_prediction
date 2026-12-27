"""Locked M21 configuration contract and shared constants."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any, Mapping

M21_CONFIG_SCHEMA = "m21-anonymous-phenotype-learning-config-v1"
M21_CONFIG_VERSION = "1"
M21_MILESTONE = "M21"
M21_STARTING_CHECKPOINT = "2198ddbe40d217a60e6f8c733f0975b2f16d672c"
M21_PREVIOUS_STATUS = "M20_NEGATIVE_SCREENING_RESULT"
M21_IMPLEMENTATION_VERSION = "m21-anonymous-phenotype-learning-v1"
M21_CHECKPOINT_SCHEMA = "m21-fold-checkpoint-v1"
M21_REPORT_SCHEMA = "m21-report-v1"
REPORT_DATE = "2026-12-27"

M21_CONFIG_PATH = "configs/m21_anonymous_phenotype_learning.json"
PRIVATE_ARTIFACTS_ROOT = "artifacts/m21"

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
EXTENDED_ROBUSTNESS_SCENARIOS = FROZEN_ROBUSTNESS_SCENARIOS + M12C_FEATURE_BLOCK_SCENARIOS
EXISTING_SCENARIOS = EXTENDED_ROBUSTNESS_SCENARIOS + FROZEN_SCHEDULE_SCENARIOS
M21_REPRESENTATION_STRESSES = (
    "M21_S_RECEPTOR_UNKNOWN", "M21_S_METASTATIC_UNKNOWN",
    "M21_S_THERAPY_UNKNOWN", "M21_S_STAGE_HISTORY_UNKNOWN",
)
ALL_SCENARIOS = EXISTING_SCENARIOS + M21_REPRESENTATION_STRESSES

RANKER_ORDER = (
    "C00_CTRL_ORIGINAL",
    "C01_CTRL_INDEPENDENT_CATEGORICAL",
    "C02_CTRL_SVD4",
    "C03_CTRL_RANDOM4",
    "C04_JOINT_REPLACE",
    "C05_JOINT_APPEND",
    "C06_JOINT_NO_STAGE",
    "C07_MCA4_APPEND",
    "C08_NMF4_APPEND",
    "C09_LCA4_APPEND",
    "C10_MASKED4_APPEND",
)
ENSEMBLE_ORDER = (
    "ENS_00", "ENS_01", "ENS_02", "ENS_03", "ENS_04", "ENS_05",
    "ENS_06", "ENS_07", "ENS_08", "ENS_09", "ENS_10", "ENS_TREE1",
)
TREE_CONTROL_IDS = ("TREE0_ORIGINAL", "TREE1_JOINT_APPEND")
ALL_STANDALONE_IDS = RANKER_ORDER + TREE_CONTROL_IDS
ALL_ENSEMBLE_IDS = ENSEMBLE_ORDER
ALL_MODEL_IDS = ALL_STANDALONE_IDS + ALL_ENSEMBLE_IDS
RANKER_TO_ENSEMBLE = dict(zip(RANKER_ORDER, ENSEMBLE_ORDER[:11]))
ENSEMBLE_TO_RANKER = {v: k for k, v in RANKER_TO_ENSEMBLE.items()}

PRIMARY_RANKER_ID = "C00_CTRL_ORIGINAL"
PRIMARY_ENSEMBLE_ID = "ENS_00"
PRIMARY_SCIENTIFIC_COMPARISON = ("C04_JOINT_REPLACE", "C00_CTRL_ORIGINAL")
PRIMARY_DEPLOYMENT_COMPARISON = ("ENS_04", "ENS_00")

MATCHED_COMPARISONS = (
    ("C04_JOINT_REPLACE", "C00_CTRL_ORIGINAL"),
    ("C05_JOINT_APPEND", "C00_CTRL_ORIGINAL"),
    ("C06_JOINT_NO_STAGE", "C00_CTRL_ORIGINAL"),
    ("C04_JOINT_REPLACE", "C06_JOINT_NO_STAGE"),
    ("C05_JOINT_APPEND", "C01_CTRL_INDEPENDENT_CATEGORICAL"),
    ("C07_MCA4_APPEND", "C00_CTRL_ORIGINAL"),
    ("C07_MCA4_APPEND", "C01_CTRL_INDEPENDENT_CATEGORICAL"),
    ("C07_MCA4_APPEND", "C02_CTRL_SVD4"),
    ("C07_MCA4_APPEND", "C03_CTRL_RANDOM4"),
    ("C08_NMF4_APPEND", "C00_CTRL_ORIGINAL"),
    ("C08_NMF4_APPEND", "C01_CTRL_INDEPENDENT_CATEGORICAL"),
    ("C08_NMF4_APPEND", "C02_CTRL_SVD4"),
    ("C08_NMF4_APPEND", "C03_CTRL_RANDOM4"),
    ("C09_LCA4_APPEND", "C00_CTRL_ORIGINAL"),
    ("C09_LCA4_APPEND", "C01_CTRL_INDEPENDENT_CATEGORICAL"),
    ("C09_LCA4_APPEND", "C02_CTRL_SVD4"),
    ("C09_LCA4_APPEND", "C03_CTRL_RANDOM4"),
    ("C10_MASKED4_APPEND", "C00_CTRL_ORIGINAL"),
    ("C10_MASKED4_APPEND", "C01_CTRL_INDEPENDENT_CATEGORICAL"),
    ("C10_MASKED4_APPEND", "C02_CTRL_SVD4"),
    ("C10_MASKED4_APPEND", "C03_CTRL_RANDOM4"),
    ("TREE1_JOINT_APPEND", "TREE0_ORIGINAL"),
    ("C01_CTRL_INDEPENDENT_CATEGORICAL", "C00_CTRL_ORIGINAL"),
    ("C02_CTRL_SVD4", "C00_CTRL_ORIGINAL"),
    ("C03_CTRL_RANDOM4", "C00_CTRL_ORIGINAL"),
)
ENSEMBLE_MATCHED_COMPARISONS = tuple(
    (eid, "ENS_00") for eid in ENSEMBLE_ORDER[1:]
)
ALL_PRIMARY_COMPARISONS = MATCHED_COMPARISONS + ENSEMBLE_MATCHED_COMPARISONS

BOOTSTRAP_RESAMPLES = 2000
BOOTSTRAP_SEED = 3201
BOOTSTRAP_CHUNK_SIZE = 100

REFERENCE_TOLERANCE = 1e-9
DECISION_TOLERANCE = 1e-12

# Accepted source columns and exact tuple groups.
TUPLE_GROUPS = {
    "R": tuple(f"RECSTATUS{i}" for i in range(1, 4)),
    "M": tuple(f"METALOC{i}" for i in range(1, 7)),
    "T": tuple(f"THERAPY{i}" for i in range(1, 5)),
    "S": ("STAGEINIT", "STAGEBSL"),
}
DIRECT_RMT_COLUMNS = ("RECSTATUS1", "RECSTATUS2", "RECSTATUS3", "METALOC1", "METALOC2", "METALOC3", "METALOC4", "METALOC5", "METALOC6", "THERAPY1", "THERAPY2", "THERAPY3", "THERAPY4")
DIRECT_RMTS_COLUMNS = DIRECT_RMT_COLUMNS + ("STAGEINIT", "STAGEBSL")
A1_REMOVED_RAW_FEATURES = (
    "stage_initial", "stage_baseline",
    "metastatic_location_slot_1", "metastatic_location_slot_2",
    "metastatic_location_slot_3", "metastatic_location_slot_4",
    "metastatic_location_slot_5", "metastatic_location_slot_6",
    "receptor_status_slot_1", "receptor_status_slot_2", "receptor_status_slot_3",
    "therapy_class_serd", "therapy_class_nsai", "therapy_class_sai",
    "therapy_class_chemotherapy", "metastatic_site_count",
    "stage_initial_baseline_gap", "therapy_class_count",
)
A3_REMOVED_RAW_FEATURES = (
    "metastatic_location_slot_1", "metastatic_location_slot_2",
    "metastatic_location_slot_3", "metastatic_location_slot_4",
    "metastatic_location_slot_5", "metastatic_location_slot_6",
    "receptor_status_slot_1", "receptor_status_slot_2", "receptor_status_slot_3",
    "therapy_class_serd", "therapy_class_nsai", "therapy_class_sai",
    "therapy_class_chemotherapy", "metastatic_site_count",
    "therapy_class_count",
)

# Predeclared field schema.
FIELD_SPECS = (
    {"name": "receptor_status_slot_1", "source_column": "RECSTATUS1", "family": "R", "documented_unknown": (), "temporal": "baseline_static_main_table"},
    {"name": "receptor_status_slot_2", "source_column": "RECSTATUS2", "family": "R", "documented_unknown": (), "temporal": "baseline_static_main_table"},
    {"name": "receptor_status_slot_3", "source_column": "RECSTATUS3", "family": "R", "documented_unknown": (), "temporal": "baseline_static_main_table"},
    {"name": "metastatic_location_slot_1", "source_column": "METALOC1", "family": "M", "documented_unknown": (), "temporal": "baseline_static_main_table"},
    {"name": "metastatic_location_slot_2", "source_column": "METALOC2", "family": "M", "documented_unknown": (), "temporal": "baseline_static_main_table"},
    {"name": "metastatic_location_slot_3", "source_column": "METALOC3", "family": "M", "documented_unknown": (), "temporal": "baseline_static_main_table"},
    {"name": "metastatic_location_slot_4", "source_column": "METALOC4", "family": "M", "documented_unknown": (), "temporal": "baseline_static_main_table"},
    {"name": "metastatic_location_slot_5", "source_column": "METALOC5", "family": "M", "documented_unknown": (), "temporal": "baseline_static_main_table"},
    {"name": "metastatic_location_slot_6", "source_column": "METALOC6", "family": "M", "documented_unknown": (), "temporal": "baseline_static_main_table"},
    {"name": "therapy_class_serd", "source_column": "THERAPY1", "family": "T", "documented_unknown": (), "temporal": "baseline_static_main_table"},
    {"name": "therapy_class_nsai", "source_column": "THERAPY2", "family": "T", "documented_unknown": (), "temporal": "baseline_static_main_table"},
    {"name": "therapy_class_sai", "source_column": "THERAPY3", "family": "T", "documented_unknown": (), "temporal": "baseline_static_main_table"},
    {"name": "therapy_class_chemotherapy", "source_column": "THERAPY4", "family": "T", "documented_unknown": (), "temporal": "baseline_static_main_table"},
    {"name": "stage_initial", "source_column": "STAGEINIT", "family": "S", "documented_unknown": (), "temporal": "baseline_static_main_table"},
    {"name": "stage_baseline", "source_column": "STAGEBSL", "family": "S", "documented_unknown": (), "temporal": "baseline_static_main_table"},
    {"name": "age_group", "source_column": "AGEGROUP", "family": "additional", "documented_unknown": (), "temporal": "baseline_static_main_table"},
    {"name": "histologic_grade", "source_column": "HISTGRAD", "family": "additional", "documented_unknown": ("99",), "temporal": "baseline_static_main_table"},
    {"name": "menopausal_status", "source_column": "MENOSTAT", "family": "additional", "documented_unknown": (), "temporal": "baseline_static_main_table"},
    {"name": "ecog_baseline", "source_column": "ECOG_BASELINE_DERIVED", "family": "additional", "documented_unknown": (), "temporal": "baseline_latest_patient_day_le_0_unique_value"},
)
FIELD_NAMES = tuple(spec["name"] for spec in FIELD_SPECS)
FIELD_FAMILY = {spec["name"]: spec["family"] for spec in FIELD_SPECS}
FIELD_UNKNOWN = {spec["name"]: tuple(spec["documented_unknown"]) for spec in FIELD_SPECS}

STRESS_BLANK_COLUMNS = {
    "M21_S_RECEPTOR_UNKNOWN": ("RECSTATUS1", "RECSTATUS2", "RECSTATUS3"),
    "M21_S_METASTATIC_UNKNOWN": ("METALOC1", "METALOC2", "METALOC3", "METALOC4", "METALOC5", "METALOC6"),
    "M21_S_THERAPY_UNKNOWN": ("THERAPY1", "THERAPY2", "THERAPY3", "THERAPY4"),
    "M21_S_STAGE_HISTORY_UNKNOWN": ("STAGEINIT", "STAGEBSL"),
}

EXPECTED_K03_REFERENCE = {
    "clean_primary": 0.6499275292421289,
    "repeat_2027_primary": 0.6565124612100831,
    "repeat_2028_primary": 0.6509086630280919,
    "repeat_2029_primary": 0.6423614634882118,
    "worst_frozen_scenario": "S05d_longitudinal_absent",
    "worst_frozen_primary": 0.6422227588859797,
    "mean_frozen_primary": 0.6471854836313950,
    "worst_schedule_scenario": "SCHED_EARLY_FOLLOWUP_RETAINED",
    "worst_schedule_primary": 0.6458949201631937,
    "mean_schedule_primary": 0.6481294850005804,
    "component_a_standalone_primary": 0.6428796863725658,
    "component_b_standalone_primary": 0.6411423820917677,
    "component_c_standalone_primary": 0.6299027104698656,
    "component_c_raw_standalone_primary": 0.6298508369705311,
    "pair_instances_15fold_total": 183536,
    "event_event_pair_instances": 78758,
    "event_censor_pair_instances": 104778,
    "within_initial_stage_iv_pairs": 22228,
    "within_initial_stage_below_iv_pairs": 67011,
    "cross_initial_stage_supported_pairs": 77541,
    "initial_stage_unclassified_pairs": 16756,
    "initial_stage_missing_supported_pairs": 16385,
    "initial_stage_both_missing_pairs": 371,
    "m20_erratum_invariant_scenarios": [
        "S01", "S04", "M12C_S_TOX_DETAIL_UNAVAILABLE",
        "M12C_S_TOXICITY_ABSENT", "M12C_S_MH_DETAIL_ABSENT", "M12C_S_CM_DETAIL_ABSENT",
    ],
    "m20_erratum_e0_prior_sequence_primary": 0.6494078236052822,
    "m20_erratum_e0_prior_modalities_primary": 0.6468909406813732,
}

EXPECTED_REPRESENTATION_SETTINGS = {
    "rare_category_support_min": 20,
    "tuple_support_min": 20,
    "mca_dimension": 4,
    "nmf_factors": 4,
    "lca_classes": 4,
    "masked_latent_dimension": 4,
}


class M21ConfigError(ValueError):
    """Invalid locked M21 configuration."""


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
        raise M21ConfigError(f"{where}.{key} mismatch: {mapping.get(key)!r} != {expected!r}")


def validate_m21_config(config: Mapping[str, Any]) -> None:
    if not isinstance(config, Mapping):
        raise M21ConfigError("M21 config must be a JSON object")
    _require(config, "schema_version", M21_CONFIG_SCHEMA, "M21")
    _require(config, "config_version", M21_CONFIG_VERSION, "M21")
    _require(config, "milestone", M21_MILESTONE, "M21")
    _require(config, "starting_checkpoint", M21_STARTING_CHECKPOINT, "M21")
    _require(config, "accepted_previous_status", M21_PREVIOUS_STATUS, "M21")
    scope = config["scope_and_constraints"]
    for key in (
        "cpu_only", "no_gpu_or_cuda", "no_torch_or_tensorflow", "no_new_dependencies",
        "allowed_packages_only_stdlib_numpy_pandas_scipy_xgboost", "preserve_existing_environments",
        "preserve_adr_057_adr_058_adr_075", "kaggle_install_dependencies_empty",
        "no_network_downloads", "no_external_datasets_or_pretrained_assets",
        "no_external_communications", "no_public_notebook_execution", "no_leaderboard_optimization",
        "frozen_development_partition_only", "confirmation_partition_unavailable",
        "no_full_1146_diagnostic_or_refit", "no_hidden_test_access", "no_notebook_generation",
        "no_kaggle_execution", "no_submission", "no_automatic_candidate_promotion",
        "no_historical_branch_reopening", "no_modification_of_k03_or_k04_1a",
        "no_scientific_changes_to_historical_artifacts", "no_outcome_dependent_representation_construction",
        "no_transductive_representations", "no_validation_derived_vocabularies_frequencies_centering_or_normalization",
        "no_new_acquisition_sensitive_or_technical_predictors",
        "no_mapping_of_masked_slots_to_named_identities",
        "no_treatment_recommendations", "no_target_encoding", "no_supervised_embedding_learning",
        "no_hyperparameter_seed_dimension_or_weight_search", "no_adaptive_candidate_expansion",
        "no_changes_to_accepted_survival_objectives",
        "committed_reports_aggregate_only_no_patient_identifiers",
        "patient_level_artifacts_only_in_ignored_artifacts_m21",
    ):
        if scope.get(key) is not True:
            raise M21ConfigError(f"scope_and_constraints flag must be true: {key}")
    if int(scope.get("development_patients", -1)) != 974 or int(scope.get("development_events", -1)) != 515 or int(scope.get("development_censored", -1)) != 459:
        raise M21ConfigError("Development population counts mismatch")
    if scope.get("development_membership_sha256") != "f99c6515f5000e2e1153e25591063e1bb707816d609e7ea617552d9610cfa122":
        raise M21ConfigError("Development membership hash mismatch")
    if config.get("date") != REPORT_DATE:
        raise M21ConfigError("M21 date mismatch")

    validation = config["validation"]
    _require(validation, "development_partition_size", 974, "validation")
    _require(validation, "confirmation_partition_size", 172, "validation")
    _require(validation, "confirmation_partition_used_for_modeling", False, "validation")
    _require(validation, "outer_folds", 15, "validation")
    _require(validation, "repeat_seeds", [2027, 2028, 2029], "validation")

    ref = config["reference_k03"]
    _require(ref, "config_sha256", "70aac62b4a7507f532947a57d4e9ef21f437fa6961eee663ba447368ba091ff4", "reference_k03")
    _require(ref, "m7_experiment_fingerprint", "33d263d3d59c027dbdb6e7a5fbdfab517ceeae0d5851f2de7a85a1807dbe2fb5", "reference_k03")
    _require(ref, "expected_component_checkpoints", 45, "reference_k03")
    _require(ref, "expected_schedule_caches", 15, "reference_k03")
    m12c = config["m12c_reference"]
    _require(m12c, "config_sha256", "81cc9e82f2facb592606adefafcca5fbb04ecff446f8e8f1fde541bc3830cb40", "m12c_reference")
    _require(m12c, "feature_manifest_sha256", "6aed214528c5f3deaa5a0d51d37bc07049fe455e96be4d91fde7d604c2c5a9a7", "m12c_reference")

    rep = config["representation_specifications"]
    _require(rep, "rare_category_support_min", 20, "representation_specifications")
    _require(rep, "tuple_support_min", 20, "representation_specifications")
    _require(rep["mca"], "dimension", 4, "mca")
    _require(rep["nmf"], "factors", 4, "nmf")
    _require(rep["lca"], "classes", 4, "lca")
    _require(rep["masked_reconstruction"], "latent_dimension", 4, "masked_reconstruction")

    panel = config["panel"]
    if tuple(panel["ranker_ids"]) != RANKER_ORDER or len(panel["ranker_ids"]) != 11:
        raise M21ConfigError("Ranker panel mismatch")
    if tuple(panel["ensemble_ids"]) != ENSEMBLE_ORDER or len(panel["ensemble_ids"]) != 12:
        raise M21ConfigError("Ensemble panel mismatch")
    if tuple(panel["tree_control_ids"]) != TREE_CONTROL_IDS:
        raise M21ConfigError("Tree control panel mismatch")
    if int(panel["total_evaluation_rows"]) != 25:
        raise M21ConfigError("M21 panel must contain 25 rows")
    _require(panel, "ensemble_tree1_id", "ENS_TREE1", "panel")

    surv = config["survival_contract"]
    _require(surv, "objective", "uniform_pairwise_logistic_ranking", "survival_contract")
    _require(surv, "l2", 1.0, "survival_contract")
    _require(surv, "max_iter", 400, "survival_contract")
    _require(surv, "pair_weighting", "uniform_no_m20_weighting", "survival_contract")

    lists = config["scenario_lists"]
    if tuple(lists["frozen_robustness_13"]) != FROZEN_ROBUSTNESS_SCENARIOS:
        raise M21ConfigError("Frozen robustness scenarios mismatch")
    if tuple(lists["m12c_feature_block_6"]) != M12C_FEATURE_BLOCK_SCENARIOS:
        raise M21ConfigError("M12C feature-block scenarios mismatch")
    if tuple(lists["schedule_7"]) != FROZEN_SCHEDULE_SCENARIOS:
        raise M21ConfigError("Schedule scenarios mismatch")
    if tuple(lists["m21_representation_4"]) != M21_REPRESENTATION_STRESSES:
        raise M21ConfigError("M21 representation stresses mismatch")
    if tuple(lists["all_30"]) != ALL_SCENARIOS:
        raise M21ConfigError("All 30 scenario list mismatch")

    rules = config["decision_rules"]
    _require(rules, "frozen_before_survival_evaluation", True, "decision_rules")
    _require(rules["mechanism_qualification"], "clean_primary_delta_min", 0.001, "decision_rules")
    _require(rules["mechanism_qualification"], "minimum_nonnegative_folds", 9, "decision_rules")
    _require(rules["mechanism_qualification"], "minimum_positive_repeat_deltas", 2, "decision_rules")
    _require(rules["mechanism_qualification"], "worst_frozen_score_delta_min", -0.003, "decision_rules")
    _require(rules["mechanism_qualification"], "mean_frozen_score_delta_min", -0.001, "decision_rules")
    _require(rules["mechanism_qualification"], "mean_schedule_score_delta_min", -0.001, "decision_rules")
    _require(rules["mechanism_qualification"], "require_positive_vs_svd4_for_c07_c10", True, "decision_rules")
    _require(rules["mechanism_qualification"], "require_positive_vs_random4_for_c07_c10", True, "decision_rules")
    _require(rules["targeted_h2_assessment"], "overall_delta_min", 0.001, "decision_rules")
    _require(rules["targeted_h2_assessment"], "within_stage_delta_min", 0.003, "decision_rules")
    ra = rules["ensemble_route_a"]
    for k, v in {
        "clean_primary_delta_min": 0.003, "minimum_nonnegative_folds": 9,
        "minimum_positive_repeat_deltas": 2, "worst_frozen_score_delta_min": -0.002,
        "mean_frozen_score_delta_min": -0.001, "worst_schedule_score_delta_min": -0.002,
        "mean_schedule_score_delta_min": -0.001, "worst_m21_stress_score_delta_min": -0.005,
    }.items():
        _require(ra, k, v, "ensemble_route_a")
    rb = rules["ensemble_route_b"]
    for k, v in {
        "worst_frozen_score_delta_min": 0.005, "clean_primary_delta_min": -0.001,
        "mean_frozen_score_delta_min": 0.0, "worst_schedule_score_delta_min": -0.002,
        "mean_schedule_score_delta_min": -0.001, "worst_m21_stress_score_delta_min": -0.005,
    }.items():
        _require(rb, k, v, "ensemble_route_b")
    _require(rules, "no_threshold_weakening_after_results", True, "decision_rules")

    boot = config["bootstrap"]
    _require(boot, "resamples", 2000, "bootstrap")
    _require(boot, "seed", 3201, "bootstrap")
    _require(boot, "fixed_oof", True, "bootstrap")


def load_m21_config(path: str | Path = M21_CONFIG_PATH) -> tuple[dict[str, Any], str]:
    p = Path(path)
    if not p.is_file():
        raise M21ConfigError(f"M21 config not found: {p}")
    raw = p.read_bytes()
    try:
        config = json.loads(raw.decode("utf-8"))
    except json.JSONDecodeError as exc:
        raise M21ConfigError(f"M21 config is not valid JSON: {p}") from exc
    validate_m21_config(config)
    return config, sha256_bytes(raw)


def config_fingerprint(config_sha: str, starting_checkpoint: str = M21_STARTING_CHECKPOINT) -> str:
    return sha256_text(f"{config_sha}|{starting_checkpoint}")

"""Locked M24B configuration contract, constants and shared helpers."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any, Mapping

M24B_CONFIG_PATH = "configs/m24b_distributionally_robust_survival.json"
M24B_CONFIG_SCHEMA = "m24b-distributionally-robust-survival-config-v1"
M24B_CONFIG_VERSION = "1"
M24B_MILESTONE = "M24B"
M24B_STARTING_CHECKPOINT = "df9a058b1abdbf5d749ffb45726f1a7ebc9b2258"
M24B_IMPLEMENTATION_VERSION = "m24b-distributionally-robust-survival-v1"
M24B_REPORT_DATE = "2026-12-28"
PRIVATE_ARTIFACTS_ROOT = "artifacts/m24b"

# Frozen historical M23 reference.
M23_CONFIG_PATH = "configs/m23_score_normalization_integration.json"
M23_CONFIG_SHA256 = "8e22ad3c095460a2df9a7bfcb311987ddbe81a38aa1d828b939802cde6a8f0eb"
M23_EXPECTED_FINGERPRINT = "bd93c7ed3d7d9e3b21be35b6c14247ac2207a546d04f3e41435d797516d97a16"
M23_CHECKPOINT_ROOT = "artifacts/m23/m23-bd93c7ed3d7d9e3b"
M21_1_CONFIG_PATH = "configs/m21_1_regularization_decomposition.json"
M21_1_CONFIG_SHA256 = "e9ce7aa5db030d7d75e082df95b9e81e2089999904ebdef83b5bf4b202712259"
M21_1_EXPECTED_FINGERPRINT = "acdf9e86ba6ad952caffdbc5532980f17fb8572c4ef7e5d1ed3730b441064d38"
M21_1_CHECKPOINT_ROOT = "artifacts/m21_1/m21_1-acdf9e86ba6ad952"
M22_CONFIG_PATH = "configs/m22_prevalence_aware_toxicity.json"
M22_CONFIG_SHA256 = "79dbd844286daab185febd9c28bd19fb8a173069696a12205c4d0edaecc6d2a4"
M22_EXPECTED_FINGERPRINT = "8a8d245c069c39cc44e57ffb5903f66d8607155108ab7a9fa3d3e7baa2389fe8"
M22_CHECKPOINT_ROOT = "artifacts/m22/m22-8a8d245c069c39cc"
M7_CHECKPOINT_ROOT = "artifacts/m7/m7-33d263d3d59c027d"
M7_EXPECTED_FINGERPRINT = "33d263d3d59c027dbdb6e7a5fbdfab517ceeae0d5851f2de7a85a1807dbe2fb5"
M19_INNER_ROOT = "artifacts/m19/m19-00df68384f362e2f"
M19_CONFIG_SHA256 = "cacde515eed9012fef18b4c4e7d9804b5f2a8b84f4d17b2b3000ab09c66853ab"
M19_EXPECTED_FINGERPRINT = "00df68384f362e2feaa018667aaa2f9a2eb263090f039d1f272ec4b3066bbb58"
M8C_CONFIG_PATH = "configs/m8c_clinical_domain_generalization.json"
M8C_CONFIG_SHA256 = "20886b311dfe62b133ba1c9b075977c17364bfdab70ea7235d7e62010ff0c17a"
M21_CONFIG_PATH = "configs/m21_anonymous_phenotype_learning.json"
M21_CONFIG_SHA256 = "3de769e135401355dfd6a63c2677ee9b9c6f7f0ceffb988dc9757b60aeb0c96a"
M21_EXPECTED_FINGERPRINT = "99d691517abb7aed30a0b9e2fc0f1b32dad546b32e7679fe71d8174d5dad6da0"

# Reference targets.
EXPECTED_REFERENCES = {
    "K03_clean_primary": 0.6499275292421289,
    "K03_worst_frozen": 0.6422227588859797,
    "K03_mean_frozen": 0.647185483631395,
    "K03_worst_schedule": 0.6458949201631937,
    "K03_mean_schedule": 0.6481294850005713,
    "V4_N08_clean_primary": 0.6522793713904805,
    "V4_N08_delta_vs_K03": 0.0023518421483516,
    "V4_N08_worst_frozen_delta": 0.0042050042067517,
    "V4_N08_mean_frozen_delta": 0.0028320510328155,
    "V4_N08_worst_schedule_delta": 0.0038397130277932,
    "V4_N08_mean_schedule_delta": 0.0026511420042955,
    "V0_N08_clean_primary": 0.6512091611449796,
    "V4_N07_clean_primary": 0.6524739556571552,
}

# Historical scenario groups (36).
FROZEN_ROBUSTNESS_SCENARIOS = (
    "S01", "S02_75pct", "S02_50pct", "S04", "S05a_ecg_absent",
    "S05b_qol_absent", "S05c_ecg_and_qol_absent", "S05d_longitudinal_absent",
    "S05e_prior_history_absent", "S03_input_ablation",
    "K01_S_ECOG_DROPOUT", "K01_S_ECOG_BASELINE_ONLY", "K01_S_ECOG_FOLLOWUP_ONLY",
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
TOXICITY_SPECIFIC_SCENARIOS = (
    "T01_CTC_DETAIL_ABSENT", "T02_SAE_DETAIL_ABSENT", "T03_SOC_ONLY",
    "T04_HLG_ONLY", "T05_RARE_DETAIL_PRUNED", "T06_DETERMINISTIC_DETAIL_THINNING",
)
HISTORICAL_36_SCENARIOS = (
    FROZEN_ROBUSTNESS_SCENARIOS + M12C_FEATURE_BLOCK_SCENARIOS
    + FROZEN_SCHEDULE_SCENARIOS + M21_REPRESENTATION_STRESSES
    + TOXICITY_SPECIFIC_SCENARIOS
)
assert len(HISTORICAL_36_SCENARIOS) == 36

# New held-out shift scenarios (never used in H7 training).
HELDOUT_SHIFT_SCENARIOS = (
    "HO01_HISTORICAL_TIMING_UNCERTAINTY",
    "HO02_COMBINED_TEMPORAL_UNCERTAINTY",
    "HO03_EARLY_OBSERVATION_CONCENTRATION",
    "HO04_LATE_OBSERVATION_CONCENTRATION",
    "HO05_SIMPLIFIED_TRIAL_LIKE_DOCUMENTATION",
    "HO06_SPARSE_FOLLOWUP_COMBINATION",
    "HO07_TOXICITY_LONGITUDINAL_REDUCTION",
    "HO08_EARLY_HISTORY_MODALITY_DISRUPTION",
)
assert len(HELDOUT_SHIFT_SCENARIOS) == 8
ALL_STRESS_SCENARIOS = HISTORICAL_36_SCENARIOS + HELDOUT_SHIFT_SCENARIOS
SCENARIO_ORDER_ALL = ("clean",) + ALL_STRESS_SCENARIOS
assert len(ALL_STRESS_SCENARIOS) == 44

# H7 training views (never used as held-out validation shifts).
TRAINING_VIEWS = (
    "TR01_REDUCED_LONGITUDINAL_OBSERVATION",
    "TR02_REDUCED_HISTORICAL_DOCUMENTATION",
    "TR03_REDUCED_SUPPLEMENTARY_CLINICAL_DETAIL",
)

# H6/H7/H8 fixed constants.
H6_ALPHA = 0.25
H6_TAU = 0.05
H6_LAMBDA_DISPERSION = 0.5
H7_LAMBDA_CONSISTENCY = 0.10
H6_TRAINING_PERMUTATION_SEED = 24121
H7_MISALIGNED_PERMUTATION_SEED = 24122
H8_LOW_MARGIN_THRESHOLD = 0.10
H8_LOW_MARGIN_WEIGHT = 1.5
H8_OTHER_WEIGHT = 1.0

# Regularizer/model fitting constants (accepted M6/M21.1).
L2_LOCKED = 1.0
SOLVER_OPTIONS = {"max_iter": 400, "ftol": 1e-13, "gtol": 1e-8, "maxls": 50}

BOOTSTRAP_RESAMPLES = 2000
BOOTSTRAP_SEED = 3201
BOOTSTRAP_CHUNK_SIZE = 100

# Training family and held-out descriptive family.
TRAINING_DOMAIN_AXES = ("D01_baseline_ecog", "D02_initial_stage", "D03_age_group", "D04_metastatic_burden")
HELDOUT_DOMAIN_AXES = ("D05_prior_treatment_history", "D06_documented_toxicity_burden")
TRAINING_DOMAINS = (
    "D01_ECOG_0", "D01_ECOG_1", "D01_ECOG_GE2",
    "D02_STAGE_IV", "D02_STAGE_BELOW_IV",
    "D03_AGE_UNDER_70", "D03_AGE_70_OR_OLDER",
    "D04_SITE_COUNT_LOW_LE2", "D04_SITE_COUNT_HIGH_GE3",
)
HELDOUT_DOMAINS = (
    "D05_PRIOR_HISTORY_DOCUMENTED",
    "D05_NO_PRIOR_HISTORY_RECORD",
    "D06_CTC_POSITIVE",
    "D06_CTC_ZERO",
)
UNKNOWN_DOMAIN_CATEGORIES = (
    "D01_ECOG_UNKNOWN", "D02_STAGE_UNKNOWN", "D03_AGE_UNKNOWN",
    "D04_SITE_COUNT_UNKNOWN", "D05_PRIOR_TIMING_UNKNOWN", "D06_CTC_MISSING",
)
ALL_DECLARED_DOMAINS = TRAINING_DOMAINS + HELDOUT_DOMAINS

TRAINING_DOMAIN_ELIGIBILITY = {
    "n_patients_min": 60,
    "events_min": 20,
    "censored_min": 20,
    "comparable_pairs_min": 100,
}
M8C_ADEQUACY_RULE = {
    "n_patients_min": 50,
    "events_min": 20,
    "censored_min": 15,
    "comparable_pairs_min": 100,
}

REFERENCE_PANEL = (
    {"id": "R00_K03", "group": "R", "role": "reference_k03", "architecture": "V0_N00",
     "components": ["A0", "B0", "C0"], "normalization": "N00", "parent": None},
    {"id": "R01_V4_N08", "group": "R", "role": "primary_experimental_reference", "architecture": "V4_N08",
     "components": ["A0", "B2", "C7"], "normalization": "N08", "parent": None},
    {"id": "R02_V0_N08", "group": "R", "role": "variance_normalized_reference", "architecture": "V0_N08",
     "components": ["A0", "B0", "C0"], "normalization": "N08", "parent": None},
    {"id": "R03_V4_N07", "group": "R", "role": "clean_performance_reference", "architecture": "V4_N07",
     "components": ["A0", "B2", "C7"], "normalization": "N07", "parent": None},
)
EXPERIMENTAL_PANEL = (
    {"id": "K01_GROUP_DRO", "group": "K", "role": "genuine_h6a_mechanism", "parent": "R00_K03",
     "architecture": "V0_N00", "components": ["A0", "B0", "C0_H6A"], "normalization": "N00",
     "negative_control": None, "primary": False},
    {"id": "K02_CONSISTENCY", "group": "K", "role": "genuine_h7_mechanism", "parent": "R00_K03",
     "architecture": "V0_N00", "components": ["A0", "B0", "C0_H7"], "normalization": "N00",
     "negative_control": None, "primary": False},
    {"id": "V01_GROUP_DRO", "group": "V", "role": "genuine_h6a_mechanism", "parent": "R01_V4_N08",
     "architecture": "V4_N08", "components": ["A0", "B2", "C7_H6A"], "normalization": "N08",
     "negative_control": "V05_GROUP_DRO_PERMUTED", "primary": False},
    {"id": "V02_GROUP_DISPERSION", "group": "V", "role": "secondary_h6b_mechanism_no_dedicated_permutation_control",
     "parent": "R01_V4_N08", "architecture": "V4_N08", "components": ["A0", "B2", "C7_H6B"],
     "normalization": "N08", "negative_control": None, "primary": False},
    {"id": "V03_CONSISTENCY", "group": "V", "role": "genuine_h7_mechanism", "parent": "R01_V4_N08",
     "architecture": "V4_N08", "components": ["A0", "B2", "C7_H7"], "normalization": "N08",
     "negative_control": "V06_CONSISTENCY_MISALIGNED", "primary": False},
    {"id": "V04_GROUP_DRO_CONSISTENCY", "group": "V", "role": "primary_combined_h6a_h7_candidate",
     "parent": "R01_V4_N08", "architecture": "V4_N08", "components": ["A0", "B2", "C7_H6A_H7"],
     "normalization": "N08", "negative_control": None, "primary": True},
    {"id": "V05_GROUP_DRO_PERMUTED", "group": "V", "role": "h6a_negative_control_permuted_training_domains",
     "parent": "R01_V4_N08", "architecture": "V4_N08", "components": ["A0", "B2", "C7_H6A_PERMUTED"],
     "normalization": "N08", "negative_control": None, "primary": False, "negative_control_role": True},
    {"id": "V06_CONSISTENCY_MISALIGNED", "group": "V", "role": "h7_negative_control_misaligned_transformed_views",
     "parent": "R01_V4_N08", "architecture": "V4_N08", "components": ["A0", "B2", "C7_H7_MISALIGNED"],
     "normalization": "N08", "negative_control": None, "primary": False, "negative_control_role": True},
    {"id": "V07_DIFFICULT_PAIR", "group": "V", "role": "conditional_h8_difficulty_weighted_ranker_secondary",
     "parent": "R01_V4_N08", "architecture": "V4_N08", "components": ["A0", "B2", "C7_H8"],
     "normalization": "N08", "negative_control": None, "primary": False},
)
CANDIDATE_PANEL = list(REFERENCE_PANEL) + list(EXPERIMENTAL_PANEL)
ALL_CANDIDATE_IDS = tuple(e["id"] for e in CANDIDATE_PANEL)
GENUINE_IDS = (
    "K01_GROUP_DRO", "K02_CONSISTENCY", "V01_GROUP_DRO", "V02_GROUP_DISPERSION",
    "V03_CONSISTENCY", "V04_GROUP_DRO_CONSISTENCY", "V07_DIFFICULT_PAIR",
)
NEGATIVE_CONTROL_IDS = ("V05_GROUP_DRO_PERMUTED", "V06_CONSISTENCY_MISALIGNED")
REFERENCE_IDS = ("R00_K03", "R01_V4_N08", "R02_V0_N08", "R03_V4_N07")

MANDATORY_COMPARISONS = (
    ("K01_GROUP_DRO", "R00_K03"), ("K02_CONSISTENCY", "R00_K03"),
    ("V01_GROUP_DRO", "R01_V4_N08"), ("V02_GROUP_DISPERSION", "R01_V4_N08"),
    ("V03_CONSISTENCY", "R01_V4_N08"), ("V04_GROUP_DRO_CONSISTENCY", "R01_V4_N08"),
    ("V07_DIFFICULT_PAIR", "R01_V4_N08"),
    ("V01_GROUP_DRO", "R00_K03"), ("V02_GROUP_DISPERSION", "R00_K03"),
    ("V03_CONSISTENCY", "R00_K03"), ("V04_GROUP_DRO_CONSISTENCY", "R00_K03"),
    ("V05_GROUP_DRO_PERMUTED", "R00_K03"), ("V06_CONSISTENCY_MISALIGNED", "R00_K03"),
    ("V07_DIFFICULT_PAIR", "R00_K03"),
    ("V01_GROUP_DRO", "V05_GROUP_DRO_PERMUTED"),
    ("V03_CONSISTENCY", "V06_CONSISTENCY_MISALIGNED"),
    ("V04_GROUP_DRO_CONSISTENCY", "V01_GROUP_DRO"),
    ("V04_GROUP_DRO_CONSISTENCY", "V03_CONSISTENCY"),
)
FACTORIAL_INTERACTION_NAME = "V04_factorial_interaction"
FACTORIAL_INTERACTION_TERMS = (
    ("V04_GROUP_DRO_CONSISTENCY", 1.0), ("V01_GROUP_DRO", -1.0),
    ("V03_CONSISTENCY", -1.0), ("R01_V4_N08", 1.0),
)

# Predeclared thresholds (17).
H6_MECHANISM = {
    "clean_delta_vs_parent_min": -0.001,
    "mean_heldout_shift_delta_vs_parent_min": 0.0015,
    "worst_heldout_shift_delta_vs_parent_min": 0.002,
    "worst_frozen_delta_vs_parent_min": -0.001,
    "mean_schedule_delta_vs_parent_min": -0.001,
    "bottom_three_eligible_domain_mean_delta_min": 0.001,
    "cross_group_discrimination_degradation_max_abs": 0.002,
    "v01_mean_heldout_contrast_vs_v05_min": 0.001,
}
H7_MECHANISM = {
    "clean_delta_vs_parent_min": -0.001,
    "mean_heldout_shift_delta_vs_parent_min": 0.0015,
    "worst_heldout_shift_delta_vs_parent_min": 0.002,
    "worst_frozen_delta_vs_parent_min": -0.001,
    "mean_schedule_delta_vs_parent_min": -0.001,
    "mean_raw_score_instability_reduction_min_fraction": 0.10,
    "candidate_raw_score_sd_ratio_vs_parent_min": 0.75,
    "v03_mean_heldout_performance_vs_v06_min": 0.001,
}
ROUTE_A = {
    "clean_delta_vs_k03_min": 0.003,
    "clean_delta_vs_parent_min": 0.001,
    "nonnegative_folds_vs_k03_min": 9,
    "positive_repeat_means_vs_k03_min": 2,
    "worst_frozen_delta_vs_k03_min": -0.002,
    "mean_frozen_delta_vs_k03_min": -0.001,
    "worst_schedule_delta_vs_k03_min": -0.002,
    "mean_schedule_delta_vs_k03_min": -0.001,
    "worst_heldout_shift_delta_vs_k03_min": -0.002,
    "mean_heldout_shift_delta_vs_k03_min": -0.001,
}
ROUTE_B = {
    "worst_frozen_delta_vs_k03_min": 0.005,
    "worst_heldout_shift_delta_vs_k03_min": 0.003,
    "mean_heldout_shift_delta_vs_k03_min": 0.002,
    "mean_heldout_shift_delta_vs_parent_min": 0.001,
    "clean_delta_vs_k03_min": -0.001,
    "clean_delta_vs_parent_min": -0.001,
    "mean_frozen_delta_vs_k03_min": 0.002,
    "worst_schedule_delta_vs_k03_min": -0.002,
    "mean_schedule_delta_vs_k03_min": -0.001,
}
DIAGNOSTIC_IMPROVEMENT_RULE = {
    "heldout_mean_delta_vs_parent_positive_min": 0.001,
    "positive_repeat_heldout_deltas_min": 2,
    "h7_relative_instability_reduction_min_fraction": 0.0,
    "h7_requires_all_15_folds_positive": True,
    "h7_requires_all_3_repeat_means_positive": True,
    "h7_candidate_component_sd_ratio_min": 0.75,
    "no_score_collapse_required": True,
    "no_mechanism_or_route_qualifies_required": True,
}
PRINCIPAL_STATUSES = (
    "M24B_ENSEMBLE_RESEARCH_ROUTE_PASSED",
    "M24B_ROBUST_TRAINING_MECHANISM_PROMISING",
    "M24B_DIAGNOSTIC_IMPROVEMENT_ONLY",
    "M24B_NEGATIVE_SCREENING_RESULT",
    "M24B_INSUFFICIENT_DOMAIN_SUPPORT",
    "M24B_BLOCKED",
)

H8_NOVELTY_CLASSIFICATION = "PARTIALLY_DISTINCT"
H8_ACTIVATED = True


class M24BConfigError(ValueError):
    """Invalid locked M24B configuration."""


def sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def sha256_text(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def sha256_file(path: str | Path) -> str:
    h = hashlib.sha256()
    with Path(path).open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def canonical_json(payload: Any) -> str:
    return json.dumps(payload, indent=2, sort_keys=True, allow_nan=False) + "\n"


def compact_canonical_json(payload: Any) -> str:
    return json.dumps(payload, sort_keys=True, separators=(",", ":"), allow_nan=False)


def config_fingerprint(config_sha: str, starting_checkpoint: str = M24B_STARTING_CHECKPOINT) -> str:
    return sha256_text(f"{config_sha}|{starting_checkpoint}")


def validate_m24b_config(config: Mapping[str, Any]) -> None:
    if not isinstance(config, Mapping):
        raise M24BConfigError("M24B config must be a JSON object")
    checks = {
        "schema_version": M24B_CONFIG_SCHEMA,
        "config_version": M24B_CONFIG_VERSION,
        "milestone": M24B_MILESTONE,
        "starting_checkpoint": M24B_STARTING_CHECKPOINT,
        "date": M24B_REPORT_DATE,
    }
    for k, v in checks.items():
        if config.get(k) != v:
            raise M24BConfigError(f"M24B config {k} mismatch: {config.get(k)!r} != {v!r}")
    panel = config.get("candidate_panel", [])
    if [str(e.get("id")) for e in panel] != list(ALL_CANDIDATE_IDS):
        raise M24BConfigError("M24B candidate panel mismatch")
    if len(panel) != 13:
        raise M24BConfigError("M24B must have 13 locked candidates (H8 activated)")
    if tuple(config.get("scenario_groups", {}).get("heldout_shift_8", [])) != HELDOUT_SHIFT_SCENARIOS:
        raise M24BConfigError("M24B heldout scenario list mismatch")
    if tuple(config.get("scenario_groups", {}).get("historical_36", [])) != HISTORICAL_36_SCENARIOS:
        raise M24BConfigError("M24B historical scenario list mismatch")
    if tuple(config.get("training_views", [])) != TRAINING_VIEWS:
        raise M24BConfigError("M24B training view list mismatch")
    opt = config.get("objectives", {})
    if float(opt.get("h6_alpha", -1)) != H6_ALPHA or float(opt.get("h6_tau", -1)) != H6_TAU:
        raise M24BConfigError("M24B H6-A constants mismatch")
    if float(opt.get("h6_lambda_group", -1)) != H6_LAMBDA_DISPERSION:
        raise M24BConfigError("M24B H6-B constant mismatch")
    if float(opt.get("h7_lambda_consistency", -1)) != H7_LAMBDA_CONSISTENCY:
        raise M24BConfigError("M24B H7 lambda mismatch")
    if int(opt.get("h6_training_permutation_seed", -1)) != H6_TRAINING_PERMUTATION_SEED:
        raise M24BConfigError("M24B H6 permutation seed mismatch")
    if int(opt.get("h7_misaligned_permutation_seed", -1)) != H7_MISALIGNED_PERMUTATION_SEED:
        raise M24BConfigError("M24B H7 misaligned seed mismatch")
    if bool(config.get("h8", {}).get("activated")) is not H8_ACTIVATED:
        raise M24BConfigError("M24B H8 activation mismatch")
    diag = config.get("criteria", {}).get("diagnostic_improvement_rule", {})
    for k, v in DIAGNOSTIC_IMPROVEMENT_RULE.items():
        if diag.get(k) != v:
            raise M24BConfigError(f"M24B diagnostic improvement rule mismatch: {k}")
    scope = config.get("scope_and_constraints", {})
    for k in (
        "cpu_only", "no_gpu_cuda_torch_tensorflow", "no_new_dependencies",
        "preserve_adr_057_adr_058", "kaggle_install_dependencies_empty",
        "no_external_network_or_datasets_or_pretrained_models",
        "no_public_communications_or_disclosure", "no_leaderboard_probing",
        "no_submission", "no_notebook_generation_or_execution", "no_hidden_test_access",
        "no_confirmation_access_or_rescoring", "no_full_data_refit_on_1146",
        "no_automatic_promotion", "no_production_routing", "no_studytpe_predictor",
        "no_masked_code_identity_inference", "no_identifier_or_row_order_features",
        "no_post_day99_information", "no_leaderboard_calibration",
        "no_broad_feature_parameter_seed_weight_search", "no_m25_advancement",
        "frozen_m3_development_partition_only", "all_active_candidates_all_15_outer_folds",
        "aggregate_only_committed_reports", "private_patient_level_artifacts_ignored",
        "preserve_hash_locked_readme_architecture_validation",
    ):
        if scope.get(k) is not True:
            raise M24BConfigError(f"M24B scope flag must be true: {k}")


def load_m24b_config(path: str | Path = M24B_CONFIG_PATH) -> tuple[dict[str, Any], str]:
    p = Path(path)
    if not p.is_file():
        raise M24BConfigError(f"M24B config missing: {p}")
    raw = p.read_bytes()
    cfg = json.loads(raw.decode("utf-8"))
    validate_m24b_config(cfg)
    return cfg, sha256_bytes(raw)


def group_scenarios() -> dict[str, tuple[str, ...]]:
    return {
        "historical_36": HISTORICAL_36_SCENARIOS,
        "frozen_robustness_13": FROZEN_ROBUSTNESS_SCENARIOS,
        "m12c_feature_block_6": M12C_FEATURE_BLOCK_SCENARIOS,
        "schedule_7": FROZEN_SCHEDULE_SCENARIOS,
        "m21_categorical_4": M21_REPRESENTATION_STRESSES,
        "m22_toxicity_6": TOXICITY_SPECIFIC_SCENARIOS,
        "heldout_shift_8": HELDOUT_SHIFT_SCENARIOS,
        "all_44_stresses": ALL_STRESS_SCENARIOS,
    }


def build_config_dict() -> dict[str, Any]:
    return {
        "schema_version": M24B_CONFIG_SCHEMA,
        "config_version": M24B_CONFIG_VERSION,
        "milestone": M24B_MILESTONE,
        "date": M24B_REPORT_DATE,
        "starting_checkpoint": M24B_STARTING_CHECKPOINT,
        "title": "M24B Trial-Oriented Distributionally Robust Survival Learning",
        "accepted_previous_statuses": {
            "M23_1a": "M23.1a CORRECTIONS PASS",
            "M24A": "M24A_NEGATIVE_SCREENING_RESULT",
        },
        "implementation_version": M24B_IMPLEMENTATION_VERSION,
        "scope_and_constraints": {
            "cpu_only": True,
            "no_gpu_cuda_torch_tensorflow": True,
            "no_new_dependencies": True,
            "preserve_adr_057_adr_058": True,
            "kaggle_install_dependencies_empty": True,
            "no_external_network_or_datasets_or_pretrained_models": True,
            "no_public_communications_or_disclosure": True,
            "no_leaderboard_probing": True,
            "no_submission": True,
            "no_notebook_generation_or_execution": True,
            "no_hidden_test_access": True,
            "no_confirmation_access_or_rescoring": True,
            "no_full_data_refit_on_1146": True,
            "no_automatic_promotion": True,
            "no_production_routing": True,
            "no_studytpe_predictor": True,
            "no_masked_code_identity_inference": True,
            "no_identifier_or_row_order_features": True,
            "no_post_day99_information": True,
            "no_leaderboard_calibration": True,
            "no_broad_feature_parameter_seed_weight_search": True,
            "no_m25_advancement": True,
            "no_qrs_pr_features": True,
            "frozen_m3_development_partition_only": True,
            "development_patients": 974,
            "development_membership_sha256": "f99c6515f5000e2e1153e25591063e1bb707816d609e7ea617552d9610cfa122",
            "all_active_candidates_all_15_outer_folds": True,
            "aggregate_only_committed_reports": True,
            "private_patient_level_artifacts_ignored": True,
            "preserve_hash_locked_readme_architecture_validation": True,
        },
        "reference_contract": {
            "m23_config_path": M23_CONFIG_PATH,
            "m23_config_sha256": M23_CONFIG_SHA256,
            "m23_experiment_fingerprint": M23_EXPECTED_FINGERPRINT,
            "m23_checkpoint_root": M23_CHECKPOINT_ROOT,
            "m21_1_config_path": M21_1_CONFIG_PATH,
            "m21_1_config_sha256": M21_1_CONFIG_SHA256,
            "m21_1_experiment_fingerprint": M21_1_EXPECTED_FINGERPRINT,
            "m21_1_checkpoint_root": M21_1_CHECKPOINT_ROOT,
            "m22_config_path": M22_CONFIG_PATH,
            "m22_config_sha256": M22_CONFIG_SHA256,
            "m22_experiment_fingerprint": M22_EXPECTED_FINGERPRINT,
            "m22_checkpoint_root": M22_CHECKPOINT_ROOT,
            "m7_checkpoint_root": M7_CHECKPOINT_ROOT,
            "m7_experiment_fingerprint": M7_EXPECTED_FINGERPRINT,
            "m19_inner_crossfit_root": M19_INNER_ROOT,
            "m19_inner_crossfit_config_sha256": M19_CONFIG_SHA256,
            "m19_inner_crossfit_fingerprint": M19_EXPECTED_FINGERPRINT,
            "m8c_config_path": M8C_CONFIG_PATH,
            "m8c_config_sha256": M8C_CONFIG_SHA256,
            "m21_config_path": M21_CONFIG_PATH,
            "m21_config_sha256": M21_CONFIG_SHA256,
            "m21_experiment_fingerprint": M21_EXPECTED_FINGERPRINT,
            "expected_references": EXPECTED_REFERENCES,
            "component_definitions": {
                "A0": "accepted K03 XGBoost survival:AFT compact clinical_baseline+ECOG",
                "B0": "accepted K03 XGBoost survival:Cox compact clinical_baseline+ECOG",
                "B2": "accepted M22 B02_BURDEN documented toxicity/SAE burden XGBoost Cox",
                "C0": "accepted M21.1 R00 uniform full-pair linear ranking on F_SHARED_TRANSFER_V2",
                "C7": "accepted M21.1 R07 projected geometry [X, X B] linear ranking",
            },
        },
        "scenario_groups": {k: list(v) for k, v in group_scenarios().items()},
        "training_views": list(TRAINING_VIEWS),
        "heldout_scenario_descriptions": {
            "HO01_HISTORICAL_TIMING_UNCERTAINTY": "M23.1a conservative exclusion of prior rows with unknown start or temporally indeterminate timing",
            "HO02_COMBINED_TEMPORAL_UNCERTAINTY": "M23.1a combined conservative prior timing exclusion and prior response/reason blanking",
            "HO03_EARLY_OBSERVATION_CONCENTRATION": "retain longitudinal monitoring observations through Day 56 only; outcomes and Day-99 population unchanged",
            "HO04_LATE_OBSERVATION_CONCENTRATION": "retain baseline and follow-up observations in Days 57-99 only; remove Days 1-56 follow-up",
            "HO05_SIMPLIFIED_TRIAL_LIKE_DOCUMENTATION": "remove ECG, QoL and prior response/reason detail; retain baseline and eligible ECOG observations",
            "HO06_SPARSE_FOLLOWUP_COMBINATION": "baseline plus at most one follow-up per longitudinal table closest to Day 56; remove prior radiotherapy and surgery",
            "HO07_TOXICITY_LONGITUDINAL_REDUCTION": "remove complete toxicity block using accepted M22/M23 missing-block semantics; longitudinal availability baseline only",
            "HO08_EARLY_HISTORY_MODALITY_DISRUPTION": "HO01 prior-timing exclusion plus complete ECG absence and follow-up ECOG absence",
        },
        "domain_protocol": {
            "training_domain_axes": list(TRAINING_DOMAIN_AXES),
            "heldout_domain_axes": list(HELDOUT_DOMAIN_AXES),
            "training_domains": list(TRAINING_DOMAINS),
            "heldout_domains": list(HELDOUT_DOMAINS),
            "unknown_categories_documented": list(UNKNOWN_DOMAIN_CATEGORIES),
            "training_domain_eligibility": dict(TRAINING_DOMAIN_ELIGIBILITY),
            "m8c_adequacy_rule": dict(M8C_ADEQUACY_RULE),
            "definitions": {
                "D01_ECOG_0": "raw baseline ECOG == 0",
                "D01_ECOG_1": "raw baseline ECOG == 1",
                "D01_ECOG_GE2": "raw baseline ECOG >= 2",
                "D02_STAGE_IV": "STAGEINIT == 8",
                "D02_STAGE_BELOW_IV": "STAGEINIT numeric in 0..7",
                "D03_AGE_UNDER_70": "AGEGROUP in {1,2,3} (<70)",
                "D03_AGE_70_OR_OLDER": "AGEGROUP in {4,5} (>=70)",
                "D04_SITE_COUNT_LOW_LE2": "documented metastatic_site_count <= 2 using masked-slot count semantics",
                "D04_SITE_COUNT_HIGH_GE3": "documented metastatic_site_count >= 3 using masked-slot count semantics",
                "D05_PRIOR_HISTORY_DOCUMENTED": "at least one row in PriorMED/PriorRAD/PriorSUR (documentation proxy)",
                "D05_NO_PRIOR_HISTORY_RECORD": "no rows in PriorMED/PriorRAD/PriorSUR (collection absence, not confirmed clinical absence)",
                "D06_CTC_POSITIVE": "documented observation-window CTCCOUNT > 0 (CTCAE Grade >=3 aggregate semantics)",
                "D06_CTC_ZERO": "documented observation-window CTCCOUNT == 0",
            },
            "unknown_documentation_notes": {
                "D01_ECOG_UNKNOWN": "missing raw baseline ECOG; excluded from D01 groups",
                "D02_STAGE_UNKNOWN": "missing/non-numeric STAGEINIT; excluded from D02 groups",
                "D03_AGE_UNKNOWN": "missing/non-numeric AGEGROUP; excluded from D03 groups",
                "D04_SITE_COUNT_UNKNOWN": "any missing METALOC slot; excluded from D04 groups",
                "D05_PRIOR_TIMING_UNKNOWN": "rows with unknown start or indeterminate timing among prior records; reported separately, not merged into absence",
                "D06_CTC_MISSING": "blank/non-numeric CTCCOUNT; excluded from D06 groups",
            },
            "overlap_policy": "domains overlap clinically and across axes; memberships are not independent studies and are reported with pairwise overlap counts",
        },
        "objectives": {
            "h6_alpha": H6_ALPHA,
            "h6_tau": H6_TAU,
            "h6_lambda_group": H6_LAMBDA_DISPERSION,
            "h7_lambda_consistency": H7_LAMBDA_CONSISTENCY,
            "h6_training_permutation_seed": H6_TRAINING_PERMUTATION_SEED,
            "h7_misaligned_permutation_seed": H7_MISALIGNED_PERMUTATION_SEED,
            "l2": L2_LOCKED,
            "solver": dict(SOLVER_OPTIONS),
            "h6a": "L_total=(1-alpha)*L_global+alpha*tau*log(mean_g exp(L_g/tau))+0.5*l2||w||^2",
            "h6b": "L_total=L_global+lambda_group*mean_g(L_g-mean_gL)^2+0.5*l2||w||^2",
            "h7": "L_total=L_global+lambda_consistency*(1/K)*sum_k mean_i((D_k w)^2)+0.5*l2||w||^2; P=(1/K)*sum_k D_k^T D_k/n",
            "h7_instability_definition": "mean over held-out HO transformations of RMS(raw_C_clean - raw_C_stressed)/SD(raw_C_clean) on validation rows, averaged over folds; candidate-specific dimensionless scale; absolute RMS and clean SD ratio reported separately",
            "minimum_instability_defined_scenarios": list(HELDOUT_SHIFT_SCENARIOS),
            "h8": "pair weights normalized to mean 1: 1.5 for comparable outer-training pairs whose members share the same accepted inner-validation fold and inner-cross-fitted normalized A/B average-score margin < 0.10, otherwise 1.0; C7 design; no outcome/validation leakage",
            "h8_low_margin_threshold": H8_LOW_MARGIN_THRESHOLD,
            "h8_low_margin_weight": H8_LOW_MARGIN_WEIGHT,
            "h8_other_weight": H8_OTHER_WEIGHT,
        },
        "h8": {
            "activated": H8_ACTIVATED,
            "novelty_classification": H8_NOVELTY_CLASSIFICATION,
            "branch": "V07_DIFFICULT_PAIR",
            "historical_equivalence_summary": "Not mathematically equivalent to M20 (outcome-gap/stage strata weighting), M21.2 (within-inner-group pair restriction with A/B offset), M16.2 (degree-balanced weighting), M19B (residual correction around K03 offset) or M15/M18 ensemble weighting. Shares inner-crossfitting concept with M21.2/M19B but uses cross-fitted A/B margin as a bounded difficulty weight on all comparable pairs.",
        },
        "candidate_panel": [dict(e) for e in CANDIDATE_PANEL],
        "mandatory_comparisons": [list(p) for p in MANDATORY_COMPARISONS],
        "factorial_interaction": {
            "name": FACTORIAL_INTERACTION_NAME,
            "definition": "C(V04)-C(V01)-C(V03)+C(R01_V4_N08)",
            "terms": [list(t) for t in FACTORIAL_INTERACTION_TERMS],
            "scenario_scope": ["clean", "frozen_robustness_13", "heldout_shift_8"],
        },
        "criteria": {
            "h6_mechanism": dict(H6_MECHANISM),
            "h7_mechanism": dict(H7_MECHANISM),
            "route_a": dict(ROUTE_A),
            "route_b": dict(ROUTE_B),
            "diagnostic_improvement_rule": dict(DIAGNOSTIC_IMPROVEMENT_RULE),
            "principal_status_priority": list(PRINCIPAL_STATUSES),
            "no_automatic_promotion": True,
            "worst_score_delta_definition": "min_s C_candidate(s) - min_s C_reference(s)",
            "minimum_matched_delta_definition": "min_s [C_candidate(s)-C_reference(s)]",
        },
        "resource_policy": {
            "cpu_only": True,
            "budget_seconds": 3600,
            "target_peak_rss_gib": 2.0,
            "hard_peak_rss_gib": 10.0,
            "thread_environment": {
                "OMP_NUM_THREADS": "1", "MKL_NUM_THREADS": "1", "OPENBLAS_NUM_THREADS": "1",
                "NUMEXPR_NUM_THREADS": "1", "VECLIB_MAXIMUM_THREADS": "1",
            },
            "resumable_checksummed_checkpoints": True,
            "private_artifacts_root": PRIVATE_ARTIFACTS_ROOT,
            "first_outer_fold_probe_required": True,
            "no_scientific_selection_from_probe": True,
        },
        "bootstrap": {
            "resamples": BOOTSTRAP_RESAMPLES, "seed": BOOTSTRAP_SEED, "chunk_size": BOOTSTRAP_CHUNK_SIZE,
            "fixed_oof_predictions": True, "common_weights_all_models_comparisons_repeats": True,
            "accepted_stratification": "frozen M3 event status x five observed-time strata",
            "metric": "within-fold registry Harrell C-index",
        },
        "pair_margin_protocol": {
            "historical_bins": [[0.0, 0.025, "[0,0.025)"], [0.025, 0.05, "[0.025,0.05)"],
                                [0.05, 0.10, "[0.05,0.10)"], [0.10, 0.20, "[0.10,0.20)"],
                                [0.20, 1.0, "[0.20,1.00]"]],
            "margin_definition": "historical K03 A0/B0 training-reference step-ECDF normalized average absolute score margin per comparable pair; fixed for every candidate",
            "low_region_max": 0.10,
            "descriptive_only": True,
        },
        "reporting_contract": {
            "aggregate_only": True,
            "no_patient_identifiers": True,
            "deterministic_canonical_reports": True,
            "config_sha256_and_fingerprint_in_reports": True,
        },
        "expected_deliverables": [
            "configs/m24b_distributionally_robust_survival.json",
            "reports/m24b_novelty_audit.json",
            "reports/m24b_reference_reconstruction.json",
            "reports/m24b_temporal_integrity.json",
            "reports/m24b_population_domain_registry.json",
            "reports/m24b_domain_support_audit.json",
            "reports/m24b_group_dro_specification.json",
            "reports/m24b_group_dro_verification.json",
            "reports/m24b_group_influence.json",
            "reports/m24b_observation_consistency_specification.json",
            "reports/m24b_observation_consistency_verification.json",
            "reports/m24b_consistency_penalty_diagnostics.json",
            "reports/m24b_h8_novelty_decision.json",
            "reports/m24b_objective_verification.json",
            "reports/m24b_training_evaluation_overlap.json",
            "reports/m24b_candidate_comparison.csv",
            "reports/m24b_cv_results.json",
            "reports/m24b_paired_comparisons.json",
            "reports/m24b_robustness_results.json",
            "reports/m24b_schedule_results.json",
            "reports/m24b_heldout_shift_results.json",
            "reports/m24b_domain_generalization.json",
            "reports/m24b_pair_margin_analysis.json",
            "reports/m24b_complementarity.json",
            "reports/m24b_factorial_interaction.json",
            "reports/m24b_primary_scenario_bootstrap.json",
            "reports/m24b_decision_assessment.json",
            "reports/m24b_runtime_resources.json",
            "reports/m24b_protected_evidence_audit.json",
            "reports/M24B_distributionally_robust_survival_learning.md",
        ],
    }

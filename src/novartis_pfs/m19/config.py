"""Locked M19 configuration contract and shared constants.

M19 investigates two narrow, predeclared architectural hypotheses on the
accepted frozen registry development partition only:
  * M19A: asymmetric feature specialization across the accepted K03 components
    (toxicity-coded representation for component B only vs A only vs both),
    preserving families, hyperparameters, equal 1/3 weights and per-component
    training-reference ECDF normalization.
  * M19B: nested cross-fitted pairwise residual risk correction around the fixed
    K03 risk offset (linear and nonlinear regularized corrections on toxicity
    or audited incremental prior-sequence features).

CPU-only, no GPU/new dependencies, no confirmation/hidden-test access, no
full-data refit, no notebook generation/execution or submission.
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any, Mapping

M19_CONFIG_SCHEMA = "m19-asymmetric-residual-survival-config-v1"
M19_CONFIG_VERSION = "1"
M19_MILESTONE = "M19"
M19_STARTING_CHECKPOINT = "330d859c6c9ce67f754fb3294616a0e6ba61f402"
M19_ACCEPTED_PREVIOUS_STATUS = "M18_NO_QUALIFIED_RESEARCH_DIRECTION"
M19_IMPLEMENTATION_VERSION = "m19-asymmetric-residual-v1"
M19_REPORT_SCHEMA = "m19-report-v1"
M19_CHECKPOINT_SCHEMA = "m19-fold-checkpoint-v1"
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
M12C_FEATURE_BLOCK_SCENARIOS = (
    "M12C_S_TOX_DETAIL_UNAVAILABLE",
    "M12C_S_TOXICITY_ABSENT",
    "M12C_S_MH_DETAIL_ABSENT",
    "M12C_S_CM_DETAIL_ABSENT",
    "M12C_S_PRIOR_SEQUENCE_DEGRADED",
    "M12C_S_PRIOR_MODALITIES_UNAVAILABLE",
)
ALL_ROBUSTNESS_SCENARIOS = FROZEN_ROBUSTNESS_SCENARIOS + M12C_FEATURE_BLOCK_SCENARIOS
ALL_SCENARIOS = ALL_ROBUSTNESS_SCENARIOS + FROZEN_SCHEDULE_SCENARIOS

# M19A locked representations and factorial panel.
ORIGINAL_COMPACT = "ORIGINAL_COMPACT"
TOXICITY_CODED = "TOXICITY_CODED"
ORIGINAL_TRANSFER = "ORIGINAL_TRANSFER"
FACTORIAL_COMPONENTS = ("A", "B", "C")
FACTORIAL_PANEL = (
    {
        "candidate_id": "REF_K03",
        "components": {"A": "A_ORIGINAL", "B": "B_ORIGINAL", "C": "C_ORIGINAL"},
        "role": "reference",
    },
    {
        "candidate_id": "M19_A01_BOTH_TOX_CONTROL",
        "components": {"A": "A_TOX", "B": "B_TOX", "C": "C_ORIGINAL"},
        "role": "factorial_control_and_m12c_reproduction",
    },
    {
        "candidate_id": "M19_A02_COX_TOX_ONLY",
        "components": {"A": "A_ORIGINAL", "B": "B_TOX", "C": "C_ORIGINAL"},
        "role": "primary_candidate",
    },
    {
        "candidate_id": "M19_A03_AFT_TOX_ONLY",
        "components": {"A": "A_TOX", "B": "B_ORIGINAL", "C": "C_ORIGINAL"},
        "role": "factorial_control",
    },
)
FACTORIAL_ORDER = tuple(row["candidate_id"] for row in FACTORIAL_PANEL)

# M19B locked residual-learning panel.
RESIDUAL_PANEL = (
    {
        "candidate_id": "REF_K03",
        "role": "reference",
        "mode": "reference",
        "features": None,
        "correction": None,
    },
    {
        "candidate_id": "M19_B01_LINEAR_TOX",
        "role": "primary_candidate",
        "mode": "residual",
        "features": "Z_TOX",
        "correction": "linear",
    },
    {
        "candidate_id": "M19_B02_LINEAR_PRIOR",
        "role": "primary_candidate",
        "mode": "residual",
        "features": "Z_PRIOR",
        "correction": "linear",
    },
    {
        "candidate_id": "M19_B03_XGB_TOX",
        "role": "primary_candidate",
        "mode": "residual",
        "features": "Z_TOX",
        "correction": "xgboost",
    },
    {
        "candidate_id": "M19_B04_PERMUTED_TOX_CONTROL",
        "role": "negative_control",
        "mode": "residual",
        "features": "Z_TOX",
        "correction": "xgboost_permuted",
    },
)
RESIDUAL_ORDER = tuple(row["candidate_id"] for row in RESIDUAL_PANEL)
PRIMARY_IMPROVEMENT_CANDIDATES = (
    "M19_A02_COX_TOX_ONLY",
    "M19_B01_LINEAR_TOX",
    "M19_B02_LINEAR_PRIOR",
    "M19_B03_XGB_TOX",
)
FACTORIAL_CONTROLS = (
    "M19_A01_BOTH_TOX_CONTROL",
    "M19_A03_AFT_TOX_ONLY",
)

# Residual objective hyperparameters (locked before scoring).
RESIDUAL_TAU = 0.10
LINEAR_LAMBDA = 1.0
CORRECTION_CAP = 0.05
XGB_MAX_DEPTH = 2
XGB_ETA = 0.03
XGB_NUM_BOOST_ROUND = 40
XGB_MIN_CHILD_WEIGHT = 5.0
XGB_SUBSAMPLE = 1.0
XGB_COLSAMPLE_BYTREE = 0.8
XGB_REG_LAMBDA = 10.0
XGB_REG_ALPHA = 0.0
XGB_BASE_SCORE = 0.0
XGB_SEED = 0
XGB_TREE_METHOD = "hist"
XGB_DEVICE = "cpu"
XGB_NTHREAD = 2
XGB_VERBOSITY = 0
NEGATIVE_CONTROL_PERMUTATION_SEED = 19041
PAIR_CHUNK_SIZE = 65536
PREPROCESS_MIN_SUPPORT = 5
PREPROCESS_CONSTANT_TOLERANCE = 1e-12

BOOTSTRAP_RESAMPLES = 2000
BOOTSTRAP_SEED = 3201

EXPECTED_K03_REFERENCE = {
    "clean_primary": 0.649927529242,
    "repeat_2027_primary": 0.656512461210,
    "worst_frozen_scenario": "S05d_longitudinal_absent",
    "worst_frozen_primary": 0.642222758886,
    "mean_frozen_primary": 0.647185483631,
    "worst_schedule_scenario": "SCHED_EARLY_FOLLOWUP_RETAINED",
    "worst_schedule_primary": 0.645894920163,
    "mean_schedule_primary": 0.648129485001,
    "component_a_standalone_primary": 0.6428796863725658,
    "component_b_standalone_primary": 0.6411423820917677,
    "component_c_standalone_primary": 0.6299027104698656,
}

EXPECTED_M12C_REFERENCE = {
    "candidate_id": "M12C_TOXICITY_CODED",
    "clean_primary": 0.650397909035,
    "repeat_2027_primary": 0.658547211080,
    "component_a_tox_standalone_primary": 0.6416892244936568,
    "component_b_tox_standalone_primary": 0.6434176135598667,
    "component_c_standalone_primary": 0.6299027104698656,
}

ROUTE_RULES = {
    "route_a_general_discrimination": {
        "clean_delta_vs_k03_min": 0.002,
        "minimum_nonnegative_folds": 10,
        "minimum_positive_repeat_deltas": 2,
        "worst_paired_frozen_delta_min": -0.003,
        "mean_frozen_delta_min": -0.001,
        "worst_paired_schedule_delta_min": -0.004,
        "mean_schedule_delta_min": -0.001,
        "require_no_unresolved_feature_integrity_or_acquisition_failure": True,
        "b03_clean_delta_vs_b04_min": 0.001,
    },
    "route_b_population_shift_robustness": {
        "macro_domain_delta_min": 0.003,
        "worst_domain_delta_min": 0.005,
        "clean_delta_vs_k03_min": -0.002,
        "mean_frozen_delta_min": -0.002,
        "mean_schedule_delta_min": -0.002,
        "minimum_positive_domain_fraction": 0.6,
        "leave_one_domain_out_macro_delta_positive": True,
        "minimum_positive_repeat_macro_deltas": 2,
        "require_no_unresolved_feature_integrity_or_acquisition_failure": True,
        "b03_macro_delta_must_exceed_b04": True,
    },
}

ALLOWED_STOP_CONDITIONS = (
    "M19_BLOCKED_INTEGRITY_OR_PROTOCOL",
    "M19_PARTIAL_RESUMABLE",
    "M19_NEGATIVE_RESEARCH_RESULT",
    "M19_ASYMMETRIC_ENSEMBLE_PROMISING_PENDING_REVIEW",
    "M19_RESIDUAL_LEARNING_PROMISING_PENDING_REVIEW",
    "M19_MULTIPLE_PROMISING_DIRECTIONS_PENDING_REVIEW",
)

EXPECTED_DELIVERABLES = (
    "configs/m19_asymmetric_residual_survival.json",
    "reports/m19_reference_verification.json",
    "reports/m19_novelty_audit.json",
    "reports/m19_protected_evidence_audit.json",
    "reports/m19a_factorial_results.json",
    "reports/m19a_component_diversity.json",
    "reports/m19a_toxicity_dependence.json",
    "reports/m19b_objective_verification.json",
    "reports/m19b_crossfit_integrity.json",
    "reports/m19b_incremental_feature_manifest.json",
    "reports/m19b_residual_diagnostics.json",
    "reports/m19_cv_results.json",
    "reports/m19_paired_comparisons.json",
    "reports/m19_robustness_results.json",
    "reports/m19_domain_results.json",
    "reports/m19_complementarity.json",
    "reports/m19_candidate_comparison.csv",
    "reports/m19_runtime_resources.json",
    "reports/M19_asymmetric_and_residual_survival.md",
)


class M19ConfigError(ValueError):
    """Raised when the locked M19 configuration violates its contract."""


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


def canonical_json(payload: Any) -> str:
    return json.dumps(payload, indent=2, sort_keys=True, allow_nan=False) + "\n"


def compact_canonical_json(payload: Any) -> str:
    return json.dumps(payload, sort_keys=True, separators=(",", ":"), allow_nan=False)


def _require(mapping: Mapping[str, Any], key: str, where: str) -> Any:
    if key not in mapping:
        raise M19ConfigError(f"Missing {key!r} in {where}")
    return mapping[key]


def validate_m19_config(config: Mapping[str, Any]) -> None:
    if config.get("schema_version") != M19_CONFIG_SCHEMA:
        raise M19ConfigError("Invalid M19 schema_version")
    if config.get("config_version") != M19_CONFIG_VERSION:
        raise M19ConfigError("Invalid M19 config_version")
    if config.get("milestone") != M19_MILESTONE:
        raise M19ConfigError("Invalid M19 milestone")
    if config.get("starting_checkpoint") != M19_STARTING_CHECKPOINT:
        raise M19ConfigError("Invalid M19 starting checkpoint")
    if config.get("accepted_previous_status") != M19_ACCEPTED_PREVIOUS_STATUS:
        raise M19ConfigError("Invalid M19 accepted previous status")
    scope = _require(config, "scope_and_constraints", "config")
    for flag in (
        "cpu_only", "no_gpu_or_cuda", "no_new_dependencies",
        "preserve_existing_python_environments", "follow_kaggle_native_runtime_first_policy",
        "no_runtime_package_installation", "kaggle_install_dependencies_empty",
        "frozen_974_development_partition_only",
        "confirmation_partition_access_prohibited_already_consumed",
        "no_confirmation_rescoring_or_targets", "no_hidden_test_access",
        "no_six_row_placeholder_population_estimate",
        "no_leaderboard_probing_or_score_driven_tuning",
        "no_transductive_target_distribution_normalization",
        "studietype_never_predictor",
        "no_inferred_masked_semantic_mapping",
        "no_post_day_99_information",
        "no_death_without_progression_reclassification",
        "no_external_patient_level_acquisition_or_training",
        "no_external_checkpoints",
        "no_full_data_refit", "no_deployment_notebook_or_execution",
        "no_kaggle_execution_or_submission", "no_automatic_promotion_or_next_milestone",
        "preserve_all_accepted_historical_artifacts",
        "patient_level_artifacts_only_ignored_artifacts_m19",
        "aggregate_only_committed_reports_no_patient_identifiers",
        "preserve_k03_and_k04_1a_immutable",
        "do_not_execute_m18d_public_notebook_or_integrated_benchmark",
    ):
        if scope.get(flag) is not True:
            raise M19ConfigError(f"Scope constraint must be true: {flag}")
    if scope.get("allowed_packages") != ["python_stdlib", "numpy", "pandas", "scipy", "xgboost"]:
        raise M19ConfigError("M19 allowed packages mismatch")
    runtime = _require(config, "runtime_policy", "config")
    if runtime.get("kaggle_install_dependencies") != []:
        raise M19ConfigError("M19 Kaggle Install dependencies must remain empty")
    if runtime.get("new_dependencies_prohibited") is not True:
        raise M19ConfigError("M19 new dependencies prohibited flag must be true")
    resources = _require(config, "resource_policy", "config")
    if resources.get("private_artifacts_root") != "artifacts/m19" or resources.get("cpu_only") is not True:
        raise M19ConfigError("M19 resource policy mismatch")
    if int(resources.get("initial_campaign_wall_budget_seconds", -1)) != 5400:
        raise M19ConfigError("M19 wall budget mismatch")
    validation = _require(config, "validation", "config")
    if int(validation.get("development_patients", -1)) != 974 or int(validation.get("confirmation_patients", -1)) != 172:
        raise M19ConfigError("M19 frozen partition counts mismatch")
    if validation.get("confirmation_partition_used_for_modeling") is not False:
        raise M19ConfigError("M19 confirmation partition must not be used")
    if validation.get("repeat_seeds") != [2027, 2028, 2029] or int(validation.get("outer_folds_per_repeat", -1)) != 5:
        raise M19ConfigError("M19 frozen fold contract mismatch")
    ref_k03 = _require(config, "reference_k03", "config")
    if tuple(ref_k03.get("component_order", [])) != K03_COMPONENTS:
        raise M19ConfigError("M19 K03 component order mismatch")
    if ref_k03.get("component_m7_candidate_ids") != K03_COMPONENT_M7_IDS:
        raise M19ConfigError("M19 K03 component mapping mismatch")
    if int(ref_k03.get("expected_component_checkpoints", -1)) != 45 or int(ref_k03.get("expected_schedule_caches", -1)) != 15:
        raise M19ConfigError("M19 reference checkpoint counts mismatch")
    m12c = _require(config, "m12c_reference", "config")
    if m12c.get("candidate_id") != "M12C_TOXICITY_CODED":
        raise M19ConfigError("M19 M12C reference candidate mismatch")
    m19a = _require(config, "m19a", "config")
    if tuple(row["candidate_id"] for row in m19a.get("factorial_panel", [])) != FACTORIAL_ORDER:
        raise M19ConfigError("M19A factorial panel mismatch")
    if m19a.get("equal_component_weights") != {
        "A": 0.3333333333333333, "B": 0.3333333333333333, "C": 0.3333333333333333
    }:
        raise M19ConfigError("M19A equal weight contract mismatch")
    if float(m19a.get("toxicity_coded_raw_feature_count", -1)) != 146.0:
        raise M19ConfigError("M19A toxicity-coded raw feature count mismatch")
    m19b = _require(config, "m19b", "config")
    if tuple(row["candidate_id"] for row in m19b.get("residual_panel", [])) != RESIDUAL_ORDER:
        raise M19ConfigError("M19B residual panel mismatch")
    params = _require(m19b, "residual_parameters", "m19b")
    if float(params.get("tau")) != RESIDUAL_TAU or float(params.get("linear_lambda")) != LINEAR_LAMBDA:
        raise M19ConfigError("M19B tau/lambda mismatch")
    if float(params.get("correction_cap")) != CORRECTION_CAP:
        raise M19ConfigError("M19B cap mismatch")
    xgb_params = _require(params, "xgboost_parameters", "residual_parameters")
    expected_xgb = {
        "max_depth": XGB_MAX_DEPTH,
        "eta": XGB_ETA,
        "num_boost_round": XGB_NUM_BOOST_ROUND,
        "min_child_weight": XGB_MIN_CHILD_WEIGHT,
        "subsample": XGB_SUBSAMPLE,
        "colsample_bytree": XGB_COLSAMPLE_BYTREE,
        "reg_lambda": XGB_REG_LAMBDA,
        "reg_alpha": XGB_REG_ALPHA,
        "base_score": XGB_BASE_SCORE,
        "seed": XGB_SEED,
        "tree_method": XGB_TREE_METHOD,
        "device": XGB_DEVICE,
        "nthread": XGB_NTHREAD,
        "verbosity": XGB_VERBOSITY,
    }
    if xgb_params != expected_xgb:
        raise M19ConfigError("M19B XGBoost parameters mismatch")
    if int(params.get("permutation_seed", -1)) != NEGATIVE_CONTROL_PERMUTATION_SEED:
        raise M19ConfigError("M19B permutation seed mismatch")
    if int(m19b.get("bootstrap_resamples", -1)) != BOOTSTRAP_RESAMPLES or int(m19b.get("bootstrap_seed", -1)) != BOOTSTRAP_SEED:
        raise M19ConfigError("M19B bootstrap contract mismatch")
    routes = _require(config, "qualification_rules", "config")
    if routes != {"route_a_general_discrimination": ROUTE_RULES["route_a_general_discrimination"], "route_b_population_shift_robustness": ROUTE_RULES["route_b_population_shift_robustness"]}:
        raise M19ConfigError("M19 qualification rules mismatch")
    if tuple(config.get("primary_improvement_candidates", [])) != PRIMARY_IMPROVEMENT_CANDIDATES:
        raise M19ConfigError("M19 primary candidate list mismatch")
    decision = _require(config, "decision_contract", "config")
    if tuple(decision.get("allowed_stop_conditions", [])) != ALLOWED_STOP_CONDITIONS:
        raise M19ConfigError("M19 allowed stop conditions mismatch")
    if decision.get("no_automatic_promotion") is not True:
        raise M19ConfigError("M19 no automatic promotion flag must be true")
    integ = _require(config, "integrity_requirements", "config")
    preserved = _require(integ, "preserved_tracked_files_sha256", "integrity")
    raw = _require(integ, "raw_csv_files_sha256", "integrity")
    if len(preserved) < 700 or len(raw) != 19:
        raise M19ConfigError("M19 protected manifest incomplete")
    for p, h in raw.items():
        if preserved.get(p) != h:
            raise M19ConfigError(f"M19 raw CSV hash missing/inconsistent: {p}")
    if tuple(config.get("expected_deliverables", [])) != EXPECTED_DELIVERABLES:
        raise M19ConfigError("M19 expected deliverables mismatch")


def load_m19_config(path: Path | str = "configs/m19_asymmetric_residual_survival.json") -> tuple[dict[str, Any], str]:
    p = Path(path)
    raw_text = p.read_text(encoding="utf-8")
    data = json.loads(raw_text)
    if raw_text != canonical_json(data):
        raise M19ConfigError("M19 config is not canonically serialized")
    validate_m19_config(data)
    return data, sha256_file(p)

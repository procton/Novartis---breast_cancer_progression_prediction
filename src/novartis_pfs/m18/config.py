"""Locked configuration contract and common helpers for M18."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any, Mapping

M18_CONFIG_SCHEMA = "m18-strategic-reset-config-v1"
M18_CONFIG_VERSION = "1"
M18_MILESTONE = "M18"
M18_STARTING_CHECKPOINT = "761da55e521b89e37c743328aa2056afaa84116e"
REPORT_DATE = "2026-12-26"

M18B_IDS = (
    "B_CTRL1_SOURCE_AFT",
    "B_CTRL2_SOURCE_RANK",
    "B_ADAPT1_WEIGHTED_AFT",
    "B_ADAPT2_WEIGHTED_RANK",
    "B_CTRL3_FULL_AFT",
    "B_CTRL3_FULL_RANK",
    "REF_K03",
)
M18B_ADAPTATION_PAIRS = (
    ("B_ADAPT1_WEIGHTED_AFT", "B_CTRL1_SOURCE_AFT"),
    ("B_ADAPT2_WEIGHTED_RANK", "B_CTRL2_SOURCE_RANK"),
)

M18C_IDS = (
    "REF_K03",
    "CTRL_UNIFORM_RANK_TRANSFER",
    "M18_BALANCED_RANK_TRANSFER",
    "M18_WORST_ENV_RANK_TRANSFER",
    "M18_K03_BALANCED_COMPONENT_C",
    "M18_K03_WORST_ENV_COMPONENT_C",
)
M18C_OBJECTIVES = {
    "CTRL_UNIFORM_RANK_TRANSFER": "uniform",
    "M18_BALANCED_RANK_TRANSFER": "balanced",
    "M18_WORST_ENV_RANK_TRANSFER": "worst_env",
}
M18C_ENSEMBLE_MAP = {
    "M18_K03_BALANCED_COMPONENT_C": "M18_BALANCED_RANK_TRANSFER",
    "M18_K03_WORST_ENV_COMPONENT_C": "M18_WORST_ENV_RANK_TRANSFER",
}

ALLOWED_STOP_CONDITIONS = (
    "M18_BLOCKED_INTEGRITY_OR_PROTOCOL",
    "M18_PARTIAL_RESUMABLE",
    "M18_NO_QUALIFIED_RESEARCH_DIRECTION",
    "M18_PROMISING_DOMAIN_ADAPTATION_PENDING_REVIEW",
    "M18_PROMISING_ROBUST_SURVIVAL_MODEL_PENDING_REVIEW",
    "M18_MULTIPLE_PROMISING_DIRECTIONS_PENDING_REVIEW",
)
M18D_SOURCE_UNAVAILABLE = "M18D_SOURCE_NOT_AVAILABLE_OWNER_ACTION_REQUIRED"

FROZEN_ROBUSTNESS = (
    "S01",
    "S02_75pct",
    "S02_50pct",
    "S04",
    "S05a_ecg_absent",
    "S05b_qol_absent",
    "S05c_ecg_and_qol_absent",
    "S05d_longitudinal_absent",
    "S05e_prior_history_absent",
    "S03_input_ablation",
    "K01_S_ECOG_DROPOUT",
    "K01_S_ECOG_BASELINE_ONLY",
    "K01_S_ECOG_FOLLOWUP_ONLY",
)
SCHEDULE_STRESSES = (
    "SCHED_28D_CADENCE",
    "SCHED_56D_CADENCE",
    "SCHED_EARLY_FOLLOWUP_RETAINED",
    "SCHED_LATE_FOLLOWUP_RETAINED",
    "SCHED_ONE_FOLLOWUP_PER_TABLE_MODALITY",
    "SCHED_MISSING_LATE_FOLLOWUP",
    "SCHED_COMPLETE_QOL_DROPOUT",
)
FEATURE_BLOCK_STRESSES = (
    "M12C_S_TOX_DETAIL_UNAVAILABLE",
    "M12C_S_TOXICITY_ABSENT",
    "M12C_S_MH_DETAIL_ABSENT",
    "M12C_S_CM_DETAIL_ABSENT",
    "M12C_S_PRIOR_SEQUENCE_DEGRADED",
    "M12C_S_PRIOR_MODALITIES_UNAVAILABLE",
)
ALL_ROBUSTNESS_SCENARIOS = FROZEN_ROBUSTNESS + FEATURE_BLOCK_STRESSES
ALL_SCENARIOS = ALL_ROBUSTNESS_SCENARIOS + SCHEDULE_STRESSES

BOOTSTRAP_RESAMPLES = 2000
BOOTSTRAP_SEED = 3201
EARLY_LANDMARK_OFFSET_DAYS = 99.0


class M18ConfigError(ValueError):
    """Raised when the locked M18 configuration is invalid."""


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


def canonical_json(payload: Mapping[str, Any], *, sort_keys: bool = True) -> str:
    return json.dumps(payload, indent=2, sort_keys=sort_keys, allow_nan=False) + "\n"


def compact_canonical_json(payload: Any) -> str:
    return json.dumps(payload, sort_keys=True, separators=(",", ":"), allow_nan=False)


def _require(mapping: Mapping[str, Any], key: str, where: str) -> Any:
    if key not in mapping:
        raise M18ConfigError(f"Missing {key!r} in {where}")
    return mapping[key]


def _require_true(mapping: Mapping[str, Any], key: str, where: str) -> None:
    if mapping.get(key) is not True:
        raise M18ConfigError(f"{where} flag must be true: {key}")


def validate_m18_config(config: Mapping[str, Any]) -> None:
    if not isinstance(config, Mapping):
        raise M18ConfigError("M18 config must be a JSON object")
    if config.get("schema_version") != M18_CONFIG_SCHEMA:
        raise M18ConfigError("Invalid M18 schema_version")
    if config.get("config_version") != M18_CONFIG_VERSION:
        raise M18ConfigError("Invalid M18 config_version")
    if config.get("milestone") != M18_MILESTONE:
        raise M18ConfigError("Invalid M18 milestone")
    if config.get("starting_checkpoint") != M18_STARTING_CHECKPOINT:
        raise M18ConfigError("Invalid M18 starting checkpoint")
    scope = _require(config, "scope_and_constraints", "config")
    for flag in (
        "cpu_only", "no_gpu_or_cuda", "no_new_dependencies", "preserve_existing_local_and_isolated_environments",
        "follow_kaggle_native_runtime_first_policy", "no_runtime_package_installation",
        "frozen_development_partition_only", "confirmation_partition_never_rescored_or_used_for_selection",
        "no_hidden_test_access", "no_hidden_test_identity_or_outcome_inference",
        "six_row_placeholder_never_used_for_population_estimation",
        "no_manufactured_trial_population_or_claim_that_pseudo_domains_are_trial",
        "no_external_patient_level_acquisition_or_training", "no_external_pretrained_model_execution",
        "no_leaderboard_probing_or_score_driven_weight_optimization", "no_reverse_engineering_hidden_outcomes",
        "no_inferred_masked_identifier_mappings", "no_post_day_99_information_in_predictors",
        "studietype_never_an_ordinary_predictor", "studietype_routing_not_implemented_or_evaluated_as_trial_estimate",
        "no_patient_identifiers_or_patient_level_predictions_in_committed_reports",
        "patient_level_checkpoints_only_under_ignored_artifacts_m18",
        "preserve_all_historical_negative_and_positive_evidence", "preserve_k03_and_k04_1a_immutable",
        "no_historical_report_config_notebook_decision_overwrite", "no_full_data_refit",
        "no_deployment_or_notebook_generation_or_execution", "no_kaggle_execution_or_submission",
        "no_automatic_promotion", "no_automatic_next_milestone", "do_not_execute_third_party_notebook",
        "do_not_launch_m18d_integrated_benchmark_until_architect_and_owner_authorize",
        "public_notebook_quarantined_in_local_other_uncommitted",
    ):
        _require_true(scope, flag, "scope_and_constraints")
    if scope.get("kaggle_install_dependencies") != []:
        raise M18ConfigError("Kaggle Install dependencies must be empty")
    if scope.get("allowed_packages") != ["python_stdlib", "numpy", "pandas", "scipy", "xgboost"]:
        raise M18ConfigError("Allowed-package contract mismatch")
    if int(scope.get("development_partition_size", -1)) != 974:
        raise M18ConfigError("Development partition size must be 974")

    resources = _require(config, "resource_policy", "config")
    _require_true(resources, "cpu_only", "resource_policy")
    _require_true(resources, "no_gpu", "resource_policy")
    if int(resources.get("initial_campaign_wall_budget_seconds", -1)) != 5400:
        raise M18ConfigError("Initial wall budget must be 5400 seconds")
    if int(resources.get("max_total_compute_threads", 99)) != 4:
        raise M18ConfigError("Max total compute threads must be 4")
    if int(resources.get("max_workers", 99)) != 1:
        raise M18ConfigError("Max workers must be 1")
    if float(resources.get("process_tree_memory_target_gib", 99)) != 2.0:
        raise M18ConfigError("Process-tree memory target must be 2.0 GiB")
    if float(resources.get("hard_process_tree_ceiling_gib", 99)) != 10.0:
        raise M18ConfigError("Hard process-tree ceiling must be 10.0 GiB")
    for flag in (
        "measure_first_fold_runtime", "resumable_checksum_verified_checkpoints",
        "budget_stop_safe_resumable_progress",
    ):
        _require_true(resources, flag, "resource_policy")
    if resources.get("private_artifacts_root") != "artifacts/m18":
        raise M18ConfigError("Private artifacts root must be artifacts/m18")

    validation = _require(config, "validation", "config")
    expected_validation = {
        "m3_config_path": "configs/m3_validation.json",
        "m3_config_sha256": "7b0e2f79eb3ceeebfeaad227ed06817479c293e5b1e790fb7838584951f40502",
        "m3_fold_manifest_path": "reports/m3_fold_manifest.json",
        "m3_fold_manifest_sha256": "a6828e4b6e7dd459703a67a914c08bbad2db87dccfc9e49697cecbaac672b210",
        "m3_robustness_protocol_path": "reports/m3_robustness_protocol.json",
        "m3_robustness_protocol_sha256": "ecfa32151c4813d6ca585758add7666205b833f9f6e9ae281c9b71b43410ed2d",
    }
    for key, value in expected_validation.items():
        if validation.get(key) != value:
            raise M18ConfigError(f"M18 validation contract mismatch: {key}")
    if int(validation.get("confirmation_partition_size", -1)) != 172:
        raise M18ConfigError("Confirmation partition size mismatch")
    if validation.get("confirmation_partition_used_for_modeling") is not False:
        raise M18ConfigError("Confirmation partition must not be used")

    reference = _require(config, "reference_k03", "config")
    if reference.get("config_sha256") != "70aac62b4a7507f532947a57d4e9ef21f437fa6961eee663ba447368ba091ff4":
        raise M18ConfigError("K03 config hash mismatch")

    m18b = _require(config, "m18b", "config")
    axes = m18b.get("axes", [])
    if [a.get("axis_id") for a in axes] != [
        "age_at_diagnosis", "baseline_ecog_severity", "initial_metastatic_stage",
        "histologic_grade", "documented_nsai_therapy_class",
    ]:
        raise M18ConfigError("M18B axes must be the five predeclared M8C clinical axes")
    for axis in axes:
        if len(axis.get("domains", [])) != 2:
            raise M18ConfigError("Each M18B axis must have two domains")
    qual_b = m18b["qualification_rule"]
    if float(qual_b["equal_domain_mean_improvement_min"]) != 0.005:
        raise M18ConfigError("M18B qualification threshold mismatch")
    if float(qual_b["worst_domain_deterioration_limit"]) != -0.015:
        raise M18ConfigError("M18B worst-domain threshold mismatch")
    if abs(float(m18b["density_ratio_discriminator"]["l2_regularization"]) - 0.1) > 1e-12:
        raise M18ConfigError("M18B discriminator L2 must be 0.1")
    if m18b["density_ratio_discriminator"].get("clip_weights") != [0.25, 4.0]:
        raise M18ConfigError("M18B weight clipping bounds mismatch")
    if int(m18b["evaluation"]["bootstrap_resamples"]) != 2000 or int(m18b["evaluation"]["bootstrap_seed"]) != 3201:
        raise M18ConfigError("M18B bootstrap protocol mismatch")

    m18c = _require(config, "m18c", "config")
    if len(m18c.get("panel", [])) != 6:
        raise M18ConfigError("M18C locked panel must have six rows")
    if float(m18c["objectives"]["tau"]) != 0.1:
        raise M18ConfigError("M18C tau must be 0.1")
    if float(m18c["model_contracts"]["ranking_l2"]) != 1.0:
        raise M18ConfigError("M18C ranking L2 must match accepted 1.0")
    if int(m18c["evaluation"]["bootstrap_resamples"]) != 2000 or int(m18c["evaluation"]["bootstrap_seed"]) != 3201:
        raise M18ConfigError("M18C bootstrap protocol mismatch")
    route_a = m18c["qualification_rules"]["route_A_general_discrimination"]
    if float(route_a["clean_delta_min"]) != 0.003:
        raise M18ConfigError("M18C route A threshold mismatch")
    route_b = m18c["qualification_rules"]["route_B_population_shift_robustness"]
    if float(route_b["macro_domain_delta_min"]) != 0.003 or float(route_b["worst_domain_delta_min"]) != 0.005:
        raise M18ConfigError("M18C route B thresholds mismatch")

    m18d = _require(config, "m18d", "config")
    if m18d.get("expected_sha256") != "6c4853ff2fc67a0dcab6cc63366caf7c18c8ae9fc8f1029c7b06d02c4a2ec076":
        raise M18ConfigError("M18D expected notebook hash mismatch")
    if m18d.get("do_not_execute_third_party_notebook") is not True:
        raise M18ConfigError("M18D must not execute notebook")
    if m18d.get("do_not_launch_integrated_benchmark") is not True:
        raise M18ConfigError("M18D benchmark launch must remain prohibited")

    integrity = _require(config, "integrity_requirements", "config")
    if integrity.get("m10_integrity_config_sha256") != "0110f064bad317eab5e249127e4d18891e1fbe36ae224448e3f8844dbf3d1852":
        raise M18ConfigError("M10 integrity config hash mismatch")

    expected = list(_require(config, "expected_deliverables", "config"))
    required = [
        "configs/m18_strategic_reset.json",
        "reports/m18_strategic_audit.json",
        "reports/m18_validation_gap_analysis.json",
        "reports/m18_historical_opportunity_matrix.csv",
        "reports/M17A_1_protocol_reconciliation.md",
        "reports/m18_adaptation_protocol.json",
        "reports/m18_overlap_diagnostics.json",
        "reports/m18_domain_transfer_results.json",
        "reports/m18_adaptation_paired_comparisons.json",
        "reports/m18_robust_objective_verification.json",
        "reports/m18_environment_learning_results.json",
        "reports/m18_robustness_results.json",
        "reports/m18_paired_comparisons.json",
        "reports/m18_complementarity.json",
        "reports/m18_public_notebook_integrated_audit.json",
        "reports/m18_public_notebook_benchmark_proposal.json",
        "reports/m18_candidate_comparison.csv",
        "reports/m18_runtime_resources.json",
        "reports/M18_strategic_reset_and_domain_shift.md",
    ]
    for item in required:
        if item not in expected:
            raise M18ConfigError(f"M18 expected_deliverables missing {item}")


def load_m18_config(path: Path | str = "configs/m18_strategic_reset.json") -> tuple[dict[str, Any], str]:
    cfg_path = Path(path)
    if not cfg_path.is_file():
        raise M18ConfigError(f"M18 config not found: {cfg_path}")
    raw = cfg_path.read_bytes()
    try:
        config = json.loads(raw.decode("utf-8"))
    except json.JSONDecodeError as exc:
        raise M18ConfigError("M18 config is not valid JSON") from exc
    validate_m18_config(config)
    return config, sha256_bytes(raw)

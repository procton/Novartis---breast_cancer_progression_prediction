"""Locked M20 configuration contract and shared constants."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any, Mapping

M20_CONFIG_SCHEMA = "m20-pair-stratified-ranking-config-v1"
M20_CONFIG_VERSION = "1"
M20_MILESTONE = "M20"
M20_STARTING_CHECKPOINT = "edad4d52df1689be0277e5468cf3fb03cbb1eb48"
M20_ACCEPTED_PREVIOUS_STATUS = "M19R_COMPLETE_NEW_RESEARCH_DIRECTION_IDENTIFIED"
M20_IMPLEMENTATION_VERSION = "m20-pair-stratified-ranking-v1"
M20_CHECKPOINT_SCHEMA = "m20-fold-checkpoint-v1"
M20_REPORT_SCHEMA = "m20-report-v1"
REPORT_DATE = "2026-12-27"

FROZEN_ROBUSTNESS_SCENARIOS = (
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
M12C_FEATURE_BLOCK_SCENARIOS = (
    "M12C_S_TOX_DETAIL_UNAVAILABLE",
    "M12C_S_TOXICITY_ABSENT",
    "M12C_S_MH_DETAIL_ABSENT",
    "M12C_S_CM_DETAIL_ABSENT",
    "M12C_S_PRIOR_SEQUENCE_DEGRADED",
    "M12C_S_PRIOR_MODALITIES_UNAVAILABLE",
)
FROZEN_SCHEDULE_SCENARIOS = (
    "SCHED_28D_CADENCE",
    "SCHED_56D_CADENCE",
    "SCHED_EARLY_FOLLOWUP_RETAINED",
    "SCHED_LATE_FOLLOWUP_RETAINED",
    "SCHED_ONE_FOLLOWUP_PER_TABLE_MODALITY",
    "SCHED_MISSING_LATE_FOLLOWUP",
    "SCHED_COMPLETE_QOL_DROPOUT",
)
EXTENDED_ROBUSTNESS_SCENARIOS = FROZEN_ROBUSTNESS_SCENARIOS + M12C_FEATURE_BLOCK_SCENARIOS
ALL_SCENARIOS = EXTENDED_ROBUSTNESS_SCENARIOS + FROZEN_SCHEDULE_SCENARIOS

RANKER_ORDER = (
    "R0_UNIFORM",
    "R1_SHORT_OBSERVED",
    "R2_SHORT_EVENT_EVENT",
    "R3_WITHIN_STAGE",
    "R4_JOINT_OBSERVED",
    "R5_JOINT_EVENT_EVENT",
)
ENSEMBLE_ORDER = (
    "E0_REF_K03",
    "E1_K03_SHORT_OBSERVED",
    "E2_K03_SHORT_EVENT_EVENT",
    "E3_K03_WITHIN_STAGE",
    "E4_K03_JOINT_OBSERVED",
    "E5_K03_JOINT_EVENT_EVENT",
)
OBJECTIVE_ORDER = RANKER_ORDER + ENSEMBLE_ORDER
RANKER_TO_ENSEMBLE = dict(zip(RANKER_ORDER, ENSEMBLE_ORDER))
ENSEMBLE_TO_RANKER = dict(zip(ENSEMBLE_ORDER, RANKER_ORDER))
RANKER_TO_REFERENCE = {"R0_UNIFORM": "R0_UNIFORM", **{r: "R0_UNIFORM" for r in RANKER_ORDER[1:]}}
ENSEMBLE_TO_REFERENCE = {"E0_REF_K03": "E0_REF_K03", **{e: "E0_REF_K03" for e in ENSEMBLE_ORDER[1:]}}
RANKER_TO_COMPARATOR = {
    "R0_UNIFORM": None,
    "R1_SHORT_OBSERVED": "R0_UNIFORM",
    "R2_SHORT_EVENT_EVENT": "R0_UNIFORM",
    "R3_WITHIN_STAGE": "R0_UNIFORM",
    "R4_JOINT_OBSERVED": "R0_UNIFORM",
    "R5_JOINT_EVENT_EVENT": "R0_UNIFORM",
}
ENSEMBLE_TO_COMPARATOR = {
    "E0_REF_K03": None,
    "E1_K03_SHORT_OBSERVED": "E0_REF_K03",
    "E2_K03_SHORT_EVENT_EVENT": "E0_REF_K03",
    "E3_K03_WITHIN_STAGE": "E0_REF_K03",
    "E4_K03_JOINT_OBSERVED": "E0_REF_K03",
    "E5_K03_JOINT_EVENT_EVENT": "E0_REF_K03",
}

EXPECTED_OBJECTIVE_WEIGHTS = {
    "R0_UNIFORM": {"global": 1.0, "short_observed": 0.0, "short_event_event": 0.0, "within_initial_stage_supported": 0.0},
    "R1_SHORT_OBSERVED": {"global": 0.75, "short_observed": 0.25, "short_event_event": 0.0, "within_initial_stage_supported": 0.0},
    "R2_SHORT_EVENT_EVENT": {"global": 0.75, "short_observed": 0.0, "short_event_event": 0.25, "within_initial_stage_supported": 0.0},
    "R3_WITHIN_STAGE": {"global": 0.75, "short_observed": 0.0, "short_event_event": 0.0, "within_initial_stage_supported": 0.25},
    "R4_JOINT_OBSERVED": {"global": 0.50, "short_observed": 0.25, "short_event_event": 0.0, "within_initial_stage_supported": 0.25},
    "R5_JOINT_EVENT_EVENT": {"global": 0.50, "short_observed": 0.0, "short_event_event": 0.25, "within_initial_stage_supported": 0.25},
}
EXPECTED_TARGETED_STRATA = {
    "R0_UNIFORM": (),
    "R1_SHORT_OBSERVED": ("observed_gap_le_365",),
    "R2_SHORT_EVENT_EVENT": ("short_event_event_le_365",),
    "R3_WITHIN_STAGE": ("within_initial_stage_supported",),
    "R4_JOINT_OBSERVED": ("observed_gap_le_365", "within_initial_stage_supported"),
    "R5_JOINT_EVENT_EVENT": ("short_event_event_le_365", "within_initial_stage_supported"),
}

PRIMARY_COMPARISONS = (
    ("R1_SHORT_OBSERVED", "R0_UNIFORM"),
    ("R2_SHORT_EVENT_EVENT", "R0_UNIFORM"),
    ("R3_WITHIN_STAGE", "R0_UNIFORM"),
    ("R4_JOINT_OBSERVED", "R0_UNIFORM"),
    ("R5_JOINT_EVENT_EVENT", "R0_UNIFORM"),
    ("E1_K03_SHORT_OBSERVED", "E0_REF_K03"),
    ("E2_K03_SHORT_EVENT_EVENT", "E0_REF_K03"),
    ("E3_K03_WITHIN_STAGE", "E0_REF_K03"),
    ("E4_K03_JOINT_OBSERVED", "E0_REF_K03"),
    ("E5_K03_JOINT_EVENT_EVENT", "E0_REF_K03"),
    ("R4_JOINT_OBSERVED", "R5_JOINT_EVENT_EVENT"),
    ("E4_K03_JOINT_OBSERVED", "E5_K03_JOINT_EVENT_EVENT"),
)

PAIR_CATEGORY_ORDER = (
    "all",
    "event_event",
    "event_censor",
    "event_censor_equal_time",
    "gap_0_180",
    "gap_181_365",
    "gap_366_730",
    "gap_gt_730",
    "observed_gap_le_365",
    "short_event_event_le_365",
    "within_initial_stage_iv",
    "within_initial_stage_below_iv",
    "within_initial_stage_supported",
    "cross_initial_stage_supported",
    "initial_stage_unclassified",
)
DISJOINT_DECOMPOSITIONS = {
    "event_status": ("event_event", "event_censor"),
    "observed_gap": ("gap_0_180", "gap_181_365", "gap_366_730", "gap_gt_730"),
    "initial_stage": (
        "within_initial_stage_iv",
        "within_initial_stage_below_iv",
        "cross_initial_stage_supported",
        "initial_stage_unclassified",
    ),
}

BOOTSTRAP_RESAMPLES = 2000
BOOTSTRAP_SEED = 3201
BOOTSTRAP_CHUNK_SIZE = 100

REFERENCE_TOLERANCE = 1e-9
PRIMARY_DECISION_TOLERANCE = 1e-12

M20_CONFIG_PATH = "configs/m20_pair_stratified_ranking.json"
M20_REPORT_PREFIX = "m20_"
PRIVATE_ARTIFACTS_ROOT = "artifacts/m20"


class M20ConfigError(ValueError):
    """Raised when the locked M20 configuration is invalid."""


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


def _require_true(mapping: Mapping[str, Any], key: str, where: str) -> None:
    if mapping.get(key) is not True:
        raise M20ConfigError(f"{where} flag must be true: {key}")


def validate_m20_config(config: Mapping[str, Any]) -> None:
    if not isinstance(config, Mapping):
        raise M20ConfigError("M20 config must be a JSON object")
    if config.get("schema_version") != M20_CONFIG_SCHEMA:
        raise M20ConfigError("Invalid M20 schema_version")
    if config.get("config_version") != M20_CONFIG_VERSION:
        raise M20ConfigError("Invalid M20 config_version")
    if config.get("milestone") != M20_MILESTONE:
        raise M20ConfigError("Invalid M20 milestone")
    if config.get("starting_checkpoint") != M20_STARTING_CHECKPOINT:
        raise M20ConfigError("M20 starting checkpoint mismatch")
    if config.get("accepted_previous_status") != M20_ACCEPTED_PREVIOUS_STATUS:
        raise M20ConfigError("M20 accepted previous status mismatch")

    scope = config["scope_and_constraints"]
    for key in (
        "cpu_only", "no_gpu_or_cuda", "no_new_dependencies", "preserve_existing_environments",
        "preserve_adr_057_and_adr_058", "no_network_downloads", "no_external_datasets_or_pretrained_models",
        "frozen_development_partition_only", "confirmation_partition_never_inspected_or_rescored",
        "no_hidden_test_access", "no_public_communications_or_forum_disclosure",
        "no_public_notebook_execution", "no_leaderboard_driven_optimization", "no_full_data_refit",
        "no_kaggle_notebook_generation_or_execution", "no_kaggle_submission", "no_model_promotion",
        "no_modification_of_k03_or_k04_1a", "no_retrospective_modification_of_historical_results",
        "no_additional_feature_engineering", "no_hyperparameter_horizon_seed_or_ensemble_weight_search",
        "no_adaptive_candidate_expansion", "no_acquisition_sensitive_predictors",
        "no_inferred_identities_for_masked_clinical_codes", "no_post_day_99_predictors",
        "studietype_never_an_ordinary_predictor",
        "patient_level_artifacts_only_under_ignored_artifacts_m20",
        "committed_reports_aggregate_only_no_patient_identifiers",
    ):
        _require_true(scope, key, "scope_and_constraints")
    if scope.get("allowed_packages") != ["python_stdlib", "numpy", "pandas", "scipy", "xgboost"]:
        raise M20ConfigError("Allowed package contract mismatch")
    if scope.get("kaggle_install_dependencies") != []:
        raise M20ConfigError("Kaggle Install dependencies must remain empty")
    if int(scope.get("development_patients")) != 974 or int(scope.get("development_events")) != 515 or int(scope.get("development_censored")) != 459:
        raise M20ConfigError("Development partition counts mismatch")
    if scope.get("development_membership_sha256") != "f99c6515f5000e2e1153e25591063e1bb707816d609e7ea617552d9610cfa122":
        raise M20ConfigError("Development membership hash mismatch")

    resources = config["resource_policy"]
    _require_true(resources, "cpu_only", "resource_policy")
    if int(resources.get("max_workers", 99)) != 1:
        raise M20ConfigError("M20 must run one worker")
    if int(resources.get("initial_campaign_wall_budget_seconds", -1)) != 3600:
        raise M20ConfigError("M20 wall budget must be 3600 seconds")
    if float(resources.get("preferred_peak_rss_gib", -1)) != 2.0 or float(resources.get("hard_process_tree_ceiling_gib", -1)) != 10.0:
        raise M20ConfigError("M20 memory policy mismatch")
    _require_true(resources, "atomic_checksum_verified_checkpoints", "resource_policy")
    _require_true(resources, "resumable", "resource_policy")

    validation = config["validation"]
    if validation.get("m3_config_sha256") != "7b0e2f79eb3ceeebfeaad227ed06817479c293e5b1e790fb7838584951f40502":
        raise M20ConfigError("M3 config hash mismatch")
    if validation.get("m3_fold_manifest_sha256") != "a6828e4b6e7dd459703a67a914c08bbad2db87dccfc9e49697cecbaac672b210":
        raise M20ConfigError("M3 manifest hash mismatch")
    if int(validation.get("development_partition_size", -1)) != 974 or int(validation.get("confirmation_partition_size", -1)) != 172:
        raise M20ConfigError("Frozen partition size mismatch")
    if validation.get("confirmation_partition_used_for_modeling") is not False:
        raise M20ConfigError("Confirmation partition must never be used")
    if list(validation.get("repeat_seeds", [])) != [2027, 2028, 2029] or int(validation.get("outer_folds", -1)) != 15:
        raise M20ConfigError("Frozen M3 repeat/fold contract mismatch")

    ref = config["reference_k03"]
    if ref.get("config_sha256") != "70aac62b4a7507f532947a57d4e9ef21f437fa6961eee663ba447368ba091ff4":
        raise M20ConfigError("K03 reference config hash mismatch")
    if ref.get("m7_experiment_fingerprint") != "33d263d3d59c027dbdb6e7a5fbdfab517ceeae0d5851f2de7a85a1807dbe2fb5":
        raise M20ConfigError("M7 reference fingerprint mismatch")
    if int(ref.get("expected_component_checkpoints", -1)) != 45 or int(ref.get("expected_schedule_caches", -1)) != 15:
        raise M20ConfigError("M7/K03 reference artifact counts mismatch")

    m12c = config["m12c_reference"]
    if m12c.get("config_sha256") != "81cc9e82f2facb592606adefafcca5fbb04ecff446f8e8f1fde541bc3830cb40":
        raise M20ConfigError("M12C reference config hash mismatch")
    if m12c.get("feature_manifest_sha256") != "6aed214528c5f3deaa5a0d51d37bc07049fe455e96be4d91fde7d604c2c5a9a7":
        raise M20ConfigError("M12C feature manifest hash mismatch")

    expected_ref = config["expected_k03_reference"]
    if abs(float(expected_ref["clean_primary"]) - 0.649927529242) > 1e-12:
        raise M20ConfigError("Unexpected expected K03 clean primary")
    if abs(float(expected_ref["repeat_2027_primary"]) - 0.656512461210) > 1e-12:
        raise M20ConfigError("Unexpected expected repeat-2027 primary")
    if int(expected_ref["pair_instances_15fold_total"]) != 183536:
        raise M20ConfigError("Unexpected expected pair count")

    fp = config["feature_and_preprocessing_contract"]
    if fp.get("feature_space") != "F_SHARED_TRANSFER_V2" or int(fp.get("raw_feature_count", -1)) != 146:
        raise M20ConfigError("M20 feature space contract mismatch")
    if fp.get("policy") != "clinical_value_focused":
        raise M20ConfigError("M20 preprocessing policy mismatch")
    model = fp["model"]
    if abs(float(model.get("l2", -1.0)) - 1.0) > 1e-15 or int(model.get("max_iter", -1)) != 400:
        raise M20ConfigError("M20 ranker regularization/budget mismatch")
    if model.get("risk_direction") != "higher_linear_score_means_earlier_progression_risk":
        raise M20ConfigError("M20 risk direction contract mismatch")

    panel = config["objective_panel"]
    if len(panel) != 6:
        raise M20ConfigError("M20 objective panel must contain exactly six rankers")
    if tuple(row.get("ranker_id") for row in panel) != RANKER_ORDER:
        raise M20ConfigError("M20 ranker order mismatch")
    if tuple(row.get("ensemble_id") for row in panel) != ENSEMBLE_ORDER:
        raise M20ConfigError("M20 ensemble order mismatch")
    for row in panel:
        rid = row["ranker_id"]
        weights = row.get("weights", {})
        if set(weights) != {"global", "short_observed", "short_event_event", "within_initial_stage_supported"}:
            raise M20ConfigError(f"Objective component keys mismatch for {rid}")
        for k, v in EXPECTED_OBJECTIVE_WEIGHTS[rid].items():
            if abs(float(weights[k]) - float(v)) > 1e-15:
                raise M20ConfigError(f"Locked objective weight changed for {rid}:{k}")
        if abs(sum(float(v) for v in weights.values()) - 1.0) > 1e-12:
            raise M20ConfigError(f"Objective weights must sum to one for {rid}")
        if tuple(row.get("targeted_pair_strata", [])) != EXPECTED_TARGETED_STRATA[rid]:
            raise M20ConfigError(f"Targeted strata mismatch for {rid}")

    lists = config["scenario_lists"]
    if tuple(lists["frozen_robustness_13"]) != FROZEN_ROBUSTNESS_SCENARIOS:
        raise M20ConfigError("Frozen robustness scenario order mismatch")
    if tuple(lists["m12c_feature_block_6"]) != M12C_FEATURE_BLOCK_SCENARIOS:
        raise M20ConfigError("M12C feature-block scenario order mismatch")
    if tuple(lists["schedule_7"]) != FROZEN_SCHEDULE_SCENARIOS:
        raise M20ConfigError("Schedule scenario order mismatch")

    rules = config["decision_rules"]
    if not rules.get("frozen_before_survival_evaluation"):
        raise M20ConfigError("Decision rules must be frozen before evaluation")
    mq = rules["mechanism_qualification"]
    if abs(float(mq["clean_standalone_delta_min"]) - 0.001) > 1e-15 or int(mq["minimum_nonnegative_clean_folds"]) != 9 or int(mq["minimum_positive_repeat_deltas"]) != 2 or abs(float(mq["targeted_pair_stratum_delta_min"]) - 0.003) > 1e-15:
        raise M20ConfigError("Mechanism qualification thresholds changed")
    ra = rules["ensemble_route_a_clean_improvement"]
    expected_ra = {"clean_primary_delta_min": 0.003, "minimum_nonnegative_clean_folds": 9, "minimum_positive_repeat_deltas": 2, "worst_frozen_delta_min": -0.002, "mean_frozen_delta_min": -0.001, "worst_schedule_delta_min": -0.002, "mean_schedule_delta_min": -0.001}
    for k, v in expected_ra.items():
        if abs(float(ra[k]) - float(v)) > 1e-15:
            raise M20ConfigError(f"Route A threshold changed: {k}")
    rb = rules["ensemble_route_b_robustness_improvement"]
    expected_rb = {"worst_frozen_delta_min": 0.005, "clean_primary_delta_min": -0.001, "mean_frozen_delta_min": 0.0, "worst_schedule_delta_min": -0.002, "mean_schedule_delta_min": -0.001}
    for k, v in expected_rb.items():
        if abs(float(rb[k]) - float(v)) > 1e-15:
            raise M20ConfigError(f"Route B threshold changed: {k}")
    if not rules.get("no_threshold_weakening_after_results") or not rules.get("no_automatic_deployment_authorization"):
        raise M20ConfigError("Decision-rule governance flags mismatch")

    boot = config["bootstrap"]
    if int(boot.get("resamples", -1)) != BOOTSTRAP_RESAMPLES or int(boot.get("seed", -1)) != BOOTSTRAP_SEED:
        raise M20ConfigError("Bootstrap protocol mismatch")
    if tuple(tuple(x) for x in boot.get("primary_comparisons", [])) != PRIMARY_COMPARISONS:
        raise M20ConfigError("Bootstrap primary comparisons mismatch")
    if boot.get("targeted_strata_for_bootstrap") != ["observed_gap_le_365", "short_event_event_le_365", "within_initial_stage_supported"]:
        raise M20ConfigError("Bootstrap targeted strata mismatch")


def load_m20_config(path: str | Path = M20_CONFIG_PATH) -> tuple[dict[str, Any], str]:
    p = Path(path)
    if not p.is_file():
        raise M20ConfigError(f"M20 config not found: {p}")
    raw = p.read_bytes()
    try:
        config = json.loads(raw.decode("utf-8"))
    except json.JSONDecodeError as exc:
        raise M20ConfigError(f"M20 config is not valid JSON: {p}") from exc
    validate_m20_config(config)
    sha = sha256_bytes(raw)
    return config, sha


def config_fingerprint(config_sha: str, starting_checkpoint: str = M20_STARTING_CHECKPOINT) -> str:
    return sha256_text(f"{config_sha}|{starting_checkpoint}")

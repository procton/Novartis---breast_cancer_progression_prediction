"""Locked M10 interpretability audit configuration loader.

M10 is an interpretation and robustness-audit milestone only. The loader
validates the locked K03 architecture contract, predeclared feature groups,
permutation seeds, robustness source contract, future K04 production-readiness
contract and protected-file hashes. It never accesses confirmation features,
outcomes or hidden test inputs.
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any, Mapping


M10_CONFIG_SCHEMA = "m10-interpretability-audit-config-v1"
M10_MILESTONE = "M10"
M10_STARTING_CHECKPOINT = "29e708925b1a69f3fd9306f67fc1739af69fdb73"
M10_K03_CONFIG_SHA256 = "70aac62b4a7507f532947a57d4e9ef21f437fa6961eee663ba447368ba091ff4"
M10_K03_CANDIDATE_ID = "ENS_K02_XGBCOX_RANK"
M10_COMPONENT_ORDER = (
    "component_a_aft_ecog",
    "component_b_xgbcox_ecog",
    "component_c_rank_transfer",
)
M10_COMPONENT_M7_IDS = {
    "component_a_aft_ecog": "REF_K02_AFT_ECOG_CLEAN",
    "component_b_xgbcox_ecog": "M7_XGBCOX_ECOG_CLEAN",
    "component_c_rank_transfer": "M7_RANK_TRANSFER_CLEAN",
}
M10_COMPONENT_MODEL_KINDS = {
    "component_a_aft_ecog": "xgboost_aft",
    "component_b_xgbcox_ecog": "xgboost_cox",
    "component_c_rank_transfer": "pairwise_ranking",
}
M10_COMPONENT_RAW_COUNTS = {
    "component_a_aft_ecog": 30,
    "component_b_xgbcox_ecog": 30,
    "component_c_rank_transfer": 146,
}
M10_COMPONENT_PRODUCTION_ENCODED_COUNTS = {
    "component_a_aft_ecog": 39,
    "component_b_xgbcox_ecog": 39,
    "component_c_rank_transfer": 151,
}
M10_COMPONENT_MODEL_FINGERPRINTS = {
    "component_a_aft_ecog": "082de1fdd83ef7eadcfcea20608b9d9f7a5799e3d0caf024fba0959a762749b6",
    "component_b_xgbcox_ecog": "1728a0f470f50f15451f4e6b72333a9de9c214f6109efa8e4e84b48972b329a7",
    "component_c_rank_transfer": "da15257c29df2626e76e70b5aca70cd5e0c09beea10745f1f7b051adc1f1a763",
}

M10_FEATURE_GROUPS: tuple[str, ...] = (
    "clinical_baseline",
    "ecog",
    "vitals",
    "ecg",
    "quality_of_life",
    "prior_medication",
    "prior_radiotherapy",
    "prior_surgery",
)
M10_GROUP_BLOCKS: dict[str, tuple[str, ...]] = {
    "clinical_baseline": ("clinical_baseline", "clinical_enhancements"),
    "ecog": ("ecog",),
    "vitals": ("vitals",),
    "ecg": ("ecg",),
    "quality_of_life": ("qs1", "qs2"),
    "prior_medication": ("prior_med",),
    "prior_radiotherapy": ("prior_rad",),
    "prior_surgery": ("prior_sur",),
}
M10_GROUP_LABELS: dict[str, str] = {
    "clinical_baseline": "Clinical baseline",
    "ecog": "ECOG",
    "vitals": "Vital signs",
    "ecg": "ECG",
    "quality_of_life": "Quality of life",
    "prior_medication": "Prior medication",
    "prior_radiotherapy": "Prior radiotherapy",
    "prior_surgery": "Prior surgery",
}
M10_BLOCK_TO_GROUP: dict[str, str] = {
    block: group for group, blocks in M10_GROUP_BLOCKS.items() for block in blocks
}

M10_EXPECTED_PERMUTATION_SEEDS: dict[str, list[int]] = {
    "clinical_baseline": list(range(104100, 104110)),
    "ecog": list(range(104200, 104210)),
    "vitals": list(range(104300, 104310)),
    "ecg": list(range(104400, 104410)),
    "quality_of_life": list(range(104500, 104510)),
    "prior_medication": list(range(104600, 104610)),
    "prior_radiotherapy": list(range(104700, 104710)),
    "prior_surgery": list(range(104800, 104810)),
}
M10_PERMUTATION_REPLICATES = 10
M10_FROZEN_FOLD_COUNT = 15
M10_XGB_IMPORTANCE_TYPES: tuple[str, ...] = (
    "weight",
    "gain",
    "cover",
    "total_gain",
    "total_cover",
)

M10_FROZEN_SCENARIOS: tuple[str, ...] = (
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
M10_SCHEDULE_SCENARIOS: tuple[str, ...] = (
    "SCHED_28D_CADENCE",
    "SCHED_56D_CADENCE",
    "SCHED_EARLY_FOLLOWUP_RETAINED",
    "SCHED_LATE_FOLLOWUP_RETAINED",
    "SCHED_ONE_FOLLOWUP_PER_TABLE_MODALITY",
    "SCHED_MISSING_LATE_FOLLOWUP",
    "SCHED_COMPLETE_QOL_DROPOUT",
)
M10_REFERENCE_VALUES_TOLERANCE = 1e-9
M10_EXPECTED_REFERENCE_VALUES = {
    "development_clean_primary_c_index": 0.649927529242,
    "development_worst_frozen_stress_scenario": "S05d_longitudinal_absent",
    "development_worst_frozen_stress_c_index": 0.642222758886,
    "development_mean_frozen_stress_c_index": 0.647185483631,
    "development_schedule_mean_stress_c_index": 0.6481294850005713,
    "development_schedule_worst_scenario": "SCHED_EARLY_FOLLOWUP_RETAINED",
    "development_schedule_worst_stress_c_index": 0.645894920163,
    "previously_recorded_confirmation_c_index": 0.6056842105263158,
    "owner_reported_public_leaderboard_score": 0.70,
    "owner_reported_public_leaderboard_rank": 2068,
}
M10_PRODUCTION_POPULATION_COUNTS = {
    "total_labeled_patients": 1146,
    "observed_events": 606,
    "right_censored_observations": 540,
}
M10_DEPLOYMENT_PACKAGES = {
    "numpy": "2.5.5",
    "pandas": "2.3.3",
    "scipy": "1.18.1",
    "xgboost-cpu": "3.5.0",
}
M10_EXPECTED_DELIVERABLES: tuple[str, ...] = (
    "configs/m10_interpretability_audit.json",
    "reports/m10_feature_interpretation_registry.json",
    "reports/m10_component_importance.json",
    "reports/m10_grouped_permutation_importance.json",
    "reports/m10_robustness_and_failure_modes.json",
    "reports/m10_production_readiness.json",
    "reports/M10_selected_architecture_audit.md",
)
M10_EXPECTED_RESEARCH_NOTEBOOKS = (
    "m8b_gpu_foundation_screening.ipynb",
    "m8b_gpu_preflight.ipynb",
    "m8b_gpu_stage_c_validation.ipynb",
    "m8b_gpu_stage_d_robustness.ipynb",
)
M10_PRIVATE_ARTIFACT_HASHES = {
    "artifacts/m9_4/confirmation_execution/predictions/confirmation_predictions.npz": "d492752164c82f5aa6188912ebb81d5090b4032cdca58cc86c37944a2d3f7f93",
    "artifacts/m9_4/confirmation_execution/predictions/confirmation_predictions_manifest.json": "cd06a191a7ef0ecc62674f1007453c469c46ad50291b3af879c6a1b935b9bcdf",
    "artifacts/m9_4/confirmation_execution/confirmation_access_marker.json": "27c31c785ffbc4928997690a3df1186871c01c4fe5cd86de9da60443735b2f04",
    "artifacts/m9_4/confirmation_execution/evaluation_receipt.json": "05c7f0688fb7578269df9a69a511192b0d39d270d5768b6891bb3b26594d15e7",
}


class M10ConfigError(ValueError):
    """Invalid M10 configuration, contract or protected-file integrity."""


def resolve_repo_path(path: str | Path) -> Path:
    p = Path(path)
    if p.is_absolute():
        return p
    return Path(__file__).resolve().parents[3] / p


def sha256_file(path: str | Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def sha256_text(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def canonical_json(payload: Any) -> str:
    return json.dumps(payload, sort_keys=True, separators=(",", ":"), allow_nan=False)


def _require_mapping(value: Any, name: str) -> Mapping[str, Any]:
    if not isinstance(value, Mapping):
        raise M10ConfigError(f"M10 configuration field '{name}' must be an object")
    return value


def _require_true(container: Mapping[str, Any], keys: tuple[str, ...], context: str) -> None:
    for key in keys:
        if container.get(key) is not True:
            raise M10ConfigError(f"M10 {context} guard must be true: {key}")


def _verify_protected_files(config: Mapping[str, Any], *, repo_root: Path) -> None:
    integrity = _require_mapping(config.get("integrity_requirements"), "integrity_requirements")
    preserved = integrity.get("preserved_tracked_files_sha256")
    if not isinstance(preserved, Mapping) or len(preserved) < 100:
        raise M10ConfigError("M10 preserved tracked-file hash manifest is incomplete")
    for rel, expected in preserved.items():
        path = repo_root / str(rel)
        if not path.is_file():
            raise M10ConfigError(f"M10 protected tracked file missing: {rel}")
        actual = sha256_file(path)
        if actual != str(expected):
            raise M10ConfigError(f"M10 protected tracked file altered: {rel}")
    raw = integrity.get("raw_csv_files_sha256")
    if not isinstance(raw, Mapping) or len(raw) != 19:
        raise M10ConfigError("M10 raw CSV hash manifest must contain 19 files")
    for rel, expected in raw.items():
        path = repo_root / str(rel)
        if not path.is_file():
            raise M10ConfigError(f"M10 raw CSV file missing: {rel}")
        actual = sha256_file(path)
        if actual != str(expected):
            raise M10ConfigError(f"M10 raw CSV file altered: {rel}")
    if dict(integrity.get("m9_4b_private_artifacts_sha256", {})) != M10_PRIVATE_ARTIFACT_HASHES:
        raise M10ConfigError("M10 M9.4B private-artifact hash contract mismatch")
    if integrity.get("submission_csv_must_be_absent") is not True:
        raise M10ConfigError("M10 submission-absence guard missing")
    if (repo_root / "submission.csv").exists():
        raise M10ConfigError("M10 submission.csv must not exist")
    if tuple(integrity.get("expected_research_notebook_set", [])) != M10_EXPECTED_RESEARCH_NOTEBOOKS:
        raise M10ConfigError("M10 research notebook set contract mismatch")
    actual_notebooks = tuple(
        sorted(p.name for p in (repo_root / "notebooks" / "research").glob("*.ipynb"))
    )
    if actual_notebooks != M10_EXPECTED_RESEARCH_NOTEBOOKS:
        raise M10ConfigError("M10 research notebooks changed")


def load_m10_config(
    config_path: str | Path = "configs/m10_interpretability_audit.json",
    *,
    verify_protected: bool = True,
) -> tuple[dict[str, Any], str]:
    path = resolve_repo_path(config_path)
    if not path.is_file():
        raise M10ConfigError(f"M10 configuration not found: {path}")
    raw = path.read_bytes()
    config_sha = hashlib.sha256(raw).hexdigest()
    try:
        config = json.loads(raw.decode("utf-8"))
    except Exception as exc:
        raise M10ConfigError("M10 configuration is not valid UTF-8 JSON") from exc
    if not isinstance(config, dict):
        raise M10ConfigError("M10 configuration must be a JSON object")
    required = (
        "schema_version",
        "milestone",
        "date",
        "starting_checkpoint",
        "mission",
        "selected_architecture",
        "stage_a_reference_contract",
        "interpretation_principles",
        "feature_groups",
        "permutation_importance_design",
        "robustness_audit_sources",
        "production_readiness_contract",
        "expected_deliverables",
        "integrity_requirements",
        "scope_restrictions",
    )
    for key in required:
        if key not in config:
            raise M10ConfigError(f"M10 configuration missing field: {key}")
    if config["schema_version"] != M10_CONFIG_SCHEMA:
        raise M10ConfigError("M10 configuration schema_version mismatch")
    if config["milestone"] != M10_MILESTONE:
        raise M10ConfigError("M10 configuration milestone mismatch")
    if config["starting_checkpoint"] != M10_STARTING_CHECKPOINT:
        raise M10ConfigError("M10 starting_checkpoint mismatch")

    arch = _require_mapping(config["selected_architecture"], "selected_architecture")
    if arch.get("candidate_id") != M10_K03_CANDIDATE_ID:
        raise M10ConfigError("M10 locked candidate id mismatch")
    k03_rel = str(arch.get("k03_config_path", ""))
    k03_path = resolve_repo_path(k03_rel)
    if not k03_path.is_file() or sha256_file(k03_path) != M10_K03_CONFIG_SHA256:
        raise M10ConfigError("M10 locked K03 configuration missing or altered")
    if arch.get("k03_config_sha256") != M10_K03_CONFIG_SHA256:
        raise M10ConfigError("M10 K03 configuration hash mismatch")
    if tuple(arch.get("component_order", [])) != M10_COMPONENT_ORDER:
        raise M10ConfigError("M10 K03 component order mismatch")
    if dict(arch.get("component_m7_ids", {})) != M10_COMPONENT_M7_IDS:
        raise M10ConfigError("M10 K03 component M7 mapping mismatch")
    if dict(arch.get("component_model_kinds", {})) != M10_COMPONENT_MODEL_KINDS:
        raise M10ConfigError("M10 K03 component model-kinds mismatch")
    specs = _require_mapping(arch.get("component_feature_specs", {}), "component_feature_specs")
    expected_specs = {
        "component_a_aft_ecog": {
            "feature_space": None,
            "blocks": ["clinical_baseline", "ecog"],
            "raw_feature_count": 30,
            "production_encoded_feature_count": 39,
        },
        "component_b_xgbcox_ecog": {
            "feature_space": None,
            "blocks": ["clinical_baseline", "ecog"],
            "raw_feature_count": 30,
            "production_encoded_feature_count": 39,
        },
        "component_c_rank_transfer": {
            "feature_space": "F_SHARED_TRANSFER_V2",
            "blocks": None,
            "raw_feature_count": 146,
            "production_encoded_feature_count": 151,
        },
    }
    if {k: dict(v) for k, v in specs.items()} != expected_specs:
        raise M10ConfigError("M10 K03 component feature specification mismatch")
    weights = _require_mapping(arch.get("ensemble_weights", {}), "ensemble_weights")
    if set(weights) != set(M10_COMPONENT_ORDER) or abs(sum(float(v) for v in weights.values()) - 1.0) > 1e-12:
        raise M10ConfigError("M10 equal component-weight contract invalid")
    for value in weights.values():
        if abs(float(value) - (1.0 / 3.0)) > 1e-15:
            raise M10ConfigError("M10 component weights must be equal one-third each")
    if arch.get("ensemble_weight_rule") != "equal_one_third_each_component":
        raise M10ConfigError("M10 equal weight rule label mismatch")
    norm = _require_mapping(arch.get("normalization", {}), "selected_architecture.normalization")
    if (
        norm.get("method") != "training_reference_empirical_cdf_midrank"
        or norm.get("fit_on_validation_or_test_data") is not False
        or norm.get("no_second_normalization_of_combined_score") is not True
    ):
        raise M10ConfigError("M10 normalization contract mismatch")
    if arch.get("risk_direction") != "higher_prediction_means_higher_risk_of_earlier_progression":
        raise M10ConfigError("M10 risk direction mismatch")
    if dict(arch.get("production_model_fingerprints", {})) != M10_COMPONENT_MODEL_FINGERPRINTS:
        raise M10ConfigError("M10 production model fingerprint contract mismatch")

    stage_a = _require_mapping(config["stage_a_reference_contract"], "stage_a_reference_contract")
    refs = _require_mapping(stage_a.get("accepted_reference_values", {}), "accepted_reference_values")
    for key, expected in M10_EXPECTED_REFERENCE_VALUES.items():
        actual = refs.get(key)
        if isinstance(expected, str):
            if actual != expected:
                raise M10ConfigError(f"M10 reference contract mismatch: {key}")
        elif key == "owner_reported_public_leaderboard_rank":
            if int(actual) != int(expected):
                raise M10ConfigError("M10 owner public rank mismatch")
        else:
            if actual is None or abs(float(actual) - float(expected)) > 1e-15:
                raise M10ConfigError(f"M10 reference contract mismatch: {key}")
    if abs(float(refs.get("numerical_tolerance_for_rounded_reference_values", -1)) - M10_REFERENCE_VALUES_TOLERANCE) > 1e-15:
        raise M10ConfigError("M10 reference-value tolerance mismatch")
    if stage_a.get("confirmation_partition_accessed_in_m10") is not False:
        raise M10ConfigError("M10 must not access confirmation partition")
    _require_true(
        stage_a,
        ("no_additional_confirmation_inference_scoring_or_subgroup_exploration",),
        "stage_a_reference_contract",
    )
    if not isinstance(stage_a.get("comparison_limitations"), list) or len(stage_a["comparison_limitations"]) < 4:
        raise M10ConfigError("M10 Stage A comparison limitations missing")
    for key in ("confirmation_evidence_source_only", "owner_public_evidence_source"):
        p = resolve_repo_path(str(stage_a.get(key, "")))
        if not p.is_file():
            raise M10ConfigError(f"M10 Stage A evidence source missing: {key}")

    principles = _require_mapping(config["interpretation_principles"], "interpretation_principles")
    _require_true(
        principles,
        (
            "no_causal_claims",
            "no_treatment_recommendations",
            "no_masked_field_identity_inference",
            "no_unapproved_feature_removal",
        ),
        "interpretation_principles",
    )
    if not isinstance(principles.get("importance_vs_direction"), str) or "magnitude" not in principles["importance_vs_direction"]:
        raise M10ConfigError("M10 importance-vs-direction statement missing")

    groups = config["feature_groups"]
    if not isinstance(groups, list) or len(groups) != len(M10_FEATURE_GROUPS):
        raise M10ConfigError("M10 must define exactly eight predeclared feature groups")
    if tuple(str(g.get("group_id")) for g in groups) != M10_FEATURE_GROUPS:
        raise M10ConfigError("M10 feature-group ids/order mismatch")
    for group in groups:
        gid = str(group["group_id"])
        if tuple(group.get("accepted_raw_blocks", [])) != M10_GROUP_BLOCKS[gid]:
            raise M10ConfigError(f"M10 feature-group block mapping mismatch: {gid}")
        if group.get("label") != M10_GROUP_LABELS[gid]:
            raise M10ConfigError(f"M10 feature-group label mismatch: {gid}")
        if not str(group.get("description", "")).strip():
            raise M10ConfigError(f"M10 feature-group description missing: {gid}")

    perm = _require_mapping(config["permutation_importance_design"], "permutation_importance_design")
    if perm.get("method") != "coherent_patient_level_block_permutation_before_preprocessing":
        raise M10ConfigError("M10 permutation method mismatch")
    if int(perm.get("frozen_development_outer_fold_count", -1)) != M10_FROZEN_FOLD_COUNT:
        raise M10ConfigError("M10 permutation fold count mismatch")
    if int(perm.get("replicates_per_eligible_group_per_fold", -1)) != M10_PERMUTATION_REPLICATES:
        raise M10ConfigError("M10 permutation replicate count mismatch")
    seeds = _require_mapping(perm.get("seeds_by_group", {}), "permutation_importance_design.seeds_by_group")
    if set(seeds) != set(M10_FEATURE_GROUPS):
        raise M10ConfigError("M10 permutation seed group set mismatch")
    all_seeds: list[int] = []
    for gid in M10_FEATURE_GROUPS:
        values = seeds[gid]
        if not isinstance(values, list) or len(values) != M10_PERMUTATION_REPLICATES:
            raise M10ConfigError(f"M10 permutation seed count mismatch: {gid}")
        ints = [int(v) for v in values]
        if any(isinstance(v, bool) or not isinstance(v, int) for v in values):
            raise M10ConfigError(f"M10 permutation seeds must be integers: {gid}")
        if len(set(ints)) != M10_PERMUTATION_REPLICATES:
            raise M10ConfigError(f"M10 duplicate permutation seeds within group: {gid}")
        if ints != M10_EXPECTED_PERMUTATION_SEEDS[gid]:
            raise M10ConfigError(f"M10 permutation seeds differ from locked values: {gid}")
        all_seeds.extend(ints)
    if len(all_seeds) != len(set(all_seeds)):
        raise M10ConfigError("M10 permutation seeds must be globally unique")
    seed_derivation = _require_mapping(perm.get("seed_derivation", {}), "seed_derivation")
    if (
        seed_derivation.get("bit_generator") != "PCG64"
        or seed_derivation.get("sample_call") != "rng.permutation(n_validation_patients)"
        or list(seed_derivation.get("seed_sequence_inputs", []))
        != ["configured_permutation_seed", "repeat_seed", "outer_fold"]
    ):
        raise M10ConfigError("M10 permutation seed derivation contract mismatch")
    _require_true(
        perm,
        (
            "same_patient_permutation_across_affected_components",
            "preserve_within_block_patient_level_relationships",
            "apply_to_raw_engineered_features_before_preprocessing",
            "preprocessing_models_normalization_fitted_on_clean_training_only",
            "no_refit_preprocessing_model_or_normalizer_on_permuted_data",
            "no_feature_removal_or_model_modification",
            "no_causal_interpretation",
        ),
        "permutation_importance_design",
    )
    metric_def = _require_mapping(perm.get("importance_metric_definition", {}), "importance_metric_definition")
    if (
        metric_def.get("delta_c_index_permuted_minus_clean") != "C_permuted - C_clean"
        or not str(metric_def.get("importance_drop_clean_minus_permuted", "")).startswith("C_clean - C_permuted")
    ):
        raise M10ConfigError("M10 permutation metric definition mismatch")
    for key in (
        "permutation_unit",
        "eligibility_rule",
        "affected_component_rule",
        "derived_interaction_policy",
        "unavoidable_cross_block_inconsistency_note",
    ):
        if not str(perm.get(key, "")).strip():
            raise M10ConfigError(f"M10 permutation design field missing: {key}")

    rob = _require_mapping(config["robustness_audit_sources"], "robustness_audit_sources")
    for key in (
        "development_robustness_report",
        "development_schedule_robustness_report",
        "original_k03_robustness_report",
        "committed_confirmation_evaluation_report",
    ):
        p = resolve_repo_path(str(rob.get(key, "")))
        if not p.is_file():
            raise M10ConfigError(f"M10 robustness source missing: {key}")
    if tuple(rob.get("expected_frozen_scenario_ids", [])) != M10_FROZEN_SCENARIOS:
        raise M10ConfigError("M10 frozen robustness scenario list mismatch")
    if tuple(rob.get("expected_schedule_scenario_ids", [])) != M10_SCHEDULE_SCENARIOS:
        raise M10ConfigError("M10 schedule robustness scenario list mismatch")
    if (
        int(rob.get("expected_pseudo_domain_count", -1)) != 16
        or int(rob.get("expected_pseudo_domain_eligible_count", -1)) != 15
        or int(rob.get("expected_pseudo_domain_insufficient_count", -1)) != 1
    ):
        raise M10ConfigError("M10 pseudo-domain counts mismatch")
    if (
        rob.get("pseudo_domain_metric_status_eligible")
        != "eligible_within_domain_registry_diagnostic"
        or rob.get("pseudo_domain_metric_status_insufficient")
        != "descriptive_only_insufficient_support"
    ):
        raise M10ConfigError("M10 pseudo-domain status strings mismatch")
    _require_true(
        rob,
        ("no_new_stress_optimization", "committed_confirmation_evidence_is_prior_aggregate_only"),
        "robustness_audit_sources",
    )

    prod = _require_mapping(config["production_readiness_contract"], "production_readiness_contract")
    pop = _require_mapping(prod.get("planned_k04_training_population", {}), "planned_k04_training_population")
    for key, expected in M10_PRODUCTION_POPULATION_COUNTS.items():
        if int(pop.get(key, -1)) != expected:
            raise M10ConfigError(f"M10 K04 population count mismatch: {key}")
    if pop.get("registry_study_type_only") is not True or pop.get("source_file") != "data/train.csv":
        raise M10ConfigError("M10 K04 population source contract mismatch")
    if int(prod.get("current_locked_k03_fit_partition_patients", -1)) != 974:
        raise M10ConfigError("M10 current K03 fit partition size mismatch")
    if int(prod.get("confirmation_partition_patients_becoming_training_members", -1)) != 172:
        raise M10ConfigError("M10 confirmation partition member count mismatch")
    if (
        prod.get("confirmation_patients_become_non_independent_after_refit") is not True
        or prod.get("previously_recorded_confirmation_estimate_remains_independent_for_refit_model") is not False
        or prod.get("full_data_refit_executed_in_m10") is not False
        or prod.get("requires_separate_milestone_owner_authorization") is not True
        or prod.get("kaggle_notebook_generation_in_m10") is not False
        or prod.get("kaggle_execution_or_submission_in_m10") is not False
    ):
        raise M10ConfigError("M10 K04 readiness guard mismatch")
    if len(prod.get("allowed_changes_after_full_data_refit", [])) < 4 or len(prod.get("forbidden_changes", [])) < 5:
        raise M10ConfigError("M10 K04 allowed/forbidden change contract incomplete")
    deps = _require_mapping(prod.get("deployment_dependencies", {}), "deployment_dependencies")
    if dict(deps.get("required_packages", {})) != M10_DEPLOYMENT_PACKAGES:
        raise M10ConfigError("M10 deployment dependency pins mismatch")
    env = _require_mapping(prod.get("expected_runtime_environment", {}), "expected_runtime_environment")
    if env.get("cpu_only") is not True or env.get("gpu_required") is not False:
        raise M10ConfigError("M10 expected runtime must be CPU-only without GPU requirement")

    if tuple(config.get("expected_deliverables", [])) != M10_EXPECTED_DELIVERABLES:
        raise M10ConfigError("M10 expected deliverables mismatch")

    scope = _require_mapping(config["scope_restrictions"], "scope_restrictions")
    _require_true(
        scope,
        (
            "no_additional_confirmation_inference_or_scoring",
            "no_confirmation_subgroup_exploration",
            "no_model_selection_or_tuning",
            "no_feature_removal_based_on_importance",
            "no_full_data_refit",
            "no_kaggle_notebook_generation",
            "no_kaggle_execution_or_submission",
            "no_gpu_required_or_used",
            "no_m11_advancement",
            "no_causal_or_treatment_recommendation_claims",
            "no_masked_field_identity_inference",
            "patient_level_audit_artifacts_only_in_ignored_artifacts_m10",
        ),
        "scope_restrictions",
    )

    if verify_protected:
        _verify_protected_files(config, repo_root=Path(__file__).resolve().parents[3])
    return config, config_sha

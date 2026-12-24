"""M9.2 variance-reduction research configuration loader and contract validation."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any, Mapping, Sequence

M92_CONFIG_SCHEMA = "m9-2-variance-reduction-config-v1"
M92_STARTING_CHECKPOINT = "fbc9067ff7bfcdbfc6b7605f732bd1aa04b85b88"
M92_PANEL_IDS = (
    "REF_K03",
    "REF_M9_1_W10",
    "M9_2_SEED16",
    "M9_2_RANK16",
    "M9_2_FULL16",
    "M9_2_SEED16_TABICL",
    "M9_2_FULL16_TABICL",
)
M92_COMPONENT_KEYS = ("A0", "C0", "R0", "A16", "C16", "R16", "T730")
M92_FROZEN_SCENARIOS = (
    "S01", "S02_75pct", "S02_50pct", "S04", "S05a_ecg_absent", "S05b_qol_absent",
    "S05c_ecg_and_qol_absent", "S05d_longitudinal_absent", "S05e_prior_history_absent",
    "S03_input_ablation", "K01_S_ECOG_DROPOUT", "K01_S_ECOG_BASELINE_ONLY",
    "K01_S_ECOG_FOLLOWUP_ONLY",
)
M92_SCHEDULE_SCENARIOS = (
    "SCHED_28D_CADENCE", "SCHED_56D_CADENCE", "SCHED_EARLY_FOLLOWUP_RETAINED",
    "SCHED_LATE_FOLLOWUP_RETAINED", "SCHED_ONE_FOLLOWUP_PER_TABLE_MODALITY",
    "SCHED_MISSING_LATE_FOLLOWUP", "SCHED_COMPLETE_QOL_DROPOUT",
)


class M92ConfigError(ValueError):
    """Invalid M9.2 configuration or contract."""


def _resolve_repo_path(path: str | Path) -> Path:
    p = Path(path)
    if p.is_absolute():
        return p
    return Path(__file__).resolve().parents[3] / p


def _sha256_file(path: str | Path) -> str:
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def _expected_component_weights() -> dict[str, dict[str, float]]:
    third = 1.0 / 3.0
    return {
        "REF_K03": {"A0": third, "C0": third, "R0": third, "A16": 0.0, "C16": 0.0, "R16": 0.0, "T730": 0.0},
        "REF_M9_1_W10": {"A0": 0.3, "C0": 0.3, "R0": 0.3, "A16": 0.0, "C16": 0.0, "R16": 0.0, "T730": 0.1},
        "M9_2_SEED16": {"A0": 0.0, "C0": 0.0, "R0": third, "A16": third, "C16": third, "R16": 0.0, "T730": 0.0},
        "M9_2_RANK16": {"A0": third, "C0": third, "R0": 0.0, "A16": 0.0, "C16": 0.0, "R16": third, "T730": 0.0},
        "M9_2_FULL16": {"A0": 0.0, "C0": 0.0, "R0": 0.0, "A16": third, "C16": third, "R16": third, "T730": 0.0},
        "M9_2_SEED16_TABICL": {"A0": 0.0, "C0": 0.0, "R0": 0.3, "A16": 0.3, "C16": 0.3, "R16": 0.0, "T730": 0.1},
        "M9_2_FULL16_TABICL": {"A0": 0.0, "C0": 0.0, "R0": 0.0, "A16": 0.3, "C16": 0.3, "R16": 0.3, "T730": 0.1},
    }


def load_m9_2_config(
    config_path: str | Path = "configs/m9_2_variance_reduction.json",
) -> tuple[dict[str, Any], str, dict[str, dict[str, Any]]]:
    path = _resolve_repo_path(config_path)
    if not path.is_file():
        raise M92ConfigError(f"M9.2 configuration not found: {path}")
    raw = path.read_bytes()
    try:
        config = json.loads(raw.decode("utf-8"))
    except json.JSONDecodeError as exc:
        raise M92ConfigError("M9.2 configuration is not valid JSON") from exc
    required = (
        "schema_version", "milestone", "starting_checkpoint", "owner_reported_external_evaluation",
        "frozen_m3", "k03_reference", "m9_1_reference", "m8a_foundation_reference",
        "m8c4_schedule_reference", "m8c_clinical_pseudo_domain_reference", "data_root",
        "local_artifacts_root", "runtime_policy", "stage_b_multi_seed", "stage_c_ranking_subsampling",
        "variance_reduction_protocol", "panel_candidates", "panel_freezing", "bootstrap",
        "robustness", "assessment_criteria", "integrity_requirements", "expected_deliverables",
    )
    for key in required:
        if key not in config:
            raise M92ConfigError(f"M9.2 configuration missing key: {key}")
    if config["schema_version"] != M92_CONFIG_SCHEMA:
        raise M92ConfigError("M9.2 configuration schema mismatch")
    if config["milestone"] != "M9.2" or config["starting_checkpoint"] != M92_STARTING_CHECKPOINT:
        raise M92ConfigError("M9.2 milestone/starting checkpoint mismatch")
    if config["data_root"] != "data" or config["local_artifacts_root"] != "artifacts/m9_2":
        raise M92ConfigError("M9.2 data/artifacts root mismatch")
    frozen = config["frozen_m3"]
    if (
        int(frozen["development_partition_size"]) != 974
        or int(frozen["confirmation_partition_size"]) != 172
        or frozen.get("confirmation_partition_untouched") is not True
    ):
        raise M92ConfigError("M9.2 frozen partition contract mismatch")
    for rel_key, hash_key in (
        ("config_path", "config_sha256"), ("fold_manifest_path", "fold_manifest_sha256"),
        ("robustness_protocol_path", "robustness_protocol_sha256"), ("m5_manifest_path", "m5_manifest_sha256"),
    ):
        p = _resolve_repo_path(frozen[rel_key])
        if not p.is_file() or _sha256_file(p) != str(frozen[hash_key]):
            raise M92ConfigError(f"M9.2 frozen M3 hash mismatch: {rel_key}")
    k03 = config["k03_reference"]
    for path_key, hash_key in (
        ("config_path", "config_sha256"), ("fixed_cv_path", "fixed_cv_sha256"),
        ("robustness_path", "robustness_sha256"), ("notebook_path", "notebook_sha256"),
        ("m7_reference_config_path", "m7_reference_config_sha256"),
    ):
        p = _resolve_repo_path(k03[path_key])
        if not p.is_file() or _sha256_file(p) != str(k03[hash_key]):
            raise M92ConfigError(f"M9.2 K03 reference hash mismatch: {path_key}")
    if tuple(k03["component_order"]) != (
        "component_a_aft_ecog", "component_b_xgbcox_ecog", "component_c_rank_transfer"
    ):
        raise M92ConfigError("M9.2 K03 component order mismatch")
    if k03["component_aliases"] != {
        "component_a_aft_ecog": "A0", "component_b_xgbcox_ecog": "C0", "component_c_rank_transfer": "R0"
    }:
        raise M92ConfigError("M9.2 K03 component aliases mismatch")
    if abs(float(k03["equal_component_weights"]) - 1.0 / 3.0) > 1e-15:
        raise M92ConfigError("M9.2 K03 equal component weights mismatch")
    for key, expected in (
        ("expected_clean_primary_c_index", 0.649927529242),
        ("expected_worst_stressed_c_index", 0.6422227588859797),
        ("expected_mean_stressed_c_index", 0.647185483631395),
    ):
        if abs(float(k03[key]) - expected) > 1e-12:
            raise M92ConfigError(f"M9.2 K03 expected reference mismatch: {key}")
    m91 = config["m9_1_reference"]
    m91_cfg = _resolve_repo_path(m91["config_path"])
    if not m91_cfg.is_file() or _sha256_file(m91_cfg) != str(m91["config_sha256"]):
        raise M92ConfigError("M9.2 M9.1 config hash mismatch")
    m91_hashes = dict(m91["report_hashes"])
    expected_m91_report_keys = {
        "reports/m9_component_registry.json", "reports/m9_reference_normalization.json",
        "reports/m9_ensemble_cv_results.json", "reports/m9_paired_comparisons.json",
        "reports/m9_robustness_results.json", "reports/m9_schedule_robustness.json",
        "reports/m9_complementarity.json", "reports/m9_candidate_comparison.csv",
        "reports/M9_1_robust_ensemble_research.md",
    }
    if set(m91_hashes) != expected_m91_report_keys:
        raise M92ConfigError("M9.2 M9.1 reference report set mismatch")
    for rel, expected_sha in m91_hashes.items():
        p = _resolve_repo_path(rel)
        if not p.is_file() or _sha256_file(p) != str(expected_sha):
            raise M92ConfigError(f"M9.2 M9.1 reference hash mismatch: {rel}")
    if m91.get("do_not_retrain_tabicl") is not True or m91.get("reconstruct_m9_1_w10_from_verified_artifacts") is not True:
        raise M92ConfigError("M9.2 M9.1 reuse guard missing")
    expected_m91_values = {
        "REF_M9_1_W10_clean_primary_c_index": 0.651638516494,
        "REF_M9_1_W10_worst_frozen_stress_primary_c_index": 0.643065125,
        "REF_M9_1_W10_mean_frozen_stress_primary_c_index": 0.648559823,
        "REF_TABICL730_normalized_clean_primary_c_index": 0.642519950438,
        "REF_TABICL730_normalized_worst_frozen_stress_primary_c_index": 0.637987544,
        "REF_TABICL730_normalized_mean_frozen_stress_primary_c_index": 0.640974256,
        "REF_K03_clean_primary_c_index": 0.649927529242,
        "REF_K03_worst_frozen_stress_primary_c_index": 0.642222758886,
        "REF_K03_mean_frozen_stress_primary_c_index": 0.647185483631,
    }
    if set(m91["expected_reference_values"]) != set(expected_m91_values):
        raise M92ConfigError("M9.2 M9.1 expected reference value keys mismatch")
    for key, expected in expected_m91_values.items():
        if abs(float(m91["expected_reference_values"][key]) - expected) > 1e-12:
            raise M92ConfigError(f"M9.2 M9.1 expected reference value mismatch: {key}")
    m8a = config["m8a_foundation_reference"]
    for key, hash_key in (("config_path", "config_sha256"), ("checkpoint_path", "checkpoint_sha256")):
        p = _resolve_repo_path(m8a[key])
        if not p.is_file() or _sha256_file(p) != str(m8a[hash_key]):
            raise M92ConfigError(f"M9.2 M8A reference hash mismatch: {key}")
    if m8a.get("tabicl_retraining_prohibited") is not True or m8a["candidate_id"] != "TABICL_V2_PSEUDO_RMST730_COMPACT":
        raise M92ConfigError("M9.2 M8A TabICL reference contract mismatch")
    sched = config["m8c4_schedule_reference"]
    for key, hash_key in (("config_path", "config_sha256"), ("schedule_report_path", "schedule_report_sha256")):
        p = _resolve_repo_path(sched[key])
        if not p.is_file() or _sha256_file(p) != str(sched[hash_key]):
            raise M92ConfigError(f"M9.2 M8C.4 reference hash mismatch: {key}")
    if tuple(str(s["scenario_id"]) for s in sched["schedule_scenarios"]) != M92_SCHEDULE_SCENARIOS:
        raise M92ConfigError("M9.2 schedule scenario IDs mismatch")
    if sched["schedule_version"] != "m8c4-schedule-stress-v1":
        raise M92ConfigError("M9.2 schedule version mismatch")
    m8c4_cfg = json.loads(_resolve_repo_path(sched["config_path"]).read_text(encoding="utf-8"))
    if [str(s["scenario_id"]) for s in m8c4_cfg["schedule_stress"]["scenarios"]] != list(M92_SCHEDULE_SCENARIOS):
        raise M92ConfigError("M9.2 schedule definition source mismatch")
    m8c = config["m8c_clinical_pseudo_domain_reference"]
    p = _resolve_repo_path(m8c["config_path"])
    if not p.is_file() or _sha256_file(p) != str(m8c["config_sha256"]):
        raise M92ConfigError("M9.2 M8C clinical reference hash mismatch")
    runtime = config["runtime_policy"]
    if (
        runtime.get("allow_gpu_execution") is not False
        or runtime.get("no_runtime_package_installation") is not True
        or runtime.get("no_model_download") is not True
        or runtime.get("no_kaggle_notebook_generation") is not True
        or runtime.get("no_kaggle_submission") is not True
        or runtime.get("no_deployment_promotion") is not True
    ):
        raise M92ConfigError("M9.2 runtime policy guard mismatch")
    if int(runtime["max_parallel_workers"]) != 3 or int(runtime["default_parallel_workers"]) != 1 or int(runtime["max_total_compute_threads"]) != 6 or int(runtime["xgboost_nthread"]) != 2:
        raise M92ConfigError("M9.2 runtime worker/thread policy mismatch")
    if float(runtime["process_tree_memory_target_gib"]) != 10.0:
        raise M92ConfigError("M9.2 memory target mismatch")
    if runtime["feasibility_fold"] != {"repeat_seed": 2027, "outer_fold": 0}:
        raise M92ConfigError("M9.2 feasibility fold mismatch")
    sb = config["stage_b_multi_seed"]
    if sb["seeds"] != list(range(16)) or int(sb["n_members"]) != 16:
        raise M92ConfigError("M9.2 Stage B seeds/members mismatch")
    if (
        sb["only_changed_model_parameter"] != "seed"
        or int(sb["fixed_num_boost_round"]) != 100
        or sb.get("no_early_stopping") is not True
        or sb.get("full_outer_training_partition") is not True
        or sb.get("no_outer_validation_feedback") is not True
        or sb.get("verify_seed0_prediction_parity") is not True
        or abs(float(sb["seed0_parity_tolerance"]) - 1e-12) > 1e-15
        or sb.get("no_seed_selection_or_discard_on_validation_performance") is not True
    ):
        raise M92ConfigError("M9.2 Stage B contract mismatch")
    sc = config["stage_c_ranking_subsampling"]
    if sc["seeds"] != list(range(16)) or int(sc["n_members"]) != 16 or abs(float(sc["fraction"]) - 0.8) > 1e-15:
        raise M92ConfigError("M9.2 Stage C sampling contract mismatch")
    if sc["feature_space"] != "F_SHARED_TRANSFER_V2" or sc["model_params"] != {"l2": 1.0, "max_iter": 400}:
        raise M92ConfigError("M9.2 Stage C model contract mismatch")
    for flag in (
        "preprocessing_fit_exclusively_on_member_subsample", "comparable_pairs_from_subsample_only",
        "retain_full_training_R0_matched_control", "no_duplicate_or_fabricated_rows",
        "no_validation_outcome_contamination",
    ):
        if sc.get(flag) is not True:
            raise M92ConfigError(f"M9.2 Stage C guard missing: {flag}")
    panels = config["panel_candidates"]
    if tuple(str(c["candidate_id"]) for c in panels) != M92_PANEL_IDS:
        raise M92ConfigError("M9.2 panel ID/order mismatch")
    expected_weights = _expected_component_weights()
    specs: dict[str, dict[str, Any]] = {}
    for entry in panels:
        cid = str(entry["candidate_id"])
        weights = {k: float(v) for k, v in entry["component_weights"].items()}
        if set(weights) != set(M92_COMPONENT_KEYS):
            raise M92ConfigError(f"M9.2 panel weight keys mismatch: {cid}")
        if any(w < -1e-15 or w > 1.0 + 1e-15 for w in weights.values()) or abs(sum(weights.values()) - 1.0) > 1e-12:
            raise M92ConfigError(f"M9.2 panel weights invalid: {cid}")
        for k in M92_COMPONENT_KEYS:
            if abs(weights[k] - expected_weights[cid][k]) > 1e-15:
                raise M92ConfigError(f"M9.2 panel weight arithmetic mismatch: {cid}:{k}")
        if not str(entry.get("formula", "")).strip() or not str(entry.get("description", "")).strip():
            raise M92ConfigError(f"M9.2 panel formula/description missing: {cid}")
        specs[cid] = dict(entry)
    pf = config["panel_freezing"]
    for flag in (
        "fixed_before_execution", "no_adaptive_or_continuous_weight_optimization",
        "no_bayesian_weight_search", "no_differential_evolution", "no_stacking",
        "no_subgroup_specific_weights", "no_public_leaderboard_optimization",
        "no_additional_seeds", "no_additional_subsampling_fractions",
        "no_additional_hyperparameter_combinations", "no_renormalization_of_combined_scores",
    ):
        if pf.get(flag) is not True:
            raise M92ConfigError(f"M9.2 panel freezing guard missing: {flag}")
    if int(pf["allowed_panel_size"]) != 7 or abs(float(pf["fixed_tabicl_weight"]) - 0.10) > 1e-15:
        raise M92ConfigError("M9.2 panel freezing contract mismatch")
    boot = config["bootstrap"]
    if int(boot["n_resamples"]) != 2000 or int(boot["seed"]) != 3201:
        raise M92ConfigError("M9.2 bootstrap contract mismatch")
    if boot["primary_reference"] != "REF_K03" or boot["secondary_reference"] != "REF_M9_1_W10":
        raise M92ConfigError("M9.2 bootstrap reference mismatch")
    got_panel_k03 = [tuple(x) for x in boot["panel_comparisons_vs_k03"]]
    expected_panel_k03 = [(cid, "REF_K03") for cid in M92_PANEL_IDS if cid != "REF_K03"]
    if got_panel_k03 != expected_panel_k03:
        raise M92ConfigError("M9.2 bootstrap vs K03 comparison mismatch")
    got_panel_w10 = [tuple(x) for x in boot["panel_comparisons_vs_m9_1_w10"]]
    expected_panel_w10 = [(cid, "REF_M9_1_W10") for cid in M92_PANEL_IDS if cid not in {"REF_K03", "REF_M9_1_W10"}]
    if got_panel_w10 != expected_panel_w10:
        raise M92ConfigError("M9.2 bootstrap vs M9.1 W10 comparison mismatch")
    if [tuple(x) for x in boot["tabicl_after_variance_reduction_comparisons"]] != [
        ("M9_2_SEED16_TABICL", "M9_2_SEED16"), ("M9_2_FULL16_TABICL", "M9_2_FULL16")
    ]:
        raise M92ConfigError("M9.2 bootstrap TabICL addition comparison mismatch")
    if [tuple(x) for x in boot["matched_component_comparisons"]] != [("A16", "A0"), ("C16", "C0"), ("R16", "R0")]:
        raise M92ConfigError("M9.2 bootstrap matched component comparison mismatch")
    rob = config["robustness"]
    if tuple(rob["frozen_scenarios"]) != M92_FROZEN_SCENARIOS or len(rob["frozen_scenarios"]) != 13:
        raise M92ConfigError("M9.2 frozen robustness scenarios mismatch")
    if tuple(rob["schedule_scenarios"]) != M92_SCHEDULE_SCENARIOS or len(rob["schedule_scenarios"]) != 7:
        raise M92ConfigError("M9.2 schedule scenarios mismatch")
    for flag in (
        "clean_fitted_state_reused_across_all_scenarios", "no_member_retraining_per_stress_scenario",
        "training_outcomes_unchanged", "training_derived_normalization_references_unchanged",
        "fitted_preprocessing_unchanged", "ensemble_weights_unchanged",
        "stress_only_validation_features", "reconstruct_k03_and_m9_1_w10_stresses_on_identical_folds",
        "verify_m9_1_reference_stresses_within_tolerance", "report_between_member_variance_changes_under_stress",
    ):
        if rob.get(flag) is not True:
            raise M92ConfigError(f"M9.2 robustness guard missing: {flag}")
    if rob.get("preprocessing_refit_on_stressed_validation") is not False:
        raise M92ConfigError("M9.2 robustness preprocessing refit guard mismatch")
    ac = config["assessment_criteria"]
    ra = ac["route_a_clean_improvement"]
    rb = ac["route_b_robustness_improvement"]
    if (
        abs(float(ra["clean_delta_vs_k03_min"]) - 0.003) > 1e-12
        or abs(float(ra["worst_frozen_stress_delta_vs_k03_min"]) - (-0.002)) > 1e-12
        or abs(float(ra["mean_frozen_stress_delta_vs_k03_min"]) - (-0.002)) > 1e-12
    ):
        raise M92ConfigError("M9.2 Route A criteria mismatch")
    if (
        abs(float(rb["worst_frozen_stress_delta_vs_k03_min"]) - 0.005) > 1e-12
        or abs(float(rb["mean_frozen_stress_delta_vs_k03_min"]) - 0.0) > 1e-12
        or abs(float(rb["clean_delta_vs_k03_min"]) - (-0.002)) > 1e-12
        or abs(float(rb["mean_schedule_stress_delta_vs_k03_min"]) - (-0.002)) > 1e-12
        or abs(float(rb["mean_eligible_within_domain_delta_vs_k03_min"]) - (-0.003)) > 1e-12
    ):
        raise M92ConfigError("M9.2 Route B criteria mismatch")
    if ac.get("report_improvement_vs_m9_1_w10") is not True:
        raise M92ConfigError("M9.2 improvement vs M9.1 W10 reporting guard missing")
    integrity = config["integrity_requirements"]
    for flag in (
        "preserve_19_raw_csv_files", "preserve_frozen_m3_development_confirmation_partitions",
        "preserve_m1_m9_1_evidence", "preserve_k01_k02_k03_configs_notebooks",
        "preserve_m8a_config_checkpoints_artifacts", "preserve_m8b_config_checkpoints_artifacts",
        "preserve_existing_isolated_environments", "use_only_frozen_974_development_partition",
        "confirmation_partition_untouched", "no_hidden_test_access", "no_transductive_fitting",
        "no_pseudo_labeling", "no_masked_code_identification", "no_kaggle_submission",
        "no_deployment_promotion", "no_kaggle_notebook_generation", "no_gpu_execution_under_m9_2",
        "no_m9_3_advancement", "no_revision_of_m9_1_thresholds", "no_retraining_of_tabicl",
        "no_member_retraining_for_each_stress_scenario",
        "no_member_selection_or_discarding_by_validation_performance",
        "patient_level_predictions_fitted_states_and_memberships_only_in_ignored_private_artifacts",
        "committed_reports_aggregate_only_no_patient_ids",
    ):
        if integrity.get(flag) is not True:
            raise M92ConfigError(f"M9.2 integrity guard missing/false: {flag}")
    protected = integrity["preserved_artifact_sha256"]
    required_protected = {
        "configs/m9_ensemble_research.json",
        "reports/m9_component_registry.json",
        "reports/m9_reference_normalization.json",
        "reports/m9_ensemble_cv_results.json",
        "reports/m9_paired_comparisons.json",
        "reports/m9_robustness_results.json",
        "reports/m9_schedule_robustness.json",
        "reports/m9_complementarity.json",
        "reports/m9_candidate_comparison.csv",
        "reports/M9_1_robust_ensemble_research.md",
        "configs/k03_calibration.json",
        "configs/m8a_foundation_models.json",
        "configs/m8c_clinical_domain_generalization.json",
        "configs/m8c4_temporal_harmonization.json",
    }
    if not required_protected.issubset(protected):
        raise M92ConfigError("M9.2 protected artifact list incomplete")
    for rel, expected_sha in protected.items():
        p = _resolve_repo_path(rel)
        actual = _sha256_file(p) if p.is_file() else None
        if actual != expected_sha:
            raise M92ConfigError(f"M9.2 protected artifact hash mismatch: {rel}")
    return config, hashlib.sha256(raw).hexdigest(), specs

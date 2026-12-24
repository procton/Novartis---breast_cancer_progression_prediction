"""M9.3 complementary native survival config loader and contract validation."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any

M93_CONFIG_SCHEMA = "m9-3-complementary-survival-config-v1"
M93_STARTING_CHECKPOINT = "940694739d7cc495bb5a2366130e4218f4bbe4b3"
M93_CPU_CANDIDATE_IDS = (
    "CPU_CATBOOST_COX_COMPACT",
    "CPU_CATBOOST_COX_TRANSFER",
    "CPU_CATBOOST_AFT_COMPACT",
    "CPU_CATBOOST_AFT_TRANSFER",
    "CPU_RANDOM_SURVIVAL_FOREST_COMPACT",
    "CPU_RANDOM_SURVIVAL_FOREST_TRANSFER",
    "CPU_EXTRA_SURVIVAL_TREES_COMPACT",
    "CPU_EXTRA_SURVIVAL_TREES_TRANSFER",
)
M93_REFERENCE_IDS = ("REF_K03", "REF_M9_1_W10")
M93_PANEL_IDS = (
    *M93_REFERENCE_IDS,
    *M93_CPU_CANDIDATE_IDS,
    *[
        candidate_id
        for cid in M93_CPU_CANDIDATE_IDS
        for candidate_id in (f"M9_3_A15_{cid}", f"M9_3_B15_{cid}")
    ],
)
M93_FROZEN_SCENARIOS = (
    "S01", "S02_75pct", "S02_50pct", "S04", "S05a_ecg_absent", "S05b_qol_absent",
    "S05c_ecg_and_qol_absent", "S05d_longitudinal_absent", "S05e_prior_history_absent",
    "S03_input_ablation", "K01_S_ECOG_DROPOUT", "K01_S_ECOG_BASELINE_ONLY",
    "K01_S_ECOG_FOLLOWUP_ONLY",
)
M93_SCHEDULE_SCENARIOS = (
    "SCHED_28D_CADENCE", "SCHED_56D_CADENCE", "SCHED_EARLY_FOLLOWUP_RETAINED",
    "SCHED_LATE_FOLLOWUP_RETAINED", "SCHED_ONE_FOLLOWUP_PER_TABLE_MODALITY",
    "SCHED_MISSING_LATE_FOLLOWUP", "SCHED_COMPLETE_QOL_DROPOUT",
)


class M93ConfigError(ValueError):
    """Invalid M9.3 configuration or contract."""


def _resolve_repo_path(path: str | Path) -> Path:
    p = Path(path)
    if p.is_absolute():
        return p
    return Path(__file__).resolve().parents[3] / p


def _sha256_file(path: str | Path) -> str:
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def _expected_component_weights() -> dict[str, dict[str, float]]:
    zero = {cid: 0.0 for cid in M93_CPU_CANDIDATE_IDS}
    expected: dict[str, dict[str, float]] = {}
    expected["REF_K03"] = {"K03": 1.0, "T730": 0.0, **zero}
    expected["REF_M9_1_W10"] = {"K03": 0.9, "T730": 0.1, **zero}
    for cid in M93_CPU_CANDIDATE_IDS:
        w = {"K03": 0.0, "T730": 0.0, **zero}
        w[cid] = 1.0
        expected[cid] = w
    for cid in M93_CPU_CANDIDATE_IDS:
        w = {"K03": 0.85, "T730": 0.0, **zero}
        w[cid] = 0.15
        expected[f"M9_3_A15_{cid}"] = w
        w2 = {"K03": 0.75, "T730": 0.10, **zero}
        w2[cid] = 0.15
        expected[f"M9_3_B15_{cid}"] = w2
    return expected


def load_m9_3_config(
    config_path: str | Path = "configs/m9_3_complementary_survival.json",
) -> tuple[dict[str, Any], str, dict[str, dict[str, Any]]]:
    path = _resolve_repo_path(config_path)
    if not path.is_file():
        raise M93ConfigError(f"M9.3 configuration not found: {path}")
    raw = path.read_bytes()
    try:
        config = json.loads(raw.decode("utf-8"))
    except json.JSONDecodeError as exc:
        raise M93ConfigError("M9.3 configuration is not valid JSON") from exc
    required = (
        "schema_version", "milestone", "starting_checkpoint", "owner_reported_external_evaluation",
        "frozen_m3", "k03_reference", "m9_1_reference", "m9_2_reference", "m8b_cpu_reference",
        "m8c4_schedule_reference", "m8c_clinical_pseudo_domain_reference", "feature_representations",
        "preprocessing", "data_root", "local_artifacts_root", "runtime_policy", "stage_c_evaluation",
        "normalization_protocol", "panel_freezing", "panel_candidates", "bootstrap", "robustness",
        "assessment_criteria", "integrity_requirements", "expected_deliverables",
    )
    for key in required:
        if key not in config:
            raise M93ConfigError(f"M9.3 configuration missing key: {key}")
    if config["schema_version"] != M93_CONFIG_SCHEMA:
        raise M93ConfigError("M9.3 configuration schema mismatch")
    if config["milestone"] != "M9.3" or config["starting_checkpoint"] != M93_STARTING_CHECKPOINT:
        raise M93ConfigError("M9.3 milestone/starting checkpoint mismatch")
    if config["data_root"] != "data" or config["local_artifacts_root"] != "artifacts/m9_3":
        raise M93ConfigError("M9.3 data/artifacts root mismatch")
    frozen = config["frozen_m3"]
    if (
        int(frozen["development_partition_size"]) != 974
        or int(frozen["confirmation_partition_size"]) != 172
        or frozen.get("confirmation_partition_untouched") is not True
    ):
        raise M93ConfigError("M9.3 frozen partition contract mismatch")
    for rel_key, hash_key in (
        ("config_path", "config_sha256"), ("fold_manifest_path", "fold_manifest_sha256"),
        ("robustness_protocol_path", "robustness_protocol_sha256"), ("m5_manifest_path", "m5_manifest_sha256"),
    ):
        p = _resolve_repo_path(frozen[rel_key])
        if not p.is_file() or _sha256_file(p) != str(frozen[hash_key]):
            raise M93ConfigError(f"M9.3 frozen M3 hash mismatch: {rel_key}")
    k03 = config["k03_reference"]
    for path_key, hash_key in (
        ("config_path", "config_sha256"), ("fixed_cv_path", "fixed_cv_sha256"),
        ("robustness_path", "robustness_sha256"), ("notebook_path", "notebook_sha256"),
    ):
        p = _resolve_repo_path(k03[path_key])
        if not p.is_file() or _sha256_file(p) != str(k03[hash_key]):
            raise M93ConfigError(f"M9.3 K03 reference hash mismatch: {path_key}")
    if abs(float(k03["expected_clean_primary_c_index"]) - 0.649927529242) > 1e-12 or abs(float(k03["expected_worst_stressed_c_index"]) - 0.6422227588859797) > 1e-12 or abs(float(k03["expected_mean_stressed_c_index"]) - 0.647185483631395) > 1e-12:
        raise M93ConfigError("M9.3 K03 expected reference mismatch")
    m91 = config["m9_1_reference"]
    p = _resolve_repo_path(m91["config_path"])
    if not p.is_file() or _sha256_file(p) != str(m91["config_sha256"]):
        raise M93ConfigError("M9.3 M9.1 config hash mismatch")
    if set(m91["report_hashes"]) != {
        "reports/m9_component_registry.json", "reports/m9_reference_normalization.json",
        "reports/m9_ensemble_cv_results.json", "reports/m9_paired_comparisons.json",
        "reports/m9_robustness_results.json", "reports/m9_schedule_robustness.json",
        "reports/m9_complementarity.json", "reports/m9_candidate_comparison.csv",
        "reports/M9_1_robust_ensemble_research.md",
    }:
        raise M93ConfigError("M9.3 M9.1 report set mismatch")
    for rel, expected_sha in m91["report_hashes"].items():
        p = _resolve_repo_path(rel)
        if not p.is_file() or _sha256_file(p) != str(expected_sha):
            raise M93ConfigError(f"M9.3 M9.1 report hash mismatch: {rel}")
    if abs(float(m91["expected_m9_1_w10_clean_primary_c_index"]) - 0.651638516494) > 1e-12 or abs(float(m91["expected_t730_normalized_clean_primary_c_index"]) - 0.642519950438) > 1e-12:
        raise M93ConfigError("M9.3 M9.1 expected values mismatch")
    if m91.get("reuse_checksum_verified_t730_artifacts_without_retraining") is not True:
        raise M93ConfigError("M9.3 M9.1 reuse guard missing")
    m92 = config["m9_2_reference"]
    p = _resolve_repo_path(m92["config_path"])
    if not p.is_file() or _sha256_file(p) != str(m92["config_sha256"]):
        raise M93ConfigError("M9.3 M9.2 config hash mismatch")
    if len(m92["report_hashes"]) < 9:
        raise M93ConfigError("M9.3 M9.2 report hashes incomplete")
    for rel, expected_sha in m92["report_hashes"].items():
        p = _resolve_repo_path(rel)
        if not p.is_file() or _sha256_file(p) != str(expected_sha):
            raise M93ConfigError(f"M9.3 M9.2 report hash mismatch: {rel}")
    m8b = config["m8b_cpu_reference"]
    for path_key, hash_key in (
        ("config_path", "config_sha256"), ("accepted_smoke_report_path", "accepted_smoke_report_sha256"),
    ):
        p = _resolve_repo_path(m8b[path_key])
        if not p.is_file() or _sha256_file(p) != str(m8b[hash_key]):
            raise M93ConfigError(f"M9.3 M8B reference hash mismatch: {path_key}")
    for rel, expected_sha in m8b["adapter_source_sha256"].items():
        p = _resolve_repo_path(rel)
        if not p.is_file() or _sha256_file(p) != str(expected_sha):
            raise M93ConfigError(f"M9.3 M8B adapter source hash mismatch: {rel}")
    if not _resolve_repo_path(m8b["isolated_venv_python"]).is_file():
        raise M93ConfigError("M9.3 isolated M8B CPU Python missing")
    if m8b.get("main_accepted_environment_unchanged") is not True:
        raise M93ConfigError("M9.3 main environment preservation guard missing")
    m8b_cfg = json.loads(_resolve_repo_path(m8b["config_path"]).read_text(encoding="utf-8"))
    current_cpus = [c for c in m8b_cfg["candidates"] if c.get("execution_scope") == "local_cpu_isolated"]
    if [c["candidate_id"] for c in current_cpus] != list(M93_CPU_CANDIDATE_IDS):
        raise M93ConfigError("M9.3 M8B current CPU candidate set mismatch")
    if current_cpus != list(m8b["candidate_entries"]):
        raise M93ConfigError("M9.3 locked CPU candidate entries differ from accepted M8B config")
    if tuple(m8b["candidate_ids"]) != M93_CPU_CANDIDATE_IDS:
        raise M93ConfigError("M9.3 locked CPU candidate IDs mismatch")
    for rep in ("compact_encoded", "transfer_encoded"):
        if m8b_cfg["feature_representations"][rep] != config["feature_representations"][rep]:
            raise M93ConfigError(f"M9.3 feature representation mismatch vs M8B: {rep}")
    expected_prep = {**m8b_cfg["preprocessing"], "policy": "clinical_value_focused"}
    if config["preprocessing"] != expected_prep:
        raise M93ConfigError("M9.3 preprocessing mismatch vs M8B/M5 policy")
    smoke = json.loads(_resolve_repo_path(m8b["accepted_smoke_report_path"]).read_text(encoding="utf-8"))
    if smoke.get("status") != "PASS" or smoke.get("synthetic_only") is not True:
        raise M93ConfigError("M9.3 accepted M8B CPU smoke report status/scope mismatch")
    if smoke["environment"]["python_version"] != m8b["expected_environment"]["python_version"]:
        raise M93ConfigError("M9.3 expected Python version mismatch vs accepted smoke")
    for pkg, ver in m8b["expected_environment"]["packages"].items():
        if smoke["environment"]["packages"].get(pkg) != ver:
            raise M93ConfigError(f"M9.3 expected package version mismatch vs accepted smoke: {pkg}")
    smoke_ids = [r["candidate_id"] for r in smoke["results"]]
    if tuple(smoke_ids) != M93_CPU_CANDIDATE_IDS:
        raise M93ConfigError("M9.3 accepted smoke candidate set mismatch")
    for res, cand in zip(smoke["results"], m8b["candidate_entries"]):
        if res["model_kind"] != cand["model_kind"] or res["feature_representation"] != cand["feature_representation"] or res["risk_conversion"] != cand["risk_conversions"][0]:
            raise M93ConfigError(f"M9.3 accepted smoke result contract mismatch: {res['candidate_id']}")
    sched = config["m8c4_schedule_reference"]
    for path_key, hash_key in (("config_path", "config_sha256"), ("schedule_report_path", "schedule_report_sha256")):
        p = _resolve_repo_path(sched[path_key])
        if not p.is_file() or _sha256_file(p) != str(sched[hash_key]):
            raise M93ConfigError(f"M9.3 M8C.4 reference hash mismatch: {path_key}")
    if tuple(str(s["scenario_id"]) for s in sched["schedule_scenarios"]) != M93_SCHEDULE_SCENARIOS:
        raise M93ConfigError("M9.3 schedule scenario IDs mismatch")
    m8c = config["m8c_clinical_pseudo_domain_reference"]
    p = _resolve_repo_path(m8c["config_path"])
    if not p.is_file() or _sha256_file(p) != str(m8c["config_sha256"]):
        raise M93ConfigError("M9.3 M8C clinical reference hash mismatch")
    runtime = config["runtime_policy"]
    if (
        runtime.get("allow_gpu_execution") is not False or runtime.get("no_runtime_package_installation") is not True
        or runtime.get("no_model_download") is not True or runtime.get("no_kaggle_notebook_generation") is not True
        or runtime.get("no_kaggle_submission") is not True or runtime.get("no_deployment_promotion") is not True
    ):
        raise M93ConfigError("M9.3 runtime policy guard mismatch")
    if (
        int(runtime["max_parallel_workers"]) != 1 or int(runtime["max_total_compute_threads"]) != 6
        or float(runtime["process_tree_memory_target_gib"]) != 10.0 or int(runtime["model_thread_count_fixed"]) != 4
    ):
        raise M93ConfigError("M9.3 resource policy mismatch")
    if runtime["feasibility_fold"] != {"repeat_seed": 2027, "outer_fold": 0} or runtime.get("require_feasibility_fold_before_full_scaling") is not True:
        raise M93ConfigError("M9.3 feasibility fold contract mismatch")
    s = config["stage_c_evaluation"]
    if s["repeat_seeds"] != [2027, 2028, 2029] or s["outer_folds"] != [0, 1, 2, 3, 4] or int(s["total_folds"]) != 15:
        raise M93ConfigError("M9.3 CV fold contract mismatch")
    for flag in (
        "fold_local_feature_preprocessing", "training_only_transformations", "no_outer_validation_early_stopping",
        "no_hyperparameter_selection", "no_new_hyperparameter_combinations",
        "fit_once_per_outer_fold_and_reuse_for_all_scenarios", "no_independent_retraining_per_stress_scenario",
        "all_eight_candidates_15_folds_no_outcome_based_shortlist",
    ):
        if s.get(flag) is not True:
            raise M93ConfigError(f"M9.3 stage C guard missing: {flag}")
    norm = config["normalization_protocol"]
    for flag in (
        "fitted_exclusively_on_outer_training_partition_reference_predictions",
        "no_second_normalization_of_combined_k03", "k03_normalization_preserved_from_accepted_artifacts",
        "t730_reused_from_verified_m9_1_m9_2_artifacts", "combined_ensemble_formula_arithmetic_preserves_component_ties",
    ):
        if norm.get(flag) is not True:
            raise M93ConfigError(f"M9.3 normalization guard missing: {flag}")
    pf = config["panel_freezing"]
    for flag in (
        "fixed_before_execution", "no_adaptive_optimization", "no_additional_weights", "no_seed_search",
        "no_subgroup_routing", "no_stacking", "no_public_leaderboard_optimization",
        "no_renormalization_of_combined_scores",
    ):
        if pf.get(flag) is not True:
            raise M93ConfigError(f"M9.3 panel freezing guard missing: {flag}")
    if int(pf["allowed_panel_size"]) != 26 or int(pf["n_reference_rows"]) != 2 or int(pf["n_standalone_component_rows"]) != 8 or int(pf["n_ensemble_candidate_rows"]) != 16:
        raise M93ConfigError("M9.3 panel size contract mismatch")
    if pf["variant_a_formula"] != "0.85 * K03 + 0.15 * P_i" or pf["variant_b_formula"] != "0.75 * K03 + 0.10 * T730 + 0.15 * P_i":
        raise M93ConfigError("M9.3 ensemble variant formulas mismatch")
    panel = config["panel_candidates"]
    if tuple(str(c["candidate_id"]) for c in panel) != M93_PANEL_IDS:
        raise M93ConfigError("M9.3 panel ID/order mismatch")
    expected_weights = _expected_component_weights()
    specs: dict[str, dict[str, Any]] = {}
    for entry in panel:
        cid = str(entry["candidate_id"])
        w = {k: float(v) for k, v in entry["component_weights"].items()}
        if set(w) != {"K03", "T730", *M93_CPU_CANDIDATE_IDS}:
            raise M93ConfigError(f"M9.3 panel weight keys mismatch: {cid}")
        if any(v < -1e-15 or v > 1.0 + 1e-15 for v in w.values()) or abs(sum(w.values()) - 1.0) > 1e-12:
            raise M93ConfigError(f"M9.3 panel weights invalid: {cid}")
        for key in w:
            if abs(w[key] - expected_weights[cid][key]) > 1e-15:
                raise M93ConfigError(f"M9.3 panel weight arithmetic mismatch: {cid}:{key}")
        if not str(entry.get("formula", "")).strip() or not str(entry.get("description", "")).strip():
            raise M93ConfigError(f"M9.3 panel formula/description missing: {cid}")
        if bool(entry.get("screening_eligible")) != (cid not in M93_REFERENCE_IDS):
            raise M93ConfigError(f"M9.3 panel screening eligibility mismatch: {cid}")
        specs[cid] = dict(entry)
    boot = config["bootstrap"]
    if int(boot["n_resamples"]) != 2000 or int(boot["seed"]) != 3201:
        raise M93ConfigError("M9.3 bootstrap contract mismatch")
    if boot["primary_reference"] != "REF_K03" or boot["secondary_reference"] != "REF_M9_1_W10":
        raise M93ConfigError("M9.3 bootstrap reference mismatch")
    if len(boot["panel_comparisons_vs_k03"]) != 25 or len(boot["panel_comparisons_vs_m9_1_w10"]) != 25 or len(boot["ensemble_minus_standalone_comparisons"]) != 16:
        raise M93ConfigError("M9.3 bootstrap comparison counts mismatch")
    if [tuple(x) for x in boot["panel_comparisons_vs_k03"]] != [(cid, "REF_K03") for cid in M93_PANEL_IDS if cid != "REF_K03"]:
        raise M93ConfigError("M9.3 bootstrap vs K03 list mismatch")
    if [tuple(x) for x in boot["panel_comparisons_vs_m9_1_w10"]] != [(cid, "REF_M9_1_W10") for cid in M93_PANEL_IDS if cid != "REF_M9_1_W10"]:
        raise M93ConfigError("M9.3 bootstrap vs W10 list mismatch")
    expected_ens = [
        *[(f"M9_3_A15_{cid}", cid) for cid in M93_CPU_CANDIDATE_IDS],
        *[(f"M9_3_B15_{cid}", cid) for cid in M93_CPU_CANDIDATE_IDS],
    ]
    if [tuple(x) for x in boot["ensemble_minus_standalone_comparisons"]] != expected_ens:
        raise M93ConfigError("M9.3 bootstrap ensemble-vs-standalone list mismatch")
    rob = config["robustness"]
    if tuple(rob["frozen_scenarios"]) != M93_FROZEN_SCENARIOS or len(rob["frozen_scenarios"]) != 13:
        raise M93ConfigError("M9.3 frozen scenario list mismatch")
    if tuple(rob["schedule_scenarios"]) != M93_SCHEDULE_SCENARIOS or len(rob["schedule_scenarios"]) != 7:
        raise M93ConfigError("M9.3 schedule scenario list mismatch")
    for flag in (
        "fit_once_per_outer_fold_reuse_same_fitted_state_all_scenarios",
        "no_independent_retraining_per_stress_scenario", "clean_fitted_pipeline_reused_across_all_scenarios",
        "training_outcomes_unchanged", "training_derived_normalization_references_unchanged",
        "fitted_preprocessing_unchanged", "ensemble_weights_unchanged", "stress_only_validation_features",
        "reconstruct_k03_and_m9_1_w10_stresses_on_identical_folds", "verify_m9_2_reference_stresses_exact",
    ):
        if rob.get(flag) is not True:
            raise M93ConfigError(f"M9.3 robustness guard missing: {flag}")
    if rob.get("preprocessing_refit_on_stressed_validation") is not False:
        raise M93ConfigError("M9.3 robustness preprocessing guard mismatch")
    ac = config["assessment_criteria"]
    ra = ac["route_a_clean_improvement"]
    rb = ac["route_b_robustness_improvement"]
    if (
        abs(float(ra["clean_delta_vs_k03_min"]) - 0.003) > 1e-12
        or abs(float(ra["worst_frozen_stress_delta_vs_k03_min"]) - (-0.002)) > 1e-12
        or abs(float(ra["mean_frozen_stress_delta_vs_k03_min"]) - (-0.002)) > 1e-12
    ):
        raise M93ConfigError("M9.3 Route A criteria mismatch")
    if (
        abs(float(rb["worst_frozen_stress_delta_vs_k03_min"]) - 0.005) > 1e-12
        or abs(float(rb["mean_frozen_stress_delta_vs_k03_min"]) - 0.0) > 1e-12
        or abs(float(rb["clean_delta_vs_k03_min"]) - (-0.002)) > 1e-12
        or abs(float(rb["mean_schedule_stress_delta_vs_k03_min"]) - (-0.002)) > 1e-12
        or abs(float(rb["mean_eligible_within_domain_delta_vs_k03_min"]) - (-0.003)) > 1e-12
    ):
        raise M93ConfigError("M9.3 Route B criteria mismatch")
    for flag in (
        "report_improvement_vs_m9_1_w10", "distinguish_standalone_vs_ensemble_contribution",
        "statistical_significance_claim_prohibited_when_ci_includes_zero", "close_branch_if_no_candidate_passes",
    ):
        if ac.get(flag) is not True:
            raise M93ConfigError(f"M9.3 assessment guard missing: {flag}")
    integrity = config["integrity_requirements"]
    for flag in (
        "preserve_19_raw_csv_files", "preserve_frozen_m3_development_confirmation_partitions",
        "preserve_m1_m9_2_evidence", "preserve_k01_k02_k03_configs_notebooks",
        "preserve_m8a_config_checkpoints_artifacts", "preserve_m8b_config_checkpoints_artifacts_smoke_reports",
        "preserve_existing_isolated_environments", "do_not_modify_main_accepted_environment",
        "use_only_frozen_974_development_partition", "confirmation_partition_untouched",
        "no_hidden_test_access", "no_transductive_fitting", "no_pseudo_labeling",
        "no_masked_code_identification", "no_public_leaderboard_tuning", "no_kaggle_submission",
        "no_deployment_promotion", "no_kaggle_notebook_generation", "no_gpu_execution_under_m9_3",
        "no_m10_advancement", "no_confirmation_evaluation", "no_full_data_refitting",
        "no_m9_1_threshold_changes", "no_new_hyperparameter_combinations",
        "no_seed_count_or_weight_search", "no_tabicl_retraining",
        "no_independent_model_retraining_for_each_stress_scenario",
        "patient_level_predictions_fitted_states_and_artifacts_only_in_ignored_private_artifacts",
        "committed_reports_aggregate_only_no_patient_ids",
    ):
        if integrity.get(flag) is not True:
            raise M93ConfigError(f"M9.3 integrity guard missing/false: {flag}")
    protected = integrity["preserved_artifact_sha256"]
    required_protected = {
        "configs/m8b_gpu_research.json", "reports/m8b_cpu_adapter_smoke.json",
        "src/novartis_pfs/m8b/cpu_survival.py", "configs/m9_2_variance_reduction.json",
        "reports/m9_2_candidate_comparison.csv", "configs/m9_ensemble_research.json",
        "reports/m9_reference_normalization.json", "configs/k03_calibration.json",
        "experiments/local/m8a/checkpoints/tabicl-regressor-v2-20260212.ckpt",
    }
    if not required_protected.issubset(protected):
        raise M93ConfigError("M9.3 protected artifact list incomplete")
    for rel, expected_sha in protected.items():
        p = _resolve_repo_path(rel)
        actual = _sha256_file(p) if p.is_file() else None
        if actual != expected_sha:
            raise M93ConfigError(f"M9.3 protected artifact hash mismatch: {rel}")
    expected_deliv = {
        "config", "adapter_verification", "cv_results", "paired_comparisons", "complementarity",
        "robustness_results", "schedule_robustness", "candidate_comparison_csv",
        "runtime_resources", "report_markdown",
    }
    if set(config["expected_deliverables"]) != expected_deliv:
        raise M93ConfigError("M9.3 expected deliverables keys mismatch")
    return config, hashlib.sha256(raw).hexdigest(), specs

"""M9.1 ensemble research configuration loader and contract validation."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any, Mapping, Sequence

M9_CONFIG_SCHEMA = "m9-ensemble-research-config-v1"
M9_STARTING_CHECKPOINT = "c305856b63b42f1f4d2a5a3a86435ebebf26d06a"
EXPECTED_PANEL_IDS = (
    "REF_K03",
    "REF_TABICL730",
    "REF_TABICL1095",
    "M9_1_TABICL730_W10",
    "M9_1_TABICL730_W20",
    "M9_1_TABICL730_W33",
    "M9_1_TABICL1095_W20",
    "M9_1_TABICLDUAL_W20",
)
EXPECTED_FROZEN_SCENARIOS = (
    "S01", "S02_75pct", "S02_50pct", "S04", "S05a_ecg_absent", "S05b_qol_absent",
    "S05c_ecg_and_qol_absent", "S05d_longitudinal_absent", "S05e_prior_history_absent",
    "S03_input_ablation", "K01_S_ECOG_DROPOUT", "K01_S_ECOG_BASELINE_ONLY", "K01_S_ECOG_FOLLOWUP_ONLY",
)
EXPECTED_SCHEDULE_SCENARIOS = (
    "SCHED_28D_CADENCE", "SCHED_56D_CADENCE", "SCHED_EARLY_FOLLOWUP_RETAINED",
    "SCHED_LATE_FOLLOWUP_RETAINED", "SCHED_ONE_FOLLOWUP_PER_TABLE_MODALITY",
    "SCHED_MISSING_LATE_FOLLOWUP", "SCHED_COMPLETE_QOL_DROPOUT",
)


class M9ConfigError(ValueError):
    """Invalid M9.1 configuration or contract."""


def _resolve_repo_path(path: str | Path) -> Path:
    p = Path(path)
    if p.is_absolute():
        return p
    return Path(__file__).resolve().parents[3] / p


def _sha256_file(path: str | Path) -> str:
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def load_m9_config(config_path: str | Path = "configs/m9_ensemble_research.json") -> tuple[dict[str, Any], str, dict[str, dict[str, Any]]]:
    path = _resolve_repo_path(config_path)
    if not path.is_file():
        raise M9ConfigError(f"M9.1 configuration not found: {path}")
    raw = path.read_bytes()
    try:
        config = json.loads(raw.decode("utf-8"))
    except json.JSONDecodeError as exc:
        raise M9ConfigError("M9.1 configuration is not valid JSON") from exc
    required = (
        "schema_version", "milestone", "starting_checkpoint", "owner_reported_external_evaluation",
        "frozen_m3", "k03_reference", "m8a_foundation_reference", "m8c4_schedule_reference",
        "m8c_clinical_pseudo_domain_reference", "data_root", "local_artifacts_root", "runtime_policy",
        "normalization_protocol", "panel_candidates", "panel_freezing", "bootstrap", "robustness",
        "assessment_criteria", "integrity_requirements", "expected_deliverables",
    )
    for key in required:
        if key not in config:
            raise M9ConfigError(f"M9.1 configuration missing key: {key}")
    if config["schema_version"] != M9_CONFIG_SCHEMA:
        raise M9ConfigError("M9.1 configuration schema mismatch")
    if config["milestone"] != "M9.1" or config["starting_checkpoint"] != M9_STARTING_CHECKPOINT:
        raise M9ConfigError("M9.1 milestone/starting checkpoint mismatch")
    if config["data_root"] != "data" or config["local_artifacts_root"] != "artifacts/m9_1":
        raise M9ConfigError("M9.1 data/artifacts root mismatch")
    frozen = config["frozen_m3"]
    if (
        int(frozen["development_partition_size"]) != 974
        or int(frozen["confirmation_partition_size"]) != 172
        or frozen.get("confirmation_partition_untouched") is not True
    ):
        raise M9ConfigError("M9.1 frozen partition contract mismatch")
    for key in ("config_path", "fold_manifest_path", "robustness_protocol_path", "m5_manifest_path"):
        path_key = key
        hash_key = key.replace("_path", "_sha256")
        if not (_resolve_repo_path(frozen[path_key])).is_file():
            raise M9ConfigError(f"M9.1 missing frozen path: {frozen[path_key]}")
        if _sha256_file(_resolve_repo_path(frozen[path_key])) != str(frozen[hash_key]):
            raise M9ConfigError(f"M9.1 frozen hash mismatch: {key}")
    k03 = config["k03_reference"]
    for path_key, hash_key in (
        ("config_path", "config_sha256"), ("fixed_cv_path", "fixed_cv_sha256"),
        ("robustness_path", "robustness_sha256"), ("notebook_path", "notebook_sha256"),
        ("m7_reference_config_path", "m7_reference_config_sha256"),
    ):
        p = _resolve_repo_path(k03[path_key])
        if not p.is_file() or _sha256_file(p) != str(k03[hash_key]):
            raise M9ConfigError(f"M9.1 K03 reference hash mismatch: {path_key}")
    if tuple(k03["component_order"]) != ("component_a_aft_ecog", "component_b_xgbcox_ecog", "component_c_rank_transfer"):
        raise M9ConfigError("M9.1 K03 component order mismatch")
    if abs(float(k03["equal_component_weights"]) - 1.0 / 3.0) > 1e-15:
        raise M9ConfigError("M9.1 K03 equal component weights must be 1/3")
    m8a = config["m8a_foundation_reference"]
    for path_key, hash_key in (
        ("config_path", "config_sha256"), ("cv_results_path", "cv_results_sha256"),
        ("robustness_results_path", "robustness_results_sha256"), ("checkpoint_path", "checkpoint_sha256"),
    ):
        p = _resolve_repo_path(m8a[path_key])
        if not p.is_file() or _sha256_file(p) != str(m8a[hash_key]):
            raise M9ConfigError(f"M9.1 M8A reference hash mismatch: {path_key}")
    if m8a["checkpoint_path"] != "experiments/local/m8a/checkpoints/tabicl-regressor-v2-20260212.ckpt":
        raise M9ConfigError("M9.1 TabICL checkpoint path mismatch")
    if m8a["isolated_python"] != "experiments/local/m8a/venv/bin/python":
        raise M9ConfigError("M9.1 isolated CPU environment path mismatch")
    if int(m8a["candidate_rmst730"]["pseudo_horizon_days"]) != 730 or int(m8a["candidate_rmst1095"]["pseudo_horizon_days"]) != 1095:
        raise M9ConfigError("M9.1 TabICL horizon definitions mismatch")
    for cid, cand in (("TABICL_V2_PSEUDO_RMST730_COMPACT", m8a["candidate_rmst730"]), ("TABICL_V2_PSEUDO_RMST1095_COMPACT", m8a["candidate_rmst1095"])):
        if cand["candidate_id"] != cid or cand["model_kind"] != "tabicl" or cand["feature_representation"] != "compact_encoded":
            raise M9ConfigError(f"M9.1 TabICL candidate mismatch: {cid}")
        if cand["model_config"]["checkpoint_sha256"] != m8a["checkpoint_sha256"]:
            raise M9ConfigError(f"M9.1 TabICL checkpoint SHA mismatch inside candidate {cid}")
        if cand["model_config"]["device"] != "cpu" or cand["model_config"]["allow_auto_download"] is not False:
            raise M9ConfigError(f"M9.1 TabICL execution must be CPU offline for {cid}")
        if cand["primary_risk_conversion"] != "neg_predicted_pseudo_rmst":
            raise M9ConfigError(f"M9.1 TabICL risk conversion mismatch for {cid}")
    if m8a.get("do_not_modify_accepted_m8a_artifacts") is not True:
        raise M9ConfigError("M9.1 must not modify accepted M8A artifacts")
    sched = config["m8c4_schedule_reference"]
    if _sha256_file(_resolve_repo_path(sched["config_path"])) != str(sched["config_sha256"]):
        raise M9ConfigError("M9.1 M8C.4 schedule reference config hash mismatch")
    if _sha256_file(_resolve_repo_path(sched["schedule_report_path"])) != str(sched["schedule_report_sha256"]):
        raise M9ConfigError("M9.1 M8C.4 schedule report hash mismatch")
    if tuple(str(s["scenario_id"]) for s in sched["schedule_scenarios"]) != EXPECTED_SCHEDULE_SCENARIOS:
        raise M9ConfigError("M9.1 schedule scenario IDs mismatch")
    if sched["schedule_version"] != "m8c4-schedule-stress-v1":
        raise M9ConfigError("M9.1 schedule version mismatch")
    m8c4_cfg = json.loads(_resolve_repo_path(sched["config_path"]).read_text(encoding="utf-8"))
    if [
        str(s["scenario_id"]) for s in m8c4_cfg["schedule_stress"]["scenarios"]
    ] != list(EXPECTED_SCHEDULE_SCENARIOS):
        raise M9ConfigError("M9.1 schedule definition source mismatch")
    if _sha256_file(_resolve_repo_path(config["m8c_clinical_pseudo_domain_reference"]["config_path"])) != str(
        config["m8c_clinical_pseudo_domain_reference"]["config_sha256"]
    ):
        raise M9ConfigError("M9.1 M8C clinical pseudo-domain config hash mismatch")
    if config["normalization_protocol"].get("self_target_exposure_prohibited") is not True or config["normalization_protocol"].get("outer_validation_or_test_reference_prohibited") is not True:
        raise M9ConfigError("M9.1 normalization protocol leakage guards missing")
    if config["panel_freezing"].get("fixed_before_execution") is not True:
        raise M9ConfigError("M9.1 panel must be locked before execution")
    for flag in (
        "no_adaptive_weight_optimization", "no_bayesian_weight_search", "no_differential_evolution",
        "no_stacking", "no_subgroup_specific_weights", "no_public_leaderboard_optimization",
    ):
        if config["panel_freezing"].get(flag) is not True:
            raise M9ConfigError(f"M9.1 panel freezing guard missing: {flag}")
    candidates = config["panel_candidates"]
    specs: dict[str, dict[str, Any]] = {}
    if tuple(str(c["candidate_id"]) for c in candidates) != EXPECTED_PANEL_IDS:
        raise M9ConfigError("M9.1 locked panel IDs/order mismatch")
    for entry in candidates:
        cid = str(entry["candidate_id"])
        weights = {k: float(v) for k, v in entry["weights"].items()}
        if set(weights) != {"K03", "TABICL730", "TABICL1095"}:
            raise M9ConfigError(f"M9.1 candidate weight keys mismatch: {cid}")
        if any(not (-1e-15 <= w <= 1.0 + 1e-15) for w in weights.values()) or abs(sum(weights.values()) - 1.0) > 1e-12:
            raise M9ConfigError(f"M9.1 candidate weights invalid: {cid}")
        if not str(entry.get("formula", "")).strip():
            raise M9ConfigError(f"M9.1 candidate formula missing: {cid}")
        specs[cid] = dict(entry)
    expected_weights = {
        "REF_K03": (1.0, 0.0, 0.0),
        "REF_TABICL730": (0.0, 1.0, 0.0),
        "REF_TABICL1095": (0.0, 0.0, 1.0),
        "M9_1_TABICL730_W10": (0.90, 0.10, 0.0),
        "M9_1_TABICL730_W20": (0.80, 0.20, 0.0),
        "M9_1_TABICL730_W33": (2.0 / 3.0, 1.0 / 3.0, 0.0),
        "M9_1_TABICL1095_W20": (0.80, 0.0, 0.20),
        "M9_1_TABICLDUAL_W20": (0.80, 0.10, 0.10),
    }
    for cid, expected in expected_weights.items():
        got = specs[cid]["weights"]
        vals = (got["K03"], got["TABICL730"], got["TABICL1095"])
        if any(abs(a - b) > 1e-15 for a, b in zip(vals, expected)):
            raise M9ConfigError(f"M9.1 fixed weight arithmetic mismatch for {cid}: {vals} != {expected}")
    boot = config["bootstrap"]
    if int(boot["n_resamples"]) != 2000 or int(boot["seed"]) != 3201:
        raise M9ConfigError("M9.1 bootstrap contract mismatch")
    comparisons = [(str(a), str(b)) for a, b in boot["comparisons"]]
    expected_comparisons = [(cid, "REF_K03") for cid in EXPECTED_PANEL_IDS if cid != "REF_K03"]
    if comparisons != expected_comparisons:
        raise M9ConfigError("M9.1 bootstrap comparison panel mismatch")
    robustness = config["robustness"]
    if tuple(robustness["frozen_scenarios"]) != EXPECTED_FROZEN_SCENARIOS or len(robustness["frozen_scenarios"]) != 13:
        raise M9ConfigError("M9.1 frozen robustness scenarios mismatch")
    if tuple(robustness["schedule_scenarios"]) != EXPECTED_SCHEDULE_SCENARIOS or len(robustness["schedule_scenarios"]) != 7:
        raise M9ConfigError("M9.1 schedule scenarios mismatch")
    for flag in (
        "clean_fitted_pipeline_reused", "training_outcomes_unchanged",
        "training_derived_normalization_references_unchanged", "fitted_preprocessing_unchanged",
        "ensemble_weights_unchanged", "stress_only_validation_features",
        "reconstruct_k03_scenario_predictions_on_identical_folds",
        "no_historical_stress_comparison_mismatch",
    ):
        if robustness.get(flag) is not True:
            raise M9ConfigError(f"M9.1 robustness guard missing: {flag}")
    ac = config["assessment_criteria"]
    ra = ac["route_a_clean_improvement"]
    rb = ac["route_b_robustness_improvement"]
    if (
        abs(float(ra["clean_delta_vs_k03_min"]) - 0.003) > 1e-12
        or abs(float(ra["worst_frozen_stress_delta_vs_k03_min"]) - (-0.002)) > 1e-12
        or abs(float(ra["mean_frozen_stress_delta_vs_k03_min"]) - (-0.002)) > 1e-12
    ):
        raise M9ConfigError("M9.1 Route A criteria mismatch")
    if (
        abs(float(rb["worst_frozen_stress_delta_vs_k03_min"]) - 0.005) > 1e-12
        or abs(float(rb["mean_frozen_stress_delta_vs_k03_min"]) - 0.0) > 1e-12
        or abs(float(rb["clean_delta_vs_k03_min"]) - (-0.002)) > 1e-12
        or abs(float(rb["mean_schedule_stress_delta_vs_k03_min"]) - (-0.002)) > 1e-12
        or abs(float(rb["mean_eligible_within_domain_delta_vs_k03_min"]) - (-0.003)) > 1e-12
    ):
        raise M9ConfigError("M9.1 Route B criteria mismatch")
    integrity = config["integrity_requirements"]
    for flag in (
        "preserve_19_raw_csv_files", "preserve_frozen_m3_development_confirmation_partitions",
        "preserve_m1_m8c4_evidence", "preserve_k01_k02_k03_configs_notebooks",
        "preserve_m8a_config_checkpoints_reports", "preserve_m8b_config_checkpoints_artifacts",
        "use_only_frozen_974_development_partition", "confirmation_partition_untouched",
        "no_hidden_test_access", "no_transductive_fitting", "no_pseudo_labeling",
        "no_masked_code_identification", "no_kaggle_submission", "no_deployment_promotion",
        "no_kaggle_notebook_generation", "no_gpu_execution_under_m9_1", "no_m9_2_advancement",
        "patient_level_predictions_and_reference_distributions_only_in_ignored_private_artifacts",
        "committed_reports_aggregate_only_no_patient_ids",
    ):
        if integrity.get(flag) is not True:
            raise M9ConfigError(f"M9.1 integrity guard missing/false: {flag}")
    for relpath, expected_sha in integrity["preserved_artifact_sha256"].items():
        p = _resolve_repo_path(relpath)
        actual = _sha256_file(p) if p.is_file() else None
        if actual != expected_sha:
            raise M9ConfigError(f"M9.1 protected artifact hash mismatch: {relpath}")
    runtime = config["runtime_policy"]
    if runtime.get("allow_gpu_execution") is not False or runtime.get("no_runtime_package_installation") is not True or runtime.get("no_model_download") is not True:
        raise M9ConfigError("M9.1 runtime policy guard mismatch")
    return config, hashlib.sha256(raw).hexdigest(), specs

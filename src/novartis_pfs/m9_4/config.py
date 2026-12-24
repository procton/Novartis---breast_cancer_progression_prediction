"""Locked M9.4 independent confirmation protocol configuration loader.

Validation is development-only and verifies accepted M3/K03/M8A/M9.1-M9.3
artifact hashes, panel definitions, reference-split protocol, predeclared
recommendation criteria and irreversible-access safeguards. It never loads
confirmation features or outcomes for model fitting or scoring.
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any, Mapping

M94_CONFIG_SCHEMA = "m9-4-confirmation-protocol-config-v1"
M94_MILESTONE = "M9.4A"
M94_STARTING_CHECKPOINT = "49f6bd1803a7195dd2b1582f7f1d4869ca697c56"
M94_PANEL_IDS = ("CTRL_K03", "CHALLENGER_M9_1_W10")
M94_CTRL_ID = "CTRL_K03"
M94_CHALLENGER_ID = "CHALLENGER_M9_1_W10"
M94_TABICL_CANDIDATE_ID = "TABICL_V2_PSEUDO_RMST730_COMPACT"
M94_K03_COMPONENT_IDS = (
    "component_a_aft_ecog",
    "component_b_xgbcox_ecog",
    "component_c_rank_transfer",
)
M94_K03_M7_IDS = {
    "component_a_aft_ecog": "REF_K02_AFT_ECOG_CLEAN",
    "component_b_xgbcox_ecog": "M7_XGBCOX_ECOG_CLEAN",
    "component_c_rank_transfer": "M7_RANK_TRANSFER_CLEAN",
}
M94_FROZEN_SCENARIOS = (
    "S01", "S02_75pct", "S02_50pct", "S04", "S05a_ecg_absent",
    "S05b_qol_absent", "S05c_ecg_and_qol_absent", "S05d_longitudinal_absent",
    "S05e_prior_history_absent", "S03_input_ablation",
    "K01_S_ECOG_DROPOUT", "K01_S_ECOG_BASELINE_ONLY", "K01_S_ECOG_FOLLOWUP_ONLY",
)
M94_SCHEDULE_SCENARIOS = (
    "SCHED_28D_CADENCE", "SCHED_56D_CADENCE", "SCHED_EARLY_FOLLOWUP_RETAINED",
    "SCHED_LATE_FOLLOWUP_RETAINED", "SCHED_ONE_FOLLOWUP_PER_TABLE_MODALITY",
    "SCHED_MISSING_LATE_FOLLOWUP", "SCHED_COMPLETE_QOL_DROPOUT",
)
M94_ALL_STRESS_SCENARIOS = M94_FROZEN_SCENARIOS + M94_SCHEDULE_SCENARIOS
M94_EXPECTED_DEV_SIZE = 974
M94_EXPECTED_DEV_EVENTS = 515
M94_EXPECTED_DEV_CENSORED = 459
M94_EXPECTED_CONFIRM_SIZE = 172
M94_EXPECTED_CONFIRM_EVENTS = 91
M94_EXPECTED_CONFIRM_CENSORED = 81
M94_CONFIRMATION_SEED = 2030
M94_DEV_MEMBERSHIP_SHA256 = "f99c6515f5000e2e1153e25591063e1bb707816d609e7ea617552d9610cfa122"
M94_CONFIRM_FINGERPRINT = "d91d2c9d56883419ff0a9f81347608498a57df15bb07ec946a118b62ed40dc5e"
M94_REFERENCE_SEED = 2031
M94_REFERENCE_FOLDS = 3
M94_REFERENCE_RANKING_TEMPLATE = "{reference_seed}:reference:{USUBJID}"
M94_BOOTSTRAP_B = 2000
M94_BOOTSTRAP_SEED = 3201
M94_ROUTE_THRESHOLDS = {
    "confirmation_clean_c_index_delta_vs_k03_min": 0.003,
    "worst_frozen_robustness_delta_vs_k03_min": -0.002,
    "mean_frozen_robustness_delta_vs_k03_min": -0.002,
    "mean_schedule_stress_delta_vs_k03_min": -0.002,
    "worst_schedule_stress_delta_vs_k03_min": -0.003,
}
M94_AUTH_FLAG = "M9_4_CONFIRMATION_AUTHORIZED"
M94_AUTH_REFERENCE = "M9_4_AUTHORIZATION_REFERENCE"
M94_LOCKED_SHA_ENV = "M9_4_LOCKED_PROTOCOL_SHA256"
M94_ALLOWED_MILESTONE_FLAGS = {
    "no_confirmation_scoring": True,
    "confirmation_performance_evaluation_authorized_in_m9_4a": False,
    "execute_confirmation_authorized_in_m9_4a": False,
}


class M94ConfigError(ValueError):
    """Invalid M9.4 configuration or accepted artifact integrity."""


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


def load_m9_4_config(
    config_path: str | Path = "configs/m9_4_confirmation_protocol.json",
) -> tuple[dict[str, Any], str, dict[str, dict[str, Any]]]:
    path = resolve_repo_path(config_path)
    if not path.is_file():
        raise M94ConfigError(f"M9.4 protocol configuration not found: {path}")
    raw = path.read_bytes()
    try:
        config = json.loads(raw.decode("utf-8"))
    except Exception as exc:
        raise M94ConfigError("M9.4 protocol configuration is not valid UTF-8 JSON") from exc
    config_sha = hashlib.sha256(raw).hexdigest()
    required = (
        "schema_version", "milestone", "date", "starting_checkpoint", "mission",
        "owner_reported_external_evaluation", "development_search_status",
        "panel_candidates", "prohibited_panel_members", "partition_contract",
        "production_fitting", "reference_normalization", "confirmation_evaluation",
        "recommendation_rule", "irreversible_access_safeguards", "arms_length_execution",
        "integrity_requirements", "expected_m9_4a_deliverables",
        "expected_m9_4b_reports", "accepted_development_reference_values",
    )
    for key in required:
        if key not in config:
            raise M94ConfigError(f"M9.4 configuration missing key: {key}")
    if config["schema_version"] != M94_CONFIG_SCHEMA:
        raise M94ConfigError("M9.4 configuration schema_version mismatch")
    if config["milestone"] != M94_MILESTONE:
        raise M94ConfigError("M9.4 configuration milestone mismatch")
    if config["starting_checkpoint"] != M94_STARTING_CHECKPOINT:
        raise M94ConfigError("M9.4 configuration starting_checkpoint mismatch")

    # Development search closure and preserved negative decisions.
    dss = config["development_search_status"]
    if dss.get("closed") is not True or dss.get("automatic_promotion_of_any_prior_candidate") is not False:
        raise M94ConfigError("M9.4 must preserve development search closure and no automatic promotion")
    if dss.get("no_additional_model_search_authorized") is not True or dss.get("no_other_candidate_authorized") is not True:
        raise M94ConfigError("M9.4 must prohibit additional model search or other candidates")
    neg = dss.get("negative_screening_decisions_preserved", {})
    for key in ("M9.1", "M9.2", "M9.3"):
        if neg.get(key) != "RETAIN_K03_NO_CANDIDATE_MEETS_PREDECLARED_ROUTE":
            raise M94ConfigError(f"M9.4 must preserve {key} negative screening decision")
    ext = config["owner_reported_external_evaluation"]
    if ext.get("status") != "supplementary_external_evidence_only_not_tuning_oracle":
        raise M94ConfigError("Owner-reported external evidence must remain supplementary only")

    # Panel lock: exactly two models, exact formulas and fixed weights.
    panel = config["panel_candidates"]
    if not isinstance(panel, list) or tuple(str(c.get("candidate_id")) for c in panel) != M94_PANEL_IDS:
        raise M94ConfigError("M9.4 panel must contain exactly CTRL_K03 and CHALLENGER_M9_1_W10")
    specs = {str(c["candidate_id"]): dict(c) for c in panel}
    ctrl = specs[M94_CTRL_ID]
    chall = specs[M94_CHALLENGER_ID]
    if ctrl.get("formula") != "K03" or ctrl.get("screening_or_promotion_eligible") is not False:
        raise M94ConfigError("M9.4 CTRL_K03 formula/role mismatch")
    if tuple(ctrl.get("component_order", [])) != M94_K03_COMPONENT_IDS:
        raise M94ConfigError("M9.4 CTRL_K03 component order mismatch")
    if {k: str(v) for k, v in ctrl.get("component_m7_ids", {}).items()} != M94_K03_M7_IDS:
        raise M94ConfigError("M9.4 CTRL_K03 component M7 mapping mismatch")
    for cid in M94_K03_COMPONENT_IDS:
        if abs(float(ctrl["component_weights"].get(cid, -1.0)) - (1.0 / 3.0)) > 1e-15:
            raise M94ConfigError("M9.4 CTRL_K03 equal component weights mismatch")
        if abs(sum(float(v) for v in ctrl["component_weights"].values()) - 1.0) > 1e-12:
            raise M94ConfigError("M9.4 CTRL_K03 weights must sum to 1")
    if ctrl.get("production_fit_partition") != "complete_frozen_974_development_partition" or ctrl.get("outer_fold_model_averaging_prohibited") is not True:
        raise M94ConfigError("M9.4 CTRL_K03 production-fit contract mismatch")
    if ctrl.get("normalization", {}).get("method") != "training_reference_empirical_cdf_midrank":
        raise M94ConfigError("M9.4 CTRL_K03 normalization method mismatch")
    if ctrl.get("normalization", {}).get("no_second_normalization_of_combined_score") is not True:
        raise M94ConfigError("M9.4 CTRL_K03 no second normalization guard missing")

    if chall.get("formula") != "0.90 * K03 + 0.10 * T730":
        raise M94ConfigError("M9.4 challenger formula mismatch")
    if abs(float(chall.get("k03_weight", -1.0)) - 0.90) > 1e-15 or abs(float(chall.get("t730_weight", -1.0)) - 0.10) > 1e-15:
        raise M94ConfigError("M9.4 challenger weights must be 0.90/0.10")
    if chall.get("screening_or_promotion_eligible") is not True:
        raise M94ConfigError("M9.4 challenger must be the sole eligible challenger")
    if chall.get("production_fit_partition") != "complete_frozen_974_development_partition" or chall.get("outer_fold_model_averaging_prohibited") is not True:
        raise M94ConfigError("M9.4 challenger production-fit contract mismatch")
    if chall.get("normalization", {}).get("no_second_normalization_of_combined_challenger_score") is not True:
        raise M94ConfigError("M9.4 challenger no second normalization guard missing")
    t730 = chall.get("tabicl_component", {})
    if t730.get("candidate_id") != M94_TABICL_CANDIDATE_ID or t730.get("model_kind") != "tabicl":
        raise M94ConfigError("M9.4 T730 candidate identity mismatch")
    if t730.get("feature_representation") != "compact_encoded" or list(t730.get("compact_blocks", [])) != ["clinical_baseline", "ecog"] or int(t730.get("raw_feature_count", -1)) != 30:
        raise M94ConfigError("M9.4 T730 compact representation mismatch")
    if float(t730.get("pseudo_horizon_days", -1.0)) != 730.0:
        raise M94ConfigError("M9.4 T730 pseudo horizon must be 730 days")
    if t730.get("risk_conversion") != "neg_predicted_pseudo_rmst":
        raise M94ConfigError("M9.4 T730 risk conversion mismatch")
    if t730.get("pseudo_target_method") != "kaplan_meier_jackknife_pseudo_observation_restricted_mean_survival_time":
        raise M94ConfigError("M9.4 T730 pseudo-target method mismatch")
    if t730.get("clipping") != "never_clip_pseudo_observations":
        raise M94ConfigError("M9.4 T730 clipping guard mismatch")
    if t730.get("checkpoint_path") != "experiments/local/m8a/checkpoints/tabicl-regressor-v2-20260212.ckpt":
        raise M94ConfigError("M9.4 T730 checkpoint path mismatch")
    if t730.get("isolated_worker", {}).get("device") != "cpu" or t730.get("isolated_worker", {}).get("no_download") is not True:
        raise M94ConfigError("M9.4 T730 isolated CPU/no-download worker guard mismatch")
    for path_key, hash_key in (
        ("source_config_path", "source_config_sha256"),
        ("accepted_cv_results_path", "accepted_cv_results_sha256"),
        ("accepted_robustness_results_path", "accepted_robustness_results_sha256"),
        ("accepted_m9_1_reference_results_path", "accepted_m9_1_reference_results_sha256"),
        ("accepted_m9_1_reference_normalization_path", "accepted_m9_1_reference_normalization_sha256"),
    ):
        p = resolve_repo_path(t730[path_key])
        if not p.is_file() or sha256_file(p) != str(t730[hash_key]):
            raise M94ConfigError(f"M9.4 T730 evidence hash mismatch: {path_key}")
    ckpt = resolve_repo_path(t730["checkpoint_path"])
    if not ckpt.is_file() or sha256_file(ckpt) != str(t730["checkpoint_sha256"]):
        raise M94ConfigError("M9.4 T730 checkpoint missing or SHA-256 mismatch")

    # M3/K03 source contracts.
    pc = config["partition_contract"]
    for path_key, hash_key in (
        ("m3_config_path", "m3_config_sha256"),
        ("m3_manifest_path", "m3_manifest_sha256"),
        ("m3_confirmation_summary_path", "m3_confirmation_summary_sha256"),
    ):
        p = resolve_repo_path(pc[path_key])
        if not p.is_file() or sha256_file(p) != str(pc[hash_key]):
            raise M94ConfigError(f"M9.4 partition contract hash mismatch: {path_key}")
    if (
        int(pc["development_partition_size"]) != M94_EXPECTED_DEV_SIZE
        or int(pc["development_events"]) != M94_EXPECTED_DEV_EVENTS
        or int(pc["development_censored"]) != M94_EXPECTED_DEV_CENSORED
        or int(pc["confirmation_partition_size"]) != M94_EXPECTED_CONFIRM_SIZE
        or int(pc["confirmation_events"]) != M94_EXPECTED_CONFIRM_EVENTS
        or int(pc["confirmation_censored"]) != M94_EXPECTED_CONFIRM_CENSORED
        or int(pc["confirmation_seed"]) != M94_CONFIRMATION_SEED
        or pc["development_membership_sha256"] != M94_DEV_MEMBERSHIP_SHA256
        or pc["confirmation_membership_fingerprint"] != M94_CONFIRM_FINGERPRINT
    ):
        raise M94ConfigError("M9.4 frozen partition contract values mismatch")
    for flag in (
        "do_not_regenerate_or_modify_partition",
        "trusted_membership_reconstruction_only_for_identity_verification",
        "confirmation_features_or_outcomes_prohibited_for_fitting_preprocessing_normalization_selection_or_protocol_changes",
    ):
        if pc.get(flag) is not True:
            raise M94ConfigError(f"M9.4 partition guard missing: {flag}")
    if pc.get("confirmation_performance_evaluation_authorized_in_m9_4a") is not False:
        raise M94ConfigError("M9.4A must not authorize confirmation performance evaluation")

    # Production fitting config and accepted source identity.
    pf = config["production_fitting"]
    if pf.get("fit_partition") != "complete_frozen_974_development_partition" or pf.get("fit_outer_fold_models_or_average_prohibited") is not True:
        raise M94ConfigError("M9.4 production fitting partition/averaging guard mismatch")
    k03_ref = pf["k03"]
    p = resolve_repo_path(k03_ref["config_path"])
    if not p.is_file() or sha256_file(p) != str(k03_ref["config_sha256"]):
        raise M94ConfigError("M9.4 K03 config hash mismatch")
    if k03_ref.get("confirmation_partition_used_for_fit_or_normalization") is not False:
        raise M94ConfigError("M9.4 K03 confirmation partition guard mismatch")
    tab_ref = pf["tabicl730"]
    if tab_ref.get("candidate_id") != M94_TABICL_CANDIDATE_ID or tab_ref.get("confirmation_features_or_outcomes_used_for_fit_or_normalization") is not False:
        raise M94ConfigError("M9.4 TabICL production-fitting guard mismatch")
    p = resolve_repo_path(tab_ref["source_config_path"])
    if not p.is_file() or sha256_file(p) != str(tab_ref["source_config_sha256"]):
        raise M94ConfigError("M9.4 M8A source config hash mismatch")
    if int(tab_ref.get("model_context_count", -1)) != M94_EXPECTED_DEV_SIZE:
        raise M94ConfigError("M9.4 TabICL complete development context size mismatch")
    agg = pf["challenger_aggregation"]
    if abs(float(agg["k03_weight"]) - 0.90) > 1e-15 or abs(float(agg["t730_weight"]) - 0.10) > 1e-15:
        raise M94ConfigError("M9.4 production challenger aggregation weights mismatch")
    if agg.get("both_components_normalized_before_combination") is not True or agg.get("no_combined_score_renormalization") is not True:
        raise M94ConfigError("M9.4 production challenger aggregation guard mismatch")

    # Reference normalization split and protocol.
    ref = config["reference_normalization"]
    if ref.get("method") != "training_reference_empirical_cdf_midrank":
        raise M94ConfigError("M9.4 reference normalization method mismatch")
    if ref.get("formula") != "F(r) = (count(ref < r) + 0.5*count(ref == r)) / n_ref":
        raise M94ConfigError("M9.4 reference normalization formula mismatch")
    rs = ref["reference_split"]
    if (
        int(rs["seed"]) != M94_REFERENCE_SEED
        or int(rs["folds"]) != M94_REFERENCE_FOLDS
        or rs["partition"] != "complete_frozen_974_development_partition"
        or rs["stratify_by"] != "event_status_x_time_strata"
        or rs["ranking_template"] != M94_REFERENCE_RANKING_TEMPLATE
        or rs["assignment_method"] != "within_stratum_sha256_rank_round_robin"
        or int(rs["minimum_cell_count"]) != 3
        or rs["fallback"] != "event_status_only"
        or rs["use_accepted_m3_strata_definitions"] is not True
        or rs["do_not_modify_m3_validation_config"] is not True
        or rs["new_reference_split_configuration"] is not True
    ):
        raise M94ConfigError("M9.4 reference split protocol mismatch")
    if int(ref.get("reference_size", -1)) != M94_EXPECTED_DEV_SIZE:
        raise M94ConfigError("M9.4 reference normalization size mismatch")
    for flag in (
        "exactly_one_reference_prediction_per_development_patient",
        "heldout_reference_patient_context_exclusion",
        "self_target_exposure_prohibited",
        "confirmation_prediction_distribution_used_for_normalization_prohibited",
        "freeze_before_confirmation_inference",
        "reference_scores_persisted_only_in_ignored_private_artifacts",
    ):
        if ref.get(flag) is not True:
            raise M94ConfigError(f"M9.4 reference normalization guard missing: {flag}")

    # Confirmation evaluation protocol.
    ce = config["confirmation_evaluation"]
    if ce.get("authorized_in_m9_4a") is not False or ce.get("requires_separate_explicit_owner_authorization_in_m9_4b") is not True:
        raise M94ConfigError("M9.4A confirmation evaluation authorization guard mismatch")
    if ce["primary_endpoint"].get("single_independent_holdout_no_repeated_cv_aggregation") is not True:
        raise M94ConfigError("M9.4 primary endpoint holdout contract mismatch")
    boot = ce["bootstrap"]
    if (
        int(boot["n_resamples"]) != M94_BOOTSTRAP_B
        or int(boot["seed"]) != M94_BOOTSTRAP_SEED
        or boot.get("common_patient_resampling_weights_across_panel_models") is not True
        or boot.get("paired_candidate_champion_resamples") is not True
        or boot.get("fixed_prediction_conditional_uncertainty_only") is not True
        or boot.get("no_significance_claim_when_ci_includes_zero") is not True
        or boot.get("clinical_trial_performance_claim_prohibited") is not True
    ):
        raise M94ConfigError("M9.4 bootstrap protocol mismatch")
    if tuple(ce["frozen_robustness_scenarios"]) != M94_FROZEN_SCENARIOS or len(ce["frozen_robustness_scenarios"]) != 13:
        raise M94ConfigError("M9.4 frozen robustness scenario list mismatch")
    if tuple(ce["schedule_stress_scenarios"]) != M94_SCHEDULE_SCENARIOS or len(ce["schedule_stress_scenarios"]) != 7:
        raise M94ConfigError("M9.4 schedule scenario list mismatch")
    frref = ce["frozen_robustness_reference"]
    for path_key, hash_key in (
        ("protocol_path", "protocol_sha256"),
        ("zero_support_feature_audit_path", "zero_support_feature_audit_sha256"),
    ):
        pth = resolve_repo_path(frref[path_key])
        if not pth.is_file() or sha256_file(pth) != str(frref[hash_key]):
            raise M94ConfigError(f"M9.4 frozen robustness reference hash mismatch: {path_key}")
    if tuple(frref["ecog_scenario_ids"]) != ("K01_S_ECOG_DROPOUT", "K01_S_ECOG_BASELINE_ONLY", "K01_S_ECOG_FOLLOWUP_ONLY") or frref["s03_scenario_id"] != "S03_input_ablation":
        raise M94ConfigError("M9.4 frozen robustness special scenario IDs mismatch")
    srref = ce["schedule_stress_reference"]
    pth = resolve_repo_path(srref["source_config_path"])
    if not pth.is_file() or sha256_file(pth) != str(srref["source_config_sha256"]):
        raise M94ConfigError("M9.4 schedule stress source config hash mismatch")
    sched_defs = srref["scenario_definitions"]
    if tuple(str(x["scenario_id"]) for x in sched_defs) != M94_SCHEDULE_SCENARIOS or len(sched_defs) != 7:
        raise M94ConfigError("M9.4 schedule scenario definitions/order mismatch")
    if srref.get("schedule_version") != "m8c4-schedule-stress-v1" or not srref.get("rules"):
        raise M94ConfigError("M9.4 schedule reference version/rules missing")
    stress = ce["stress_application"]
    for flag in (
        "validation_confirmation_features_only",
        "fitted_models_and_development_preprocessing_unchanged",
        "training_normalization_reference_unchanged",
        "ensemble_weights_unchanged",
        "fit_once_on_complete_development_and_reuse_same_fitted_state_all_scenarios",
        "no_retraining_per_stress_scenario",
        "outcomes_never_used_to_construct_stress_features",
    ):
        if stress.get(flag) is not True:
            raise M94ConfigError(f"M9.4 stress application guard missing: {flag}")
    sa = ce["subgroup_adequacy"]
    if (
        int(sa["n_patients_min"]) != 100 or int(sa["events_min"]) != 30
        or int(sa["censored_min"]) != 30 or sa.get("sparse_or_inadequate_subgroups_descriptive_only_no_promotion_criterion") is not True
    ):
        raise M94ConfigError("M9.4 subgroup adequacy rule mismatch")

    # Predeclared recommendation criteria.
    rr = config["recommendation_rule"]
    if rr.get("no_automatic_promotion") is not True or rr.get("prospective_engineering_criteria_not_statistical_guarantees") is not True:
        raise M94ConfigError("M9.4 recommendation rule guard mismatch")
    if rr.get("does_not_revise_accepted_development_screening_decisions") is not True:
        raise M94ConfigError("M9.4 recommendation rule must not revise development decisions")
    if rr["recommend_challenger_if_all"] != M94_ROUTE_THRESHOLDS:
        raise M94ConfigError("M9.4 recommendation thresholds mismatch")
    if rr.get("default_deployment_champion") != M94_CTRL_ID or rr.get("if_criteria_not_met_recommend") != "RETAIN_K03":
        raise M94ConfigError("M9.4 default champion/fallback rule mismatch")
    if rr.get("report_paired_ci_and_uncertainty") is not True or rr.get("significance_claim_prohibited_if_ci_includes_zero") is not True:
        raise M94ConfigError("M9.4 uncertainty handling guard mismatch")

    # Irreversible-access safeguards.
    safe = config["irreversible_access_safeguards"]
    if tuple(safe["two_stages"]) != ("PREPARE", "EXECUTE_CONFIRMATION"):
        raise M94ConfigError("M9.4 irrevocable access stages mismatch")
    prep = safe["prepare_stage"]
    if prep.get("authorized_in_m9_4a") is not True or prep.get("must_not_evaluate_confirmation_outcomes") is not True or prep.get("must_not_load_confirmation_features_for_fitting") is not True or prep.get("commit_and_push_locked_protocol_before_confirmation_scoring") is not True:
        raise M94ConfigError("M9.4 PREPARE safeguards mismatch")
    exe = safe["execute_confirmation_stage"]
    if exe.get("authorized_in_m9_4a") is not False or exe.get("requires_explicit_owner_authorization") is not True:
        raise M94ConfigError("M9.4 EXECUTE_CONFIRMATION authorization guard mismatch")
    envs = exe["required_env_vars"]
    if envs.get("authorization_flag") != M94_AUTH_FLAG or envs.get("required_flag_value") != "1" or envs.get("authorization_reference") != M94_AUTH_REFERENCE or envs.get("locked_protocol_sha256") != M94_LOCKED_SHA_ENV:
        raise M94ConfigError("M9.4 authorization env contract mismatch")
    for flag in (
        "verify_locked_protocol_hash_before_any_execution",
        "fit_models_development_only",
        "generate_and_persist_clean_and_stressed_confirmation_predictions_before_opening_targets",
        "freeze_and_checksum_all_prediction_artifacts_before_opening_targets",
        "score_locked_panel_in_one_predeclared_batch",
        "mark_confirmation_partition_accessed",
        "immutable_evaluation_receipt",
        "access_marker_written_immediately_after_targets_opened",
        "subsequent_exact_reproduction_verification_only",
        "no_modified_candidate_or_repeated_tuning_against_confirmation_outcomes",
    ):
        if exe.get(flag) is not True:
            raise M94ConfigError(f"M9.4 EXECUTE_CONFIRMATION safeguard missing: {flag}")
    if safe.get("private_artifacts_root") != "artifacts/m9_4" or safe.get("receipt_path") != "artifacts/m9_4/confirmation_execution/evaluation_receipt.json" or safe.get("access_marker_path") != "artifacts/m9_4/confirmation_execution/confirmation_access_marker.json":
        raise M94ConfigError("M9.4 private artifact/receipt paths mismatch")
    if safe.get("no_confirmation_scoring_authorized_now") is not True:
        raise M94ConfigError("M9.4A no-confirmation-scoring guard missing")

    arm = config["arms_length_execution"]
    for flag in (
        "m9_4b_execution_requires_owner_authorization_reference", "no_kaggle_notebook_generation",
        "no_kaggle_submission", "no_deployment_promotion", "no_full_1146_data_refit",
        "no_gpu_execution", "no_confirmation_partition_evaluation",
        "no_model_search_or_hyperparameter_tuning", "future_full_data_refitting_requires_separate_milestone_authorization",
    ):
        if arm.get(flag) is not True:
            raise M94ConfigError(f"M9.4 arms-length guard missing: {flag}")
    if arm.get("m9_4a_end_to_end_prepare_authorized") is not True:
        raise M94ConfigError("M9.4A prepare authorization missing")

    # Accepted artifact and raw-data integrity.
    integrity = config["integrity_requirements"]
    for flag in (
        "preserve_19_raw_csv_files", "preserve_accepted_m3_partition_and_fingerprints",
        "preserve_m1_m9_3_evidence", "preserve_k01_k02_k03_configs_notebooks",
        "preserve_m8a_m8b_artifacts_checkpoints_isolated_env", "confirmation_partition_untouched_in_m9_4a",
        "no_hidden_test_access", "no_confirmation_scoring_in_m9_4a",
        "no_confirmation_features_or_outcomes_for_fit_preprocessing_normalization_selection",
        "no_adaptive_optimization_or_weight_search", "no_new_hyperparameters",
        "no_outer_fold_model_averaging",
        "patient_level_predictions_reference_scores_and_execution_artifacts_only_in_ignored_artifacts_m9_4",
        "committed_reports_aggregate_only_no_patient_ids",
    ):
        if integrity.get(flag) is not True:
            raise M94ConfigError(f"M9.4 integrity guard missing: {flag}")
    protected = integrity["preserved_artifact_sha256"]
    required_protected = {
        "configs/m3_validation.json", "reports/m3_fold_manifest.json",
        "reports/m3_confirmation_partition_summary.json", "configs/k03_calibration.json",
        "reports/k03_fixed_config_cv.json", "reports/k03_robustness_results.json",
        "notebooks/k03_three_family_ensemble.ipynb", "configs/m8a_foundation_models.json",
        "experiments/local/m8a/checkpoints/tabicl-regressor-v2-20260212.ckpt",
        "configs/m9_ensemble_research.json", "reports/m9_reference_normalization.json",
        "configs/m9_3_complementary_survival.json", "reports/m9_3_cv_results.json",
    }
    if not required_protected.issubset(protected):
        raise M94ConfigError("M9.4 protected artifact list incomplete")
    for rel, expected_sha in protected.items():
        p = resolve_repo_path(rel)
        if not p.is_file() or sha256_file(p) != str(expected_sha):
            raise M94ConfigError(f"M9.4 protected artifact hash mismatch: {rel}")
    raw_expected = integrity["raw_csv_files_sha256"]
    raw_files = sorted(p for p in (resolve_repo_path("data")).rglob("*.csv"))
    if len(raw_files) != 19 or len(raw_expected) != 19:
        raise M94ConfigError(f"M9.4 raw CSV file count mismatch: actual={len(raw_files)}, expected={len(raw_expected)}")
    for rel, expected_sha in raw_expected.items():
        p = resolve_repo_path(rel)
        if not p.is_file() or sha256_file(p) != str(expected_sha):
            raise M94ConfigError(f"M9.4 raw CSV hash mismatch: {rel}")
    if resolve_repo_path("submission.csv").exists():
        raise M94ConfigError("M9.4 must not have submission.csv")
    research_nbs = sorted(p.name for p in (resolve_repo_path("notebooks/research")).glob("*.ipynb"))
    if research_nbs != [
        "m8b_gpu_foundation_screening.ipynb", "m8b_gpu_preflight.ipynb",
        "m8b_gpu_stage_c_validation.ipynb", "m8b_gpu_stage_d_robustness.ipynb",
    ]:
        raise M94ConfigError("Unexpected research notebook set in M9.4A")

    # Accepted development reference values are historical context only.
    rv = config["accepted_development_reference_values"]
    expected_rv = {
        "K03_clean_primary_c_index": 0.649927529242,
        "K03_worst_frozen_stress_c_index": 0.642222758886,
        "K03_mean_frozen_stress_c_index": 0.647185483631,
        "M9_1_W10_clean_primary_c_index": 0.651638516494,
        "M9_1_W10_worst_frozen_stress_c_index": 0.643065124583,
        "M9_1_W10_mean_frozen_stress_c_index": 0.648559823415,
        "T730_normalized_clean_primary_c_index": 0.642519950438,
    }
    for key, val in expected_rv.items():
        if abs(float(rv[key]) - val) > 1e-12:
            raise M94ConfigError(f"M9.4 accepted development reference mismatch: {key}")
    if rv.get("K03_worst_frozen_scenario") != "S05d_longitudinal_absent":
        raise M94ConfigError("M9.4 accepted K03 worst scenario mismatch")
    if int(rv["numerical_tolerance"] != 1e-12):
        raise M94ConfigError("M9.4 accepted reference tolerance mismatch")
    return config, config_sha, specs

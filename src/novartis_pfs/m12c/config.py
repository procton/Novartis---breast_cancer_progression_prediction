"""M12C locked configuration and fail-closed contract validation."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any, Mapping

from novartis_pfs.m12c.features import CANDIDATE_BLOCKS, candidate_feature_columns

M12C_CONFIG_SCHEMA = "m12c-clinical-information-recovery-config-v1"
M12C_CONFIG_VERSION = "1"
M12C_MILESTONE = "M12C"
M12C_STARTING_CHECKPOINT = "d2c49a5a26c5e4e3dc0fdb3ba3858f3c703cddca"
M12C_RUNNER_VERSION = "m12c-campaign-v1"
M12C_CHECKPOINT_SCHEMA = "m12c-fold-checkpoint-v1"
M12C_REPORT_SCHEMA = "m12c-report-v1"

CANDIDATE_ORDER = (
    "REF_K03_CLEAN",
    "M12C_TOXICITY_COMPACT",
    "M12C_TOXICITY_CODED",
    "M12C_PRIOR_SEQUENCE",
    "M12C_HISTORY_MEDICATION",
    "M12C_COMBINED_CLINICAL",
    "M12C_COMBINED_INTERACTIONS",
)
ELIGIBLE_CANDIDATES = tuple(c for c in CANDIDATE_ORDER if c != "REF_K03_CLEAN")
COMPONENT_ORDER = ("component_a_aft_ecog", "component_b_xgbcox_ecog", "component_c_rank_transfer")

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
NEW_FEATURE_BLOCK_SCENARIOS = (
    "M12C_S_TOX_DETAIL_UNAVAILABLE",
    "M12C_S_TOXICITY_ABSENT",
    "M12C_S_MH_DETAIL_ABSENT",
    "M12C_S_CM_DETAIL_ABSENT",
    "M12C_S_PRIOR_SEQUENCE_DEGRADED",
    "M12C_S_PRIOR_MODALITIES_UNAVAILABLE",
)
ALL_ROBUSTNESS_SCENARIOS = FROZEN_ROBUSTNESS_SCENARIOS + NEW_FEATURE_BLOCK_SCENARIOS
ALL_SCENARIOS = ALL_ROBUSTNESS_SCENARIOS + FROZEN_SCHEDULE_SCENARIOS
ALLOWED_STOP_CONDITIONS = (
    "M12C_EXPLORATORY_IMPROVEMENT_FOUND",
    "M12C_NEGATIVE_SCREENING_RESULT",
    "M12C_NO_CANDIDATE_MEETS_RESEARCH_ROUTE",
    "M12C_BLOCKED_VALIDATION_OR_RESOURCE_FAILURE",
)
EXPECTED_K03_REFERENCE = {
    "clean_primary": 0.649927529242,
    "repeat_2027_primary": 0.656512461210,
    "worst_frozen_scenario": "S05d_longitudinal_absent",
    "worst_frozen_primary": 0.642222758886,
    "mean_frozen_primary": 0.647185483631,
    "worst_schedule_scenario": "SCHED_EARLY_FOLLOWUP_RETAINED",
    "worst_schedule_primary": 0.645894920163,
    "mean_schedule_primary": 0.6481294850005804,
}
EXPECTED_DELIVERABLES = (
    "configs/m12c_clinical_information_recovery.json",
    "reports/m12c_external_asset_qualification.json",
    "reports/m12c_external_schema_compatibility.json",
    "reports/m12c_feature_manifest.json",
    "reports/m12c_feature_support_audit.json",
    "reports/m12c_stage_b_screening.json",
    "reports/m12c_cv_results.json",
    "reports/m12c_robustness_results.json",
    "reports/m12c_domain_specialization_assessment.json",
    "reports/m12c_complementarity.json",
    "reports/m12c_candidate_comparison.csv",
    "reports/m12c_runtime_resources.json",
    "reports/M12C_clinical_information_recovery.md",
)


class M12CConfigError(ValueError):
    """Raised when locked M12C configuration violates contract."""


def sha256_file(path: Path | str) -> str:
    h = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def canonical_json(payload: Mapping[str, Any]) -> str:
    return json.dumps(payload, indent=2, sort_keys=True, allow_nan=False) + "\n"


def _require(mapping: Mapping[str, Any], key: str, where: str) -> Any:
    if key not in mapping:
        raise M12CConfigError(f"Missing {key!r} in {where}")
    return mapping[key]


def validate_m12c_config(config: Mapping[str, Any]) -> None:
    if config.get("schema_version") != M12C_CONFIG_SCHEMA:
        raise M12CConfigError("Invalid M12C schema_version")
    if config.get("config_version") != M12C_CONFIG_VERSION:
        raise M12CConfigError("Invalid M12C config_version")
    if config.get("milestone") != M12C_MILESTONE:
        raise M12CConfigError("Invalid M12C milestone")
    if config.get("starting_checkpoint") != M12C_STARTING_CHECKPOINT:
        raise M12CConfigError("Invalid M12C starting checkpoint")
    scope = _require(config, "scope_and_constraints", "config")
    for flag in (
        "cpu_only", "no_cuda_or_gpu", "no_gpu_dependent_models", "no_new_dependencies",
        "no_external_patient_data_training", "no_external_patient_data_acquisition",
        "no_confirmation_access_or_rescoring", "no_hidden_test_access", "no_full_data_refit",
        "no_new_kaggle_notebooks", "no_submission", "no_hyperparameter_search",
        "no_feature_selection_search", "no_ensemble_weight_search",
        "no_masked_code_identity_mapping", "no_patient_linkage",
        "no_public_forum_disclosure", "no_provider_or_organizer_contact",
        "preserve_historical_evidence", "aggregate_only_reports",
        "private_checkpoints_only_ignored",
    ):
        if scope.get(flag) is not True:
            raise M12CConfigError(f"Scope constraint must be true: {flag}")
    if scope.get("allowed_packages") != ["python_stdlib", "numpy", "pandas", "scipy", "xgboost"]:
        raise M12CConfigError("M12C allowed packages contract mismatch")
    runtime = _require(config, "runtime_policy", "config")
    if runtime.get("policy_ids") != ["ADR-057", "ADR-058", "ADR-060"]:
        raise M12CConfigError("M12C runtime policy must reference ADR-057/058/060")
    if runtime.get("verified_native_kaggle_cpu_runtime") != {
        "python": "3.13.18", "numpy": "2.1.3", "pandas": "2.3.3",
        "scipy": "1.16.3", "xgboost": "3.4.1",
    }:
        raise M12CConfigError("Verified native runtime mismatch")
    if runtime.get("kaggle_install_dependencies") != []:
        raise M12CConfigError("M12C Kaggle Install dependencies must remain empty")
    if runtime.get("new_dependencies_prohibited") is not True:
        raise M12CConfigError("New dependencies must be prohibited")
    sem = _require(config, "semantic_corrections", "config")
    if sem.get("version") != "m12a1-semantic-erratum-v1":
        raise M12CConfigError("Invalid semantic erratum version")
    if "CTCAE Grade >= 3" not in str(sem.get("ctc_definition")) or "CTCSOC" not in str(sem.get("ctc_definition")):
        raise M12CConfigError("Corrected CTC Grade >=3 definition missing")
    if sem.get("radioloc_categories") != {
        "1": "Lymph nodes", "2": "Breast", "3": "Brain", "4": "Thorax", "5": "Abdomen", "6": "Other"
    }:
        raise M12CConfigError("RADIOLOC documented categories mismatch")
    for flag in ("uses_corrected_ctc_semantics", "uses_documented_radioloc_categories", "no_individual_grade_onset_or_masked_identity_inference"):
        if sem.get(flag) is not True:
            raise M12CConfigError(f"Semantic constraint must be true: {flag}")
    ext = _require(config, "external_e03_qualification", "config")
    if ext.get("source_id") != "E03_FIGSHARE_CDK46_CTDNA" or int(ext.get("article_id", -1)) != 13365521:
        raise M12CConfigError("E03 identity mismatch")
    for flag in ("eligible_for_m12c_training", "eligible_for_m12c_external_validation", "restricted_companion_acquired", "provider_contact_performed"):
        if ext.get(flag) is not False:
            raise M12CConfigError(f"E03 constraint must be false: {flag}")
    for flag in ("public_file_license_and_identity_verified", "bounded_feasibility_inspection_completed", "other_external_datasets_remain_blocked"):
        if ext.get(flag) is not True:
            raise M12CConfigError(f"E03 constraint must be true: {flag}")
    if ext.get("public_file_sha256") != "43b4a60c2c2f8d17769eabdb81e1d9c3f54d3d283b6f574cd238e8f7228b03d3":
        raise M12CConfigError("E03 file SHA-256 mismatch")
    candidates = _require(config, "candidate_panel", "config")
    if not isinstance(candidates, list) or len(candidates) != len(CANDIDATE_ORDER):
        raise M12CConfigError("M12C panel must contain exactly seven candidates")
    for item, cid in zip(candidates, CANDIDATE_ORDER):
        if item.get("candidate_id") != cid:
            raise M12CConfigError("M12C candidate order/ID mismatch")
        expected_cols = len(candidate_feature_columns(cid))
        if int(item.get("raw_feature_count", -1)) != expected_cols:
            raise M12CConfigError(f"Candidate raw feature count mismatch: {cid}")
        if list(item.get("blocks", [])) != list(CANDIDATE_BLOCKS[cid]):
            raise M12CConfigError(f"Candidate block list mismatch: {cid}")
    models = _require(config, "component_model_config", "config")
    if models.get("component_order") != list(COMPONENT_ORDER):
        raise M12CConfigError("Component order mismatch")
    if models.get("ensemble_weights") != {c: 0.3333333333333333 for c in COMPONENT_ORDER}:
        raise M12CConfigError("Ensemble weights must be fixed equal thirds")
    if models.get("component_c_policy") != "accepted_k03_rank_transfer_fixed_for_all_candidates":
        raise M12CConfigError("Component C policy mismatch")
    if models.get("component_a_objective") != "survival:aft" or models.get("component_b_objective") != "survival:cox":
        raise M12CConfigError("Component A/B objective mismatch")
    if models.get("num_boost_round") != 100 or models.get("early_stopping_used") is not False:
        raise M12CConfigError("Training budget/early stopping mismatch")
    polish = models.get("component_a_params", {})
    if polish.get("max_depth") != 2 or polish.get("eta") != 0.05 or polish.get("min_child_weight") != 5.0 or polish.get("reg_lambda") != 1.0:
        raise M12CConfigError("Component A accepted params mismatch")
    pc = models.get("component_b_params", {})
    if pc.get("max_depth") != 2 or pc.get("eta") != 0.05 or pc.get("min_child_weight") != 10.0 or pc.get("reg_lambda") != 10.0:
        raise M12CConfigError("Component B accepted params mismatch")
    if models.get("component_c_params") != {"l2": 1.0, "max_iter": 400}:
        raise M12CConfigError("Component C params mismatch")
    prep = _require(config, "preprocessing", "config")
    if prep.get("policy") != "clinical_value_focused" or int(prep.get("min_raw_support", -1)) != 5 or int(prep.get("min_encoded_support", -1)) != 5:
        raise M12CConfigError("Preprocessing policy/support mismatch")
    if prep.get("fold_local_training_only") is not True or prep.get("acquisition_restricted") is not False:
        raise M12CConfigError("Preprocessing isolation/restriction mismatch")
    stress = _require(config, "stress_protocol", "config")
    if list(stress.get("existing_frozen_scenarios", [])) != list(FROZEN_ROBUSTNESS_SCENARIOS):
        raise M12CConfigError("Existing frozen scenarios mismatch")
    if list(stress.get("existing_schedule_scenarios", [])) != list(FROZEN_SCHEDULE_SCENARIOS):
        raise M12CConfigError("Existing schedule scenarios mismatch")
    if list(stress.get("new_feature_block_scenarios", [])) != list(NEW_FEATURE_BLOCK_SCENARIOS):
        raise M12CConfigError("New feature-block scenarios mismatch")
    if list(stress.get("all_scenarios", [])) != list(ALL_SCENARIOS):
        raise M12CConfigError("All scenarios mismatch")
    for flag in ("outcomes_unchanged_in_all_stresses", "same_fitted_model_and_preprocessing_state_across_stresses", "validation_only_stress_scoring", "no_fabricated_observations", "no_outcome_dependent_stress"):
        if stress.get(flag) is not True:
            raise M12CConfigError(f"Stress constraint must be true: {flag}")
    gates = _require(config, "quality_and_leakage_gates", "config")
    for flag in (
        "corrected_ctc_semantics_verified", "documented_radioloc_categories_verified",
        "day99_temporal_eligibility_enforced", "no_masked_future_reconstruction",
        "deterministic_duplicate_conflict_handling", "valid_range_and_category_support",
        "explicit_missingness_semantics", "patient_partition_isolation_verified",
        "fold_local_support_filtering", "row_order_invariance_verified",
        "no_feature_identity_inference", "no_outcome_dependent_feature_search",
        "no_forbidden_feature_use",
    ):
        if gates.get(flag) is not True:
            raise M12CConfigError(f"Quality/leakage gate must be true: {flag}")
    sb = _require(config, "stage_b_screening_rules", "config")
    if int(sb.get("repeat_seed", -1)) != 2027 or int(sb.get("outer_folds", -1)) != 5:
        raise M12CConfigError("Stage B screening fold contract mismatch")
    cr = _require(sb, "clean_route", "stage_b_screening_rules")
    if cr.get("clean_delta_min") != 0.001 or int(cr.get("minimum_nonnegative_folds", -1)) != 4:
        raise M12CConfigError("Stage B clean route thresholds mismatch")
    if cr.get("worst_robustness_delta_min") != -0.003 or cr.get("mean_robustness_delta_min") != -0.001 or cr.get("worst_schedule_delta_min") != -0.004 or cr.get("mean_schedule_delta_min") != -0.001:
        raise M12CConfigError("Stage B clean robustness guardrails mismatch")
    rr = _require(sb, "robustness_route", "stage_b_screening_rules")
    if rr.get("worst_robustness_delta_min") != 0.005 or rr.get("clean_delta_min") != -0.002 or rr.get("mean_robustness_delta_min") != -0.002 or rr.get("mean_schedule_delta_min") != -0.003 or rr.get("worst_schedule_delta_min") != -0.005:
        raise M12CConfigError("Stage B robustness route thresholds mismatch")
    if sb.get("if_no_candidate_passes") != "close campaign after Stage B; do not activate Stage C" or sb.get("control_is_diagnostic_only") is not True:
        raise M12CConfigError("Stage B closure rule mismatch")
    sc = _require(config, "stage_c_rules", "config")
    if sc.get("route_a_clean_delta_min") != 0.003 or sc.get("route_b_worst_robustness_delta_min") != 0.005:
        raise M12CConfigError("Stage C route thresholds mismatch")
    if sc.get("no_automatic_promotion") is not True:
        raise M12CConfigError("No automatic promotion must be true")
    bc = _require(sc, "bootstrap", "stage_c_rules")
    if int(bc.get("n_resamples", -1)) != 2000 or int(bc.get("seed", -1)) != 3201:
        raise M12CConfigError("Bootstrap contract mismatch")
    dom = _require(config, "domain_specialization_assessment", "config")
    for flag in ("registry_specific_specialization_reported_separately_from_cross_domain_robustness", "routing_architecture_prospective_only", "no_trial_performance_claim_from_local_registry", "no_routing_notebook_authorized_in_m12c", "do_not_promote_candidate_solely_for_acquisition_patterns"):
        if dom.get(flag) is not True:
            raise M12CConfigError(f"Domain-specialization constraint must be true: {flag}")
    rep = _require(config, "reporting_contract", "config")
    if rep.get("aggregate_only") is not True or rep.get("no_patient_identifiers") is not True:
        raise M12CConfigError("Reporting privacy contract mismatch")
    decision = _require(config, "decision_contract", "config")
    if decision.get("allowed_stop_conditions") != list(ALLOWED_STOP_CONDITIONS):
        raise M12CConfigError("Allowed stop conditions mismatch")
    if decision.get("no_automatic_m12c_deployment_or_external_acquisition") is not True:
        raise M12CConfigError("Decision scope mismatch")
    integ = _require(config, "integrity_requirements", "config")
    preserved = _require(integ, "preserved_tracked_files_sha256", "integrity")
    raw = _require(integ, "raw_csv_files_sha256", "integrity")
    if len(preserved) < 500 or len(raw) != 19:
        raise M12CConfigError("Protected artifact hash lists incomplete")
    for p, h in raw.items():
        if preserved.get(p) != h:
            raise M12CConfigError(f"Raw CSV hash missing/inconsistent: {p}")
    if integ.get("semantic_erratum_sha256") != "9e690c4c4a7fcdbad979c13990f01210b2dcabc8c790f67cf7f658d680c07397":
        raise M12CConfigError("Semantic erratum hash mismatch")
    if integ.get("m12b_config_sha256") != "363a3fbdd5679a6b7f6b17a6c193b53714d2acb0da8d7e1b7a7cb42a42f39432":
        raise M12CConfigError("M12B locked config hash mismatch")
    if len(str(integ.get("m12b_markdown_sha256", ""))) != 64:
        raise M12CConfigError("M12B markdown hash required")
    if len(config.get("expected_deliverables", [])) != len(EXPECTED_DELIVERABLES):
        raise M12CConfigError("Expected deliverables length mismatch")
    if tuple(config.get("expected_deliverables", [])) != EXPECTED_DELIVERABLES:
        raise M12CConfigError("Expected deliverables mismatch")


def load_m12c_config(path: Path | str) -> tuple[dict[str, Any], str]:
    p = Path(path)
    raw_text = p.read_text(encoding="utf-8")
    data = json.loads(raw_text)
    canonical = canonical_json(data)
    if raw_text != canonical:
        raise M12CConfigError("M12C config is not canonically serialized")
    validate_m12c_config(data)
    return data, sha256_file(p)

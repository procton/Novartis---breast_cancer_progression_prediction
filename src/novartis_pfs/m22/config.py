"""Locked M22 configuration contract and shared constants."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any, Mapping

M22_CONFIG_PATH = "configs/m22_prevalence_aware_toxicity.json"
M22_CONFIG_SCHEMA = "m22-prevalence-aware-toxicity-config-v1"
M22_CONFIG_VERSION = "1"
M22_MILESTONE = "M22"
M22_STARTING_CHECKPOINT = "0e8e0b6a6162a49aaf0daed06894dbfcac8bf681"
M22_IMPLEMENTATION_VERSION = "m22-prevalence-aware-toxicity-v1"
M22_CHECKPOINT_SCHEMA = "m22-fold-checkpoint-v1"
M22_REPORT_SCHEMA = "m22-report-v1"
M22_IMPLEMENTATION_ROOT = "src/novartis_pfs/m22"
M22_SCRIPT_PATH = "scripts/run_m22_campaign.py"
M22_PRIVATE_ARTIFACTS_ROOT = "artifacts/m22"
REPORT_DATE = "2026-12-27"

# Candidate identities.
B00 = "B00_ORIGINAL"
B01 = "B01_HISTORICAL_CODED"
B02 = "B02_BURDEN"
B03 = "B03_BURDEN_BREADTH"
B04 = "B04_PREVALENCE_POOL"
B05 = "B05_COMPOSITION"
B06 = "B06_TF_NORMALIZED"
B07 = "B07_TFIDF"
B08 = "B08_SHRUNK_COMPOSITION"
B09 = "B09_SET_SVD2"
B10 = "B10_CONDITIONAL_BURDEN"
D01 = "D01_DOCUMENTATION_ONLY"

STANDALONE_MAIN_IDS = (B00, B01, B02, B03, B04, B05, B06, B07, B08, B09, B10)
STANDALONE_IDS = STANDALONE_MAIN_IDS + (D01,)
ENSEMBLE_MAIN_IDS = tuple(f"E{i:02d}" for i in range(11))
ENSEMBLE_IDS = ENSEMBLE_MAIN_IDS + ("ED01",)
B_TO_E = {
    B00: "E00", B01: "E01", B02: "E02", B03: "E03", B04: "E04", B05: "E05",
    B06: "E06", B07: "E07", B08: "E08", B09: "E09", B10: "E10", D01: "ED01",
}
E_TO_B = {v: k for k, v in B_TO_E.items()}
ALL_MODEL_IDS = STANDALONE_IDS + ENSEMBLE_IDS
ELIGIBLE_STANDALONE = (B02, B03, B04, B05, B06, B07, B08, B09, B10)
ELIGIBLE_ENSEMBLES = ("E02", "E03", "E04", "E05", "E06", "E07", "E08", "E09", "E10")
DIAGNOSTIC_ONLY_ROWS = (D01, "ED01")

# Scenario lists.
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
ALL_SCENARIOS = (
    FROZEN_ROBUSTNESS_SCENARIOS + M12C_FEATURE_BLOCK_SCENARIOS
    + FROZEN_SCHEDULE_SCENARIOS + M21_REPRESENTATION_STRESSES
    + TOXICITY_SPECIFIC_SCENARIOS
)
SCENARIO_ORDER_ALL = ("clean",) + ALL_SCENARIOS
COMPLETE_TOXICITY_ABSENCE_SCENARIO = "M12C_S_TOXICITY_ABSENT"
COMPLETE_DETAIL_ABSENCE_SCENARIO = "M12C_S_TOX_DETAIL_UNAVAILABLE"
T05_SCENARIO = "T05_RARE_DETAIL_PRUNED"
T06_SCENARIO = "T06_DETERMINISTIC_DETAIL_THINNING"
THINNING_SEED = 20261230
THINNING_PREFIX = "m22-detail-thinning-v1"

# Toxicity source schema.
VIEW_NAMES = ("CTCSOC", "CTCHLG", "SAESOC", "SAEHLG")
VIEW_FAMILY = {"CTCSOC": "CTC", "CTCHLG": "CTC", "SAESOC": "SAE", "SAEHLG": "SAE"}
VIEW_COLUMNS: dict[str, tuple[str, ...]] = {
    "CTCSOC": tuple(f"CTCSOC_{i}" for i in range(1, 18)),
    "CTCHLG": tuple(f"CTCHLG_{i}" for i in range(1, 26)),
    "SAESOC": tuple(f"SAESOC_{i}" for i in range(1, 18)),
    "SAEHLG": tuple(f"SAEHLG_{i}" for i in range(1, 42) if i not in (13, 22)),
}
VIEW_SLOT_INDICES: dict[str, tuple[int, ...]] = {
    g: tuple(int(c.split("_")[1]) for c in VIEW_COLUMNS[g]) for g in VIEW_NAMES
}
ALL_VIEW_COLUMNS = tuple(c for g in VIEW_NAMES for c in VIEW_COLUMNS[g])
ABSENT_SAEHLG_SLOTS = (13, 22)
ZERO_SUPPORT_SAEHLG_SLOTS = (10, 29, 37)
REQUIRED_RAW_COLUMNS = ("CTCCOUNT", "SAECOUNT", *ALL_VIEW_COLUMNS)

# Conditional burden baseline covariates exactly 24 compact baseline features.
LONGITUDINAL_ECOG_SUMMARIES = (
    "ecog_latest", "ecog_change", "ecog_best", "ecog_worst",
    "ecog_improved", "ecog_worsened",
)
BASE_COMPACT_COLUMNS = (
    "age_group", "menopausal_status", "ethnicity", "stage_initial", "stage_baseline",
    "time_since_initial_diagnosis_days", "metastatic_indicator", "locoregional_indicator",
    "metastatic_location_slot_1", "metastatic_location_slot_2", "metastatic_location_slot_3",
    "metastatic_location_slot_4", "metastatic_location_slot_5", "metastatic_location_slot_6",
    "receptor_status_slot_1", "receptor_status_slot_2", "receptor_status_slot_3",
    "histologic_grade_ordinal", "histologic_grade_unknown", "therapy_class_serd",
    "therapy_class_nsai", "therapy_class_sai", "therapy_class_chemotherapy",
    "ecog_baseline", "ecog_latest", "ecog_change", "ecog_best", "ecog_worst",
    "ecog_improved", "ecog_worsened",
)
BASELINE_CONDITIONAL_COVARIATES = tuple(
    c for c in BASE_COMPACT_COLUMNS if c not in LONGITUDINAL_ECOG_SUMMARIES
)
assert len(BASELINE_CONDITIONAL_COVARIATES) == 24

# Small fixed reference constants (historical anchor values).
EXPECTED_K03_REFERENCE = {
    "clean_primary": 0.6499275292421289,
    "repeat_2027_primary": 0.6565124612100831,
    "repeat_2028_primary": 0.6509086630280919,
    "repeat_2029_primary": 0.6423614634882118,
    "worst_frozen_scenario": "S05d_longitudinal_absent",
    "worst_frozen_primary": 0.6422227588859797,
    "mean_frozen_primary": 0.6471854836313950,
    "worst_schedule_scenario": "SCHED_EARLY_FOLLOWUP_RETAINED",
    "worst_schedule_primary": 0.6458949201631937,
    "mean_schedule_primary": 0.6481294850005804,
    "component_a_standalone_primary": 0.6428796863725658,
    "component_b_standalone_primary": 0.6411423820917677,
    "component_c_raw_standalone_primary": 0.6298508369705311,
    "component_c_standardized_primary": 0.6299027104698656,
}
EXPECTED_M12C_CODED = {
    "clean_primary": 0.6503979090345414,
    "repeat_2027_primary": 0.6585472110800558,
    "component_b_tox_primary": 0.6434176135598667,
    "component_a_tox_primary": 0.6416892244936568,
}
EXPECTED_M19A_A02 = {"clean_primary": 0.6499620379019949}

MARGIN_BINS = (
    (0.0, 0.025, "[0,0.025)"),
    (0.025, 0.05, "[0.025,0.05)"),
    (0.05, 0.10, "[0.05,0.10)"),
    (0.10, 0.20, "[0.10,0.20)"),
    (0.20, 1.0, "[0.20,1.00]"),
)
BOOTSTRAP_RESAMPLES = 2000
BOOTSTRAP_SEED = 3201
BOOTSTRAP_CHUNK_SIZE = 100
SUBGROUP_ADEQUACY = {"n_patients_min": 50, "events_min": 20, "censored_min": 15, "comparable_pairs_min": 100}
DOCUMENTATION_STRATA = (
    "unknown_or_missing_total",
    "documented_zero_no_positive_detail",
    "positive_complete_detail",
    "positive_incomplete_detail",
)
PRINCIPAL_STATUSES = (
    "M22_ENSEMBLE_RESEARCH_ROUTE_PASSED",
    "M22_TOXICITY_REPRESENTATION_PROMISING",
    "M22_H3_TARGETED_SIGNAL_ONLY",
    "M22_NEGATIVE_SCREENING_RESULT",
    "M22_BLOCKED_INTEGRITY_OR_NUMERICAL_FAILURE",
)
EXECUTION_STATUSES = ("COMPLETE", "PARTIAL_RESUMABLE_BUDGET_STOP", "BLOCKED_OR_FAILED")
EXPECTED_DELIVERABLES = (
    "configs/m22_prevalence_aware_toxicity.json",
    "reports/m22_novelty_assessment.json",
    "reports/m22_reference_reconstruction.json",
    "reports/m22_toxicity_information_audit.json",
    "reports/m22_feature_manifest.json",
    "reports/m22_positive_support_audit.json",
    "reports/m22_representation_specification.json",
    "reports/m22_pooling_diagnostics.json",
    "reports/m22_tfidf_diagnostics.json",
    "reports/m22_composition_shrinkage.json",
    "reports/m22_svd_diagnostics.json",
    "reports/m22_conditional_burden_diagnostics.json",
    "reports/m22_representation_verification.json",
    "reports/m22_component_cv_results.json",
    "reports/m22_ensemble_cv_results.json",
    "reports/m22_matched_comparisons.json",
    "reports/m22_toxicity_robustness.json",
    "reports/m22_robustness_results.json",
    "reports/m22_schedule_results.json",
    "reports/m22_documentation_sensitivity.json",
    "reports/m22_clinical_domain_diagnostics.json",
    "reports/m22_ac_complementarity.json",
    "reports/m22_ac_margin_decomposition.json",
    "reports/m22_targeted_pair_results.json",
    "reports/m22_paired_comparisons.json",
    "reports/m22_decision_assessment.json",
    "reports/m22_candidate_comparison.csv",
    "reports/m22_runtime_resources.json",
    "reports/m22_protected_evidence_audit.json",
    "reports/M22_prevalence_aware_toxicity.md",
)


class M22ConfigError(ValueError):
    """Invalid locked M22 configuration."""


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


def canonical_json(payload: Any) -> str:
    return json.dumps(payload, indent=2, sort_keys=True, allow_nan=False) + "\n"


def compact_canonical_json(payload: Any) -> str:
    return json.dumps(payload, sort_keys=True, separators=(",", ":"), allow_nan=False)


def config_fingerprint(config_sha: str, starting_checkpoint: str = M22_STARTING_CHECKPOINT) -> str:
    return sha256_text(f"{config_sha}|{starting_checkpoint}")


def _require_true(mapping: Mapping[str, Any], key: str, where: str) -> None:
    if mapping.get(key) is not True:
        raise M22ConfigError(f"{where}.{key} must be true")


def validate_m22_config(config: Mapping[str, Any]) -> None:
    if not isinstance(config, Mapping):
        raise M22ConfigError("M22 config must be a JSON object")
    checks = {
        "schema_version": M22_CONFIG_SCHEMA,
        "config_version": M22_CONFIG_VERSION,
        "milestone": M22_MILESTONE,
        "starting_checkpoint": M22_STARTING_CHECKPOINT,
        "accepted_previous_status": "M21_2_NEGATIVE_SCREENING_RESULT",
        "date": REPORT_DATE,
    }
    for k, v in checks.items():
        if config.get(k) != v:
            raise M22ConfigError(f"M22 config {k} mismatch: {config.get(k)!r} != {v!r}")
    scope = config.get("scope_and_constraints", {})
    for k in (
        "cpu_only", "no_gpu_or_cuda", "no_torch_or_tensorflow", "no_new_dependencies",
        "allowed_packages_only_stdlib_numpy_pandas_scipy_xgboost", "preserve_existing_environments",
        "preserve_adr_057_adr_058_adr_075", "kaggle_install_dependencies_empty",
        "no_network_downloads", "no_external_datasets_or_pretrained_models",
        "no_public_communications", "no_public_notebook_execution", "no_leaderboard_optimization",
        "no_new_raw_clinical_data_sources", "no_masked_identity_inference",
        "no_hidden_clinical_code_mapping", "no_reconstructed_pruned_categories",
        "no_invented_observation_dates", "no_invented_toxicity_grades",
        "no_death_to_progression_recoding", "no_target_encoding",
        "no_outcome_dependent_categorical_pooling", "no_validation_derived_dictionaries_or_support",
        "no_query_cohort_distribution_fitting", "no_transductive_preprocessing",
        "frozen_development_partition_only", "confirmation_partition_access_prohibited_and_consumed",
        "no_confirmation_rescoring", "no_hidden_test_access", "no_full_1146_diagnostic_or_refit",
        "no_notebook_generation", "no_kaggle_execution", "no_submission", "no_automatic_promotion",
        "no_changes_to_k03_or_k04_1a", "no_m21_1_generalized_ridge_combination",
        "no_m21_2_complementarity_objective", "no_continuous_ecdf_normalization",
        "no_registry_specific_routing", "no_xgboost_hyperparameter_search",
        "no_ensemble_weight_search", "no_support_threshold_search",
        "no_latent_dimensionality_search", "no_seed_search", "no_adaptive_candidate_expansion",
        "no_retrospective_decision_rule_changes", "no_changes_to_historical_artifacts",
        "committed_reports_aggregate_only_no_patient_identifiers",
        "patient_level_artifacts_only_in_ignored_artifacts_m22",
        "preserve_hash_locked_readme_architecture_validation",
        "all_15_frozen_outer_folds_directly_evaluated",
        "no_single_repeat_terminal_screening",
    ):
        _require_true(scope, k, "scope_and_constraints")
    if (scope.get("development_patients"), scope.get("development_events"), scope.get("development_censored")) != (974, 515, 459):
        raise M22ConfigError("M22 development population counts mismatch")
    if scope.get("development_membership_sha256") != "f99c6515f5000e2e1153e25591063e1bb707816d609e7ea617552d9610cfa122":
        raise M22ConfigError("M22 development membership fingerprint mismatch")
    panel = config.get("panel", {})
    if tuple(panel.get("standalone_component_b_ids", [])) != STANDALONE_IDS:
        raise M22ConfigError("M22 standalone panel mismatch")
    if tuple(panel.get("ensemble_ids", [])) != ENSEMBLE_IDS:
        raise M22ConfigError("M22 ensemble panel mismatch")
    if panel.get("mapping") != B_TO_E:
        raise M22ConfigError("M22 component-B to ensemble mapping mismatch")
    if int(panel.get("total_evaluation_rows", -1)) != 24:
        raise M22ConfigError("M22 total evaluation rows must be 24")
    if tuple(panel.get("eligible_standalone_mechanism_candidates", [])) != ELIGIBLE_STANDALONE:
        raise M22ConfigError("M22 eligible mechanism candidates mismatch")
    if tuple(panel.get("eligible_research_ensembles", [])) != ELIGIBLE_ENSEMBLES:
        raise M22ConfigError("M22 eligible ensemble mismatch")
    if tuple(panel.get("diagnostic_only_rows", [])) != DIAGNOSTIC_ONLY_ROWS:
        raise M22ConfigError("M22 diagnostic-only rows mismatch")
    act = panel.get("dependency_activation", {})
    if act.get("D01_DOCUMENTATION_ONLY_activated") is not True or act.get("ED01_activated") is not True:
        raise M22ConfigError("M22 D01/ED01 activation decision mismatch")
    if act.get("decision_made_before_survival_results") is not True:
        raise M22ConfigError("M22 D01 decision must be pre-results")
    cm = config.get("component_model_config", {})
    if cm.get("component_b_objective") != "survival:cox" or int(cm.get("component_b_params", {}).get("num_boost_round", -1)) != 100:
        raise M22ConfigError("M22 component B model contract mismatch")
    if cm.get("component_b_params", {}) != {
        "num_boost_round": 100, "max_depth": 2, "eta": 0.05, "min_child_weight": 10.0,
        "subsample": 0.8, "colsample_bytree": 0.8, "reg_lambda": 10.0, "reg_alpha": 0.0,
        "tree_method": "hist", "device": "cpu", "seed": 0, "nthread": 2, "verbosity": 0,
    }:
        raise M22ConfigError("M22 component B XGBoost parameters mismatch")
    if cm.get("ensemble_weights") != {"component_a": 1 / 3, "component_b": 1 / 3, "component_c": 1 / 3}:
        raise M22ConfigError("M22 ensemble weights mismatch")
    rs = config.get("representation_spec", {})
    if rs.get("support_pooling", {}).get("fixed_positive_patient_support_threshold") != 10:
        raise M22ConfigError("M22 support threshold must be 10")
    if rs.get("empirical_shrinkage", {}).get("alpha") != 2.0:
        raise M22ConfigError("M22 shrinkage alpha must be 2.0")
    if rs.get("svd", {}).get("rank") != 2:
        raise M22ConfigError("M22 SVD rank must be 2")
    if rs.get("conditional_burden", {}).get("baseline_covariates") != list(BASELINE_CONDITIONAL_COVARIATES):
        raise M22ConfigError("M22 conditional-burden baseline covariates mismatch")
    if rs.get("conditional_burden", {}).get("model", "").find("lambda=1.0") < 0:
        raise M22ConfigError("M22 conditional-burden Ridge L2 must be 1.0")
    tc = config.get("semantic_contract", {})
    if tuple(tc.get("absent_schema_slots", [])) != ("SAEHLG_13", "SAEHLG_22"):
        raise M22ConfigError("M22 absent SAEHLG slots mismatch")
    if tuple(tc.get("zero_positive_support_schema_slots", [])) != ("SAEHLG_10", "SAEHLG_29", "SAEHLG_37"):
        raise M22ConfigError("M22 zero-support SAEHLG slots mismatch")
    if tc.get("aeacnrib_excluded_from_new_representations") is not True or tc.get("aeacnrib_preserved_only_for_exact_historical_b01_reproduction") is not True:
        raise M22ConfigError("M22 AEACNRIB policy mismatch")
    sp = config.get("stress_protocol", {})
    if tuple(sp.get("frozen_robustness_13", [])) != FROZEN_ROBUSTNESS_SCENARIOS:
        raise M22ConfigError("M22 frozen robustness list mismatch")
    if tuple(sp.get("m12c_feature_block_6", [])) != M12C_FEATURE_BLOCK_SCENARIOS:
        raise M22ConfigError("M22 M12C stress list mismatch")
    if tuple(sp.get("schedule_7", [])) != FROZEN_SCHEDULE_SCENARIOS:
        raise M22ConfigError("M22 schedule list mismatch")
    if tuple(sp.get("m21_representation_4", [])) != M21_REPRESENTATION_STRESSES:
        raise M22ConfigError("M22 M21 stress list mismatch")
    if tuple(sp.get("toxicity_specific_6", [])) != TOXICITY_SPECIFIC_SCENARIOS:
        raise M22ConfigError("M22 toxicity-specific stress list mismatch")
    if tuple(sp.get("all_36", [])) != ALL_SCENARIOS:
        raise M22ConfigError("M22 all scenarios list mismatch")
    if sp.get("validation_only_perturbations") is not True or sp.get("clean_fitted_states_reused") is not True or sp.get("outcomes_unchanged") is not True:
        raise M22ConfigError("M22 stress isolation flags mismatch")
    if sp.get("thinning_seed") != THINNING_SEED:
        raise M22ConfigError("M22 thinning seed mismatch")
    diag = config.get("diagnostics_and_decision_rules", {})
    if diag.get("bootstrap", {}).get("resamples") != BOOTSTRAP_RESAMPLES or diag.get("bootstrap", {}).get("seed") != BOOTSTRAP_SEED:
        raise M22ConfigError("M22 bootstrap contract mismatch")
    if tuple(tuple(x[:2]) for x in diag.get("margin_bins", [])) != tuple((a, b) for a, b, _ in MARGIN_BINS):
        raise M22ConfigError("M22 margin bins mismatch")
    h3 = diag.get("h3_original_m19r_assessment", {})
    if h3.get("primary_representation") != B09 or h3.get("standalone_improve_B00_min") != 0.001 or h3.get("standalone_improve_B01_min") != 0.001:
        raise M22ConfigError("M22 H3 thresholds mismatch")
    mq = diag.get("mechanism_qualification", {})
    for k, v in {
        "clean_standalone_delta_vs_B00_min": 0.002,
        "minimum_nonnegative_folds_vs_B00": 9,
        "minimum_positive_repeats": 2,
        "clean_delta_vs_B01_min": 0.0,
        "worst_frozen_score_delta_vs_B00_min": -0.003,
        "mean_frozen_score_delta_vs_B00_min": -0.001,
        "complete_toxicity_absence_delta_vs_B00_min": -0.005,
        "mean_schedule_score_delta_vs_B00_min": -0.001,
    }.items():
        if mq.get(k) != v:
            raise M22ConfigError(f"M22 mechanism threshold mismatch: {k}")
    ra = diag.get("route_a", {})
    for k, v in {
        "clean_primary_delta_vs_E00_min": 0.003,
        "minimum_nonnegative_folds": 9,
        "minimum_positive_repeats": 2,
        "worst_frozen_score_delta_vs_E00_min": -0.002,
        "mean_frozen_score_delta_vs_E00_min": -0.001,
        "worst_schedule_score_delta_vs_E00_min": -0.002,
        "mean_schedule_score_delta_vs_E00_min": -0.001,
        "worst_m21_stress_score_delta_vs_E00_min": -0.005,
        "complete_toxicity_absence_delta_vs_E00_min": -0.003,
        "complete_detail_absence_delta_vs_E00_min": -0.003,
        "worst_toxicity_specific_stress_score_delta_vs_E00_min": -0.003,
    }.items():
        if ra.get(k) != v:
            raise M22ConfigError(f"M22 Route A threshold mismatch: {k}")
    rb = diag.get("route_b", {})
    for k, v in {
        "worst_frozen_score_improvement_vs_E00_min": 0.005,
        "clean_primary_delta_vs_E00_min": -0.001,
        "mean_frozen_score_delta_vs_E00_min": 0.0,
        "worst_schedule_score_delta_vs_E00_min": -0.002,
        "mean_schedule_score_delta_vs_E00_min": -0.001,
        "worst_m21_stress_score_delta_vs_E00_min": -0.005,
        "complete_toxicity_absence_delta_vs_E00_min": -0.003,
        "complete_detail_absence_delta_vs_E00_min": -0.003,
        "worst_toxicity_specific_stress_score_delta_vs_E00_min": -0.003,
    }.items():
        if rb.get(k) != v:
            raise M22ConfigError(f"M22 Route B threshold mismatch: {k}")
    if tuple(diag.get("principal_statuses", [])) != PRINCIPAL_STATUSES:
        raise M22ConfigError("M22 principal status vocabulary mismatch")
    if tuple(diag.get("execution_completeness_statuses", [])) != EXECUTION_STATUSES:
        raise M22ConfigError("M22 execution status vocabulary mismatch")
    if diag.get("no_threshold_relaxation_after_results") is not True:
        raise M22ConfigError("M22 threshold relaxation prohibition mismatch")
    rc = config.get("resource_policy", {})
    if int(rc.get("initial_campaign_wall_budget_seconds", -1)) != 3600:
        raise M22ConfigError("M22 wall budget mismatch")
    if float(rc.get("preferred_peak_rss_gib", -1)) != 2.0 or float(rc.get("hard_peak_rss_gib", -1)) != 10.0:
        raise M22ConfigError("M22 RSS targets mismatch")
    if tuple(config.get("expected_deliverables", [])) != EXPECTED_DELIVERABLES:
        raise M22ConfigError("M22 expected deliverables mismatch")


def load_m22_config(path: str | Path = M22_CONFIG_PATH) -> tuple[dict[str, Any], str]:
    p = Path(path)
    if not p.is_file():
        raise M22ConfigError(f"M22 config not found: {p}")
    raw = p.read_bytes()
    try:
        config = json.loads(raw.decode("utf-8"))
    except json.JSONDecodeError as exc:
        raise M22ConfigError(f"M22 config invalid JSON: {p}") from exc
    validate_m22_config(config)
    return config, sha256_bytes(raw)

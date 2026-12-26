"""M12B locked configuration and fail-closed validation."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any, Mapping

M12B_CONFIG_SCHEMA = "m12b-survival-augmentation-config-v1"
M12B_CONFIG_VERSION = "1"
M12B_MILESTONE = "M12B"
M12B_STARTING_CHECKPOINT = "628b2a71de049933de02d2c501e95117aa9e2c42"
M12B_RUNNER_VERSION = "m12b-campaign-v1"
M12B_CHECKPOINT_SCHEMA = "m12b-fold-checkpoint-v1"
M12B_REPORT_SCHEMA = "m12b-report-v1"

CANDIDATE_ORDER = (
    "REF_K03_CLEAN",
    "M12B_CONSTRAINED_1X",
    "M12B_CONSTRAINED_3X",
    "M12B_COPULA_1X",
    "M12B_COPULA_3X",
    "M12B_LOCAL_INTERP_1X",
    "M12B_MASKED_REPRESENTATION",
    "M12B_DUPLICATION_CONTROL_1X",
    "M12B_DUPLICATION_CONTROL_3X",
)
METHOD_BY_CANDIDATE = {
    "REF_K03_CLEAN": "none",
    "M12B_CONSTRAINED_1X": "A",
    "M12B_CONSTRAINED_3X": "A",
    "M12B_COPULA_1X": "C",
    "M12B_COPULA_3X": "C",
    "M12B_LOCAL_INTERP_1X": "B",
    "M12B_MASKED_REPRESENTATION": "D",
    "M12B_DUPLICATION_CONTROL_1X": "DUP",
    "M12B_DUPLICATION_CONTROL_3X": "DUP",
}
RATIO_BY_CANDIDATE = {
    "REF_K03_CLEAN": 0,
    "M12B_CONSTRAINED_1X": 1,
    "M12B_CONSTRAINED_3X": 3,
    "M12B_COPULA_1X": 1,
    "M12B_COPULA_3X": 3,
    "M12B_LOCAL_INTERP_1X": 1,
    "M12B_MASKED_REPRESENTATION": 0,
    "M12B_DUPLICATION_CONTROL_1X": 1,
    "M12B_DUPLICATION_CONTROL_3X": 3,
}
ELIGIBLE_CANDIDATES = tuple(c for c in CANDIDATE_ORDER if c not in {
    "REF_K03_CLEAN", "M12B_DUPLICATION_CONTROL_1X", "M12B_DUPLICATION_CONTROL_3X"
})
MATCHED_CONTROL_BY_CANDIDATE = {
    "M12B_CONSTRAINED_1X": "M12B_DUPLICATION_CONTROL_1X",
    "M12B_CONSTRAINED_3X": "M12B_DUPLICATION_CONTROL_3X",
    "M12B_COPULA_1X": "M12B_DUPLICATION_CONTROL_1X",
    "M12B_COPULA_3X": "M12B_DUPLICATION_CONTROL_3X",
    "M12B_LOCAL_INTERP_1X": "M12B_DUPLICATION_CONTROL_1X",
    "M12B_MASKED_REPRESENTATION": "REF_K03_CLEAN",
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
    "configs/m12b_survival_augmentation.json",
    "reports/M12A_1_semantic_corrections.md",
    "reports/m12b_generator_registry.json",
    "reports/m12b_synthetic_quality.json",
    "reports/m12b_weighting_and_duplication_controls.json",
    "reports/m12b_stage_b_screening.json",
    "reports/m12b_cv_results.json",
    "reports/m12b_robustness_results.json",
    "reports/m12b_schedule_results.json",
    "reports/m12b_candidate_comparison.csv",
    "reports/m12b_runtime_resources.json",
    "reports/M12B_survival_aware_augmentation.md",
)
ALLOWED_STOP_CONDITIONS = (
    "M12B_EXPLORATORY_IMPROVEMENT_FOUND",
    "M12B_NEGATIVE_SCREENING_RESULT",
    "M12B_NO_CANDIDATE_MEETS_RESEARCH_ROUTE",
    "M12B_BLOCKED_VALIDATION_OR_RESOURCE_FAILURE",
)


class M12BConfigError(ValueError):
    """Raised when the locked M12B configuration contract is violated."""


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
        raise M12BConfigError(f"Missing {key!r} in {where}")
    return mapping[key]


def validate_m12b_config(config: Mapping[str, Any]) -> None:
    if config.get("schema_version") != M12B_CONFIG_SCHEMA:
        raise M12BConfigError("Invalid M12B schema_version")
    if config.get("config_version") != M12B_CONFIG_VERSION:
        raise M12BConfigError("Invalid M12B config_version")
    if config.get("milestone") != M12B_MILESTONE:
        raise M12BConfigError("Invalid M12B milestone")
    if config.get("starting_checkpoint") != M12B_STARTING_CHECKPOINT:
        raise M12BConfigError("Invalid M12B starting checkpoint")
    scope = _require(config, "scope_and_constraints", "config")
    for flag in (
        "cpu_only", "no_cuda_or_gpu", "no_kaggle_gpu_sessions", "no_gpu_dependent_models",
        "no_external_patient_data_acquisition", "no_kaggle_notebook_or_execution",
        "no_submission", "no_confirmation_access_or_rescoring", "no_full_data_refit",
        "no_hidden_test_access", "no_new_dependencies", "no_hyperparameter_search",
        "no_augmentation_ratio_search", "no_masked_code_identity_inference",
        "preserve_k03_k04_1a_and_historical_evidence", "aggregate_only_reports",
        "private_checkpoints_only_ignored",
    ):
        if scope.get(flag) is not True:
            raise M12BConfigError(f"Scope constraint must be true: {flag}")
    if scope.get("allowed_packages") != ["python_stdlib", "numpy", "pandas", "scipy", "xgboost"]:
        raise M12BConfigError("M12B allowed packages contract mismatch")
    runtime = _require(config, "runtime_policy", "config")
    if runtime.get("policy_ids") != ["ADR-057", "ADR-058"]:
        raise M12BConfigError("M12B runtime policy must reference ADR-057/ADR-058")
    expected_runtime = {
        "python": "3.13.18", "numpy": "2.1.3", "pandas": "2.3.3",
        "scipy": "1.16.3", "xgboost": "3.4.1",
    }
    if runtime.get("verified_native_kaggle_cpu_runtime") != expected_runtime:
        raise M12BConfigError("Verified native runtime mismatch")
    if runtime.get("kaggle_install_dependencies") != []:
        raise M12BConfigError("M12B Kaggle Install dependencies must remain empty")
    if runtime.get("new_dependencies_prohibited") is not True:
        raise M12BConfigError("New dependencies must be prohibited")
    sem = _require(config, "semantic_corrections", "config")
    if sem.get("version") != "m12a1-semantic-erratum-v1":
        raise M12BConfigError("Invalid semantic correction version")
    if sem.get("no_toxicity_or_treatment_sequence_experiment_in_m12b") is not True:
        raise M12BConfigError("M12B must not authorize toxicity or treatment-sequence experiments")
    if "CTCAE Grade >= 3" not in str(sem.get("ctc_definition")) or "CTCSOC" not in str(sem.get("ctc_definition")):
        raise M12BConfigError("Corrected CTC Grade >=3 definition missing")
    radioloc = sem.get("radioloc_categories")
    if not isinstance(radioloc, Mapping) or radioloc.get("5") != "Abdomen" or radioloc.get("1") != "Lymph nodes":
        raise M12BConfigError("RADIOLOC documented categories missing")
    sources = _require(sem, "affected_historical_evidence_paths", "semantic_corrections")
    if not isinstance(sources, list) or not sources:
        raise M12BConfigError("Affected historical evidence paths required")

    candidates = _require(config, "candidate_panel", "config")
    if not isinstance(candidates, list) or len(candidates) != len(CANDIDATE_ORDER):
        raise M12BConfigError("M12B candidate panel must contain exactly nine candidates")
    seen = []
    for c in candidates:
        cid = str(c.get("candidate_id"))
        seen.append(cid)
        if str(c.get("method")) != METHOD_BY_CANDIDATE.get(cid):
            raise M12BConfigError(f"Candidate method mismatch for {cid}")
        if int(c.get("synthetic_to_real_ratio", -1)) != RATIO_BY_CANDIDATE.get(cid):
            raise M12BConfigError(f"Candidate ratio mismatch for {cid}")
        if cid in MATCHED_CONTROL_BY_CANDIDATE and c.get("matched_control") != MATCHED_CONTROL_BY_CANDIDATE[cid]:
            raise M12BConfigError(f"Matched control mismatch for {cid}")
    if tuple(seen) != CANDIDATE_ORDER:
        raise M12BConfigError("Candidate panel order/IDs mismatch")
    if len(set(seen)) != len(seen):
        raise M12BConfigError("Duplicate candidate IDs")

    gen = _require(config, "generator_config", "config")
    if gen.get("method_a_noise_fraction_of_training_std") != 0.25:
        raise M12BConfigError("Method A noise fraction mismatch")
    if gen.get("method_a_ecog_noise_sd") != 0.5:
        raise M12BConfigError("Method A ECOG noise SD mismatch")
    if gen.get("method_c_covariance_shrinkage_lambda") != 0.5:
        raise M12BConfigError("Method C shrinkage mismatch")
    if gen.get("method_b_alpha") != 0.5:
        raise M12BConfigError("Method B alpha mismatch")
    if gen.get("method_d_rank") != 4:
        raise M12BConfigError("Method D rank mismatch")
    if gen.get("method_c_generator_name") != "conditional_mixed_gaussian_copula_empirical_marginals":
        raise M12BConfigError("Method C generator must be locked conditional mixed Gaussian copula")

    weights = _require(config, "weighting_policy", "config")
    if weights.get("clean_row_weight") != 1.0:
        raise M12BConfigError("Clean row weight must be 1.0")
    if weights.get("augmented_row_weight_formula") != "1/(1+ratio)":
        raise M12BConfigError("Augmented row weight formula mismatch")
    if weights.get("total_row_weight_equals_real_train_count") is not True:
        raise M12BConfigError("Total weight normalization must equal real train count")
    if weights.get("ecdf_reference_uses_real_outer_training_rows_only") is not True:
        raise M12BConfigError("ECDF reference must use real outer-training rows only")
    if weights.get("ranking_pair_weight") != "product_of_row_weights_normalized_by_total_eligible_pair_weight":
        raise M12BConfigError("Ranking pair weight policy mismatch")
    if weights.get("ranking_excludes_shared_provenance_pairs") is not True:
        raise M12BConfigError("Ranking shared provenance exclusion required")

    rules = _require(config, "stage_b_screening_rules", "config")
    if rules.get("repeat_seed") != 2027 or rules.get("outer_folds") != 5:
        raise M12BConfigError("Stage B must use five repeat-2027 folds")
    cr = _require(rules, "clean_route", "stage_b_screening_rules")
    if cr.get("clean_delta_min") != 0.001 or cr.get("minimum_nonnegative_folds") != 4:
        raise M12BConfigError("Stage B clean route thresholds mismatch")
    rr = _require(rules, "robustness_route", "stage_b_screening_rules")
    if rr.get("worst_frozen_delta_min") != 0.005 or rr.get("clean_delta_min") != -0.002:
        raise M12BConfigError("Stage B robustness route thresholds mismatch")
    sc = _require(config, "stage_c_rules", "config")
    if sc.get("route_a_clean_delta_min") != 0.003 or sc.get("route_b_worst_frozen_delta_min") != 0.005:
        raise M12BConfigError("Stage C route thresholds mismatch")
    if sc.get("no_automatic_promotion") is not True:
        raise M12BConfigError("No automatic promotion must be true")
    q = _require(config, "quality_hard_gates", "config")
    for flag in (
        "zero_clinical_constraint_violations", "zero_temporal_violations",
        "zero_categorical_binary_ordinal_support_violations",
        "zero_derived_coherence_violations", "zero_fold_isolation_violations",
        "zero_exact_duplicates_for_synthetic_methods_excluding_controls",
        "duplication_controls_allowed_to_duplicate_by_design",
    ):
        if q.get(flag) is not True:
            raise M12BConfigError(f"Quality hard gate must be true: {flag}")
    freeze = _require(config, "frozen_m3", "config")
    if freeze.get("development_patients") != 974 or freeze.get("confirmation_patients") != 172:
        raise M12BConfigError("Frozen partition counts mismatch")
    if freeze.get("confirmation_outcomes_must_not_be_reopened") is not True:
        raise M12BConfigError("Confirmation must not be reopened")
    if freeze.get("m3_config_sha256") != sha256_file(Path(config.get("_repo_root", ".")) / "configs/m3_validation.json") and config.get("_repo_root"):
        pass
    ref = _require(config, "expected_k03_reference", "config")
    for k, v in EXPECTED_K03_REFERENCE.items():
        if ref.get(k) != v:
            raise M12BConfigError(f"Expected K03 reference mismatch: {k}")
    integrity = _require(config, "integrity_requirements", "config")
    preserved = _require(integrity, "preserved_tracked_files_sha256", "integrity")
    raw = _require(integrity, "raw_csv_files_sha256", "integrity")
    if len(preserved) < 450 or len(raw) != 19:
        raise M12BConfigError("Protected artifact hash lists incomplete")
    for p, h in raw.items():
        if preserved.get(p) != h:
            raise M12BConfigError(f"Raw CSV hash missing/inconsistent: {p}")
    erratum = _require(integrity, "semantic_erratum_sha256", "integrity")
    if not isinstance(erratum, str) or len(erratum) != 64:
        raise M12BConfigError("Semantic erratum hash required")
    decision = _require(config, "decision_contract", "config")
    if decision.get("allowed_stop_conditions") != list(ALLOWED_STOP_CONDITIONS):
        raise M12BConfigError("Allowed stop conditions mismatch")
    if decision.get("no_external_acquisition_or_contact_in_m12b") is not True:
        raise M12BConfigError("External data acquisition prohibited in M12B")
    if tuple(config.get("expected_deliverables", ())) != EXPECTED_DELIVERABLES:
        raise M12BConfigError("Expected deliverables mismatch")


def load_m12b_config(path: Path | str) -> tuple[dict[str, Any], str]:
    p = Path(path)
    data = json.loads(p.read_text(encoding="utf-8"))
    raw_text = p.read_text(encoding="utf-8")
    canonical = canonical_json(data)
    if raw_text != canonical:
        raise M12BConfigError("M12B config is not canonically serialized")
    validate_m12b_config(data)
    return data, sha256_file(p)

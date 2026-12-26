"""Locked configuration contract and status vocabulary for M17A qualification."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any, Mapping

M17A_CONFIG_SCHEMA = "m17a-targeted-cdk46-external-qualification-config-v1"
M17A_CONFIG_VERSION = "1"
M17A_MILESTONE = "M17A"
M17A_STARTING_CHECKPOINT = "40d29ff05230d0acde62aa72571475976b098729"
M17A_IMPLEMENTATION_VERSION = "m17a-qualification-v1"
M17A_REPORT_SCHEMA = "m17a-report-v1"
REPORT_DATE = "2026-12-26"

TARGET_DATASET_ID = "E13_PANNUNZIO_CDK46_MBC"
TARGET_DOI = "10.1016/j.breast.2026.104715"
TARGET_PMID = "41637793"
TARGET_PMCID = "PMC12890713"
TARGET_REPO = "https://github.com/LucaMastrantoni/cdk46i-metastatic-bc-ml"
TARGET_COMMIT = "5be448c1f4f6d4d2220cae2367487dc6b7705a25"
TARGET_PUBLICATION_LICENSE = "CC BY-NC-ND 4.0"
TARGET_REPO_LICENSE = "MIT"

# Exactly three predeclared feasibility statuses for M17A.
M17A_FEASIBLE_FULL = "M17A_FEASIBLE_FOR_FULL_RESEARCH_USE"
M17A_FEASIBLE_AUXILIARY = "M17A_FEASIBLE_FOR_AUXILIARY_OR_RESTRICTED_USE_ONLY"
M17A_NOT_FEASIBLE = "M17A_NOT_FEASIBLE_OR_BLOCKED"
FEASIBILITY_STATUSES = (
    M17A_FEASIBLE_FULL,
    M17A_FEASIBLE_AUXILIARY,
    M17A_NOT_FEASIBLE,
)
STATUS_PRECEDENCE = (
    M17A_NOT_FEASIBLE,
    M17A_FEASIBLE_AUXILIARY,
    M17A_FEASIBLE_FULL,
)

GATE_DATA_AVAILABILITY = "G1_actual_public_data_availability"
GATE_LICENSE = "G2_dataset_and_model_licensing"
GATE_INDEPENDENCE = "G3_cohort_independence"
GATE_ENDPOINT = "G4_documented_progression_endpoint_compatibility"
GATE_LANDMARK = "G5_day99_landmark_verifiability"
GATE_SHARED_FEATURES = "G6_legitimate_shared_feature_availability"
GATE_PRETRAINED_MODEL = "G7_pretrained_model_artifact_safety_and_compatibility"
GATE_IDS = (
    GATE_DATA_AVAILABILITY,
    GATE_LICENSE,
    GATE_INDEPENDENCE,
    GATE_ENDPOINT,
    GATE_LANDMARK,
    GATE_SHARED_FEATURES,
    GATE_PRETRAINED_MODEL,
)

ALLOWED_CLASSIFICATIONS = (
    "EXACT_SEMANTIC_MATCH",
    "DOCUMENTED_COARSENED_MATCH",
    "SOURCE_SPECIFIC_ONLY",
    "TEMPORALLY_INCOMPATIBLE",
    "AMBIGUOUS_SEMANTICS",
    "UNSUPPORTED",
)

EXPECTED_VALIDATION_HEADERS = (
    "Age", "Menopausal", "Hormone_Resistance_Primary", "Hormone_Resistance_Secondary",
    "ER", "PgR", "HER2", "Ki67", "Histotype", "M_Brain", "M_Liver", "M_Bone",
    "M_Peritoneal", "Bone_Only", "Sinc", "PD", "PFS",
)
EXPECTED_INFERENCE_HEADERS = EXPECTED_VALIDATION_HEADERS
EXPECTED_INFERENCE_PREDICTION_HEADERS = EXPECTED_VALIDATION_HEADERS + (
    "risk_score", "risk_group", "6months_surv", "6months_binary",
)

M12C_SELECTED_FEATURES = (
    "m12c_tox_ctc_total", "m12c_tox_sae_total", "m12c_tox_any_burden",
    "m12c_tox_ctc_soc_nonzero_slot_count", "m12c_tox_ctc_hlg_nonzero_slot_count",
    "m12c_prior_med_record_count", "m12c_prior_med_class_count", "m12c_prior_med_episode_count",
    "m12c_prior_med_treatment_free_interval_latest", "m12c_prior_med_treatment_free_interval_max",
    "m12c_prior_rad_record_count", "m12c_prior_rad_latest_start_days_before_baseline",
    "m12c_prior_sur_record_count", "m12c_prior_sur_latest_day_before_baseline",
    "m12c_mh_count_total", "m12c_cm_count_total",
)

EXPECTED_DELIVERABLES = (
    "configs/m17a_targeted_cdk46_external_qualification.json",
    "reports/m17a_public_asset_manifest.json",
    "reports/m17a_external_dataset_registry.json",
    "reports/m17a_license_and_independence_assessment.json",
    "reports/m17a_endpoint_and_landmark_assessment.json",
    "reports/m17a_pretrained_model_assessment.json",
    "reports/m17a_shared_feature_matrix.csv",
    "reports/m17a_qualification_decision.json",
    "reports/M17A_targeted_cdk46_external_qualification.md",
)


class M17AConfigError(ValueError):
    """Raised when locked M17A configuration violates its contract."""


def sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def sha256_file(path: Path | str) -> str:
    h = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def canonical_json(payload: Mapping[str, Any]) -> str:
    return json.dumps(payload, indent=2, sort_keys=True, allow_nan=False) + "\n"


def compact_canonical_json(payload: Any) -> str:
    return json.dumps(payload, sort_keys=True, separators=(",", ":"), allow_nan=False)


def _require(mapping: Mapping[str, Any], key: str, where: str) -> Any:
    if key not in mapping:
        raise M17AConfigError(f"Missing {key!r} in {where}")
    return mapping[key]


def _req_true(mapping: Mapping[str, Any], key: str, where: str) -> None:
    if mapping.get(key) is not True:
        raise M17AConfigError(f"{where} flag must be true: {key}")


def _req_false(mapping: Mapping[str, Any], key: str, where: str) -> None:
    if mapping.get(key) is not False:
        raise M17AConfigError(f"{where} flag must be false: {key}")


def _req_eq(mapping: Mapping[str, Any], key: str, value: Any, where: str) -> None:
    if mapping.get(key) != value:
        raise M17AConfigError(f"{where} mismatch: {key}")


def validate_m17a_config(config: Mapping[str, Any]) -> None:
    if not isinstance(config, Mapping):
        raise M17AConfigError("M17A config must be a JSON object")
    for key, val in (
        ("schema_version", M17A_CONFIG_SCHEMA),
        ("config_version", M17A_CONFIG_VERSION),
        ("milestone", M17A_MILESTONE),
        ("starting_checkpoint", M17A_STARTING_CHECKPOINT),
    ):
        _req_eq(config, key, val, "config")
    if not isinstance(config.get("title"), str) or not config["title"]:
        raise M17AConfigError("Missing M17A title")
    if not isinstance(config.get("objective"), str) or not config["objective"]:
        raise M17AConfigError("Missing M17A objective")

    scope = _require(config, "scope_and_constraints", "config")
    for flag in (
        "cpu_only", "no_gpu_or_cuda", "no_new_dependencies", "preserve_local_environments",
        "preserve_kaggle_native_runtime_first_policy", "no_model_training",
        "no_model_inference", "no_untrusted_third_party_code_execution",
        "no_model_unpickling_or_deserialization", "static_public_asset_inspection_in_memory_only",
        "no_patient_level_external_file_committed_or_saved", "no_external_dataset_training_or_integration",
        "no_prediction_or_survival_model_evaluation", "no_confirmation_partition_access",
        "no_hidden_test_access", "no_full_data_refit", "no_public_leaderboard_optimization",
        "no_notebook_generation_or_execution", "no_kaggle_submission",
        "no_provider_or_organizer_contact", "no_public_forum_or_channel_disclosure",
        "no_additional_agreement_acceptance", "no_patient_identification_or_linkage_or_reidentification",
        "no_masked_code_identity_inference", "preserve_k03_and_k04_1a",
        "preserve_m16_2_and_all_historical_evidence", "preserve_all_raw_csvs",
        "private_artifacts_ignored_if_created", "aggregate_only_committed_evidence",
        "no_revisit_of_previously_blocked_m12a_m14a_sources",
    ):
        _req_true(scope, flag, "scope_and_constraints")
    _req_eq(scope, "kaggle_install_dependencies", [], "scope_and_constraints")
    _req_eq(scope, "allowed_packages", ["python_stdlib", "numpy", "pandas", "scipy", "xgboost"], "scope_and_constraints")

    runtime = _require(config, "runtime_policy", "config")
    _req_true(runtime, "new_dependencies_prohibited", "runtime_policy")
    _req_true(runtime, "kaggle_install_dependencies_empty", "runtime_policy")
    for pid in ("ADR-057", "ADR-058", "ADR-060", "ADR-064"):
        if pid not in runtime.get("policy_ids", []):
            raise M17AConfigError(f"M17A runtime policy missing {pid}")

    resources = _require(config, "resource_policy", "config")
    for flag in ("cpu_only", "no_gpu", "external_raw_files_never_written_to_disk", "early_termination_allowed_if_assets_unavailable_or_unsuitable"):
        _req_true(resources, flag, "resource_policy")
    if int(resources.get("qualification_wall_budget_seconds", -1)) != 3600:
        raise M17AConfigError("M17A wall budget must be 3600 seconds")
    if int(resources.get("max_total_compute_threads", 99)) > 4 or int(resources.get("max_workers", 99)) != 1:
        raise M17AConfigError("M17A concurrency policy mismatch")
    if float(resources.get("process_tree_memory_target_gib", 99)) != 2.0 or float(resources.get("hard_process_tree_ceiling_gib", 99)) != 10.0:
        raise M17AConfigError("M17A memory policy mismatch")

    target = _require(config, "target_source", "config")
    for key, val in (
        ("dataset_id", TARGET_DATASET_ID), ("doi", TARGET_DOI), ("pmid", TARGET_PMID),
        ("pmcid", TARGET_PMCID), ("repository_url", TARGET_REPO), ("repository_pinned_commit", TARGET_COMMIT),
        ("publication_license", TARGET_PUBLICATION_LICENSE), ("repository_license", TARGET_REPO_LICENSE),
    ):
        _req_eq(target, key, val, "target_source")
    for key in ("title", "citation", "publication_date", "cohort_design", "data_availability_statement", "endpoint_statement", "conflict_statement"):
        if not isinstance(target.get(key), str) or not target[key]:
            raise M17AConfigError(f"target_source missing {key}")
    if target.get("reported_total_cohort_size") != 459 or target.get("reported_training_size") != 321 or target.get("reported_validation_size") != 138:
        raise M17AConfigError("target_source reported cohort counts mismatch")
    if target.get("reported_total_events") != 253 or target.get("reported_training_events") != 175 or target.get("reported_validation_events") != 78:
        raise M17AConfigError("target_source reported event counts mismatch")
    for key in ("public_full_cohort_available", "public_validation_dataset_in_repository", "public_training_dataset_in_repository", "public_model_artifacts_in_repository"):
        if not isinstance(target.get(key), bool):
            raise M17AConfigError(f"target_source flag must be boolean: {key}")
    if target["public_full_cohort_available"] is not False or target["public_training_dataset_in_repository"] is not False:
        raise M17AConfigError("M17A target must not assume full cohort/training release")

    assets = _require(config, "public_assets", "config")
    if not isinstance(assets, list) or len(assets) != 14:
        raise M17AConfigError("M17A public_assets inventory incomplete")
    paths = [a.get("path") for a in assets]
    if len(set(paths)) != len(paths):
        raise M17AConfigError("Duplicate public asset path")
    required_assets = {
        "README.md", "LICENSE", "env/env.yml", "App/requirements.txt", "App/app.py", "App/utils.py",
        "Datasets/validation_dataset.xlsx", "Datasets/Inference_dataset.xlsx",
        "Datasets/Inference_with_predictions.xlsx", "Models/coxnet_model.joblib",
        "Models/gbm_model.joblib", "App/shap_background_gbm.pkl",
        "Notebooks/Inference.ipynb", "Notebooks/Validation.ipynb",
    }
    if not required_assets.issubset(set(paths)):
        raise M17AConfigError(f"Missing required public assets: {sorted(required_assets - set(paths))}")
    for a in assets:
        if not isinstance(a, Mapping):
            raise M17AConfigError("Public asset entry must be object")
        for key in ("path", "category", "expected_format", "size_bytes", "git_blob_sha1", "raw_sha256"):
            if not isinstance(a.get(key), (str, int)) or (key in ("size_bytes",) and (not isinstance(a.get(key), int) or a[key] <= 0)):
                raise M17AConfigError(f"Invalid public asset field {key}: {a.get('path')}")
        if len(str(a["raw_sha256"])) != 64 or len(str(a["git_blob_sha1"])) != 40:
            raise M17AConfigError(f"Invalid asset digest lengths: {a['path']}")
        hex_chars = set("0123456789abcdef")
        if not set(str(a["raw_sha256"])) <= hex_chars or not set(str(a["git_blob_sha1"])) <= hex_chars:
            raise M17AConfigError(f"Invalid asset digest characters: {a['path']}")
        if a["path"] == "Datasets/validation_dataset.xlsx":
            if tuple(a.get("expected_headers", ())) != EXPECTED_VALIDATION_HEADERS:
                raise M17AConfigError("Validation dataset expected_headers mismatch")
        if a["path"] == "Datasets/Inference_dataset.xlsx":
            if tuple(a.get("expected_headers", ())) != EXPECTED_INFERENCE_HEADERS:
                raise M17AConfigError("Inference dataset expected_headers mismatch")
        if a["path"] == "Datasets/Inference_with_predictions.xlsx":
            if tuple(a.get("expected_headers", ())) != EXPECTED_INFERENCE_PREDICTION_HEADERS:
                raise M17AConfigError("Inference-with-predictions expected_headers mismatch")

    statuses = _require(config, "feasibility_statuses", "config")
    if list(statuses) != list(FEASIBILITY_STATUSES):
        raise M17AConfigError("M17A feasibility_statuses mismatch")
    _req_eq(config, "status_precedence", list(STATUS_PRECEDENCE), "config")
    gates = _require(config, "qualification_gates", "config")
    if not isinstance(gates, list) or tuple(g.get("gate_id") for g in gates) != GATE_IDS:
        raise M17AConfigError("M17A qualification_gates mismatch")
    for g in gates:
        if not isinstance(g.get("requirement"), str) or not g["requirement"]:
            raise M17AConfigError(f"Gate missing requirement: {g.get('gate_id')}")
        if g.get("required_for_full_use") is not True:
            raise M17AConfigError(f"Gate required_for_full_use must be true: {g.get('gate_id')}")
    gate_by_id = {g["gate_id"]: g for g in gates}
    if gate_by_id[GATE_PRETRAINED_MODEL].get("required_for_auxiliary_use") is not False:
        raise M17AConfigError("Pretrained model reuse must not be mandatory for auxiliary data-only status")
    if gate_by_id[GATE_LICENSE].get("required_for_auxiliary_use") is not True:
        raise M17AConfigError("License gate must be required for auxiliary use")
    for gid in (GATE_DATA_AVAILABILITY, GATE_INDEPENDENCE, GATE_ENDPOINT, GATE_LANDMARK, GATE_SHARED_FEATURES):
        if gate_by_id[gid].get("required_for_full_use") is not True:
            raise M17AConfigError(f"Full-use gate not required: {gid}")

    contract = _require(config, "decision_contract", "config")
    _req_eq(contract, "allowed_feasibility_statuses", list(FEASIBILITY_STATUSES), "decision_contract")
    _req_eq(contract, "precedence", list(STATUS_PRECEDENCE), "decision_contract")
    _req_true(contract, "no_automatic_promotion_training_validation_notebook_refit_or_submission", "decision_contract")
    _req_true(contract, "no_external_acquisition_or_integration_authorized", "decision_contract")
    _req_true(contract, "stop_and_await_architect_review_and_owner_authorization", "decision_contract")
    _req_eq(contract, "full_use_required_gates", [GATE_DATA_AVAILABILITY, GATE_LICENSE, GATE_INDEPENDENCE, GATE_ENDPOINT, GATE_LANDMARK, GATE_SHARED_FEATURES], "decision_contract")
    _req_eq(contract, "auxiliary_use_required_gate", GATE_LICENSE, "decision_contract")

    endpoint = _require(config, "endpoint_and_landmark_contract", "config")
    for flag in (
        "competition_endpoint_is_documented_progression_only",
        "combined_pfs_with_death_is_not_documented_progression",
        "death_to_progression_recoding_prohibited",
        "separate_death_progression_and_censor_fields_required",
        "exact_day99_risk_set_requires_treatment_start_anchor_and_event_censor_timing",
        "baseline_only_features_cannot_substitute_for_longitudinal_competition_representation",
    ):
        _req_true(endpoint, flag, "endpoint_and_landmark_contract")

    mapping_contract = _require(config, "feature_mapping_contract", "config")
    _req_eq(mapping_contract, "allowed_classifications", list(ALLOWED_CLASSIFICATIONS), "feature_mapping_contract")
    manifests = _require(mapping_contract, "accepted_manifests", "feature_mapping_contract")
    _req_eq(mapping_contract, "accepted_manifests", {
        "base_feature_space": "F_SHARED_TRANSFER_V2",
        "base_feature_count": 146,
        "compact_feature_space": "F_CLINICAL_BASELINE_plus_ECOG",
        "compact_raw_feature_count": 30,
        "m12c_selected_feature_count": 16,
        "m12c_selected_features": list(M12C_SELECTED_FEATURES),
        "m5_feature_space_manifest_path": "reports/m5_feature_space_manifest.json",
        "m12c_feature_manifest_path": "reports/m12c_feature_manifest.json",
    }, "feature_mapping_contract")
    _req_true(mapping_contract, "masked_competition_variables_never_mapped_to_named_external_fields", "feature_mapping_contract")
    _req_true(mapping_contract, "no_identity_inference_for_masked_metastatic_site_receptor_treatment_codes", "feature_mapping_contract")
    _req_eq(mapping_contract, "matrix_path", "reports/m17a_shared_feature_matrix.csv", "feature_mapping_contract")

    reporting = _require(config, "reporting_contract", "config")
    for flag in (
        "aggregate_only_no_patient_identifiers", "no_patient_level_external_rows_in_committed_reports",
        "raw_external_patient_level_files_never_committed", "static_inspection_only_no_code_execution_no_unpickling",
        "precise_provenance_and_hashes_recorded", "limitations_and_unresolved_gates_explicit",
    ):
        _req_true(reporting, flag, "reporting_contract")

    _req_eq(config, "expected_deliverables", list(EXPECTED_DELIVERABLES), "config")

    integ = _require(config, "integrity_requirements", "config")
    if not isinstance(integ.get("preserved_tracked_files_sha256"), dict) or len(integ["preserved_tracked_files_sha256"]) < 701:
        raise M17AConfigError("M17A protected tracked baseline incomplete")
    if not isinstance(integ.get("raw_csv_files_sha256"), dict) or len(integ["raw_csv_files_sha256"]) != 19:
        raise M17AConfigError("M17A raw CSV baseline incomplete")
    if not isinstance(integ.get("m16_2_deliverables_sha256"), dict) or len(integ["m16_2_deliverables_sha256"]) < 14:
        raise M17AConfigError("M17A M16.2 deliverables baseline incomplete")
    if not isinstance(integ.get("private_reference_artifacts_sha256"), dict) or len(integ["private_reference_artifacts_sha256"]) != 4:
        raise M17AConfigError("M17A private reference baseline incomplete")
    for key in ("m16_2_config_sha256", "m16_2_markdown_sha256", "m3_config_sha256", "k03_config_sha256", "m5_feature_space_manifest_sha256"):
        if not isinstance(integ.get(key), str) or len(integ[key]) != 64:
            raise M17AConfigError(f"M17A protected hash missing: {key}")
    _req_true(integ, "submission_csv_must_be_absent", "integrity_requirements")


def load_m17a_config(config_or_path: str | Path | Mapping[str, Any]) -> tuple[dict[str, Any], str]:
    if isinstance(config_or_path, Mapping):
        config = dict(config_or_path)
        config_sha = sha256_bytes(compact_canonical_json(config).encode("utf-8"))
    else:
        path = Path(config_or_path)
        if not path.is_file():
            raise M17AConfigError(f"M17A configuration not found: {path}")
        raw = path.read_bytes()
        config_sha = sha256_bytes(raw)
        try:
            config = json.loads(raw.decode("utf-8"))
        except json.JSONDecodeError as exc:
            raise M17AConfigError("M17A configuration is not valid JSON") from exc
    validate_m17a_config(config)
    return config, config_sha

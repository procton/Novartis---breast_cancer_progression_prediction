"""Locked configuration loading and fail-closed validation for M14A."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any, Mapping

M14A_CONFIG_SCHEMA = "m14a-external-transfer-feasibility-config-v1"
M14A_CONFIG_VERSION = "1"
M14A_MILESTONE = "M14A"
M14A_STARTING_CHECKPOINT = "9d50c54144dda27fb528782b7bc2b97dc3fcbec6"
M14A_REPORT_SCHEMA = "m14a-external-feasibility-report-v1"

ALLOWED_STOP_CONDITIONS = (
    "M14A_DIRECT_TRANSFER_FEASIBLE",
    "M14A_AUXILIARY_TRANSFER_FEASIBLE",
    "M14A_NO_COMPATIBLE_EXTERNAL_COHORT",
    "M14A_BLOCKED_BY_LICENSE_ACCESS_OR_DATA_INTEGRITY",
)
STOP_CONDITION_PRECEDENCE = (
    "M14A_BLOCKED_BY_LICENSE_ACCESS_OR_DATA_INTEGRITY",
    "M14A_DIRECT_TRANSFER_FEASIBLE",
    "M14A_AUXILIARY_TRANSFER_FEASIBLE",
    "M14A_NO_COMPATIBLE_EXTERNAL_COHORT",
)
ALLOWED_CLASSIFICATIONS = (
    "EXACT_SEMANTIC_MATCH",
    "DOCUMENTED_COARSENED_MATCH",
    "SOURCE_SPECIFIC_ONLY",
    "TEMPORALLY_INCOMPATIBLE",
    "AMBIGUOUS_SEMANTICS",
    "UNSUPPORTED",
)
ALLOWED_ENDPOINT_CATEGORIES = (
    "A_direct_landmark_survival_candidate",
    "B_auxiliary_survival_candidate",
    "C_auxiliary_representation_or_prognostic_candidate",
    "D_not_suitable",
)
EXPECTED_DELIVERABLES = (
    "configs/m14a_external_transfer_feasibility.json",
    "reports/m14a_external_dataset_registry.json",
    "reports/m14a_license_and_independence_assessment.json",
    "reports/m14a_asset_manifest.json",
    "reports/m14a_schema_compatibility.json",
    "reports/m14a_endpoint_qualification.json",
    "reports/m14a_shared_feature_matrix.csv",
    "reports/m14b_proposed_transfer_protocol.json",
    "reports/M14A_external_cohort_transfer_feasibility.md",
)

EXPECTED_REFERENCE_HASHES = {
    "m13_config_sha256": "fb65e981828d7e875e9f918e3722961a8a641d357e3cb97570822461194097d8",
    "m13_markdown_sha256": "c2d7c8cbf982f2f6ce021ea5c8c803704f87d89973dead62bedb5a4d355da028",
    "m12c_config_sha256": "81cc9e82f2facb592606adefafcca5fbb04ecff446f8e8f1fde541bc3830cb40",
    "runtime_profile_registry_sha256": "965fd02406cde48d8d0f649c25120c7fdfce83bc36e6099ca1aa2123dde9b049",
}

EXPECTED_SOURCE_FILES_DIGEST = {
    "E10": "15a0b35a8aaeb84a3d556efcf988eb1277275cea9234877c5033b89d7db579d4",
    "E11": "8b9d06925271ece22faced3d6f6f966908c8d808a2b1fb19c1658b9c27698b20",
    "E12": "7250057a1addde4f1c56bf1c0ebb3f868f26e0a076250b256e3307f27ee8c110",
}

EXPECTED_SOURCE_BASE = {
    "E10": {
        "dataset_id": "E10_PHILA_PYROTINIB_HER2_MBC",
        "doi": "10.17632/62224ppy2z.1",
        "version": 1,
        "license_name": "CC BY 4.0",
        "license": "CC BY 4.0",
        "expected_file_count": 10,
        "expected_total_bytes": 296058880,
        "reported_cohort_size": 590,
        "qualified_primary_category": "A_direct_landmark_survival_candidate",
    },
    "E11": {
        "dataset_id": "E11_TDXd_REAL_WORLD_HER2_MBC",
        "doi": "10.17632/njtcwdd5px.1",
        "version": 1,
        "license_name": "CC BY 4.0",
        "license": "CC BY 4.0",
        "expected_file_count": 1,
        "expected_total_bytes": 37156,
        "reported_cohort_size": 118,
        "qualified_primary_category": "C_auxiliary_representation_or_prognostic_candidate",
    },
    "E12": {
        "dataset_id": "E12_MARIBOR_EHR_RECURRENCE",
        "doi": "10.5281/zenodo.20392055",
        "version": 1,
        "license_name": "CC BY 4.0",
        "license": "CC BY 4.0",
        "expected_file_count": 1,
        "expected_total_bytes": 858779,
        "reported_cohort_size": 2064,
        "qualified_primary_category": "C_auxiliary_representation_or_prognostic_candidate",
    },
}


class M14AConfigError(ValueError):
    """Raised when locked M14A configuration violates its contract."""


def sha256_file(path: Path | str) -> str:
    h = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def md5_file(path: Path | str) -> str:
    h = hashlib.md5()
    with Path(path).open("rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def canonical_json(payload: Mapping[str, Any]) -> str:
    return json.dumps(payload, indent=2, sort_keys=True, allow_nan=False) + "\n"


def _require(mapping: Mapping[str, Any], key: str, where: str) -> Any:
    if key not in mapping:
        raise M14AConfigError(f"Missing {key!r} in {where}")
    return mapping[key]


def _require_true(mapping: Mapping[str, Any], key: str, where: str) -> None:
    if mapping.get(key) is not True:
        raise M14AConfigError(f"{where} flag must be true: {key}")


def _require_false(mapping: Mapping[str, Any], key: str, where: str) -> None:
    if mapping.get(key) is not False:
        raise M14AConfigError(f"{where} flag must be false: {key}")


def validate_m14a_config(config: Mapping[str, Any]) -> None:
    if not isinstance(config, Mapping):
        raise M14AConfigError("M14A config must be a JSON object")
    if config.get("schema_version") != M14A_CONFIG_SCHEMA:
        raise M14AConfigError("Invalid M14A schema_version")
    if config.get("config_version") != M14A_CONFIG_VERSION:
        raise M14AConfigError("Invalid M14A config_version")
    if config.get("milestone") != M14A_MILESTONE:
        raise M14AConfigError("Invalid M14A milestone")
    if config.get("starting_checkpoint") != M14A_STARTING_CHECKPOINT:
        raise M14AConfigError("Invalid M14A starting checkpoint")
    if not isinstance(config.get("title"), str) or not config["title"]:
        raise M14AConfigError("Missing M14A title")
    if not isinstance(config.get("objective"), str) or not config["objective"]:
        raise M14AConfigError("Missing M14A objective")

    scope = _require(config, "scope_and_constraints", "config")
    for flag in (
        "cpu_only", "no_gpu_or_cuda", "no_new_dependencies", "preserve_local_environments",
        "preserve_kaggle_native_runtime_first_policy", "no_model_training",
        "no_synthetic_campaign", "no_predictive_model_evaluation",
        "no_confirmation_partition_inference_scoring_or_selection", "no_hidden_test_access",
        "no_full_data_refit", "no_public_leaderboard_optimization",
        "no_notebook_generation_or_execution", "no_kaggle_submission",
        "no_external_upload_or_submission", "no_provider_or_organizer_contact",
        "no_public_forum_disclosure", "no_additional_agreement_acceptance",
        "no_patient_identification_or_linkage_or_reidentification",
        "no_masked_code_identity_inference",
        "no_revisit_of_previously_blocked_m12a_sources",
        "private_external_patient_files_ignored_local_only",
        "aggregate_only_committed_evidence",
        "preserve_all_historical_artifacts_configs_notebooks_raw_csvs",
    ):
        _require_true(scope, flag, "scope_and_constraints")
    if scope.get("kaggle_install_dependencies") != []:
        raise M14AConfigError("M14A Kaggle Install dependencies must remain empty")
    if scope.get("allowed_packages") != ["python_stdlib", "numpy", "pandas", "scipy", "xgboost"]:
        raise M14AConfigError("M14A allowed-package contract mismatch")

    runtime = _require(config, "runtime_policy", "config")
    for pid in ("ADR-057", "ADR-058", "ADR-060", "ADR-063"):
        if pid not in runtime.get("policy_ids", []):
            raise M14AConfigError(f"M14A runtime policy missing {pid}")
    expected_runtime = {
        "python": "3.13.18", "numpy": "2.1.3", "pandas": "2.3.3",
        "scipy": "1.16.3", "xgboost": "3.4.1",
    }
    if runtime.get("verified_native_kaggle_cpu_runtime") != expected_runtime:
        raise M14AConfigError("M14A verified native Kaggle CPU runtime mismatch")
    _require_true(runtime, "new_dependencies_prohibited", "runtime_policy")
    if not isinstance(runtime.get("forbidden_packages"), list) or not runtime["forbidden_packages"]:
        raise M14AConfigError("M14A forbidden_packages must be non-empty")
    if "pandas 2.3.3" not in str(runtime.get("sas_reader", "")):
        raise M14AConfigError("M14A SAS reader contract must record pandas native reader")
    if "zipfile" not in str(runtime.get("xlsx_reader", "")):
        raise M14AConfigError("M14A XLSX reader contract must record stdlib parser")

    resources = _require(config, "resource_policy", "config")
    _require_true(resources, "cpu_only", "resource_policy")
    _require_true(resources, "no_gpu", "resource_policy")
    if int(resources.get("feasibility_wall_budget_seconds", -1)) != 7200:
        raise M14AConfigError("M14A feasibility wall budget must be 7200 seconds")
    if int(resources.get("max_total_compute_threads", 99)) > 4 or int(resources.get("max_workers", 99)) > 1:
        raise M14AConfigError("M14A resource concurrency policy mismatch")
    if float(resources.get("process_tree_memory_target_gib", 99)) != 2.0 or float(resources.get("hard_process_tree_ceiling_gib", 99)) != 10.0:
        raise M14AConfigError("M14A memory policy mismatch")
    if resources.get("external_raw_data_private_root") != "experiments/local/m14a":
        raise M14AConfigError("M14A private external-data root mismatch")
    _require_true(resources, "external_raw_data_gitignored", "resource_policy")
    _require_true(resources, "early_termination_allowed_if_assets_unavailable_or_unsuitable", "resource_policy")

    governance = _require(config, "competition_and_governance", "config")
    if "docs/COMPETITION.md" not in governance.get("governing_documents", []):
        raise M14AConfigError("M14A governing documents must include docs/COMPETITION.md")
    if "docs/SECURITY.md" not in governance.get("governing_documents", []):
        raise M14AConfigError("M14A governing documents must include docs/SECURITY.md")
    if "ADR-060" not in governance.get("policy_ids", []):
        raise M14AConfigError("M14A governance must include ADR-060")
    if not isinstance(governance.get("license_gate_requirements"), list) or len(governance["license_gate_requirements"]) < 7:
        raise M14AConfigError("M14A license gate requirements incomplete")

    license_policy = _require(config, "license_policy", "config")
    if license_policy.get("required_open_license") != "CC BY 4.0 (or equivalent clearly permissive license permitting commercial/adaptive use with attribution)":
        raise M14AConfigError("M14A required open license mismatch")
    if license_policy.get("accepted_source_licenses") != {"E10": "CC BY 4.0", "E11": "CC BY 4.0", "E12": "CC BY 4.0"}:
        raise M14AConfigError("M14A accepted source licenses mismatch")
    _require_true(license_policy, "no_additional_restrictions_imposed_by_license", "license_policy")
    if not isinstance(license_policy.get("attribution_obligations"), list) or len(license_policy["attribution_obligations"]) < 5:
        raise M14AConfigError("M14A attribution obligations incomplete")

    gates = _require(config, "source_qualification_gates", "config")
    for flag in (
        "require_authoritative_metadata_snapshot", "require_exact_license_match",
        "require_public_open_confidential_false", "require_no_account_or_agreement_for_download",
        "require_publisher_checksum_or_md5_verification", "require_local_sha256_verification",
        "require_source_independence_assessment",
        "require_no_known_or_reasonably_suspected_hidden_cohort_overlap",
        "require_no_provider_or_organizer_contact", "require_no_public_disclosure",
        "require_private_ignored_storage",
        "reject_ambiguous_restricted_embargoed_insufficiently_documented",
    ):
        _require_true(gates, flag, "source_qualification_gates")

    sources = _require(config, "sources", "config")
    if not isinstance(sources, list) or len(sources) != 3:
        raise M14AConfigError("M14A must define exactly three authorized sources E10-E12")
    seen_ids = set()
    for src in sources:
        if not isinstance(src, Mapping):
            raise M14AConfigError("M14A source entry must be an object")
        sid = src.get("short_id")
        if sid not in EXPECTED_SOURCE_BASE:
            raise M14AConfigError(f"Unexpected M14A source short_id: {sid}")
        if sid in seen_ids:
            raise M14AConfigError(f"Duplicate M14A source: {sid}")
        seen_ids.add(sid)
        exp = EXPECTED_SOURCE_BASE[sid]
        if src.get("dataset_id") != exp["dataset_id"]:
            raise M14AConfigError(f"Source dataset_id mismatch: {sid}")
        if src.get("doi") != exp["doi"] or int(src.get("version", -1)) != exp["version"]:
            raise M14AConfigError(f"Source DOI/version mismatch: {sid}")
        if src.get("license_name") != exp["license_name"]:
            raise M14AConfigError(f"Source license mismatch: {sid}")
        if src.get("license_url") not in {"http://creativecommons.org/licenses/by/4.0", "https://creativecommons.org/licenses/by/4.0/", "https://creativecommons.org/licenses/by/4.0"}:
            raise M14AConfigError(f"Source license URL mismatch: {sid}")
        if src.get("access_status") != "open" or src.get("is_confidential") is not False:
            raise M14AConfigError(f"Source must be verified open/non-confidential: {sid}")
        _require_false(src, "agreement_required", "source")
        _require_false(src, "account_required", "source")
        if int(src.get("expected_file_count", -1)) != exp["expected_file_count"] or int(src.get("expected_total_bytes", -1)) != exp["expected_total_bytes"]:
            raise M14AConfigError(f"Source file count/size mismatch: {sid}")
        if int(src.get("reported_cohort_size", -1)) != exp["reported_cohort_size"]:
            raise M14AConfigError(f"Source reported cohort size mismatch: {sid}")
        if src.get("qualified_primary_category") != exp["qualified_primary_category"] or src["qualified_primary_category"] not in ALLOWED_ENDPOINT_CATEGORIES:
            raise M14AConfigError(f"Source qualified category mismatch: {sid}")
        for field in ("title", "source_url", "api_snapshot_url", "publication_url", "population", "treatment", "source_independence", "intended_use", "format"):
            if not src.get(field):
                raise M14AConfigError(f"Source {sid} missing {field}")
        if not str(src.get("source_independence", "")).lower().startswith("independent"):
            raise M14AConfigError(f"Source independence assessment must begin with independent: {sid}")
        files = src.get("expected_files")
        if not isinstance(files, list) or len(files) != exp["expected_file_count"]:
            raise M14AConfigError(f"Source expected_files count mismatch: {sid}")
        if int(sum(int(f.get("size_bytes", -1)) for f in files)) != exp["expected_total_bytes"]:
            raise M14AConfigError(f"Source expected file bytes mismatch: {sid}")
        for f in files:
            if not isinstance(f, Mapping):
                raise M14AConfigError(f"Invalid expected file entry: {sid}")
            for key in ("file_id", "filename", "size_bytes", "download_url"):
                if not f.get(key):
                    raise M14AConfigError(f"Source file missing {key}: {sid}")
            if not str(f.get("filename")).endswith((".sas7bdat", ".xlsx", ".zip")):
                raise M14AConfigError(f"Unexpected external file format: {sid}")
            if not any(k in f for k in ("publisher_sha256", "publisher_md5", "local_sha256", "sha256", "md5")):
                raise M14AConfigError(f"Source file missing publisher checksum: {sid}")
            if "publisher_sha256" in f and len(str(f["publisher_sha256"])) != 64:
                raise M14AConfigError(f"Invalid publisher sha256: {sid}")
            if "publisher_md5" in f and len(str(f["publisher_md5"])) != 32:
                raise M14AConfigError(f"Invalid publisher md5: {sid}")
            if "local_sha256" in f and len(str(f["local_sha256"])) != 64:
                raise M14AConfigError(f"Invalid local sha256 pin: {sid}")
        files_digest = hashlib.sha256(
            json.dumps(files, sort_keys=True, separators=(",", ":"), allow_nan=False).encode("utf-8")
        ).hexdigest()
        if files_digest != EXPECTED_SOURCE_FILES_DIGEST[sid]:
            raise M14AConfigError(f"Source expected-files pins mismatch: {sid}")
    if seen_ids != set(EXPECTED_SOURCE_BASE):
        raise M14AConfigError("M14A sources must exactly cover E10, E11, E12")

    endpoint = _require(config, "endpoint_qualification_contract", "config")
    if endpoint.get("allowed_categories") != list(ALLOWED_ENDPOINT_CATEGORIES):
        raise M14AConfigError("M14A endpoint categories mismatch")
    if int(endpoint.get("day99_landmark_day", -1)) != 99:
        raise M14AConfigError("M14A Day-99 landmark day mismatch")
    if endpoint.get("primary_cutoff_predeclaration") != {"E10": "20250530", "E11": "v1_single_release", "E12": "v1_single_release"}:
        raise M14AConfigError("M14A primary cutoff predeclaration mismatch")
    if endpoint.get("e10_secondary_sensitivity_cutoff") != "20240330":
        raise M14AConfigError("M14A E10 sensitivity cutoff mismatch")
    _require_true(endpoint, "endpoint_semantics_never_relabeled", "endpoint_qualification_contract")
    _require_true(endpoint, "do_not_pool_different_subtypes_therapies_endpoints_or_censoring", "endpoint_qualification_contract")
    if "never recoded" not in str(endpoint.get("death_policy", "")).lower() and "never recode" not in str(endpoint.get("death_policy", "")).lower():
        raise M14AConfigError("M14A death policy must prohibit recoding death as progression")

    fm = _require(config, "feature_mapping_contract", "config")
    manifests = _require(fm, "accepted_manifests", "feature_mapping_contract")
    if manifests.get("base_feature_space") != "F_SHARED_TRANSFER_V2" or int(manifests.get("base_feature_count", -1)) != 146:
        raise M14AConfigError("M14A base feature-space contract mismatch")
    if int(manifests.get("compact_raw_feature_count", -1)) != 30:
        raise M14AConfigError("M14A compact feature count mismatch")
    if tuple(fm.get("allowed_classifications", [])) != ALLOWED_CLASSIFICATIONS:
        raise M14AConfigError("M14A classification vocabulary mismatch")
    if tuple(fm.get("classification_order", [])) != ALLOWED_CLASSIFICATIONS:
        raise M14AConfigError("M14A classification order mismatch")
    if fm.get("source_specific_mapping_matrix_csv") != "reports/m14a_shared_feature_matrix.csv":
        raise M14AConfigError("M14A mapping matrix path mismatch")
    for flag in ("masked_code_policy", "temporal_policy", "outcome_leakage_policy"):
        if not fm.get(flag):
            raise M14AConfigError(f"M14A feature mapping policy missing: {flag}")
    if "Never map named external metastatic sites" not in str(fm.get("masked_code_policy")):
        raise M14AConfigError("M14A masked-code policy wording mismatch")
    if len(manifests.get("m12c_selected_features", [])) < 10:
        raise M14AConfigError("M14A M12C selected feature list incomplete")

    m14b = _require(config, "m14b_protocol_contract", "config")
    _require_true(m14b, "prepare_only_not_execute", "m14b_protocol_contract")
    if m14b.get("proposal_status") != "PROPOSED_NOT_AUTHORIZED_NOT_EXECUTED":
        raise M14AConfigError("M14B proposal status mismatch")
    elements = m14b.get("required_protocol_elements", [])
    for required in (
        "external-source-only prognostic model using documented shared clinical features",
        "transfer of source-trained prognostic score as auxiliary feature in registry-trained survival model",
        "prior-centered regularization learned from independent external source data with registry adaptation",
        "source-specific survival models with shared representation and separate outcome heads",
        "external auxiliary-task pretraining followed by registry-only survival adaptation",
        "matched registry-only controls on identical reduced shared representation",
        "source-specific treatment and outcome semantics separated",
        "registry evaluation only on frozen 974-patient M3 development partition and 15 frozen folds",
        "historical confirmation partition 172 not reopened",
        "no external performance result represented as competition trial performance",
    ):
        if required not in elements:
            raise M14AConfigError(f"M14B protocol element missing: {required}")
    if int(m14b.get("registry_development_partition_size", -1)) != 974 or int(m14b.get("registry_confirmation_partition_size", -1)) != 172:
        raise M14AConfigError("M14B registry partition size mismatch")
    if m14b.get("registry_folds") != 15 or m14b.get("repeat_seeds") != [2027, 2028, 2029]:
        raise M14AConfigError("M14B registry fold contract mismatch")
    _require_true(m14b, "registry_confirmation_partition_consumed", "m14b_protocol_contract")
    _require_false(m14b, "registry_reopen_or_rescore_confirmation_allowed", "m14b_protocol_contract")
    _require_true(m14b, "accumulated_prior_exploration_limitation", "m14b_protocol_contract")
    _require_true(m14b, "no_automatic_promotion_or_deployment", "m14b_protocol_contract")

    rep = _require(config, "reporting_contract", "config")
    for flag in ("aggregate_only", "no_patient_identifiers", "no_patient_level_rows_committed", "no_external_raw_files_committed", "canonical_json_required", "source_attribution_required"):
        _require_true(rep, flag, "reporting_contract")
    _require_false(rep, "daily_notebooks_or_submissions", "reporting_contract")
    if rep.get("private_external_storage") != "experiments/local/m14a":
        raise M14AConfigError("M14A reporting private path mismatch")

    decision = _require(config, "decision_contract", "config")
    if decision.get("allowed_stop_conditions") != list(ALLOWED_STOP_CONDITIONS):
        raise M14AConfigError("M14A allowed stop conditions mismatch")
    if tuple(decision.get("precedence", [])) != STOP_CONDITION_PRECEDENCE:
        raise M14AConfigError("M14A stop-condition precedence mismatch")
    _require_true(decision, "no_automatic_promotion_training_notebook_submission_confirmation_refit_or_next_milestone", "decision_contract")

    integrity = _require(config, "integrity_requirements", "config")
    tracked = _require(integrity, "preserved_tracked_files_sha256", "integrity")
    raw = _require(integrity, "raw_csv_files_sha256", "integrity")
    if len(tracked) != 562 or len(raw) != 19:
        raise M14AConfigError("M14A protected historical file/raw CSV hash lists incomplete")
    for path, digest in raw.items():
        if tracked.get(path) != digest:
            raise M14AConfigError(f"Raw CSV hash missing or inconsistent in tracked map: {path}")
    for path, digest in tracked.items():
        if not isinstance(digest, str) or len(digest) != 64:
            raise M14AConfigError(f"Invalid protected file SHA-256: {path}")
    for key, expected in EXPECTED_REFERENCE_HASHES.items():
        if integrity.get(key) != expected:
            raise M14AConfigError(f"Invalid reference hash: {key}")
    _require_true(integrity, "submission_csv_must_be_absent", "integrity_requirements")

    if tuple(config.get("expected_deliverables", [])) != EXPECTED_DELIVERABLES:
        raise M14AConfigError("M14A expected deliverables mismatch")


def load_m14a_config(path: Path | str) -> tuple[dict[str, Any], str]:
    p = Path(path)
    raw_text = p.read_text(encoding="utf-8")
    data = json.loads(raw_text)
    if raw_text != canonical_json(data):
        raise M14AConfigError("M14A config is not canonically serialized")
    validate_m14a_config(data)
    return data, sha256_file(p)

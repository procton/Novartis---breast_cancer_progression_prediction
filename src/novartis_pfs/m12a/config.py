"""Configuration loading and fail-closed validation for M12A audit."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any, Mapping

M12A_CONFIG_SCHEMA = "m12a-data-centric-research-config-v1"
M12A_CONFIG_VERSION = "1"
M12A_REPORT_SCHEMA = "m12a-audit-v1"
M12A_MILESTONE = "M12A"
M12A_STARTING_CHECKPOINT = "3d6942743ef1307c76d3bbe40fc4460e42c27878"

M12A_ALLOWED_CLASSIFICATIONS = (
    "ELIGIBLE_PENDING_ARCHITECT_APPROVAL",
    "REQUIRES_LICENSE_CLARIFICATION",
    "RESTRICTED_ACCESS",
    "INSUFFICIENT_INDEPENDENCE",
    "CLINICALLY_INCOMPATIBLE",
    "REJECTED",
)

M12A_ALLOWED_STOP_CONDITIONS = (
    "READY_FOR_M12B_M12C_ARCHITECT_REVIEW",
    "PARTIAL_EXTERNAL_DATA_ELIGIBILITY_UNRESOLVED",
    "NO_ELIGIBLE_EXTERNAL_COHORT_IDENTIFIED",
)

M12A_EXPECTED_DELIVERABLES = (
    "configs/m12a_data_centric_research.json",
    "reports/m12a_existing_data_opportunity_audit.json",
    "reports/m12a_external_dataset_registry.json",
    "reports/m12a_external_data_eligibility.csv",
    "reports/m12a_clinical_harmonization_matrix.csv",
    "reports/m12a_augmentation_feasibility.json",
    "reports/m12a_validation_protocol.json",
    "reports/M12A_data_centric_research_audit.md",
)

_REQUIRED_SCOPE_FLAGS = (
    "cpu_only",
    "no_cuda_or_gpu",
    "no_kaggle_gpu_sessions",
    "no_gpu_dependent_models",
    "no_external_patient_data_download",
    "no_external_data_acquisition",
    "no_synthetic_data_campaign",
    "no_model_training",
    "no_confirmation_outcome_access_or_rescoring",
    "no_test_access",
    "no_notebook_generation_or_execution",
    "no_kaggle_submission",
    "no_automatic_milestone_advancement",
    "no_patient_identification_or_linkage",
    "no_masked_code_identity_inference",
    "preserve_all_accepted_evidence_and_raw_data",
)

_REQUIRED_PROHIBITED_ACTIONS = (
    "external_patient_level_download",
    "external_kaggle_dataset_creation",
    "redistribution_of_external_source_material",
    "accept_external_license_or_data_use_agreement_on_owner_behalf",
    "synthetic_or_model_training_in_m12a",
    "confirmation_or_hidden_test_access",
    "leaderboard_probing_or_tuning",
)


class M12AConfigError(ValueError):
    """Raised when the M12A configuration contract is violated."""


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def canonical_json(payload: Mapping[str, Any]) -> str:
    return json.dumps(payload, indent=2, sort_keys=True, allow_nan=False) + "\n"


def _require(mapping: Mapping[str, Any], key: str, where: str) -> Any:
    if key not in mapping:
        raise M12AConfigError(f"Missing required key {key!r} in {where}")
    return mapping[key]


def validate_m12a_config(config: Mapping[str, Any]) -> None:
    if not isinstance(config, Mapping):
        raise M12AConfigError("M12A config must be a JSON object")
    if config.get("schema_version") != M12A_CONFIG_SCHEMA:
        raise M12AConfigError("Invalid M12A config schema_version")
    if config.get("milestone") != M12A_MILESTONE:
        raise M12AConfigError("Invalid M12A milestone")
    if config.get("starting_checkpoint") != M12A_STARTING_CHECKPOINT:
        raise M12AConfigError("Invalid M12A starting checkpoints")
    if config.get("config_version") != M12A_CONFIG_VERSION:
        raise M12AConfigError("Invalid M12A config_version")

    scope = _require(config, "scope_and_constraints", "config")
    for flag in _REQUIRED_SCOPE_FLAGS:
        if scope.get(flag) is not True:
            raise M12AConfigError(f"M12A scope constraint must be true: {flag}")
    if scope.get("kaggle_install_dependencies") != []:
        raise M12AConfigError("M12A Kaggle Install dependencies must remain empty")

    runtime = _require(config, "runtime_policy", "config")
    if runtime.get("policy_ids") != ["ADR-057", "ADR-058"]:
        raise M12AConfigError("M12A runtime policy must reference ADR-057/ADR-058")
    verified = runtime.get("verified_native_kaggle_cpu_runtime")
    if not isinstance(verified, Mapping):
        raise M12AConfigError("Missing verified native Kaggle CPU runtime block")
    expected = {
        "python": "3.13.18",
        "numpy": "2.1.3",
        "pandas": "2.3.3",
        "scipy": "1.16.3",
        "xgboost": "3.4.1",
    }
    for key, value in expected.items():
        if verified.get(key) != value:
            raise M12AConfigError(f"Unexpected verified runtime {key}: {verified.get(key)!r}")
    if runtime.get("additional_runtime_dependencies_allowed_without_architect_approval") is not False:
        raise M12AConfigError("Additional dependencies must require Architect approval")

    integrity = _require(config, "integrity_requirements", "config")
    tracked = _require(integrity, "preserved_tracked_files_sha256", "integrity")
    raw = _require(integrity, "raw_csv_files_sha256", "integrity")
    if not isinstance(tracked, dict) or len(tracked) < 400:
        raise M12AConfigError("M12A must preserve the accepted repository evidence chain")
    if not isinstance(raw, dict) or len(raw) != 19:
        raise M12AConfigError("M12A must preserve exactly 19 raw competition CSVs")
    if not all(v == "1" * 64 or (isinstance(v, str) and len(v) == 64) for v in tracked.values()):
        raise M12AConfigError("Invalid preserved-file hash list")
    if not all(isinstance(v, str) and len(v) == 64 for v in raw.values()):
        raise M12AConfigError("Invalid raw-file hash list")
    for path, digest in raw.items():
        if tracked.get(path) != digest:
            raise M12AConfigError(f"Raw CSV hash missing or inconsistent in tracked map: {path}")

    prohibited = _require(config, "prohibited_actions", "config")
    for action in _REQUIRED_PROHIBITED_ACTIONS:
        if prohibited.get(action) is not True:
            raise M12AConfigError(f"Prohibited action must be true: {action}")

    frozen = _require(config, "frozen_partition_contract", "config")
    if frozen.get("development_patients") != 974 or frozen.get("confirmation_patients") != 172:
        raise M12AConfigError("Invalid frozen partition counts")
    if frozen.get("confirmation_partition_consumed") is not True:
        raise M12AConfigError("Confirmation partition must be recorded as consumed")
    if frozen.get("reopen_or_rescore_confirmation_allowed") is not False:
        raise M12AConfigError("Reopening/rescoring confirmation must be prohibited")
    if frozen.get("development_folds") != 15 or frozen.get("repeat_seeds") != [2027, 2028, 2029]:
        raise M12AConfigError("Invalid frozen development fold framework")

    external = _require(config, "external_discovery", "config")
    sources = _require(external, "sources", "external_discovery")
    if not isinstance(sources, list) or len(sources) < 4:
        raise M12AConfigError("External discovery must record candidate sources")
    ids: list[str] = []
    for src in sources:
        if not isinstance(src, Mapping):
            raise M12AConfigError("External source row must be an object")
        sid = src.get("dataset_id")
        if not isinstance(sid, str) or not sid:
            raise M12AConfigError("External source missing dataset_id")
        if sid in ids:
            raise M12AConfigError(f"Duplicate external dataset_id: {sid}")
        ids.append(sid)
        if src.get("classification") not in M12A_ALLOWED_CLASSIFICATIONS:
            raise M12AConfigError(f"Invalid classification for {sid}: {src.get('classification')!r}")
        for field in (
            "name",
            "source_links",
            "license_name",
            "license_evidence",
            "independence_assessment",
            "endpoint_definition",
            "recommended_use",
        ):
            val = src.get(field)
            if not val:
                raise M12AConfigError(f"External source {sid} missing {field}")
        if not isinstance(src.get("source_links"), list) or not all(
            isinstance(u, str) and u.startswith("http") for u in src["source_links"]
        ):
            raise M12AConfigError(f"External source {sid} has invalid source_links")
        if not isinstance(src.get("recommended_use"), list) or not src["recommended_use"]:
            raise M12AConfigError(f"External source {sid} must have a non-empty recommended_use list")
        if "verification_status" not in src:
            raise M12AConfigError(f"External source {sid} missing verification_status")

    queries = external.get("search_queries_log")
    if not isinstance(queries, list) or len(queries) < 4:
        raise M12AConfigError("M12A must record search queries and outcomes")
    for q in queries:
        if not isinstance(q, Mapping) or not q.get("query") or not q.get("outcome"):
            raise M12AConfigError("Invalid search query log entry")
    if external.get("search_date") != config.get("date"):
        raise M12AConfigError("External search_date must equal audit date")

    harmonization = _require(config, "harmonization_matrix", "config")
    if not isinstance(harmonization, list) or len(harmonization) < 4:
        raise M12AConfigError("Harmonization matrix must cover candidate sources")
    h_ids = {row.get("dataset_id") for row in harmonization if isinstance(row, Mapping)}
    for required_id in ("E01_MSK_CHORD_2024", "E02_GENIE_BPC_BRCA_V1", "E03_FIGSHARE_CDK46_CTDNA", "E04_PROJECT_DATA_SPHERE"):
        if required_id not in h_ids:
            raise M12AConfigError(f"Harmonization matrix missing {required_id}")

    aug = _require(config, "augmentation_feasibility", "config")
    methods = _require(aug, "methods", "augmentation_feasibility")
    if not isinstance(methods, list) or len(methods) < 5:
        raise M12AConfigError("Augmentation panel must assess methods A-E")
    if [m.get("method_id") for m in methods] != ["A", "B", "C", "D", "E"]:
        raise M12AConfigError("Augmentation methods must be ordered A-E")
    ratios = aug.get("bounded_ratio_panel")
    if ratios != [0, 1, 3]:
        raise M12AConfigError("Bounded augmentation ratio panel must be [0, 1, 3]")
    panel = aug.get("bounded_m12b_candidate_panel")
    if not isinstance(panel, list) or not (4 <= len(panel) <= 10):
        raise M12AConfigError("M12B bounded candidate panel must contain 4-10 candidates")
    if aug.get("experiments_executed_in_m12a") is not False:
        raise M12AConfigError("M12A must not execute augmentation experiments")

    validation = _require(config, "validation_protocol", "config")
    if validation.get("executed_in_m12a") is not False:
        raise M12AConfigError("M12A must not execute predictive validation")
    if validation.get("confirmation_outcomes_reopened") is not False:
        raise M12AConfigError("Confirmation outcomes must not be reopened")
    if validation.get("exploratory_status") is not True:
        raise M12AConfigError("New development results must be classified exploratory")
    if validation.get("candidate_panel_predeclared_before_execution") is not True:
        raise M12AConfigError("M12B/M12C candidate panels must be predeclared")

    decision = _require(config, "decision", "config")
    if decision.get("stop_condition") not in M12A_ALLOWED_STOP_CONDITIONS:
        raise M12AConfigError("Invalid stop condition")
    shortlist = decision.get("ranked_external_dataset_shortlist")
    if not isinstance(shortlist, list) or not shortlist:
        raise M12AConfigError("Decision requires ranked external dataset shortlist")
    for sid in shortlist:
        if sid not in ids:
            raise M12AConfigError(f"Shortlist references unknown dataset_id: {sid}")
    if decision.get("external_acquisition_authorized_in_m12a") is not False:
        raise M12AConfigError("No external acquisition is authorized in M12A")

    if tuple(config.get("expected_deliverables", ())) != M12A_EXPECTED_DELIVERABLES:
        raise M12AConfigError("M12A expected deliverables mismatch")


def load_m12a_config(path: Path | str) -> tuple[dict[str, Any], str]:
    config_path = Path(path)
    data = json.loads(config_path.read_text(encoding="utf-8"))
    validate_m12a_config(data)
    canonical = json.dumps(data, indent=2, sort_keys=True, allow_nan=False) + "\n"
    if config_path.read_text(encoding="utf-8") != canonical:
        raise M12AConfigError("M12A config is not canonically serialized")
    return dict(data), sha256_file(config_path)

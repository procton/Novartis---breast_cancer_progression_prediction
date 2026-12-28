"""M23.1 locked audit configuration contract and shared helpers."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any, Mapping

M23_1_CONFIG_PATH = "configs/m23_1_integrity_domain_audit.json"
M23_1_CONFIG_SCHEMA = "m23-1-integrity-domain-audit-config-v1"
M23_1_CONFIG_VERSION = "1"
M23_1_MILESTONE = "M23.1"
M23_1_STARTING_CHECKPOINT = "7b0ae82c69712d1b7cfcd008cb157b996186e8df"
M23_1_IMPLEMENTATION_VERSION = "m23-1-integrity-domain-audit-v1"
M23_1_IMPLEMENTATION_ROOT = "src/novartis_pfs/m23_1"
M23_1_SCRIPT_PATH = "scripts/run_m23_1_audit.py"
M23_1_PRIVATE_ARTIFACTS_ROOT = "artifacts/m23_1"
REPORT_DATE = "2026-12-28"

EXPECTED_M23_CONFIG_SHA = "8e22ad3c095460a2df9a7bfcb311987ddbe81a38aa1d828b939802cde6a8f0eb"
EXPECTED_M23_FINGERPRINT = "bd93c7ed3d7d9e3b21be35b6c14247ac2207a546d04f3e41435d797516d97a16"

PRINCIPAL_STATUSES = (
    "M23_1_DISTINCT_TRANSFER_HYPOTHESIS_IDENTIFIED",
    "M23_1_TEMPORAL_CORRECTION_REQUIRED",
    "M23_1_AUDIT_COMPLETE_NO_DISTINCT_HYPOTHESIS",
    "M23_1_BLOCKED",
)

TEMPORAL_CLASSES = (
    "TEMPORALLY_VERIFIED",
    "DOCUMENTED_OBSERVATION_WINDOW",
    "TEMPORALLY_AMBIGUOUS",
    "DOCUMENTATION_PROCESS_DEPENDENT",
    "REQUIRES_DEFENSIVE_VALIDATION",
    "PROHIBITED_FUTURE_INFORMATION",
    "NOT_APPLICABLE",
)

TRANSFER_CLASSES = (
    "SHARED_CLINICAL_CORE",
    "SHARED_BUT_DISTRIBUTION_SHIFTED",
    "PROTOCOL_DEPENDENT_CLINICAL_INFORMATION",
    "REGISTRY_DOCUMENTATION_DEPENDENT",
    "TRIAL_SPECIFIC_HYPOTHESIS_UNVERIFIED",
    "TEMPORALLY_UNCERTAIN",
    "PROHIBITED_TECHNICAL_ARTIFACT",
)

REASSESSMENT_CLASSES = (
    "REJECTED_FOR_REGISTRY_AND_TRANSFER_EVIDENCE",
    "REJECTED_FOR_REGISTRY_ONLY",
    "TRANSFER_HYPOTHESIS_UNRESOLVED",
    "TECHNICALLY_OR_SCIENTIFICALLY_INVALID",
    "REDUNDANT_WITH_ACCEPTED_RESEARCH",
    "POTENTIALLY_DISTINCT_FUTURE_HYPOTHESIS",
)

STAGE_F_CONFIGS = ("V0_N00", "V0_N08", "V1_N08", "V4_N07", "V4_N08", "V5_N08")


class M23_1ConfigError(ValueError):
    """Invalid locked M23.1 configuration."""


def sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def sha256_text(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def sha256_file(path: str | Path) -> str:
    h = hashlib.sha256()
    with Path(path).open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def canonical_json(payload: Any) -> str:
    return json.dumps(payload, indent=2, sort_keys=True, allow_nan=False) + "\n"


def compact_canonical_json(payload: Any) -> str:
    return json.dumps(payload, sort_keys=True, separators=(",", ":"), allow_nan=False)


def config_fingerprint(config_sha: str, starting_checkpoint: str = M23_1_STARTING_CHECKPOINT) -> str:
    return sha256_text(f"{config_sha}|{starting_checkpoint}")


def load_m23_1_config(path: str | Path = M23_1_CONFIG_PATH) -> tuple[dict[str, Any], str]:
    p = Path(path)
    if not p.is_file():
        raise M23_1ConfigError(f"M23.1 config missing: {p}")
    raw = p.read_bytes()
    try:
        config = json.loads(raw.decode("utf-8"))
    except Exception as exc:
        raise M23_1ConfigError(f"Invalid M23.1 config JSON: {exc}") from exc
    if config.get("schema_version") != M23_1_CONFIG_SCHEMA:
        raise M23_1ConfigError("M23.1 config schema mismatch")
    if config.get("config_version") != M23_1_CONFIG_VERSION:
        raise M23_1ConfigError("M23.1 config version mismatch")
    if config.get("starting_checkpoint") != M23_1_STARTING_CHECKPOINT:
        raise M23_1ConfigError("M23.1 starting checkpoint mismatch")
    if config.get("reference_contract", {}).get("m23_config_sha256") != EXPECTED_M23_CONFIG_SHA:
        raise M23_1ConfigError("M23.1 reference contract M23 config SHA mismatch")
    if tuple(config.get("decision_status_vocabulary", {}).get("principal", ())) != PRINCIPAL_STATUSES:
        raise M23_1ConfigError("M23.1 principal status list mismatch")
    if tuple(config.get("stage_c_temporal", {}).get("classifications", ())) != TEMPORAL_CLASSES:
        raise M23_1ConfigError("M23.1 temporal classifications mismatch")
    if tuple(config.get("stage_d_domain", {}).get("transfer_classes", ())) != TRANSFER_CLASSES:
        raise M23_1ConfigError("M23.1 transfer classifications mismatch")
    if tuple(config.get("stage_e_historical", {}).get("reassessment_classes", ())) != REASSESSMENT_CLASSES:
        raise M23_1ConfigError("M23.1 reassessment classifications mismatch")
    for rel in config.get("expected_deliverables", ()):
        if not isinstance(rel, str) or not rel:
            raise M23_1ConfigError("Invalid expected deliverable path")
    return config, sha256_bytes(raw)


def audit_identity(config: Mapping[str, Any], config_sha: str, fingerprint: str) -> dict[str, Any]:
    return {
        "date": config.get("date", REPORT_DATE),
        "milestone": "M23.1",
        "config_sha256": config_sha,
        "experiment_fingerprint": fingerprint,
        "aggregate_only_no_patient_identifiers": True,
    }

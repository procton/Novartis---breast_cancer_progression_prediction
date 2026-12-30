"""Locked M32A configuration, constants and shared utilities."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any, Mapping

M32A_MILESTONE = "M32A"
M32A_DATE = "2026-12-30"
M32A_STARTING_CHECKPOINT = "13ef8ab7f1bba74ba7506fb553766807b87f647d"
M32A_CONFIG_PATH = "configs/m32a_foundation_dependency_reassessment.json"
M32A_CONFIG_SCHEMA = "m32a-foundation-dependency-reassessment-config-v1"
M32A_CONFIG_FILE_SHA256 = "3165de2f1e4a5a33f3485dcb69b5f81506239228d75d0292f93e89cd9da92d8a"
M32A_IMPLEMENTATION_VERSION = "m32a-foundation-dependency-reassessment-v1"
M32A_STATUS = "M32A_OWNER_RUNTIME_DIAGNOSTICS_REQUIRED"
M32A_FINAL_STATUS = M32A_STATUS

ALLOWED_STATUSES = (
    "M32A_IMMEDIATELY_EXECUTABLE_OPPORTUNITY_IDENTIFIED",
    "M32A_CONDITIONAL_DEPENDENCY_OPPORTUNITY",
    "M32A_CONDITIONAL_GPU_OPPORTUNITY",
    "M32A_LICENSE_OR_ASSET_CLEARANCE_REQUIRED",
    "M32A_OWNER_RUNTIME_DIAGNOSTICS_REQUIRED",
    "M32A_NO_MATERIAL_NEW_OPPORTUNITY",
    "M32A_PARTIAL_EXTERNAL_VERIFICATION",
    "M32A_BLOCKED",
)
STATUS_PRECEDENCE = tuple(ALLOWED_STATUSES[i] for i in (7, 0, 2, 4, 1, 3, 6, 5))

REPORT_PATHS = (
    "reports/M32A_foundation_dependency_reassessment.md",
    "reports/m32a_public_component_inventory.json",
    "reports/m32a_tabpfn_assessment.md",
    "reports/m32a_survivalpfn_assessment.md",
    "reports/m32a_tabicl_mitra_reassessment.md",
    "reports/m32a_catboost_assessment.md",
    "reports/m32a_kernel_methodology_comparison.json",
    "reports/m32a_additional_model_shortlist.csv",
    "reports/m32a_survival_target_matrix.csv",
    "reports/m32a_dependency_compatibility_matrix.csv",
    "reports/m32a_dependency_graph.json",
    "reports/m32a_license_and_eligibility_matrix.csv",
    "reports/m32a_cpu_gpu_feasibility.json",
    "reports/m32a_ranked_opportunities.json",
    "reports/m32a_governance_policy_reassessment.md",
    "reports/m32a_kaggle_native_runtime_diagnostic.py",
    "reports/m32b_proposed_protocol.json",
    "reports/m32a_primary_sources.json",
    "reports/m32a_audit_coverage.json",
    "reports/m32a_runtime_resources.json",
    "reports/m32a_protected_evidence.json",
)
REPORT_PATH_SET = frozenset(REPORT_PATHS)
CSV_REPORT_PATHS = frozenset({
    "reports/m32a_additional_model_shortlist.csv",
    "reports/m32a_survival_target_matrix.csv",
    "reports/m32a_dependency_compatibility_matrix.csv",
    "reports/m32a_license_and_eligibility_matrix.csv",
})
DELIVERABLE_PATHS = (
    "configs/m32a_foundation_dependency_reassessment.json",
    "scripts/run_m32a_audit.py",
) + REPORT_PATHS

EXPECTED_PUBLIC_NOTEBOOKS = {
    "other/23-recipe73.ipynb": "8ad92624b656612ee9a30e3cc780b3b11b675e0e047d9f2f00491fcda41b1bda",
    "other/day-99-a-second-opinion-beyond-0-73.ipynb": "6c4853ff2fc67a0dcab6cc63366caf7c18c8ae9fc8f1029c7b06d02c4a2ec076",
    "other/novartis-bc-day-99-no-test-row-fits-lb-0-74.ipynb": "930bd134cbded6b6e46cd2e39b891435456f1fe4d89cac853a63d7f7378e563c",
}

PROTECTED_M9_4B_HASHES = {
    "artifacts/m9_4/confirmation_execution/confirmation_access_marker.json": "27c31c785ffbc4928997690a3df1186871c01c4fe5cd86de9da60443735b2f04",
    "artifacts/m9_4/confirmation_execution/evaluation_receipt.json": "05c7f0688fb7578269df9a69a511192b0d39d270d5768b6891bb3b26594d15e7",
    "artifacts/m9_4/confirmation_execution/predictions/confirmation_predictions_manifest.json": "cd06a191a7ef0ecc62674f1007453c469c46ad50291b3af879c6a1b935b9bcdf",
    "artifacts/m9_4/confirmation_execution/predictions/confirmation_predictions.npz": "d492752164c82f5aa6188912ebb81d5090b4032cdca58cc86c37944a2d3f7f93",
}
LOCAL_ASSET_FINGERPRINTS = {
    "experiments/local/m8a/checkpoints/survivalpfn_v0.1.pt": {
        "size_bytes": 75435990,
        "sha256": "a7b844809ad2dc5a675384704f7b6d85dfb88e96b82031c4542ce90a4fd439bb",
    },
    "experiments/local/m8a/checkpoints/tabicl-regressor-v2-20260212.ckpt": {
        "size_bytes": 114324594,
        "sha256": "0db9cb538f114e79026bf08f45f41ad8dd7ad2de2aaca9a5ca8cd3bd9748ae7a",
    },
}
M31B_FROZEN_REPORT_PREFIXES = ("reports/m31b_", "reports/M31B_")
M31A_FROZEN_REPORT_PREFIXES = ("reports/m31a_", "reports/M31A_")
M16_2_FROZEN_REPORT_PREFIXES = ("reports/m16_2_", "reports/M16_2_")
PRIVATE_M9_4B_ARTIFACTS = tuple(sorted(PROTECTED_M9_4B_HASHES))
WORKER_CATBOOST_PYTHON = "experiments/local/m8b/venv_cpu/bin/python"
WORKER_M8A_PYTHON = "experiments/local/m8a/venv/bin/python"
NATIVE_PROFILE_REGISTRY_PATH = "configs/kaggle_native_runtime_profile_registry.json"


class M32AConfigError(ValueError):
    """Invalid or unauthorized M32A configuration."""


def canonical_json(payload: Any) -> str:
    return json.dumps(jsonable(payload), sort_keys=True, separators=(",", ":"), ensure_ascii=False)


def jsonable(payload: Any) -> Any:
    import numpy as np

    if isinstance(payload, Mapping):
        return {str(k): jsonable(v) for k, v in payload.items()}
    if isinstance(payload, (list, tuple)):
        return [jsonable(v) for v in payload]
    if isinstance(payload, np.generic):
        return payload.item()
    if isinstance(payload, np.ndarray):
        return payload.tolist()
    if isinstance(payload, float):
        if payload != payload or payload in (float("inf"), float("-inf")):
            raise M32AConfigError("Non-finite float in JSON payload")
        return payload
    return payload


def sha256_file(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def implementation_fingerprint() -> dict[str, Any]:
    root = Path(__file__).resolve().parent
    files = sorted(p for p in root.glob("*.py") if "__pycache__" not in p.parts)
    entries = [{"relative_path": p.name, "sha256": sha256_file(p)} for p in files]
    combined = hashlib.sha256(
        "\n".join(f"{e['relative_path']}:{e['sha256']}" for e in entries).encode("utf-8")
    ).hexdigest()
    return {
        "implementation_version": M32A_IMPLEMENTATION_VERSION,
        "file_count": len(entries),
        "files": entries,
        "combined_sha256": combined,
    }


def validate_m32a_config(payload: Mapping[str, Any]) -> dict[str, Any]:
    if not isinstance(payload, Mapping):
        raise M32AConfigError("M32A config must be a JSON object")
    if payload.get("schema_version") != M32A_CONFIG_SCHEMA:
        raise M32AConfigError("Unexpected schema_version")
    if payload.get("milestone") != M32A_MILESTONE:
        raise M32AConfigError("Unexpected milestone")
    if payload.get("config_version") != "1":
        raise M32AConfigError("Unexpected config_version")
    if payload.get("date") != M32A_DATE:
        raise M32AConfigError("Unexpected date")
    if payload.get("starting_checkpoint") != M32A_STARTING_CHECKPOINT:
        raise M32AConfigError("Unexpected starting_checkpoint")
    if tuple(payload.get("allowed_statuses", [])) != ALLOWED_STATUSES:
        raise M32AConfigError("Allowed statuses mismatch")
    if tuple(x.get("status") for x in payload.get("status_precedence", [])) != STATUS_PRECEDENCE:
        raise M32AConfigError("Status precedence mismatch")
    scope = payload.get("scope", {})
    required_true = (
        "aggregate_only_no_patient_identifiers", "cpu_only", "no_new_dependencies",
        "no_real_patient_training", "no_external_asset_download_or_execution",
    )
    for key in required_true:
        if scope.get(key) is not True:
            raise M32AConfigError(f"Scope guard {key} must be true")
    prohibited = set(scope.get("prohibited", []))
    for required in ("M32B execution", "package installation, upgrade, shadowing or environment modification", "real-patient model training, feature search or inference", "GPU or CUDA execution"):
        if required not in prohibited:
            raise M32AConfigError(f"Missing prohibited action: {required}")
    rubric = payload.get("rubric", {})
    weights = rubric.get("criteria_weights", {})
    if int(sum(weights.values())) != 100:
        raise M32AConfigError("Rubric weights must sum to 100")
    if rubric.get("predeclared_before_scoring") is not True or rubric.get("hard_blocker_override") is not True:
        raise M32AConfigError("Rubric freeze/override guard missing")
    if tuple(payload.get("deliverable_paths", [])) != DELIVERABLE_PATHS:
        raise M32AConfigError("Deliverable paths mismatch")
    if payload.get("proposed_protocol", {}).get("status") != "PROPOSED_NOT_AUTHORIZED_NOT_EXECUTED":
        raise M32AConfigError("Proposed protocol status mismatch")
    if int(payload.get("proposed_protocol", {}).get("max_materially_distinct_hypotheses", 0)) > 3:
        raise M32AConfigError("Proposed protocol exceeds hypothesis limit")
    return dict(payload)


def load_m32a_config(root: str | Path = ".", config_path: str | Path = M32A_CONFIG_PATH) -> tuple[dict[str, Any], str]:
    repo_root = Path(root).resolve()
    path = Path(config_path)
    if not path.is_absolute():
        path = repo_root / path
    if not path.is_file():
        raise M32AConfigError(f"Missing M32A config: {path}")
    data = path.read_bytes()
    payload = json.loads(data.decode("utf-8"))
    validated = validate_m32a_config(payload)
    return validated, hashlib.sha256(data).hexdigest()

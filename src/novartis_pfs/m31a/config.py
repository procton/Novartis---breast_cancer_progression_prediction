"""Locked M31A configuration and shared utilities."""

from __future__ import annotations

import hashlib
import json
import math
from pathlib import Path
from typing import Any

M31A_MILESTONE = "M31A"
M31A_DATE = "2026-12-30"
M31A_CONFIG_PATH = "configs/m31a_competitive_architecture_audit.json"
M31A_CONFIG_FILE_SHA256 = "3a0d4c949d052ff4cfda3d30d0f82f4cf22c0f81d46ad24f2786ab9e66ad9c72"
M31A_CONFIG_CANONICAL_SHA256 = "2235cc149e32e7a8af9ee2c9e57aa358f2ab31425e0f33d454c02b8927788138"
M31A_IMPLEMENTATION_VERSION = "m31a-competitive-architecture-audit-v1"
M31A_STATUS = "M31A_CONDITIONAL_OPPORTUNITY_REQUIRES_GOVERNANCE_REVIEW"
ALLOWED_STATUSES = (
    "M31A_MATERIAL_COMPETITIVE_ARCHITECTURE_IDENTIFIED",
    "M31A_CONDITIONAL_OPPORTUNITY_REQUIRES_GOVERNANCE_REVIEW",
    "M31A_EXTERNAL_MODEL_DEPENDENCY_REQUIRES_REVIEW",
    "M31A_NO_DEFENSIBLE_NEW_ARCHITECTURE",
    "M31A_PARTIAL_SOURCE_COVERAGE",
    "M31A_BLOCKED",
)
EXPECTED_NOTEBOOKS = {
    "other/23-recipe73.ipynb": "8ad92624b656612ee9a30e3cc780b3b11b675e0e047d9f2f00491fcda41b1bda",
    "other/day-99-a-second-opinion-beyond-0-73.ipynb": "6c4853ff2fc67a0dcab6cc63366caf7c18c8ae9fc8f1029c7b06d02c4a2ec076",
    "other/novartis-bc-day-99-no-test-row-fits-lb-0-74.ipynb": "930bd134cbded6b6e46cd2e39b891435456f1fe4d89cac853a63d7f7378e563c",
}
MISSING_PRIMARY_ALT = "other/novartis-bc-two-study-survival-blend-lb-0-71.ipynb"
PRIMARY_NOTEBOOK = "other/novartis-bc-day-99-no-test-row-fits-lb-0-74.ipynb"
REPORT_PATHS = (
    "reports/M31A_competitive_architecture_audit.md",
    "reports/m31a_notebook_inventory.json",
    "reports/m31a_computational_graph.json",
    "reports/m31a_architecture_diagrams.md",
    "reports/m31a_prediction_branch_inventory.csv",
    "reports/m31a_feature_difference_matrix.csv",
    "reports/m31a_governance_restriction_review.csv",
    "reports/m31a_k05_k06_adversarial_review.md",
    "reports/m31a_study_specific_mathematics.md",
    "reports/m31a_foundation_model_assessment.json",
    "reports/m31a_competitive_score_attribution.md",
    "reports/m31a_historical_coverage_matrix.csv",
    "reports/m31a_ranked_opportunities.json",
    "reports/m31a_candidate_architecture_A.md",
    "reports/m31a_candidate_architecture_B.md",
    "reports/m31a_candidate_architecture_C.md",
    "reports/m31a_recommended_architecture.md",
    "reports/m31b_proposed_protocol.json",
    "reports/m31a_findings_register.json",
    "reports/m31a_audit_coverage.json",
    "reports/m31a_runtime_resources.json",
    "reports/m31a_protected_evidence.json",
)
M30_1_REPORT_PATHS = (
    "reports/M30_1_bootstrap_reporting_correction.md",
    "reports/m30_1_defect_inventory.json",
    "reports/m30_1_corrected_paired_comparisons.json",
    "reports/m30_1_corrected_candidate_comparison.csv",
    "reports/m30_1_independent_oracle.json",
    "reports/m30_1_cross_report_consistency.json",
    "reports/m30_1_decision.json",
    "reports/m30_1_historical_reporting_audit.json",
    "reports/m30_1_protected_evidence.json",
    "reports/m30_1_runtime_resources.json",
)
PROTECTED_M9_4B = {
    "artifacts/m9_4/confirmation_execution/confirmation_access_marker.json": "27c31c785ffbc4928997690a3df1186871c01c4fe5cd86de9da60443735b2f04",
    "artifacts/m9_4/confirmation_execution/evaluation_receipt.json": "05c7f0688fb7578269df9a69a511192b0d39d270d5768b6891bb3b26594d15e7",
    "artifacts/m9_4/confirmation_execution/predictions/confirmation_predictions_manifest.json": "cd06a191a7ef0ecc62674f1007453c469c46ad50291b3af879c6a1b935b9bcdf",
    "artifacts/m9_4/confirmation_execution/predictions/confirmation_predictions.npz": "d492752164c82f5aa6188912ebb81d5090b4032cdca58cc86c37944a2d3f7f93",
}
THIRD_PARTY_NOTEBOOKS = EXPECTED_NOTEBOOKS


class M31AConfigError(ValueError):
    """Invalid or mutated locked M31A configuration."""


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


def atomic_write_json(path: str | Path, payload: Any) -> None:
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    tmp = p.with_suffix(p.suffix + ".tmp")
    tmp.write_text(canonical_json(payload), encoding="utf-8")
    tmp.replace(p)


def atomic_write_text(path: str | Path, text: str) -> None:
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    tmp = p.with_suffix(p.suffix + ".tmp")
    tmp.write_text(text, encoding="utf-8")
    tmp.replace(p)


def load_m31a_config(path: str | Path = M31A_CONFIG_PATH) -> tuple[dict[str, Any], str]:
    p = Path(path)
    raw = p.read_bytes()
    sha = sha256_bytes(raw)
    if sha != M31A_CONFIG_FILE_SHA256:
        raise M31AConfigError(f"M31A config file SHA-256 mismatch: {sha}")
    payload = json.loads(raw.decode("utf-8"))
    if sha256_text(compact_canonical_json(payload)) != M31A_CONFIG_CANONICAL_SHA256:
        raise M31AConfigError("M31A config canonical SHA-256 mismatch")
    if payload.get("schema_version") != "m31a-competitive-architecture-audit-config-v1":
        raise M31AConfigError("M31A config schema mismatch")
    return payload, sha


def implementation_fingerprint() -> dict[str, Any]:
    root = Path(__file__).resolve().parent
    files = sorted(p for p in root.glob("*.py") if p.name != "__init__.py")
    hashes = {p.name: sha256_file(p) for p in files}
    combined = sha256_text("\n".join(f"{k}:{v}" for k, v in sorted(hashes.items())))
    return {"files": hashes, "combined_sha256": combined, "implementation_version": M31A_IMPLEMENTATION_VERSION}


def jsonable(obj: Any) -> Any:
    import numpy as np

    if isinstance(obj, dict):
        return {str(k): jsonable(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [jsonable(v) for v in obj]
    if isinstance(obj, np.floating):
        return float(obj)
    if isinstance(obj, np.integer):
        return int(obj)
    if isinstance(obj, np.bool_):
        return bool(obj)
    if isinstance(obj, np.ndarray):
        return jsonable(obj.tolist())
    if isinstance(obj, float) and not math.isfinite(obj):
        return None
    return obj

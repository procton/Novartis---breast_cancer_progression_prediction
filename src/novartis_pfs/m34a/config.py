"""Locked M34A configuration, identity constants and deterministic serialization."""

from __future__ import annotations

import hashlib
import json
import math
from pathlib import Path
from typing import Any

M34A_MILESTONE = "M34A"
M34A_DATE = "2026-12-31"
M34A_STARTING_CHECKPOINT = "d4d9dc64b397cf40399ffead9639bbab3266dae5"
M34A_CONFIG_PATH = "configs/m34a_competitive_replication.json"
M34A_CONFIG_SHA256 = "2b36108ddc09daa1b114aa4d4306ce353843b5069571f218b00ba741d1b198c0"
M34A_SCHEMA = "m34a-competitive-replication-config-v1"
M34A_IMPLEMENTATION_VERSION = "m34a-competitive-reference-replication-v1"
M34A_REFERENCE_NOTEBOOK_PATH = "other/novartis-bc-day-99-no-test-row-fits-lb-0-74.ipynb"
M34A_REFERENCE_SHA256 = "930bd134cbded6b6e46cd2e39b891435456f1fe4d89cac853a63d7f7378e563c"
M34A_REPORT_PATHS = (
    "reports/M34A_competitive_reference_replication.md",
    "reports/m34a_reference_identity.json",
    "reports/m34a_source_traceability.csv",
    "reports/m34a_execution_graph.json",
    "reports/m34a_compliance_assessment.json",
    "reports/m34a_dependency_manifest.json",
    "reports/m34a_external_asset_inventory.json",
    "reports/m34a_model_inventory.csv",
    "reports/m34a_scientific_deviations.json",
    "reports/m34a_numerical_parity.json",
    "reports/m34a_runtime_resources.json",
    "reports/m34a_replication_decision.json",
    "reports/m34a_manual_kaggle_instructions.md",
)
STATUS_BLOCKED_COMPLIANCE = "M34A_BLOCKED_COMPLIANCE_OR_AUTHORIZATION"
STATUS_BLOCKED_ASSET = "M34A_BLOCKED_ASSET_OR_RUNTIME_REQUIREMENT"
STATUS_PARITY_FAILED = "M34A_REPLICATION_PARITY_FAILED"
STATUS_READY_DEVIATIONS = "M34A_REPLICATION_READY_WITH_DOCUMENTED_DEVIATIONS"
STATUS_EXACT_READY = "M34A_EXACT_REPLICATION_READY_FOR_MANUAL_KAGGLE_EXECUTION"
ALL_STATUSES = (
    STATUS_EXACT_READY,
    STATUS_READY_DEVIATIONS,
    STATUS_BLOCKED_ASSET,
    STATUS_BLOCKED_COMPLIANCE,
    STATUS_PARITY_FAILED,
)
CLASSIFICATIONS = (
    "EXACT_PRESERVED",
    "TECHNICAL_ADAPTATION_ONLY",
    "SCIENTIFIC_DEVIATION",
    "COMPLIANCE_REVIEW_REQUIRED",
    "UNAVAILABLE_DEPENDENCY",
)
K07_NOTEBOOK_PATH = "notebooks/releases/k07_competitive_reference_replication.ipynb"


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


def jsonable(obj: Any) -> Any:
    if isinstance(obj, dict):
        return {str(k): jsonable(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [jsonable(v) for v in obj]
    if isinstance(obj, bool):
        return bool(obj)
    if isinstance(obj, int):
        return int(obj)
    if isinstance(obj, float):
        return float(obj) if math.isfinite(float(obj)) else None
    if obj is None or isinstance(obj, str):
        return obj
    if hasattr(obj, "item"):
        return jsonable(obj.item())
    if hasattr(obj, "tolist"):
        return jsonable(obj.tolist())
    return obj


def atomic_write_text(path: str | Path, text: str) -> None:
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    tmp = p.with_suffix(p.suffix + ".tmp")
    tmp.write_text(text, encoding="utf-8")
    tmp.replace(p)


def atomic_write_json(path: str | Path, payload: Any) -> None:
    atomic_write_text(path, canonical_json(jsonable(payload)))


def load_config(repo_root: str | Path = ".", config_path: str | Path = M34A_CONFIG_PATH) -> tuple[dict[str, Any], str]:
    root = Path(repo_root).resolve()
    p = Path(config_path)
    if not p.is_absolute():
        p = root / p
    raw = p.read_bytes()
    payload = json.loads(raw.decode("utf-8"))
    if payload.get("schema_version") != M34A_SCHEMA:
        raise ValueError("M34A config schema mismatch")
    if payload.get("milestone") != M34A_MILESTONE:
        raise ValueError("M34A config milestone mismatch")
    if payload.get("starting_checkpoint") != M34A_STARTING_CHECKPOINT:
        raise ValueError("M34A config starting checkpoint mismatch")
    return payload, hashlib.sha256(raw).hexdigest()


def implementation_fingerprint(repo_root: str | Path = ".") -> dict[str, Any]:
    root = Path(repo_root).resolve()
    files: dict[str, str] = {}
    for p in sorted((root / "src/novartis_pfs/m34a").glob("*.py")):
        files[f"src/novartis_pfs/m34a/{p.name}"] = sha256_file(p)
    files["scripts/run_m34a_audit.py"] = sha256_file(root / "scripts/run_m34a_audit.py")
    combined = sha256_text("\n".join(f"{k}:{files[k]}" for k in sorted(files)))
    return {"implementation_version": M34A_IMPLEMENTATION_VERSION, "files": files, "combined_sha256": combined}

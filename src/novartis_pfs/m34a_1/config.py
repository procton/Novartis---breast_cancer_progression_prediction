"""Locked M34A.1 paths, configuration loading and provenance helpers."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any

M34A_1_MILESTONE = "M34A.1"
M34A_1_DATE = "2026-12-31"
M34A_1_STARTING_CHECKPOINT = "3057ff47178e8ecc506496aa7c566f85584ffe35"
M34A_1_CONFIG_PATH = "configs/m34a_1_runtime_preflight.json"
M34A_1_CONFIG_SHA256 = "c4ccc7d074bedd8dbaec8ce8936bf2184e93a4f0c9ae6f23e5d2ada0311a1003"
M34A_1_NOTEBOOK_PATH = "notebooks/releases/m34a_1_kaggle_runtime_preflight.ipynb"
M34A_1_NOTEBOOK_ID = "M34A_1_KAGGLE_RUNTIME_PREFLIGHT"
M34A_1_PROVENANCE_PATH = "reports/m34a_1_notebook_provenance.json"
M34A_1_SOURCE_PREFIX = "src/novartis_pfs/m34a_1/"
M34A_1_SCRIPT_PATHS = (
    "scripts/generate_m34a_1_notebook.py",
    "scripts/run_m34a_1_local_verification.py",
)
M34A_1_REPORT_PATHS = (
    "reports/M34A_1_runtime_enablement.md",
    "reports/m34a_1_asset_qualification.json",
    "reports/m34a_1_dependency_resolution.json",
    "reports/m34a_1_license_assessment.json",
    "reports/m34a_1_runtime_exception.json",
    "reports/m34a_1_local_verification.json",
    "reports/m34a_1_manual_kaggle_instructions.md",
    "reports/m34a_1_decision.json",
    "reports/m34a_1_notebook_provenance.json",
)
M34A_1_STATUSES = (
    "M34A_1_READY_FOR_KAGGLE_DISCOVERY",
    "M34A_1_READY_FOR_KAGGLE_VERIFIED_RUNTIME",
    "M34A_1_PRETRAINED_STACK_VERIFIED_LOCALLY",
    "M34A_1_BLOCKED_SECURITY_OR_LICENSE",
    "M34A_1_TECHNICAL_FAILURE",
)
M34A_1_GENERATOR_VERSION = "m34a-1-notebook-generator-v1"
M34A_1_SOURCE_EXPORTER_VERSION = "m34a-1-readable-source-exporter-v1"


def sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def sha256_file(path: str | Path) -> str:
    h = hashlib.sha256()
    with Path(path).open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def canonical_json_bytes(payload: Any) -> bytes:
    return (json.dumps(payload, indent=2, sort_keys=True, allow_nan=False) + "\n").encode("utf-8")


def load_config(repo_root: str | Path = ".", config_path: str | Path = M34A_1_CONFIG_PATH) -> tuple[dict[str, Any], str, str]:
    root = Path(repo_root).resolve()
    p = Path(config_path)
    if not p.is_absolute():
        p = root / p
    raw = p.read_text(encoding="utf-8")
    payload = json.loads(raw)
    if payload.get("milestone") != M34A_1_MILESTONE:
        raise ValueError("M34A.1 config milestone mismatch")
    if payload.get("starting_checkpoint") != M34A_1_STARTING_CHECKPOINT:
        raise ValueError("M34A.1 config starting checkpoint mismatch")
    return payload, raw, hashlib.sha256(raw.encode("utf-8")).hexdigest()


def implementation_fingerprint(repo_root: str | Path = ".") -> dict[str, Any]:
    root = Path(repo_root).resolve()
    files = {}
    for p in sorted((root / "src/novartis_pfs/m34a_1").glob("*.py")):
        files[p.relative_to(root).as_posix()] = sha256_file(p)
    for rel in M34A_1_SCRIPT_PATHS:
        p = root / rel
        if p.is_file():
            files[rel] = sha256_file(p)
    combined = hashlib.sha256("\n".join(f"{k}:{files[k]}" for k in sorted(files)).encode()).hexdigest()
    return {"implementation_version": "m34a-1-runtime-preflight-v1", "files": files, "combined_sha256": combined}

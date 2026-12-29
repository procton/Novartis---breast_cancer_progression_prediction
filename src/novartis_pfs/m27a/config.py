"""Locked M27A configuration, canonical hashes, seed derivation and reporting helpers."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any

M27A_MILESTONE = "M27A"
M27A_CANDIDATE_ID = "M27A_BIRS_STATISTICAL_ENGINE"
M27A_CONFIG_PATH = "configs/m27a_birs_statistical_engine.json"
M27A_CONFIG_SCHEMA = "m27a-birs-statistical-engine-config-v1"
M27A_CONFIG_VERSION = "1"
M27A_DATE = "2026-12-29"
M27A_STARTING_CHECKPOINT = "fe16d72224d4de3d791a4016d3ff6baf12f00451"
M27A_CONFIG_FILE_SHA256 = "f07879971b20f54dbe9bf4cc6260cdd23331d4e6f76baff2e3f1c405ec0fa46d"
M27A_CONFIG_CANONICAL_SHA256 = "611d59330c9ef80b068d9a5d409498100618e3386d710ac623229e9a053d2e58"
M27A_IMPLEMENTATION_VERSION = "m27a-birs-statistical-engine-v1"
M27A_PRIVATE_ARTIFACTS_ROOT = "artifacts/m27a"
M27A_REPORT_SCHEMA_PREFIX = "m27a-"
M27A_EXPECTED_M26X_ARTIFACTS = 37
M27A_EXPECTED_M26_RECOMMENDED_SHA256 = "11716046e25e32ca08282a7214836ec1577afb312ecbbeb87929e25ab814ce7a"
M27A_EXPECTED_M26X_MANIFEST_SHA256 = "6fa6b505889d59c0b64b5c01d340196b7c796f3b36bbb7605585bb6bb4a29f88"
M27A_EXPECTED_M26X_PHASE1_SHA256 = "a6e0097019c578a5f1c9556b900215019c0cea08afdf69e0c4b94797a59781ca"
M27A_EXPECTED_M26X_PRINCIPAL_SHA256 = "284a08f6805f499a8407f6d7c003a8b4c2dc28725138dbdde00efde6340059ae"
M27A_EXPECTED_REF_K05_P3_CLEAN_PRIMARY = 0.6521840059161509
M27A_EXPECTED_K03_CLEAN_PRIMARY = 0.6499275292421289

M27A_REPORT_FILES = (
    "reports/m27a_statistical_specification.md",
    "reports/m27a_claude_proposal_reassessment.md",
    "reports/m27a_numerical_verification.json",
    "reports/m27a_simulation_registry.json",
    "reports/m27a_null_calibration.json",
    "reports/m27a_crossfit_calibration.json",
    "reports/m27a_permutation_diagnostics.json",
    "reports/m27a_power_analysis.json",
    "reports/m27a_multiple_testing.json",
    "reports/m27a_equivalence_assessment.json",
    "reports/m27a_likelihood_vs_concordance.json",
    "reports/m27a_method_comparison.csv",
    "reports/m27a_proposed_m27b_protocol.md",
    "reports/m27a_runtime_resources.json",
    "reports/m27a_protected_evidence.json",
    "reports/M27A_statistical_engine_and_calibration.md",
)
M27A_DELIVERABLES = (
    M27A_CONFIG_PATH,
    "src/novartis_pfs/m27a/__init__.py",
    "src/novartis_pfs/m27a/config.py",
    "src/novartis_pfs/m27a/cox.py",
    "src/novartis_pfs/m27a/information.py",
    "src/novartis_pfs/m27a/simulation.py",
    "src/novartis_pfs/m27a/crossfit.py",
    "src/novartis_pfs/m27a/permutation.py",
    "src/novartis_pfs/m27a/power.py",
    "src/novartis_pfs/m27a/multiplicity.py",
    "src/novartis_pfs/m27a/equivalence.py",
    "src/novartis_pfs/m27a/verification.py",
    "src/novartis_pfs/m27a/store.py",
    "src/novartis_pfs/m27a/runner.py",
    "scripts/run_m27a_calibration.py",
) + M27A_REPORT_FILES


class M27AConfigError(ValueError):
    """Invalid locked M27A configuration."""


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


def atomic_write_json(path: str | Path, payload: Any) -> Path:
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    tmp = p.with_suffix(p.suffix + ".tmp")
    tmp.write_text(canonical_json(payload), encoding="utf-8")
    tmp.replace(p)
    return p


def atomic_write_text(path: str | Path, text: str) -> Path:
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    tmp = p.with_suffix(p.suffix + ".tmp")
    tmp.write_text(text, encoding="utf-8")
    tmp.replace(p)
    return p


def experiment_fingerprint(
    config_canonical_sha: str = M27A_CONFIG_CANONICAL_SHA256,
    starting_checkpoint: str = M27A_STARTING_CHECKPOINT,
) -> str:
    return sha256_text(f"{config_canonical_sha}|{starting_checkpoint}")


def load_m27a_config(path: str | Path = M27A_CONFIG_PATH) -> tuple[dict[str, Any], str]:
    p = Path(path)
    if not p.is_file():
        raise M27AConfigError(f"M27A config missing: {p}")
    raw = p.read_bytes()
    file_sha = sha256_bytes(raw)
    try:
        cfg = json.loads(raw.decode("utf-8"))
    except Exception as exc:
        raise M27AConfigError(f"Invalid M27A config JSON: {exc}") from exc
    if not isinstance(cfg, dict):
        raise M27AConfigError("M27A config must be a JSON object")
    if cfg.get("schema_version") != M27A_CONFIG_SCHEMA:
        raise M27AConfigError("M27A config schema mismatch")
    if str(cfg.get("config_version")) != M27A_CONFIG_VERSION:
        raise M27AConfigError("M27A config version mismatch")
    if cfg.get("milestone") != M27A_MILESTONE:
        raise M27AConfigError("M27A milestone mismatch")
    if cfg.get("candidate_id") != M27A_CANDIDATE_ID:
        raise M27AConfigError("M27A candidate ID mismatch")
    if cfg.get("starting_checkpoint") != M27A_STARTING_CHECKPOINT:
        raise M27AConfigError("M27A starting checkpoint mismatch")
    if file_sha != M27A_CONFIG_FILE_SHA256:
        raise M27AConfigError("M27A config file SHA-256 mismatch against locked value")
    canonical_sha = sha256_bytes(compact_canonical_json(cfg).encode("utf-8"))
    if canonical_sha != M27A_CONFIG_CANONICAL_SHA256:
        raise M27AConfigError("M27A canonical config SHA-256 mismatch against locked value")
    auth = cfg.get("authorization", {})
    required_true = (
        "owner_authorized_m27a", "synthetic_and_historical_aggregate_only",
        "no_real_patient_birs_screening", "no_real_patient_model_fitting",
        "no_real_patient_feature_selection", "no_real_patient_oof_hypothesis_analysis",
        "no_confirmation_access", "no_hidden_test_access", "no_full_data_refit",
        "no_external_data", "no_new_dependencies", "no_gpu_cuda_torch_tensorflow",
        "no_kaggle_execution", "no_notebook_generation",
        "no_submission_generation_or_submission", "no_m27b_execution",
        "no_automatic_promotion", "cpu_only", "commit_and_push_authorized",
    )
    for key in required_true:
        if auth.get(key) is not True:
            raise M27AConfigError(f"M27A authorization guard must be true: {key}")
    if tuple(cfg.get("deliverables", ())) != M27A_DELIVERABLES:
        raise M27AConfigError("M27A locked deliverables list mismatch")
    return cfg, file_sha


def component_source_files() -> tuple[str, ...]:
    root = Path(__file__).resolve().parent
    return tuple(sorted(p.name for p in root.glob("*.py")))


def implementation_fingerprint() -> dict[str, Any]:
    root = Path(__file__).resolve().parent
    files = {p.name: sha256_file(p) for p in sorted(root.glob("*.py"))}
    combined = sha256_text("\n".join(f"{k}:{files[k]}" for k in sorted(files)))
    return {
        "implementation_version": M27A_IMPLEMENTATION_VERSION,
        "files": files,
        "combined_sha256": combined,
    }


def seed_for(stream: int | str, *parts: Any) -> int:
    """Deterministic independent 64-bit seed from a named stream and keys."""
    if isinstance(stream, int):
        stream_id = f"stream:{stream}"
    else:
        stream_id = str(stream)
    text = "|".join([stream_id] + [str(p) for p in parts])
    return int.from_bytes(hashlib.sha256(text.encode("utf-8")).digest()[:8], "little", signed=False)

"""Locked M29.1 correction configuration and shared utilities."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any, Mapping

from novartis_pfs.m29.config import (
    M29_CONFIG_PATH as ORIGINAL_M29_CONFIG_PATH,
    M29_CONFIG_FILE_SHA256 as ORIGINAL_M29_CONFIG_FILE_SHA256,
    M29_CONFIG_CANONICAL_SHA256 as ORIGINAL_M29_CONFIG_CANONICAL_SHA256,
    load_m29_config,
)

M29_1_MILESTONE = "M29.1"
M29_1_CONFIG_PATH = "configs/m29_1_stress_integrity_correction.json"
M29_1_CONFIG_SCHEMA = "m29-1-stress-integrity-correction-config-v1"
M29_1_CONFIG_VERSION = "1"
M29_1_DATE = "2026-12-29"
M29_1_STARTING_CHECKPOINT = "c7392b5525eeea46ab7555bbeec50033df55fd8e"
M29_1_CONFIG_FILE_SHA256 = "cd49f49606dd6c1d6f6ffb2d491148e7986426400f9aa535dc2fdf620483a6da"
M29_1_CONFIG_CANONICAL_SHA256 = "19a3778dc07ce1d297fbae4060c4ce6ffd9253e6dc507911db8ab360dda0b5bf"
M29_1_IMPLEMENTATION_VERSION = "m29-1-stress-integrity-correction-v1"
M29_1_PRIVATE_ARTIFACTS_ROOT = "artifacts/m29_1"

CHECKPOINT_SCHEMA = "m29-1-fold-checkpoint-v1"

REPORT_PATHS = (
    "reports/M29_1_stress_inference_integrity_correction.md",
    "reports/m29_1_root_cause.json",
    "reports/m29_1_scenario_dispatch_verification.json",
    "reports/m29_1_independent_oracle.json",
    "reports/m29_1_clean_parity.json",
    "reports/m29_1_robustness_results.json",
    "reports/m29_1_transfer_proxy_results.json",
    "reports/m29_1_paired_comparisons.json",
    "reports/m29_1_candidate_comparison.csv",
    "reports/m29_1_decision.json",
    "reports/m29_1_retrospective_scope.json",
    "reports/m29_1_runtime_resources.json",
)

STATUS_MULTIPLE = "M29_1_CORRECTED_MULTIPLE_CANDIDATES_IDENTIFIED"
STATUS_SINGLE = "M29_1_CORRECTED_COMPETITIVE_CANDIDATE_IDENTIFIED"
STATUS_NONE = "M29_1_CORRECTED_NO_COMPETITIVE_CANDIDATE"
STATUS_INTEGRITY_FAILURE = "M29_1_INCOMPLETE_INTEGRITY_FAILURE"
ALL_STATUSES = (STATUS_MULTIPLE, STATUS_SINGLE, STATUS_NONE, STATUS_INTEGRITY_FAILURE)

EXPECTED_CLEAN_PRIMARIES = {
    "REF_K05_P3": 0.6521840059161509,
    "T01_DIRECT_BASELINE_THERAPY_ABLATION": 0.6537173949343037,
    "T02_COMPLETE_BASELINE_THERAPY_ABLATION": 0.6537023243669238,
    "T03_TREATMENT_STRATIFIED_COX": 0.6279165145950717,
    "T04_WITHIN_TREATMENT_RANKING": 0.6335356628417689,
    "T05_TEACHER_NEUTRAL_ENSEMBLE": 0.6533025888920739,
    "T06_NEUTRAL_CONDITIONAL_ENSEMBLE": 0.6469180118641075,
    "CTRL_UNSTRATIFIED_NEUTRAL_COX": 0.6282020972316698,
    "T02_C7_NEUTRAL_COMPONENT": 0.6392603918847274,
}
CLEAN_PARITY_TOL = 1e-10

BOOTSTRAP_REPLICATES = 2000
BOOTSTRAP_SEED = 3201
WALL_BUDGET_SECONDS = 5400
TARGET_RSS_GIB = 2.0
HARD_RSS_GIB = 10.0


class M29_1ConfigError(ValueError):
    """Invalid or mutated locked M29.1 configuration or preserved M29 contract."""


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


def experiment_fingerprint(config_sha: str, starting_checkpoint: str = M29_1_STARTING_CHECKPOINT) -> str:
    return sha256_text(f"{config_sha}|{starting_checkpoint}")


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


def load_m29_1_config(path: str | Path = M29_1_CONFIG_PATH) -> tuple[dict[str, Any], str, dict[str, Any]]:
    p = Path(path)
    if not p.is_file():
        raise M29_1ConfigError(f"M29.1 config missing: {p}")
    raw = p.read_bytes()
    file_sha = sha256_bytes(raw)
    if file_sha != M29_1_CONFIG_FILE_SHA256:
        raise M29_1ConfigError("M29.1 config file SHA-256 mismatch (mutation guard)")
    try:
        cfg = json.loads(raw.decode("utf-8"))
    except Exception as exc:
        raise M29_1ConfigError(f"Invalid M29.1 config JSON: {exc}") from exc
    if not isinstance(cfg, dict):
        raise M29_1ConfigError("M29.1 config must be a JSON object")
    canonical_sha = sha256_bytes(compact_canonical_json(cfg).encode("utf-8"))
    if canonical_sha != M29_1_CONFIG_CANONICAL_SHA256:
        raise M29_1ConfigError("M29.1 canonical config SHA-256 mismatch (mutation guard)")
    for k, expected in (("schema_version", M29_1_CONFIG_SCHEMA), ("config_version", M29_1_CONFIG_VERSION),
                        ("milestone", M29_1_MILESTONE), ("starting_checkpoint", M29_1_STARTING_CHECKPOINT)):
        if str(cfg.get(k)) != str(expected):
            raise M29_1ConfigError(f"M29.1 config identity mismatch: {k}")
    for k, v in cfg.get("authorization", {}).items():
        if v is not True:
            raise M29_1ConfigError(f"M29.1 authorization guard must be true: {k}")
    if cfg.get("original_config_path") != ORIGINAL_M29_CONFIG_PATH:
        raise M29_1ConfigError("Original M29 config path mismatch")
    if cfg.get("original_config_file_sha256") != ORIGINAL_M29_CONFIG_FILE_SHA256:
        raise M29_1ConfigError("Original M29 config SHA-256 reference mismatch")
    if cfg.get("original_config_canonical_sha256") != ORIGINAL_M29_CONFIG_CANONICAL_SHA256:
        raise M29_1ConfigError("Original M29 canonical config SHA-256 reference mismatch")
    # Load and verify byte-unchanged original M29 scientific config.
    orig_path = p.parent / "m29_treatment_conditional_survival.json"
    if not orig_path.is_file():
        orig_path = Path(ORIGINAL_M29_CONFIG_PATH)
    orig_cfg, orig_sha = load_m29_config(orig_path)
    if orig_sha != ORIGINAL_M29_CONFIG_FILE_SHA256:
        raise M29_1ConfigError("Original M29 config verification failed")
    preserved = cfg.get("preserved_scientific_contract", {})
    checks = {
        "panel_ids": (preserved.get("original_panel_ids"), orig_cfg["panel_ids"]),
        "treatment_semantics": (preserved.get("original_treatment_semantics"), orig_cfg["treatment_semantics"]),
        "support_rules": (preserved.get("original_support_rules"), orig_cfg["support_rules"]),
        "route_a": (preserved.get("original_route_a"), orig_cfg["decision_rules"]["route_a_clean_improvement"]),
        "route_b": (preserved.get("original_route_b"), orig_cfg["decision_rules"]["route_b_observation_robustness_opportunity"]),
        "route_c": (preserved.get("original_route_c"), orig_cfg["decision_rules"]["route_c_treatment_transfer_opportunity"]),
        "bootstrap": (preserved.get("original_bootstrap"), {"replicates": orig_cfg["bootstrap"]["replicates"], "seed": orig_cfg["bootstrap"]["seed"]}),
        "scenario_groups": (preserved.get("original_robustness_scenario_groups"), orig_cfg["robustness_protocol"]["scenario_groups"]),
        "duplicate_effective_exclusions": (preserved.get("original_duplicate_effective_exclusions"), orig_cfg["robustness_protocol"]["duplicate_effective_exclusions"]),
        "loro_protocol": (preserved.get("original_leave_one_regime_out_protocol"), orig_cfg["leave_one_regime_out_protocol"]),
        "k06_protocol": (preserved.get("original_k06_protocol"), orig_cfg["k06_prospective_protocol"]),
    }
    for name, (a, b) in checks.items():
        if a != b:
            raise M29_1ConfigError(f"Preserved M29 scientific contract mismatch: {name}")
    if tuple(cfg["artifact_schemas"]["required_reports"]) != REPORT_PATHS:
        raise M29_1ConfigError("M29.1 required report paths mismatch")
    if int(cfg["bootstrap"]["replicates"]) != BOOTSTRAP_REPLICATES or int(cfg["bootstrap"]["seed"]) != BOOTSTRAP_SEED:
        raise M29_1ConfigError("M29.1 bootstrap contract mismatch")
    if cfg["clean_parity_expected"] != EXPECTED_CLEAN_PRIMARIES:
        raise M29_1ConfigError("M29.1 clean parity expected values mismatch")
    if cfg["decision_statuses"] != {
        "multiple_candidates": STATUS_MULTIPLE, "single_candidate": STATUS_SINGLE,
        "no_candidate": STATUS_NONE, "integrity_failure": STATUS_INTEGRITY_FAILURE,
    }:
        raise M29_1ConfigError("M29.1 decision statuses mismatch")
    return cfg, file_sha, orig_cfg


def implementation_fingerprint() -> dict[str, Any]:
    root = Path(__file__).resolve().parents[1]
    files: dict[str, str] = {}
    for sub in ("m29", "m29_1"):
        for p in sorted((root / sub).glob("*.py")):
            files[f"{sub}/{p.name}"] = sha256_file(p)
    combined = sha256_text("\n".join(f"{k}:{files[k]}" for k in sorted(files)))
    return {"implementation_version": M29_1_IMPLEMENTATION_VERSION, "files": files, "combined_sha256": combined}

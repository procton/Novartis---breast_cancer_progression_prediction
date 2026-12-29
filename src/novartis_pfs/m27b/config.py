"""Locked configuration contract and shared utilities for M27B."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any, Mapping

M27B_MILESTONE = "M27B"
M27B_CANDIDATE_ID = "M27B_ECOG_INCREMENTAL_RISK_CORRECTION"
M27B_CONFIG_PATH = "configs/m27b_ecog_incremental_risk.json"
M27B_CONFIG_SCHEMA = "m27b-ecog-incremental-risk-config-v1"
M27B_CONFIG_VERSION = "1"
M27B_DATE = "2026-12-29"
M27B_STARTING_CHECKPOINT = "f7bb112c8dd1964aa1634854a57d0f712cd8da2e"
M27B_CONFIG_FILE_SHA256 = "6b3416a5e01ce9988eaa29ad3fbc4fae33b3df02e2977a9949d28364dc16a1e0"
M27B_CONFIG_CANONICAL_SHA256 = "7e47204011803447640cfc5e421af4d314db63f979421b399966260484dc2aa3"
M27B_IMPLEMENTATION_VERSION = "m27b-ecog-incremental-risk-v1"
M27B_PRIVATE_ARTIFACTS_ROOT = "artifacts/m27b"
M27B_REPORT_SCHEMA_PREFIX = "m27b-"

M3_CONFIG_PATH = "configs/m3_validation.json"
M3_CONFIG_SHA256 = "7b0e2f79eb3ceeebfeaad227ed06817479c293e5b1e790fb7838584951f40502"
M3_FOLD_MANIFEST_PATH = "reports/m3_fold_manifest.json"
M3_FOLD_MANIFEST_SHA256 = "a6828e4b6e7dd459703a67a914c08bbad2db87dccfc9e49697cecbaac672b210"
M3_ROBUSTNESS_PROTOCOL_PATH = "reports/m3_robustness_protocol.json"
M3_ROBUSTNESS_PROTOCOL_SHA256 = "ecfa32151c4813d6ca585758add7666205b833f9f6e9ae281c9b71b43410ed2d"

DEV_N = 974
DEV_EVENTS = 515
DEV_CENSORED = 459
DEV_MEMBERSHIP_SHA256 = "f99c6515f5000e2e1153e25591063e1bb707816d609e7ea617552d9610cfa122"
EXPECTED_REF_K05_P3_CLEAN_PRIMARY = 0.6521840059161509
REF_PRIMARY_ABS_TOL = 1e-10
REF_FOLD_SCORE_ABS_TOL = 1e-9
REF_PREDICTION_ABS_TOL = 1e-9

PANEL_IDS = (
    "REF_K05_P3",
    "M27B_ECOG_CHANGE",
    "M27B_ECOG_LATEST_CONTROL",
    "M27B_ECOG_NOISE_CONTROL",
)
PRIMARY_REFERENCE = "REF_K05_P3"
PRIMARY_CANDIDATE = "M27B_ECOG_CHANGE"
CONTROL_LATEST = "M27B_ECOG_LATEST_CONTROL"
CONTROL_NOISE = "M27B_ECOG_NOISE_CONTROL"
DIRECT_COMPARISONS = (
    ("M27B_ECOG_CHANGE", "REF_K05_P3"),
    ("M27B_ECOG_LATEST_CONTROL", "REF_K05_P3"),
    ("M27B_ECOG_NOISE_CONTROL", "REF_K05_P3"),
    ("M27B_ECOG_CHANGE", "M27B_ECOG_LATEST_CONTROL"),
    ("M27B_ECOG_CHANGE", "M27B_ECOG_NOISE_CONTROL"),
)

STRESS_LEVELS = ("clean", "S_ECOG_75pct", "S_ECOG_50pct", "S_ECOG_DROPOUT")
STRESS_THINNING_SEED = 3101
ECOG_NOISE_SEED = 27101
BOOTSTRAP_REPLICATES = 2000
BOOTSTRAP_SEED = 3201
BOOTSTRAP_CHUNK_SIZE = 100

B_MIN, B_MAX = 0.001, 10.0
G_MIN, G_MAX = -2.0, 2.0
PENALTY_G = 0.10
KKT_TOLERANCE = 1e-6
SLOPE_FLOOR = 0.001
CALIB_COEF_MAX = 100.0
MIN_SUPPORT_OBSERVED = 75
MIN_SUPPORT_EVENTS = 25
MIN_SUPPORT_DISTINCT_VALUES = 2

DECISION_CLEAN_DELTA_MIN = 0.001
DECISION_STRESS_DELTA_MIN = -0.002
DECISION_UNCERTAINTY_LOW = -0.002
DECISION_UNCERTAINTY_HIGH = 0.001
TARGET_RSS_GIB = 2.0
HARD_RSS_GIB = 10.0
WALL_BUDGET_SECONDS = 3600

REPORT_PATHS = (
    "reports/m27b_reference_verification.json",
    "reports/m27b_ecog_novelty_audit.json",
    "reports/m27b_ecog_support.json",
    "reports/m27b_crossfit_integrity.json",
    "reports/m27b_numerical_verification.json",
    "reports/m27b_coefficient_diagnostics.json",
    "reports/m27b_cv_results.json",
    "reports/m27b_paired_comparisons.json",
    "reports/m27b_partial_likelihood.json",
    "reports/m27b_robustness_results.json",
    "reports/m27b_complementarity.json",
    "reports/m27b_candidate_comparison.csv",
    "reports/m27b_runtime_resources.json",
    "reports/m27b_decision.json",
    "reports/M27B_ecog_incremental_risk_correction.md",
    "reports/m27b_protected_evidence.json",
)


class M27BConfigError(ValueError):
    """Invalid or mutated locked M27B configuration."""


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


def experiment_fingerprint(config_sha: str, starting_checkpoint: str = M27B_STARTING_CHECKPOINT) -> str:
    return sha256_text(f"{config_sha}|{starting_checkpoint}")


config_fingerprint = experiment_fingerprint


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


def load_m27b_config(path: str | Path = M27B_CONFIG_PATH) -> tuple[dict[str, Any], str]:
    p = Path(path)
    if not p.is_file():
        raise M27BConfigError(f"M27B config missing: {p}")
    raw = p.read_bytes()
    file_sha = sha256_bytes(raw)
    if file_sha != M27B_CONFIG_FILE_SHA256:
        raise M27BConfigError("M27B config file SHA-256 mismatch (configuration mutation guard)")
    try:
        cfg = json.loads(raw.decode("utf-8"))
    except Exception as exc:
        raise M27BConfigError(f"Invalid M27B config JSON: {exc}") from exc
    if not isinstance(cfg, dict):
        raise M27BConfigError("M27B config must be a JSON object")
    canonical_sha = sha256_bytes(compact_canonical_json(cfg).encode("utf-8"))
    if canonical_sha != M27B_CONFIG_CANONICAL_SHA256:
        raise M27BConfigError("M27B canonical config SHA-256 mismatch (configuration mutation guard)")
    if cfg.get("schema_version") != M27B_CONFIG_SCHEMA:
        raise M27BConfigError("M27B config schema mismatch")
    if str(cfg.get("config_version")) != M27B_CONFIG_VERSION:
        raise M27BConfigError("M27B config version mismatch")
    if cfg.get("milestone") != M27B_MILESTONE or cfg.get("candidate_id") != M27B_CANDIDATE_ID:
        raise M27BConfigError("M27B milestone/candidate identity mismatch")
    if cfg.get("starting_checkpoint") != M27B_STARTING_CHECKPOINT:
        raise M27BConfigError("M27B starting checkpoint mismatch")
    auth = cfg.get("authorization", {})
    for key, val in auth.items():
        if val is not True:
            raise M27BConfigError(f"M27B authorization guard must be true: {key}")
    if tuple(row["id"] for row in cfg["panel"]) != PANEL_IDS:
        raise M27BConfigError("M27B panel must contain exactly the four locked rows in order")
    if len(cfg["panel"]) != 4:
        raise M27BConfigError("M27B panel row count mismatch")
    if float(cfg["reference"]["expected_clean_primary"]) != EXPECTED_REF_K05_P3_CLEAN_PRIMARY:
        raise M27BConfigError("M27B expected reference primary mismatch")
    if tuple(cfg["panel_ids"]) != PANEL_IDS:
        raise M27BConfigError("M27B panel_ids mismatch")
    if tuple(tuple(x) for x in cfg["direct_comparisons"]) != DIRECT_COMPARISONS:
        raise M27BConfigError("M27B direct comparisons mismatch")
    if cfg["ecog_contrast"]["valid_grades"] != [0, 1, 2, 3, 4]:
        raise M27BConfigError("M27B valid ECOG grades mismatch")
    if list(cfg["ecog_contrast"]["early_window_inclusive"]) != [0.0, 30.0] or list(cfg["ecog_contrast"]["late_window_inclusive"]) != [31.0, 99.0]:
        raise M27BConfigError("M27B ECOG windows mismatch")
    if float(cfg["noise_control"]["seed"]) != ECOG_NOISE_SEED:
        raise M27BConfigError("M27B noise seed mismatch")
    if float(cfg["second_stage"]["penalty_g"]) != PENALTY_G:
        raise M27BConfigError("M27B g penalty mismatch")
    if list(cfg["second_stage"]["bounds"]["b"]) != [B_MIN, B_MAX] or list(cfg["second_stage"]["bounds"]["g"]) != [G_MIN, G_MAX]:
        raise M27BConfigError("M27B coefficient bounds mismatch")
    if float(cfg["calibration_diagnostic"]["slope_floor"]) != SLOPE_FLOOR:
        raise M27BConfigError("M27B calibration slope floor mismatch")
    if tuple(cfg["stress_protocol"]["levels"]) != STRESS_LEVELS:
        raise M27BConfigError("M27B stress levels mismatch")
    if int(cfg["bootstrap"]["replicates"]) != BOOTSTRAP_REPLICATES or int(cfg["bootstrap"]["seed"]) != BOOTSTRAP_SEED:
        raise M27BConfigError("M27B bootstrap contract mismatch")
    return cfg, file_sha


def implementation_fingerprint() -> dict[str, Any]:
    root = Path(__file__).resolve().parent
    files = {p.name: sha256_file(p) for p in sorted(root.glob("*.py"))}
    combined = sha256_text("\n".join(f"{k}:{files[k]}" for k in sorted(files)))
    return {
        "implementation_version": M27B_IMPLEMENTATION_VERSION,
        "files": files,
        "combined_sha256": combined,
    }

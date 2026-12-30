"""Locked M30 configuration, identity constants and shared utilities."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any, Mapping

M30_MILESTONE = "M30"
M30_DATE = "2026-12-30"
M30_CONFIG_PATH = "configs/m30_competitive_reconstruction.json"
M30_CONFIG_SCHEMA = "m30-competitive-reconstruction-config-v1"
M30_CONFIG_VERSION = "1"
M30_STARTING_CHECKPOINT = "da9f176ec6bbfd71c3d5efeed8471d5756550171"
M30_CONFIG_FILE_SHA256 = "8ce35b6b47892428bc3dbf41d2d110eba8d760f6a0a0d43b7cd9caf7685cb2da"
M30_CONFIG_CANONICAL_SHA256 = "cc0031c426b227e29e6e62edd454d2bb85acc7a3a4d10a9a3766d465152cef43"
M30_IMPLEMENTATION_VERSION = "m30-competitive-reconstruction-v1"
M30_PRIVATE_ARTIFACTS_ROOT = "artifacts/m30"

M30_DEV_N = 974
M30_DEV_EVENTS = 515
M30_DEV_CENSORED = 459
M30_DEV_MEMBERSHIP_SHA256 = "f99c6515f5000e2e1153e25591063e1bb707816d609e7ea617552d9610cfa122"
M30_REF_K05_P3_CLEAN_PRIMARY = 0.6521840059161509
M30_REF_K06_CLEAN_PRIMARY = 0.6537023243669238
M30_REF_PRIMARY_TOL = 1e-10
M30_REF_FOLD_TOL = 1e-9
M30_REF_PRED_TOL = 1e-10

PANEL_IDS = (
    "REF_K05_P3",
    "REF_K06",
    "RMST12_COMPACT",
    "RMST12_TRANSFER",
    "RMST12_PUBLIC_SAFE",
    "RMST12_PUBLIC_SAFE_PROBIT",
    "ENS_K05_RMST_COMPACT",
    "ENS_K05_RMST_TRANSFER",
    "ENS_K05_RMST_PUBLIC",
    "ENS_K06_RMST_COMPACT",
    "ENS_K06_RMST_TRANSFER",
    "ENS_K06_RMST_PUBLIC",
)
REF_ID_PRIMARY = "REF_K06"
REF_ID_SECONDARY = "REF_K05_P3"
REFERENCE_IDS = ("REF_K05_P3", "REF_K06")
RMST_CANDIDATE_IDS = (
    "RMST12_COMPACT", "RMST12_TRANSFER", "RMST12_PUBLIC_SAFE", "RMST12_PUBLIC_SAFE_PROBIT",
)
ENSEMBLE_IDS = (
    "ENS_K05_RMST_COMPACT", "ENS_K05_RMST_TRANSFER", "ENS_K05_RMST_PUBLIC",
    "ENS_K06_RMST_COMPACT", "ENS_K06_RMST_TRANSFER", "ENS_K06_RMST_PUBLIC",
)
ROUTE_C_ELIGIBLE_IDS = ENSEMBLE_IDS
CANDIDATE_IDS = RMST_CANDIDATE_IDS + ENSEMBLE_IDS
# For each ensemble: (reference, component, representation key used by worker)
ENSEMBLE_DEFINITION = {
    "ENS_K05_RMST_COMPACT": ("REF_K05_P3", "RMST12_COMPACT", "F1_COMPACT"),
    "ENS_K05_RMST_TRANSFER": ("REF_K05_P3", "RMST12_TRANSFER", "F2_SHARED_TRANSFER"),
    "ENS_K05_RMST_PUBLIC": ("REF_K05_P3", "RMST12_PUBLIC_SAFE", "F3_PUBLIC_REFERENCE_SAFE"),
    "ENS_K06_RMST_COMPACT": ("REF_K06", "RMST12_COMPACT", "F1_COMPACT"),
    "ENS_K06_RMST_TRANSFER": ("REF_K06", "RMST12_TRANSFER", "F2_SHARED_TRANSFER"),
    "ENS_K06_RMST_PUBLIC": ("REF_K06", "RMST12_PUBLIC_SAFE", "F3_PUBLIC_REFERENCE_SAFE"),
}
COMPONENT_TO_REPRESENTATION = {
    "RMST12_COMPACT": "F1_COMPACT",
    "RMST12_TRANSFER": "F2_SHARED_TRANSFER",
    "RMST12_PUBLIC_SAFE": "F3_PUBLIC_REFERENCE_SAFE",
    "RMST12_PUBLIC_SAFE_PROBIT": "F3_PUBLIC_REFERENCE_SAFE",
}
REPRESENTATION_NAMES = ("F1_COMPACT", "F2_SHARED_TRANSFER", "F3_PUBLIC_REFERENCE_SAFE")

STRESS_STATES = (
    "clean",
    "S01", "S02_75pct", "S02_50pct", "S04", "S05a_ecg_absent",
    "S05b_qol_absent", "S05c_ecg_and_qol_absent", "S05d_longitudinal_absent",
    "S05e_prior_history_absent", "S03_input_ablation",
    "K01_S_ECOG_DROPOUT", "K01_S_ECOG_BASELINE_ONLY", "K01_S_ECOG_FOLLOWUP_ONLY",
    "M12C_S_TOX_DETAIL_UNAVAILABLE", "M12C_S_TOXICITY_ABSENT",
    "M12C_S_MH_DETAIL_ABSENT", "M12C_S_CM_DETAIL_ABSENT",
    "M12C_S_PRIOR_SEQUENCE_DEGRADED", "M12C_S_PRIOR_MODALITIES_UNAVAILABLE",
    "SCHED_28D_CADENCE", "SCHED_56D_CADENCE", "SCHED_EARLY_FOLLOWUP_RETAINED",
    "SCHED_LATE_FOLLOWUP_RETAINED", "SCHED_ONE_FOLLOWUP_PER_TABLE_MODALITY",
    "SCHED_MISSING_LATE_FOLLOWUP", "SCHED_COMPLETE_QOL_DROPOUT",
    "M21_S_RECEPTOR_UNKNOWN", "M21_S_METASTATIC_UNKNOWN",
    "M21_S_THERAPY_UNKNOWN", "M21_S_STAGE_HISTORY_UNKNOWN",
    "T01_CTC_DETAIL_ABSENT", "T02_SAE_DETAIL_ABSENT", "T03_SOC_ONLY",
    "T04_HLG_ONLY", "T05_RARE_DETAIL_PRUNED", "T06_DETERMINISTIC_DETAIL_THINNING",
    "HO01_HISTORICAL_TIMING_UNCERTAINTY", "HO02_COMBINED_TEMPORAL_UNCERTAINTY",
    "HO03_EARLY_OBSERVATION_CONCENTRATION", "HO04_LATE_OBSERVATION_CONCENTRATION",
    "HO05_SIMPLIFIED_TRIAL_LIKE_DOCUMENTATION", "HO06_SPARSE_FOLLOWUP_COMBINATION",
    "HO07_TOXICITY_LONGITUDINAL_REDUCTION", "HO08_EARLY_HISTORY_MODALITY_DISRUPTION",
)
assert len(STRESS_STATES) == 45
FROZEN_13 = (
    "S01", "S02_75pct", "S02_50pct", "S04", "S05a_ecg_absent",
    "S05b_qol_absent", "S05c_ecg_and_qol_absent", "S05d_longitudinal_absent",
    "S05e_prior_history_absent", "S03_input_ablation",
    "K01_S_ECOG_DROPOUT", "K01_S_ECOG_BASELINE_ONLY", "K01_S_ECOG_FOLLOWUP_ONLY",
)
SCHEDULE_7 = (
    "SCHED_28D_CADENCE", "SCHED_56D_CADENCE", "SCHED_EARLY_FOLLOWUP_RETAINED",
    "SCHED_LATE_FOLLOWUP_RETAINED", "SCHED_ONE_FOLLOWUP_PER_TABLE_MODALITY",
    "SCHED_MISSING_LATE_FOLLOWUP", "SCHED_COMPLETE_QOL_DROPOUT",
)
M12C_6 = (
    "M12C_S_TOX_DETAIL_UNAVAILABLE", "M12C_S_TOXICITY_ABSENT",
    "M12C_S_MH_DETAIL_ABSENT", "M12C_S_CM_DETAIL_ABSENT",
    "M12C_S_PRIOR_SEQUENCE_DEGRADED", "M12C_S_PRIOR_MODALITIES_UNAVAILABLE",
)
M21_4 = (
    "M21_S_RECEPTOR_UNKNOWN", "M21_S_METASTATIC_UNKNOWN",
    "M21_S_THERAPY_UNKNOWN", "M21_S_STAGE_HISTORY_UNKNOWN",
)
M22_TOX_6 = (
    "T01_CTC_DETAIL_ABSENT", "T02_SAE_DETAIL_ABSENT", "T03_SOC_ONLY",
    "T04_HLG_ONLY", "T05_RARE_DETAIL_PRUNED", "T06_DETERMINISTIC_DETAIL_THINNING",
)
HO_8 = (
    "HO01_HISTORICAL_TIMING_UNCERTAINTY", "HO02_COMBINED_TEMPORAL_UNCERTAINTY",
    "HO03_EARLY_OBSERVATION_CONCENTRATION", "HO04_LATE_OBSERVATION_CONCENTRATION",
    "HO05_SIMPLIFIED_TRIAL_LIKE_DOCUMENTATION", "HO06_SPARSE_FOLLOWUP_COMBINATION",
    "HO07_TOXICITY_LONGITUDINAL_REDUCTION", "HO08_EARLY_HISTORY_MODALITY_DISRUPTION",
)
TRANSFER_PROXY_8 = (
    "S05c_ecg_and_qol_absent",
    "S05d_longitudinal_absent",
    "S05e_prior_history_absent",
    "M12C_S_TOXICITY_ABSENT",
    "HO05_SIMPLIFIED_TRIAL_LIKE_DOCUMENTATION",
    "HO06_SPARSE_FOLLOWUP_COMBINATION",
    "HO07_TOXICITY_LONGITUDINAL_REDUCTION",
    "HO08_EARLY_HISTORY_MODALITY_DISRUPTION",
)
TREATMENT_ABLATION_SCENARIO = "M30_TREATMENT_ABLATION"
WORKER_SCENARIOS = STRESS_STATES + (TREATMENT_ABLATION_SCENARIO,)

BOOTSTRAP_REPLICATES = 2000
BOOTSTRAP_SEED = 3201
BOOTSTRAP_CHUNK_SIZE = 100

ROUTE_A = {
    "clean_delta_vs_k06_min": 0.002,
    "positive_repeat_delta_min": 2,
    "nonnegative_folds_min": 9,
    "mean_transfer_proxy_delta_min": 0.0,
    "worst_frozen_delta_min": -0.003,
    "mean_schedule_delta_min": -0.002,
}
ROUTE_B = {
    "clean_delta_vs_k06_min": -0.0015,
    "mean_transfer_proxy_delta_min": 0.003,
    "worst_frozen_delta_min": 0.0,
    "mean_schedule_delta_min": 0.0,
    "positive_transfer_proxy_repeat_delta_min": 2,
}
ROUTE_C = {
    "clean_delta_vs_k06_min": 0.001,
    "positive_repeat_delta_min": 3,
    "mean_transfer_proxy_delta_min": 0.001,
    "worst_frozen_delta_min": -0.002,
    "require_positive_net_equivalent_pair_improvement": True,
    "independent_component_disagreement_vs_k06_min": 0.05,
}
STATUS_COMPETITIVE = "M30_COMPETITIVE_CANDIDATE_IDENTIFIED"
STATUS_MULTIPLE = "M30_MULTIPLE_COMPETITIVE_CANDIDATES_IDENTIFIED"
STATUS_COMPLEMENTARY = "M30_COMPLEMENTARY_SIGNAL_REQUIRES_ARCHITECT_REVIEW"
STATUS_NONE = "M30_NO_COMPETITIVE_CANDIDATE_IDENTIFIED"
STATUS_PARTIAL = "M30_PARTIAL_CAMPAIGN_RESUMABLE"
STATUS_BLOCKED = "M30_BLOCKED_METHODOLOGICAL_OR_RUNTIME_INCOMPATIBILITY"
ALL_STATUSES = (
    STATUS_COMPETITIVE, STATUS_MULTIPLE, STATUS_COMPLEMENTARY,
    STATUS_NONE, STATUS_PARTIAL, STATUS_BLOCKED,
)
REPORT_PATHS = (
    "reports/M30_competitive_reference_reconstruction.md",
    "reports/m30_public_notebook_inventory.json",
    "reports/m30_public_methodology_audit.json",
    "reports/m30_methodology_difference_matrix.csv",
    "reports/m30_feature_manifest.json",
    "reports/m30_rmst_numerical_verification.json",
    "reports/m30_reference_verification.json",
    "reports/m30_cv_results.json",
    "reports/m30_candidate_comparison.csv",
    "reports/m30_paired_comparisons.json",
    "reports/m30_robustness_results.json",
    "reports/m30_transfer_proxy_results.json",
    "reports/m30_complementarity.json",
    "reports/m30_component_diagnostics.json",
    "reports/m30_runtime_resources.json",
    "reports/m30_protected_evidence.json",
    "reports/m30_decision.json",
)
WALL_BUDGET_SECONDS = 7200
TARGET_RSS_GIB = 2.0
HARD_RSS_GIB = 10.0
MAX_CPU_THREADS = 4
RMST_WORKER_PYTHON = "experiments/local/m8a/venv/bin/python"


class M30ConfigError(ValueError):
    """Invalid or mutated locked M30 configuration."""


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


def experiment_fingerprint(config_sha: str) -> str:
    return sha256_text(f"{config_sha}|{M30_STARTING_CHECKPOINT}")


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


def load_m30_config(path: str | Path = M30_CONFIG_PATH) -> tuple[dict[str, Any], str]:
    p = Path(path)
    if not p.is_file():
        raise M30ConfigError(f"M30 config missing: {p}")
    raw = p.read_bytes()
    file_sha = sha256_bytes(raw)
    if file_sha != M30_CONFIG_FILE_SHA256:
        raise M30ConfigError("M30 config file SHA-256 mismatch (mutation guard)")
    try:
        cfg = json.loads(raw.decode("utf-8"))
    except Exception as exc:
        raise M30ConfigError(f"Invalid M30 config JSON: {exc}") from exc
    if not isinstance(cfg, dict):
        raise M30ConfigError("M30 config must be a JSON object")
    canonical_sha = sha256_bytes(compact_canonical_json(cfg).encode("utf-8"))
    if canonical_sha != M30_CONFIG_CANONICAL_SHA256:
        raise M30ConfigError("M30 canonical config SHA-256 mismatch (mutation guard)")
    for k, expected in (
        ("schema_version", M30_CONFIG_SCHEMA),
        ("config_version", M30_CONFIG_VERSION),
        ("milestone", M30_MILESTONE),
        ("starting_checkpoint", M30_STARTING_CHECKPOINT),
    ):
        if str(cfg.get(k)) != str(expected):
            raise M30ConfigError(f"M30 config identity mismatch: {k}")
    for k, v in cfg.get("authorization", {}).items():
        if isinstance(v, bool) and v is not True:
            raise M30ConfigError(f"M30 authorization guard must be true: {k}")
    if int(cfg.get("authorization", {}).get("max_cpu_threads", 0)) != MAX_CPU_THREADS:
        raise M30ConfigError("M30 authorization CPU thread limit mismatch")
    if tuple(cfg.get("candidate_panel_ids", [])) != PANEL_IDS:
        raise M30ConfigError("M30 panel IDs mismatch")
    if tuple(cfg.get("validation_protocol", {}).get("stress_states", [])) != STRESS_STATES:
        raise M30ConfigError("M30 stress states mismatch")
    if tuple(cfg.get("artifact_schemas", {}).get("required_reports", [])) != REPORT_PATHS:
        raise M30ConfigError("M30 required report paths mismatch")
    if float(cfg.get("resource_limits", {}).get("campaign_wall_budget_seconds", 0)) != WALL_BUDGET_SECONDS:
        raise M30ConfigError("M30 wall budget mismatch")
    if float(cfg.get("resource_limits", {}).get("max_cpu_threads", 0)) != MAX_CPU_THREADS:
        raise M30ConfigError("M30 CPU thread budget mismatch")
    if int(cfg.get("bootstrap", {}).get("replicates", 0)) != BOOTSTRAP_REPLICATES or int(cfg.get("bootstrap", {}).get("seed", 0)) != BOOTSTRAP_SEED:
        raise M30ConfigError("M30 bootstrap contract mismatch")
    if cfg.get("reference_expected_primaries") != {
        "REF_K05_P3": M30_REF_K05_P3_CLEAN_PRIMARY,
        "REF_K06": M30_REF_K06_CLEAN_PRIMARY,
    }:
        raise M30ConfigError("M30 expected reference primaries mismatch")
    return cfg, file_sha


def implementation_fingerprint() -> dict[str, Any]:
    root = Path(__file__).resolve().parents[1]
    files: dict[str, str] = {}
    for p in sorted((root / "m30").glob("*.py")):
        files[f"m30/{p.name}"] = sha256_file(p)
    combined = sha256_text("\n".join(f"{k}:{files[k]}" for k in sorted(files)))
    return {
        "implementation_version": M30_IMPLEMENTATION_VERSION,
        "files": files,
        "combined_sha256": combined,
    }


def panel_role_map() -> dict[str, str]:
    return {
        "REF_K05_P3": "reference",
        "REF_K06": "primary_reference",
        "RMST12_COMPACT": "standalone_candidate",
        "RMST12_TRANSFER": "standalone_candidate",
        "RMST12_PUBLIC_SAFE": "standalone_candidate",
        "RMST12_PUBLIC_SAFE_PROBIT": "aggregation_diagnostic",
        "ENS_K05_RMST_COMPACT": "fixed_complementary_ensemble",
        "ENS_K05_RMST_TRANSFER": "fixed_complementary_ensemble",
        "ENS_K05_RMST_PUBLIC": "fixed_complementary_ensemble",
        "ENS_K06_RMST_COMPACT": "fixed_complementary_ensemble",
        "ENS_K06_RMST_TRANSFER": "fixed_complementary_ensemble",
        "ENS_K06_RMST_PUBLIC": "fixed_complementary_ensemble",
    }

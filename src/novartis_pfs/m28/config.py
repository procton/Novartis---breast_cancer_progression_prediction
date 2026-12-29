"""Locked configuration contract and shared utilities for M28."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any, Mapping

M28_MILESTONE = "M28"
M28_CANDIDATE_ID = "M28_KNOWLEDGE_DISTILLATION_SURVIVAL"
M28_CONFIG_PATH = "configs/m28_knowledge_distillation.json"
M28_CONFIG_SCHEMA = "m28-knowledge-distillation-config-v1"
M28_CONFIG_VERSION = "1"
M28_DATE = "2026-12-29"
M28_STARTING_CHECKPOINT = "5f3321ca55b418a396e32f2ebc1107d14a4458e9"
M28_CONFIG_FILE_SHA256 = "bbbd446066f2d3843976496ba20c2be5eeca9c5c5459a56fcbd1a28b33daee10"
M28_CONFIG_CANONICAL_SHA256 = "056839dae36f954d1ce927699a18d2720a6a011ca642783a8447a5f052ee2af8"
M28_IMPLEMENTATION_VERSION = "m28-knowledge-distillation-survival-v1"
M28_PRIVATE_ARTIFACTS_ROOT = "artifacts/m28"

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
EXPECTED_REF_PRIMARY = 0.6521840059161509
REF_PRIMARY_TOL = 1e-10
REF_FOLD_TOL = 1e-9
REF_PRED_TOL = 1e-9

PANEL_IDS = (
    "REF_K05_P3",
    "CTRL_COMPACT_SUPERVISED",
    "CTRL_CONVENTIONAL_ENSEMBLE",
    "M28_D1_PURE_DISTILLATION",
    "M28_D2_HYBRID_STUDENT",
    "M28_D3_TEACHER_DISTILLED",
    "M28_D4_TEACHER_HYBRID",
)
CONTROL_IDS = ("CTRL_COMPACT_SUPERVISED", "CTRL_CONVENTIONAL_ENSEMBLE")
ELIGIBLE_IDS = (
    "M28_D1_PURE_DISTILLATION",
    "M28_D2_HYBRID_STUDENT",
    "M28_D3_TEACHER_DISTILLED",
    "M28_D4_TEACHER_HYBRID",
)
DIAGNOSTIC_TEACHER_ID = "NORMALIZED_TEACHER_DIAGNOSTIC"
MATCHED_CONTROL_MAP = {
    "M28_D1_PURE_DISTILLATION": "CTRL_COMPACT_SUPERVISED",
    "M28_D2_HYBRID_STUDENT": "CTRL_COMPACT_SUPERVISED",
    "M28_D3_TEACHER_DISTILLED": "CTRL_CONVENTIONAL_ENSEMBLE",
    "M28_D4_TEACHER_HYBRID": "CTRL_CONVENTIONAL_ENSEMBLE",
}
PRIMARY_MATCHED_COMPARISONS = tuple(MATCHED_CONTROL_MAP.items())
ALL_VS_REF = tuple((c, "REF_K05_P3") for c in ELIGIBLE_IDS)
ADDITIONAL_COMPARISONS = (
    ("M28_D1_PURE_DISTILLATION", "M28_D2_HYBRID_STUDENT"),
    ("M28_D3_TEACHER_DISTILLED", "M28_D4_TEACHER_HYBRID"),
    (DIAGNOSTIC_TEACHER_ID, "REF_K05_P3"),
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
DUPLICATE_EFFECTIVE_EXCLUSIONS = (
    "M12C_S_PRIOR_MODALITIES_UNAVAILABLE",
    "SCHED_COMPLETE_QOL_DROPOUT",
)
FROZEN_SCENARIOS = (
    "S01", "S02_75pct", "S02_50pct", "S04", "S05a_ecg_absent",
    "S05b_qol_absent", "S05c_ecg_and_qol_absent", "S05d_longitudinal_absent",
    "S05e_prior_history_absent", "S03_input_ablation",
    "K01_S_ECOG_DROPOUT", "K01_S_ECOG_BASELINE_ONLY", "K01_S_ECOG_FOLLOWUP_ONLY",
)
SCHEDULE_SCENARIOS = (
    "SCHED_28D_CADENCE", "SCHED_56D_CADENCE", "SCHED_EARLY_FOLLOWUP_RETAINED",
    "SCHED_LATE_FOLLOWUP_RETAINED", "SCHED_ONE_FOLLOWUP_PER_TABLE_MODALITY",
    "SCHED_MISSING_LATE_FOLLOWUP", "SCHED_COMPLETE_QOL_DROPOUT",
)
M12C_SCENARIOS = (
    "M12C_S_TOX_DETAIL_UNAVAILABLE", "M12C_S_TOXICITY_ABSENT",
    "M12C_S_MH_DETAIL_ABSENT", "M12C_S_CM_DETAIL_ABSENT",
    "M12C_S_PRIOR_SEQUENCE_DEGRADED", "M12C_S_PRIOR_MODALITIES_UNAVAILABLE",
)
M21_SCENARIOS = (
    "M21_S_RECEPTOR_UNKNOWN", "M21_S_METASTATIC_UNKNOWN",
    "M21_S_THERAPY_UNKNOWN", "M21_S_STAGE_HISTORY_UNKNOWN",
)
M22_TOX_SCENARIOS = (
    "T01_CTC_DETAIL_ABSENT", "T02_SAE_DETAIL_ABSENT", "T03_SOC_ONLY",
    "T04_HLG_ONLY", "T05_RARE_DETAIL_PRUNED", "T06_DETERMINISTIC_DETAIL_THINNING",
)
HO_SCENARIOS = (
    "HO01_HISTORICAL_TIMING_UNCERTAINTY",
    "HO02_COMBINED_TEMPORAL_UNCERTAINTY",
    "HO03_EARLY_OBSERVATION_CONCENTRATION",
    "HO04_LATE_OBSERVATION_CONCENTRATION",
    "HO05_SIMPLIFIED_TRIAL_LIKE_DOCUMENTATION",
    "HO06_SPARSE_FOLLOWUP_COMBINATION",
    "HO07_TOXICITY_LONGITUDINAL_REDUCTION",
    "HO08_EARLY_HISTORY_MODALITY_DISRUPTION",
)
HISTORICAL_36 = FROZEN_SCENARIOS + M12C_SCENARIOS + SCHEDULE_SCENARIOS + M21_SCENARIOS + M22_TOX_SCENARIOS
ALL_44 = HISTORICAL_36 + HO_SCENARIOS
STRESS_STATES = ("clean",) + ALL_44
assert len(FROZEN_SCENARIOS) == 13 and len(SCHEDULE_SCENARIOS) == 7
assert len(M12C_SCENARIOS) == 6 and len(M21_SCENARIOS) == 4
assert len(M22_TOX_SCENARIOS) == 6 and len(HO_SCENARIOS) == 8
assert len(HISTORICAL_36) == 36 and len(ALL_44) == 44

BOOTSTRAP_REPLICATES = 2000
BOOTSTRAP_SEED = 3201
BOOTSTRAP_CHUNK_SIZE = 100
STUDENT_SEED = 2801
ROUTE_A = {
    "clean_delta_vs_ref_min": 0.001,
    "positive_clean_repeat_deltas_min": 2,
    "mean_transfer_proxy_delta_vs_ref_min": -0.001,
    "worst_frozen_delta_vs_ref_min": -0.003,
    "mean_schedule_delta_vs_ref_min": -0.002,
    "positive_clean_delta_vs_matched_control": True,
}
ROUTE_B = {
    "clean_delta_vs_ref_min": -0.003,
    "mean_transfer_proxy_delta_vs_ref_min": 0.003,
    "positive_mean_transfer_proxy_repeat_deltas_min": 2,
    "positive_transfer_proxy_scenario_delta_count_min": 5,
    "worst_transfer_proxy_delta_vs_ref_min": -0.001,
    "worst_frozen_delta_vs_ref_min": -0.003,
    "mean_schedule_delta_vs_ref_min": -0.002,
    "positive_mean_transfer_proxy_delta_vs_matched_control": True,
    "clean_comparable_pair_ranking_disagreement_vs_ref_min": 0.02,
}
M28_FINAL_STATUSES = (
    "M28_CLEAN_COMPETITIVE_CANDIDATE_IDENTIFIED",
    "M28_TRANSFER_ROBUST_CANDIDATE_IDENTIFIED",
    "M28_MULTIPLE_COMPETITIVE_CANDIDATES_IDENTIFIED",
    "M28_DIAGNOSTIC_IMPROVEMENT_ONLY",
    "M28_NO_COMPETITIVE_CANDIDATE_IDENTIFIED",
    "M28_INCOMPLETE_TECHNICAL_OR_INTEGRITY_FAILURE",
)
REPORT_PATHS = (
    "reports/m28_novelty_audit.json",
    "reports/m28_reference_verification.json",
    "reports/m28_teacher_crossfit.json",
    "reports/m28_feature_contract.json",
    "reports/m28_student_fidelity.json",
    "reports/m28_numerical_verification.json",
    "reports/m28_cv_results.json",
    "reports/m28_paired_comparisons.json",
    "reports/m28_robustness_results.json",
    "reports/m28_transfer_proxy_results.json",
    "reports/m28_complementarity.json",
    "reports/m28_candidate_comparison.csv",
    "reports/m28_runtime_resources.json",
    "reports/m28_decision.json",
    "reports/M28_knowledge_distillation_survival.md",
    "reports/m28_protected_evidence.json",
)
WALL_BUDGET_SECONDS = 3600
TARGET_RSS_GIB = 2.0
HARD_RSS_GIB = 10.0


class M28ConfigError(ValueError):
    """Invalid or mutated locked M28 configuration."""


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


def experiment_fingerprint(config_sha: str, starting_checkpoint: str = M28_STARTING_CHECKPOINT) -> str:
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


def load_m28_config(path: str | Path = M28_CONFIG_PATH) -> tuple[dict[str, Any], str]:
    p = Path(path)
    if not p.is_file():
        raise M28ConfigError(f"M28 config missing: {p}")
    raw = p.read_bytes()
    file_sha = sha256_bytes(raw)
    if file_sha != M28_CONFIG_FILE_SHA256:
        raise M28ConfigError("M28 config file SHA-256 mismatch (mutation guard)")
    try:
        cfg = json.loads(raw.decode("utf-8"))
    except Exception as exc:
        raise M28ConfigError(f"Invalid M28 config JSON: {exc}") from exc
    if not isinstance(cfg, dict):
        raise M28ConfigError("M28 config must be a JSON object")
    canonical_sha = sha256_bytes(compact_canonical_json(cfg).encode("utf-8"))
    if canonical_sha != M28_CONFIG_CANONICAL_SHA256:
        raise M28ConfigError("M28 canonical config SHA-256 mismatch (mutation guard)")
    checks = {
        "schema_version": M28_CONFIG_SCHEMA,
        "config_version": M28_CONFIG_VERSION,
        "milestone": M28_MILESTONE,
        "candidate_id": M28_CANDIDATE_ID,
        "starting_checkpoint": M28_STARTING_CHECKPOINT,
    }
    for k, v in checks.items():
        if str(cfg.get(k)) != str(v):
            raise M28ConfigError(f"M28 config identity mismatch: {k}")
    for k, v in cfg.get("authorization", {}).items():
        if v is not True:
            raise M28ConfigError(f"M28 authorization guard must be true: {k}")
    if tuple(cfg["panel_ids"]) != PANEL_IDS or len(cfg["panel"]) != 7:
        raise M28ConfigError("M28 seven-row panel identity mismatch")
    if [p["id"] for p in cfg["panel"]] != list(PANEL_IDS):
        raise M28ConfigError("M28 panel order mismatch")
    if tuple(cfg["matched_control_map"].items()) != PRIMARY_MATCHED_COMPARISONS:
        raise M28ConfigError("M28 matched control map mismatch")
    if tuple(cfg["scenario_groups"]["all_44_stresses"]) != ALL_44:
        raise M28ConfigError("M28 all-44 scenario list mismatch")
    if tuple(cfg["scenario_groups"]["historical_36"]) != HISTORICAL_36:
        raise M28ConfigError("M28 historical-36 scenario list mismatch")
    if tuple(cfg["scenario_groups"]["frozen_robustness_13"]) != FROZEN_SCENARIOS:
        raise M28ConfigError("M28 frozen-13 scenario list mismatch")
    if tuple(cfg["scenario_groups"]["schedule_7"]) != SCHEDULE_SCENARIOS:
        raise M28ConfigError("M28 schedule-7 scenario list mismatch")
    if tuple(cfg["scenario_groups"]["m12c_feature_block_6"]) != M12C_SCENARIOS:
        raise M28ConfigError("M28 M12C-6 scenario list mismatch")
    if tuple(cfg["scenario_groups"]["m21_representation_4"]) != M21_SCENARIOS:
        raise M28ConfigError("M28 M21-4 scenario list mismatch")
    if tuple(cfg["scenario_groups"]["m22_toxicity_6"]) != M22_TOX_SCENARIOS:
        raise M28ConfigError("M28 M22-6 scenario list mismatch")
    if tuple(cfg["scenario_groups"]["m24b_heldout_shift_8"]) != HO_SCENARIOS:
        raise M28ConfigError("M28 HO-8 scenario list mismatch")
    if tuple(cfg["scenario_groups"]["transfer_proxy_primary_8"]) != TRANSFER_PROXY_8:
        raise M28ConfigError("M28 transfer-proxy scenario list mismatch")
    if tuple(cfg["scenario_groups"]["duplicate_effective_exclusions"]) != DUPLICATE_EFFECTIVE_EXCLUSIONS:
        raise M28ConfigError("M28 duplicate exclusion list mismatch")
    if int(cfg["bootstrap"]["replicates"]) != BOOTSTRAP_REPLICATES or int(cfg["bootstrap"]["seed"]) != BOOTSTRAP_SEED:
        raise M28ConfigError("M28 bootstrap contract mismatch")
    if cfg["decision_rules"]["route_a_clean_predictive_improvement"] != ROUTE_A:
        raise M28ConfigError("M28 Route A contract mismatch")
    if cfg["decision_rules"]["route_b_transfer_robustness_opportunity"] != ROUTE_B:
        raise M28ConfigError("M28 Route B contract mismatch")
    return cfg, file_sha


def implementation_fingerprint() -> dict[str, Any]:
    root = Path(__file__).resolve().parent
    files = {p.name: sha256_file(p) for p in sorted(root.glob("*.py"))}
    combined = sha256_text("\n".join(f"{k}:{files[k]}" for k in sorted(files)))
    return {"implementation_version": M28_IMPLEMENTATION_VERSION, "files": files, "combined_sha256": combined}

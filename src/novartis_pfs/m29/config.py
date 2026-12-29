"""Locked M29 configuration contract and shared utilities."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any, Mapping

M29_MILESTONE = "M29"
M29_CANDIDATE_ID = "M29_TREATMENT_CONDITIONAL_SURVIVAL"
M29_CONFIG_PATH = "configs/m29_treatment_conditional_survival.json"
M29_CONFIG_SCHEMA = "m29-treatment-conditional-survival-config-v1"
M29_CONFIG_VERSION = "1"
M29_DATE = "2026-12-29"
M29_STARTING_CHECKPOINT = "6956e0660b2f495fb458391b8ec719f096624bc4"
M29_CONFIG_FILE_SHA256 = "8a13de225847b15404646e2ed57b8949b25dd0c59ad4a65b4a66f5f5592145ef"
M29_CONFIG_CANONICAL_SHA256 = "4d65ab35896b3609a5e154a4e3defdc48d9fcb97be1492f6b32083fc8ea0aebe"
M29_IMPLEMENTATION_VERSION = "m29-treatment-conditional-survival-v1"
M29_PRIVATE_ARTIFACTS_ROOT = "artifacts/m29"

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
    "T01_DIRECT_BASELINE_THERAPY_ABLATION",
    "T02_COMPLETE_BASELINE_THERAPY_ABLATION",
    "T03_TREATMENT_STRATIFIED_COX",
    "T04_WITHIN_TREATMENT_RANKING",
    "T05_TEACHER_NEUTRAL_ENSEMBLE",
    "T06_NEUTRAL_CONDITIONAL_ENSEMBLE",
    "CTRL_UNSTRATIFIED_NEUTRAL_COX",
)
AB_ELIGIBLE_IDS = (
    "T01_DIRECT_BASELINE_THERAPY_ABLATION",
    "T02_COMPLETE_BASELINE_THERAPY_ABLATION",
    "T03_TREATMENT_STRATIFIED_COX",
    "T04_WITHIN_TREATMENT_RANKING",
    "T05_TEACHER_NEUTRAL_ENSEMBLE",
    "T06_NEUTRAL_CONDITIONAL_ENSEMBLE",
)
ROUTE_C_ELIGIBLE_IDS = (
    "T02_COMPLETE_BASELINE_THERAPY_ABLATION",
    "T03_TREATMENT_STRATIFIED_COX",
    "T04_WITHIN_TREATMENT_RANKING",
    "T06_NEUTRAL_CONDITIONAL_ENSEMBLE",
)
CONTROL_IDS = ("CTRL_UNSTRATIFIED_NEUTRAL_COX",)
DIAGNOSTIC_COMPONENT_IDS = (
    "T02_C7_NEUTRAL_COMPONENT",
    "TREATMENT_ONLY_COX_DIAGNOSTIC",
    "REGIME_ONLY_SHRINKAGE_DIAGNOSTIC",
)
T01_ID = "T01_DIRECT_BASELINE_THERAPY_ABLATION"
T02_ID = "T02_COMPLETE_BASELINE_THERAPY_ABLATION"
T03_ID = "T03_TREATMENT_STRATIFIED_COX"
T04_ID = "T04_WITHIN_TREATMENT_RANKING"
T05_ID = "T05_TEACHER_NEUTRAL_ENSEMBLE"
T06_ID = "T06_NEUTRAL_CONDITIONAL_ENSEMBLE"
CTRL_ID = "CTRL_UNSTRATIFIED_NEUTRAL_COX"
REF_ID = "REF_K05_P3"
T02_C7_ID = "T02_C7_NEUTRAL_COMPONENT"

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
assert len(ALL_44) == 44 and len(STRESS_STATES) == 45

BOOTSTRAP_REPLICATES = 2000
BOOTSTRAP_SEED = 3201
BOOTSTRAP_CHUNK_SIZE = 100
PERMUTATIONS_PER_FOLD = 10
PERMUTATION_SEED = 2901
CONSTRAINED_MIN_STRATUM_SIZE = 10
TREATMENT_INDICATORS = ("THERAPY1", "THERAPY2", "THERAPY3", "THERAPY4")
TREATMENT_ALL = ("THERAPY1", "THERAPY2", "THERAPY3", "THERAPY4", "THERAPY5")
DIRECT_THERAPY_FEATURES = (
    "therapy_class_serd", "therapy_class_nsai", "therapy_class_sai", "therapy_class_chemotherapy",
)
DERIVED_THERAPY_FEATURES = ("therapy_class_count",)
CATEGORICAL_FAMILY_T = DIRECT_THERAPY_FEATURES
T01_REMOVED_TRANSFER = DIRECT_THERAPY_FEATURES
T02_REMOVED_TRANSFER = DIRECT_THERAPY_FEATURES + DERIVED_THERAPY_FEATURES
INCOMPLETE_REGIME = "INCOMPLETE"
SUPPORT_MIN_PATIENTS = 40
SUPPORT_MIN_EVENTS = 15
MIN_WITHIN_PAIR_FRACTION = 0.20
LORO_MIN_REGIME_PATIENTS = 40
LORO_MIN_REGIME_EVENTS = 15
LORO_MIN_REMAINING_PATIENTS = 400
LORO_MIN_REMAINING_EVENTS = 150
LORO_MIN_VALIDATION_PATIENTS = 10
LORO_MIN_VALIDATION_PAIRS = 10

ROUTE_A = {
    "clean_delta_vs_ref_min": 0.001,
    "positive_clean_repeat_deltas_min": 2,
    "mean_transfer_proxy_delta_vs_ref_min": -0.001,
    "worst_frozen_delta_vs_ref_min": -0.003,
    "mean_schedule_delta_vs_ref_min": -0.002,
}
ROUTE_B = {
    "clean_delta_vs_ref_min": -0.003,
    "mean_transfer_proxy_delta_vs_ref_min": 0.003,
    "positive_transfer_proxy_repeat_deltas_min": 2,
    "positive_transfer_proxy_scenario_delta_count_min": 5,
    "worst_frozen_delta_vs_ref_min": -0.003,
    "mean_schedule_delta_vs_ref_min": -0.002,
    "clean_comparable_pair_ranking_disagreement_vs_ref_min": 0.02,
}
ROUTE_C = {
    "clean_delta_vs_ref_min": -0.005,
    "within_treatment_delta_vs_ref_min": 0.002,
    "positive_within_treatment_repeat_deltas_min": 2,
    "leave_one_regime_out_macro_delta_vs_ref_min": 0.005,
    "positive_leave_one_regime_out_repeat_deltas_min": 2,
    "min_adequately_evaluated_target_regimes_across_all_three_repeats": 2,
    "mean_transfer_proxy_delta_vs_ref_min": -0.002,
    "worst_frozen_delta_vs_ref_min": -0.005,
    "clean_comparable_pair_ranking_disagreement_vs_ref_min": 0.02,
    "exact_treatment_only_inference_invariance": True,
}
ROUTE_C_ELIGIBLE = set(ROUTE_C_ELIGIBLE_IDS)

REPORT_PATHS = (
    "reports/m29_novelty_audit.json",
    "reports/m29_treatment_lineage.json",
    "reports/m29_treatment_support.json",
    "reports/m29_reference_verification.json",
    "reports/m29_pair_decomposition.json",
    "reports/m29_treatment_sensitivity.json",
    "reports/m29_progression_decision.json",
    "reports/m29_numerical_verification.json",
    "reports/m29_cv_results.json",
    "reports/m29_regime_transfer.json",
    "reports/m29_robustness_results.json",
    "reports/m29_paired_comparisons.json",
    "reports/m29_complementarity.json",
    "reports/m29_candidate_comparison.csv",
    "reports/m29_k06_feasibility.json",
    "reports/m29_runtime_resources.json",
    "reports/m29_decision.json",
    "reports/M29_treatment_conditional_survival.md",
    "reports/m29_protected_evidence.json",
)
WALL_BUDGET_SECONDS = 5400
TARGET_RSS_GIB = 2.0
HARD_RSS_GIB = 10.0


class M29ConfigError(ValueError):
    """Invalid or mutated locked M29 configuration."""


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


def experiment_fingerprint(config_sha: str, starting_checkpoint: str = M29_STARTING_CHECKPOINT) -> str:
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


def load_m29_config(path: str | Path = M29_CONFIG_PATH) -> tuple[dict[str, Any], str]:
    p = Path(path)
    if not p.is_file():
        raise M29ConfigError(f"M29 config missing: {p}")
    raw = p.read_bytes()
    file_sha = sha256_bytes(raw)
    if file_sha != M29_CONFIG_FILE_SHA256:
        raise M29ConfigError("M29 config file SHA-256 mismatch (mutation guard)")
    try:
        cfg = json.loads(raw.decode("utf-8"))
    except Exception as exc:
        raise M29ConfigError(f"Invalid M29 config JSON: {exc}") from exc
    if not isinstance(cfg, dict):
        raise M29ConfigError("M29 config must be a JSON object")
    canonical_sha = sha256_bytes(compact_canonical_json(cfg).encode("utf-8"))
    if canonical_sha != M29_CONFIG_CANONICAL_SHA256:
        raise M29ConfigError("M29 canonical config SHA-256 mismatch (mutation guard)")
    checks = {
        "schema_version": M29_CONFIG_SCHEMA, "config_version": M29_CONFIG_VERSION,
        "milestone": M29_MILESTONE, "candidate_id": M29_CANDIDATE_ID,
        "starting_checkpoint": M29_STARTING_CHECKPOINT,
    }
    for k, v in checks.items():
        if str(cfg.get(k)) != str(v):
            raise M29ConfigError(f"M29 config identity mismatch: {k}")
    for k, v in cfg.get("authorization", {}).items():
        if v is not True:
            raise M29ConfigError(f"M29 authorization guard must be true: {k}")
    if tuple(cfg["panel_ids"]) != PANEL_IDS or len(cfg["panel"]) != 8:
        raise M29ConfigError("M29 eight-row panel identity mismatch")
    if [p["id"] for p in cfg["panel"]] != list(PANEL_IDS):
        raise M29ConfigError("M29 panel order mismatch")
    if int(cfg["bootstrap"]["replicates"]) != BOOTSTRAP_REPLICATES or int(cfg["bootstrap"]["seed"]) != BOOTSTRAP_SEED:
        raise M29ConfigError("M29 bootstrap contract mismatch")
    if tuple(cfg["robustness_protocol"]["scenario_groups"]["all_44_stresses"]) != ALL_44:
        raise M29ConfigError("M29 all-44 scenario list mismatch")
    if tuple(cfg["robustness_protocol"]["scenario_groups"]["transfer_proxy_primary_8"]) != TRANSFER_PROXY_8:
        raise M29ConfigError("M29 transfer-proxy scenario list mismatch")
    if tuple(cfg["robustness_protocol"]["duplicate_effective_exclusions"]) != DUPLICATE_EFFECTIVE_EXCLUSIONS:
        raise M29ConfigError("M29 duplicate exclusion list mismatch")
    if cfg["decision_rules"]["route_a_clean_improvement"] != ROUTE_A:
        raise M29ConfigError("M29 Route A contract mismatch")
    if cfg["decision_rules"]["route_b_observation_robustness_opportunity"] != ROUTE_B:
        raise M29ConfigError("M29 Route B contract mismatch")
    if cfg["decision_rules"]["route_c_treatment_transfer_opportunity"] != {
        "eligible_ids": list(ROUTE_C_ELIGIBLE_IDS), **ROUTE_C,
    }:
        raise M29ConfigError("M29 Route C contract mismatch")
    req = cfg["artifact_schemas"]["required_reports"]
    if tuple(req) != REPORT_PATHS:
        raise M29ConfigError("M29 required report path mismatch")
    return cfg, file_sha


def implementation_fingerprint() -> dict[str, Any]:
    root = Path(__file__).resolve().parent
    files = {p.name: sha256_file(p) for p in sorted(root.glob("*.py"))}
    combined = sha256_text("\n".join(f"{k}:{files[k]}" for k in sorted(files)))
    return {"implementation_version": M29_IMPLEMENTATION_VERSION, "files": files, "combined_sha256": combined}

"""Locked M32B configuration and shared constants."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any

M32B_MILESTONE = "M32B"
M32B_DATE = "2026-12-30"
M32B_STARTING_CHECKPOINT = "ee1ec71ba31020c820522ec761c051a6fde02cf9"
M32B_CONFIG_PATH = "configs/m32b_catboost_kernel_competitive.json"
M32B_CONFIG_SCHEMA = "m32b-catboost-kernel-competitive-config-v1"
M32B_CONFIG_FILE_SHA256 = "4892a0e66713b02d64ab1923bed425a7938fa035ac36df1c483ca2f15e0815ab"
M32B_CONFIG_CANONICAL_SHA256 = "eb1998cc4ac2f588b273deb37368d3c4312b123cd257bee27554107bd0b0ea49"
M32B_IMPLEMENTATION_VERSION = "m32b-catboost-kernel-competitive-v1"
M32B_OWNER_RUNTIME_OBSERVATION_CONFIG = "configs/kaggle_native_runtime_owner_observations.json"
M32B_PRIVATE_ARTIFACTS_ROOT = "artifacts/m32b"
M32B_WORKER_PYTHON = "experiments/local/m8b/venv_cpu/bin/python"
M32B_MAIN_PYTHON = ".venv/bin/python"

PANEL_IDS = (
    "REF_K06", "REF_K05_P3", "CTRL_XGB_MATCHED", "CB_COX_NUMERIC", "CB_COX_CATEGORICAL",
    "CB_AFT", "CB_DISCRETE_HAZARD", "CB_HORIZON", "CTRL_KERNEL_M16", "KERNEL_POLY3",
    "KERNEL_RBF", "KERNEL_ADDITIVE", "CB_SURVIVAL_TRIO", "KERNEL_COMPOSITE",
    "INDEPENDENT_CB_KERNEL", "K06_CB_KERNEL_COMPLEMENT",
)
REFERENCE_IDS = ("REF_K06", "REF_K05_P3")
REF_ID_PRIMARY = "REF_K06"
REF_ID_SECONDARY = "REF_K05_P3"
CONTROL_IDS = ("CTRL_XGB_MATCHED", "CTRL_KERNEL_M16")
RAW_COMPONENT_IDS = (
    "CTRL_XGB_MATCHED", "CB_COX_NUMERIC", "CB_COX_CATEGORICAL", "CB_AFT",
    "CB_DISCRETE_HAZARD", "CB_HORIZON", "CTRL_KERNEL_M16", "KERNEL_POLY3",
    "KERNEL_RBF", "KERNEL_ADDITIVE",
)
CANDIDATE_IDS = (
    "CB_COX_NUMERIC", "CB_COX_CATEGORICAL", "CB_AFT", "CB_DISCRETE_HAZARD", "CB_HORIZON",
    "KERNEL_POLY3", "KERNEL_RBF", "KERNEL_ADDITIVE", "CB_SURVIVAL_TRIO",
    "KERNEL_COMPOSITE", "INDEPENDENT_CB_KERNEL", "K06_CB_KERNEL_COMPLEMENT",
)
ROUTE_A_ELIGIBLE_IDS = CANDIDATE_IDS
ROUTE_B_ELIGIBLE_IDS = CANDIDATE_IDS
ROUTE_C_ELIGIBLE_IDS = CANDIDATE_IDS
CATBOOST_COMPONENT_IDS = ("CB_COX_NUMERIC", "CB_COX_CATEGORICAL", "CB_AFT", "CB_DISCRETE_HAZARD", "CB_HORIZON")
KERNEL_COMPONENT_IDS = ("CTRL_KERNEL_M16", "KERNEL_POLY3", "KERNEL_RBF", "KERNEL_ADDITIVE")
STRESS_STATES = (
    "clean", "S01", "S02_75pct", "S02_50pct", "S04", "S05a_ecg_absent", "S05b_qol_absent",
    "S05c_ecg_and_qol_absent", "S05d_longitudinal_absent", "S05e_prior_history_absent",
    "S03_input_ablation", "K01_S_ECOG_DROPOUT", "K01_S_ECOG_BASELINE_ONLY", "K01_S_ECOG_FOLLOWUP_ONLY",
    "M12C_S_TOX_DETAIL_UNAVAILABLE", "M12C_S_TOXICITY_ABSENT", "M12C_S_MH_DETAIL_ABSENT",
    "M12C_S_CM_DETAIL_ABSENT", "M12C_S_PRIOR_SEQUENCE_DEGRADED", "M12C_S_PRIOR_MODALITIES_UNAVAILABLE",
    "SCHED_28D_CADENCE", "SCHED_56D_CADENCE", "SCHED_EARLY_FOLLOWUP_RETAINED",
    "SCHED_LATE_FOLLOWUP_RETAINED", "SCHED_ONE_FOLLOWUP_PER_TABLE_MODALITY",
    "SCHED_MISSING_LATE_FOLLOWUP", "SCHED_COMPLETE_QOL_DROPOUT", "M21_S_RECEPTOR_UNKNOWN",
    "M21_S_METASTATIC_UNKNOWN", "M21_S_THERAPY_UNKNOWN", "M21_S_STAGE_HISTORY_UNKNOWN",
    "T01_CTC_DETAIL_ABSENT", "T02_SAE_DETAIL_ABSENT", "T03_SOC_ONLY", "T04_HLG_ONLY",
    "T05_RARE_DETAIL_PRUNED", "T06_DETERMINISTIC_DETAIL_THINNING",
    "HO01_HISTORICAL_TIMING_UNCERTAINTY", "HO02_COMBINED_TEMPORAL_UNCERTAINTY",
    "HO03_EARLY_OBSERVATION_CONCENTRATION", "HO04_LATE_OBSERVATION_CONCENTRATION",
    "HO05_SIMPLIFIED_TRIAL_LIKE_DOCUMENTATION", "HO06_SPARSE_FOLLOWUP_COMBINATION",
    "HO07_TOXICITY_LONGITUDINAL_REDUCTION", "HO08_EARLY_HISTORY_MODALITY_DISRUPTION",
)
assert len(STRESS_STATES) == 45
FROZEN_13 = (
    "S01", "S02_75pct", "S02_50pct", "S04", "S05a_ecg_absent", "S05b_qol_absent",
    "S05c_ecg_and_qol_absent", "S05d_longitudinal_absent", "S05e_prior_history_absent",
    "S03_input_ablation", "K01_S_ECOG_DROPOUT", "K01_S_ECOG_BASELINE_ONLY", "K01_S_ECOG_FOLLOWUP_ONLY",
)
SCHEDULE_7 = (
    "SCHED_28D_CADENCE", "SCHED_56D_CADENCE", "SCHED_EARLY_FOLLOWUP_RETAINED",
    "SCHED_LATE_FOLLOWUP_RETAINED", "SCHED_ONE_FOLLOWUP_PER_TABLE_MODALITY",
    "SCHED_MISSING_LATE_FOLLOWUP", "SCHED_COMPLETE_QOL_DROPOUT",
)
TRANSFER_PROXY_8 = (
    "S05c_ecg_and_qol_absent", "S05d_longitudinal_absent", "S05e_prior_history_absent",
    "M12C_S_TOXICITY_ABSENT", "HO05_SIMPLIFIED_TRIAL_LIKE_DOCUMENTATION",
    "HO06_SPARSE_FOLLOWUP_COMBINATION", "HO07_TOXICITY_LONGITUDINAL_REDUCTION",
    "HO08_EARLY_HISTORY_MODALITY_DISRUPTION",
)
M12C_6 = (
    "M12C_S_TOX_DETAIL_UNAVAILABLE", "M12C_S_TOXICITY_ABSENT", "M12C_S_MH_DETAIL_ABSENT",
    "M12C_S_CM_DETAIL_ABSENT", "M12C_S_PRIOR_SEQUENCE_DEGRADED", "M12C_S_PRIOR_MODALITIES_UNAVAILABLE",
)
M21_4 = ("M21_S_RECEPTOR_UNKNOWN", "M21_S_METASTATIC_UNKNOWN", "M21_S_THERAPY_UNKNOWN", "M21_S_STAGE_HISTORY_UNKNOWN")
M22_TOX_6 = ("T01_CTC_DETAIL_ABSENT", "T02_SAE_DETAIL_ABSENT", "T03_SOC_ONLY", "T04_HLG_ONLY", "T05_RARE_DETAIL_PRUNED", "T06_DETERMINISTIC_DETAIL_THINNING")
HO_8 = (
    "HO01_HISTORICAL_TIMING_UNCERTAINTY", "HO02_COMBINED_TEMPORAL_UNCERTAINTY",
    "HO03_EARLY_OBSERVATION_CONCENTRATION", "HO04_LATE_OBSERVATION_CONCENTRATION",
    "HO05_SIMPLIFIED_TRIAL_LIKE_DOCUMENTATION", "HO06_SPARSE_FOLLOWUP_COMBINATION",
    "HO07_TOXICITY_LONGITUDINAL_REDUCTION", "HO08_EARLY_HISTORY_MODALITY_DISRUPTION",
)
M30_REFERENCE_ROOT = "artifacts/m30/m30-b60cc703b3fe885f/references"
M30_CONFIG_FILE_SHA256 = "8ce35b6b47892428bc3dbf41d2d110eba8d760f6a0a0d43b7cd9caf7685cb2da"
M30_EXPERIMENT_FINGERPRINT = "b60cc703b3fe885f3926069f046566429aafe6a6425bfb73c4e4b4489c34cf2d"
M30_IMPLEMENTATION_COMBINED_SHA256 = "9242ebf8a8696aea220f5bf9be97720910545ade7d97570de0f2658e21c5fb5d"
M30_REFERENCE_SCHEMA = "m30-reference-fold-checkpoint-v1"
EXPECTED_REF_K05_P3 = 0.6521840059161509
EXPECTED_REF_K06 = 0.6537023243669238
M30_REFERENCE_TOL = 1e-10

BOOTSTRAP_REPLICATES = 2000
BOOTSTRAP_SEED = 3201
BOOTSTRAP_CHUNK_SIZE = 100
WALL_BUDGET_SECONDS = 7200
TARGET_RSS_GIB = 2.0
HARD_RSS_GIB = 10.0
MAX_CPU_THREADS = 4

ROUTE_A = {
    "clean_delta_vs_ref_min": 0.002,
    "positive_clean_repeat_deltas_min": 2,
    "nonnegative_folds_min": 9,
    "mean_transfer_proxy_delta_min": -0.001,
    "worst_frozen_delta_min": -0.003,
    "mean_schedule_delta_min": -0.002,
}
ROUTE_B = {
    "clean_delta_vs_ref_min": -0.002,
    "mean_transfer_proxy_delta_min": 0.0025,
    "positive_transfer_proxy_repeat_deltas_min": 2,
    "worst_frozen_delta_min": 0.0,
    "mean_schedule_delta_min": -0.001,
}
ROUTE_C = {
    "clean_delta_vs_ref_min": -0.0015,
    "clean_repeat_deltas_ge_minus_0_002_count_min": 2,
    "mean_transfer_proxy_delta_min": -0.0005,
    "worst_frozen_delta_min": -0.003,
    "mean_schedule_delta_min": -0.002,
    "comparable_pair_disagreement_vs_ref_min": 0.05,
    "mean_within_fold_spearman_vs_ref_max": 0.98,
}
STATUS_MULTIPLE = "M32B_MULTIPLE_COMPETITIVE_CANDIDATES_IDENTIFIED"
STATUS_REGISTRY = "M32B_REGISTRY_IMPROVEMENT_IDENTIFIED"
STATUS_PORTABILITY = "M32B_PORTABILITY_CANDIDATE_IDENTIFIED"
STATUS_EXPERIMENTAL = "M32B_EXPERIMENTAL_SUBMISSION_REVIEW_RECOMMENDED"
STATUS_NONE = "M32B_NO_COMPETITIVE_CANDIDATE_IDENTIFIED"
STATUS_PARTIAL = "M32B_PARTIAL_CAMPAIGN_RESUMABLE"
STATUS_BLOCKED = "M32B_BLOCKED_INTEGRITY_OR_RUNTIME"
ALL_STATUSES = (STATUS_MULTIPLE, STATUS_REGISTRY, STATUS_PORTABILITY, STATUS_EXPERIMENTAL, STATUS_NONE, STATUS_PARTIAL, STATUS_BLOCKED)

REPORT_PATHS = (
    "reports/M32B_catboost_kernel_competitive.md",
    "reports/m32b_owner_runtime_observation.json",
    "reports/m32b_architecture_manifest.json",
    "reports/m32b_feature_manifest.json",
    "reports/m32b_reference_verification.json",
    "reports/m32b_catboost_objective_verification.json",
    "reports/m32b_kernel_objective_verification.json",
    "reports/m32b_inner_crossfit_integrity.json",
    "reports/m32b_cv_results.json",
    "reports/m32b_candidate_comparison.csv",
    "reports/m32b_paired_comparisons.json",
    "reports/m32b_robustness_results.json",
    "reports/m32b_transfer_proxy_results.json",
    "reports/m32b_complementarity.json",
    "reports/m32b_family_diagnostics.json",
    "reports/m32b_categorical_handling.json",
    "reports/m32b_lightgbm_novelty_review.md",
    "reports/m32b_qualification_decision.json",
    "reports/m32b_cross_report_consistency.json",
    "reports/m32b_runtime_resources.json",
    "reports/m32b_protected_evidence.json",
)
EXACT_DELIVERABLES = (
    "configs/m32b_catboost_kernel_competitive.json",
    M32B_OWNER_RUNTIME_OBSERVATION_CONFIG,
    "scripts/run_m32b_campaign.py",
) + REPORT_PATHS
PROTECTED_M9_4B = {
    "artifacts/m9_4/confirmation_execution/confirmation_access_marker.json": "27c31c785ffbc4928997690a3df1186871c01c4fe5cd86de9da60443735b2f04",
    "artifacts/m9_4/confirmation_execution/evaluation_receipt.json": "05c7f0688fb7578269df9a69a511192b0d39d270d5768b6891bb3b26594d15e7",
    "artifacts/m9_4/confirmation_execution/predictions/confirmation_predictions_manifest.json": "cd06a191a7ef0ecc62674f1007453c469c46ad50291b3af879c6a1b935b9bcdf",
    "artifacts/m9_4/confirmation_execution/predictions/confirmation_predictions.npz": "d492752164c82f5aa6188912ebb81d5090b4032cdca58cc86c37944a2d3f7f93",
}
THIRD_PARTY_NOTEBOOKS = {
    "other/23-recipe73.ipynb": "8ad92624b656612ee9a30e3cc780b3b11b675e0e047d9f2f00491fcda41b1bda",
    "other/day-99-a-second-opinion-beyond-0-73.ipynb": "6c4853ff2fc67a0dcab6cc63366caf7c18c8ae9fc8f1029c7b06d02c4a2ec076",
    "other/novartis-bc-day-99-no-test-row-fits-lb-0-74.ipynb": "930bd134cbded6b6e46cd2e39b891435456f1fe4d89cac853a63d7f7378e563c",
}
HISTORICAL_REGISTRY_PATH = "configs/kaggle_native_runtime_profile_registry.json"
HISTORICAL_REGISTRY_SHA256 = "965fd02406cde48d8d0f649c25120c7fdfce83bc36e6099ca1aa2123dde9b049"


class M32BConfigError(ValueError):
    """Invalid or mutated M32B configuration."""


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
    return json.dumps(payload, sort_keys=True, separators=(",", ":"), ensure_ascii=False, allow_nan=False)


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


def load_m32b_config(path: str | Path = M32B_CONFIG_PATH) -> tuple[dict[str, Any], str]:
    p = Path(path)
    raw = p.read_bytes()
    sha = sha256_bytes(raw)
    if sha != M32B_CONFIG_FILE_SHA256:
        raise M32BConfigError(f"M32B config file SHA-256 mismatch: {sha}")
    payload = json.loads(raw.decode("utf-8"))
    if sha256_text(compact_canonical_json(payload)) != M32B_CONFIG_CANONICAL_SHA256:
        raise M32BConfigError("M32B config canonical SHA-256 mismatch")
    if payload.get("schema_version") != M32B_CONFIG_SCHEMA or payload.get("milestone") != M32B_MILESTONE:
        raise M32BConfigError("M32B config identity mismatch")
    if tuple(payload["panel_ids"]) != PANEL_IDS or tuple(payload["candidate_ids"]) != CANDIDATE_IDS:
        raise M32BConfigError("M32B panel/candidate mismatch")
    if payload.get("starting_checkpoint") != M32B_STARTING_CHECKPOINT:
        raise M32BConfigError("M32B starting checkpoint mismatch")
    if payload["scope"].get("cpu_only") is not True or payload["scope"].get("no_gpu_execution") is not True:
        raise M32BConfigError("M32B CPU-only guard mismatch")
    if payload["authorization"].get("no_m33") is not True or payload["authorization"].get("no_full_data_refit") is not True:
        raise M32BConfigError("M32B authorization guard mismatch")
    if payload["reference_source"]["expected_clean_primaries"] != {"REF_K05_P3": EXPECTED_REF_K05_P3, "REF_K06": EXPECTED_REF_K06}:
        raise M32BConfigError("M32B expected reference primaries mismatch")
    if payload["routes"]["route_a"] != ROUTE_A or payload["routes"]["route_b"] != ROUTE_B or payload["routes"]["route_c"] != ROUTE_C:
        raise M32BConfigError("M32B route thresholds mismatch")
    if tuple(payload["deliverables"]) != EXACT_DELIVERABLES:
        raise M32BConfigError("M32B deliverables mismatch")
    return payload, sha


def experiment_fingerprint(config_sha: str) -> str:
    return sha256_text(f"{config_sha}|{M32B_STARTING_CHECKPOINT}")


def implementation_fingerprint() -> dict[str, Any]:
    root = Path(__file__).resolve().parent
    files = sorted(p for p in root.glob("*.py") if "__pycache__" not in p.parts)
    entries = [
        {"relative_path": f"src/novartis_pfs/m32b/{p.name}", "sha256": sha256_file(p)}
        for p in files
    ]
    combined = sha256_text("\n".join(f"{e['relative_path']}:{e['sha256']}" for e in entries))
    return {
        "implementation_version": M32B_IMPLEMENTATION_VERSION,
        "file_count": len(entries),
        "files": entries,
        "combined_sha256": combined,
    }

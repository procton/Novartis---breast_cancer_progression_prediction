"""Locked M33B configuration, paths and deterministic serialization utilities."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any, Mapping

M33B_MILESTONE = "M33B"
M33B_DATE = "2026-12-31"
M33B_STARTING_CHECKPOINT = "9c725a3ffbe4d1aad77f4196ab786b150ae90a0e"
M33B_CONFIG_PATH = "configs/m33b_temporal_survival_correction.json"
M33B_SCHEMA = "m33b-temporal-survival-correction-config-v1"
M33B_IMPLEMENTATION_VERSION = "m33b-temporal-survival-correction-v1"
M33B_PRIVATE_ARTIFACTS_ROOT = "artifacts/m33b"

PANEL_IDS = (
    "REF_K06",
    "CTRL_MARGINAL_CHANGE",
    "CTRL_AVAILABILITY_ONLY",
    "TEMPORAL_P07",
    "TEMPORAL_P01",
    "TEMPORAL_COMBINED",
    "TEMPORAL_EXCESS",
    "CTRL_TEMPORAL_DESTRUCTION",
)
PANEL_ROWS = {
    "REF_K06": ("A", "reference"),
    "CTRL_MARGINAL_CHANGE": ("B", "diagnostic_control"),
    "CTRL_AVAILABILITY_ONLY": ("C", "diagnostic_control_permanently_non_selectable"),
    "TEMPORAL_P07": ("D", "experimental_candidate"),
    "TEMPORAL_P01": ("E", "experimental_candidate"),
    "TEMPORAL_COMBINED": ("F", "experimental_candidate"),
    "TEMPORAL_EXCESS": ("G", "experimental_candidate_conditional"),
    "CTRL_TEMPORAL_DESTRUCTION": ("H", "negative_control_non_selectable"),
}
DIAGNOSTIC_CONTROL_IDS = (
    "DIAG_P01_MARGINAL",
    "DIAG_P07_MARGINAL",
    "DIAG_P07_EXPECTED_CONCORDANCE",
)
SELECTABLE_CANDIDATE_IDS = ("TEMPORAL_P07", "TEMPORAL_P01", "TEMPORAL_COMBINED", "TEMPORAL_EXCESS")
REF_ID = "REF_K06"
PRIMARY_CANDIDATE = "TEMPORAL_COMBINED"
SECONDARY_CANDIDATES = ("TEMPORAL_P07", "TEMPORAL_P01", "TEMPORAL_EXCESS")
NON_REFERENCE_PANEL_IDS = tuple(x for x in PANEL_IDS if x != REF_ID)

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

STATUS_BLOCKED = "M33B_BLOCKED_INTEGRITY_OR_RUNTIME"
STATUS_PARTIAL = "M33B_PARTIAL_CAMPAIGN_RESUMABLE"
STATUS_PRIMARY = "M33B_TEMPORAL_PREDICTIVE_SIGNAL_IDENTIFIED"
STATUS_SECONDARY = "M33B_SECONDARY_TEMPORAL_SIGNAL_REQUIRES_REVIEW"
STATUS_CONTROLS = "M33B_TEMPORAL_SIGNAL_EXPLAINED_BY_CONTROLS"
STATUS_DISTINCT = "M33B_DISTINCT_INFORMATION_WITHOUT_COMPETITIVE_GAIN"
ALL_STATUSES = (
    STATUS_PRIMARY, STATUS_SECONDARY, STATUS_DISTINCT,
    STATUS_CONTROLS, STATUS_PARTIAL, STATUS_BLOCKED,
)
STATUS_PRECEDENCE = (
    STATUS_BLOCKED, STATUS_PARTIAL, STATUS_PRIMARY, STATUS_SECONDARY,
    STATUS_CONTROLS, STATUS_DISTINCT,
)

REPORT_PATHS = (
    "reports/M33B_temporal_survival_correction.md",
    "reports/m33b_feature_support.json",
    "reports/m33b_crossfit_verification.json",
    "reports/m33b_candidate_comparison.csv",
    "reports/m33b_paired_comparisons.json",
    "reports/m33b_temporal_destruction.json",
    "reports/m33b_robustness.json",
    "reports/m33b_feature_contribution.json",
    "reports/m33b_qualification_decision.json",
    "reports/m33b_runtime_integrity.json",
)
REPORT_BY_NAME = {Path(p).name: p for p in REPORT_PATHS}

SHORTLIST_FEATURES = ("P07_J09", "P07_J10", "P01_J11", "P01_J03", "P01_J01")
FEATURE_P07 = ("P07_J09", "P07_J10")
FEATURE_P01 = ("P01_J11", "P01_J03", "P01_J01")
FEATURE_EXCESS = "P07_J09_EXCESS"

MARGINAL_COLUMNS_P01 = (
    "P01_ecog_marginal_mean_signed_change", "P01_ecog_marginal_mean_abs_change",
    "P01_ecog_marginal_prop_positive", "P01_ecog_marginal_prop_negative",
    "P01_weight_marginal_mean_signed_change", "P01_weight_marginal_mean_abs_change",
    "P01_weight_marginal_prop_positive", "P01_weight_marginal_prop_negative",
)
MARGINAL_COLUMNS_P07 = (
    "P07_weight_marginal_mean_signed_change", "P07_weight_marginal_mean_abs_change",
    "P07_weight_marginal_prop_positive", "P07_weight_marginal_prop_negative",
    "P07_hr_marginal_mean_signed_change", "P07_hr_marginal_mean_abs_change",
    "P07_hr_marginal_prop_positive", "P07_hr_marginal_prop_negative",
)
AVAILABILITY_COLUMNS_P01 = (
    "P01_avail_n_matched_states", "P01_avail_n_eligible_intervals",
    "P01_avail_fraction_original_concepts_computable", "P01_avail_matched_observation_span_days",
)
AVAILABILITY_COLUMNS_P07 = (
    "P07_avail_n_matched_states", "P07_avail_n_eligible_intervals",
    "P07_avail_fraction_original_concepts_computable", "P07_avail_matched_observation_span_days",
)
EXPECTED_CONCORDANCE_COLUMNS = (
    "P07_marginal_expected_concordance",
    "P07_marginal_prop_weight_positive",
    "P07_marginal_prop_hr_positive",
)
ALL_MARGINAL_COLUMNS = MARGINAL_COLUMNS_P01 + MARGINAL_COLUMNS_P07
ALL_AVAILABILITY_COLUMNS = AVAILABILITY_COLUMNS_P01 + AVAILABILITY_COLUMNS_P07
ALL_MODEL_FEATURE_COLUMNS = tuple(dict.fromkeys(
    SHORTLIST_FEATURES + (FEATURE_EXCESS,) + ALL_MARGINAL_COLUMNS
    + ALL_AVAILABILITY_COLUMNS + EXPECTED_CONCORDANCE_COLUMNS
))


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


def atomic_write_text(path: str | Path, text: str) -> None:
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    tmp = p.with_suffix(p.suffix + ".tmp")
    tmp.write_text(text, encoding="utf-8")
    tmp.replace(p)


def atomic_write_json(path: str | Path, payload: Any) -> None:
    atomic_write_text(path, canonical_json(jsonable(payload)))


def jsonable(obj: Any) -> Any:
    if isinstance(obj, dict):
        return {str(k): jsonable(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [jsonable(v) for v in obj]
    if isinstance(obj, (np_integer_types())):
        return int(obj)
    if isinstance(obj, (np_floating_types())):
        v = float(obj)
        return None if not np_isfinite(v) else v
    if isinstance(obj, bool):
        return bool(obj)
    if isinstance(obj, float):
        return None if not np_isfinite(obj) else float(obj)
    if obj is None or isinstance(obj, (str, int)):
        return obj
    if hasattr(obj, "tolist"):
        return jsonable(obj.tolist())
    return obj


def np_integer_types():
    import numpy as np
    return (np.integer,)


def np_floating_types():
    import numpy as np
    return (np.floating,)


def np_isfinite(v: float) -> bool:
    import math
    return math.isfinite(float(v))


def load_config(path: str | Path = M33B_CONFIG_PATH, repo_root: str | Path = ".") -> tuple[dict[str, Any], str]:
    root = Path(repo_root).resolve()
    p = Path(path)
    if not p.is_absolute():
        p = root / p
    if not p.is_file():
        raise FileNotFoundError(f"M33B config missing: {p}")
    raw = p.read_bytes()
    payload = json.loads(raw.decode("utf-8"))
    if payload.get("schema_version") != M33B_SCHEMA:
        raise ValueError("M33B config schema mismatch")
    if payload.get("milestone") != M33B_MILESTONE:
        raise ValueError("M33B config milestone mismatch")
    if payload.get("starting_checkpoint") != M33B_STARTING_CHECKPOINT:
        raise ValueError("M33B config starting checkpoint mismatch")
    if tuple(payload.get("status_precedence", [])) != STATUS_PRECEDENCE:
        raise ValueError("M33B status precedence mismatch")
    if tuple(payload.get("deliverables", [])) != (
        "configs/m33b_temporal_survival_correction.json",
        "scripts/run_m33b_temporal_campaign.py",
        "src/novartis_pfs/m33b/",
        "reports/M33B_temporal_survival_correction.md",
        "reports/m33b_feature_support.json",
        "reports/m33b_crossfit_verification.json",
        "reports/m33b_candidate_comparison.csv",
        "reports/m33b_paired_comparisons.json",
        "reports/m33b_temporal_destruction.json",
        "reports/m33b_robustness.json",
        "reports/m33b_feature_contribution.json",
        "reports/m33b_qualification_decision.json",
        "reports/m33b_runtime_integrity.json",
        "tests/test_m33b_*.py",
    ):
        raise ValueError("M33B deliverables list mismatch")
    auth = payload.get("scope", {})
    for key in (
        "cpu_only", "no_gpu", "no_new_dependencies", "no_environment_modification",
        "no_confirmation_access", "no_hidden_test_access", "no_full_data_refit",
        "no_kaggle_execution", "no_notebook_generation", "no_submission",
        "no_m34_advancement", "preserve_historical_artifacts",
        "preserve_k06_architecture_unchanged", "preserve_p3_temporal_contract",
        "no_outcome_informed_thresholds", "aggregate_only_committed_reports",
    ):
        if auth.get(key) is not True:
            raise ValueError(f"M33B authorization guard not true: {key}")
    panel = payload["panel"]
    if len(panel) != 8 or [r["id"] for r in panel] != list(PANEL_IDS):
        raise ValueError("M33B panel must contain exactly the 8 locked rows")
    return payload, hashlib.sha256(raw).hexdigest()


def experiment_fingerprint(config_sha256: str) -> str:
    return sha256_text(f"{config_sha256}|{M33B_STARTING_CHECKPOINT}")


def implementation_fingerprint(repo_root: str | Path = ".") -> dict[str, Any]:
    root = Path(repo_root).resolve()
    files: dict[str, str] = {}
    for p in sorted((root / "src/novartis_pfs/m33b").glob("*.py")):
        files[f"src/novartis_pfs/m33b/{p.name}"] = sha256_file(p)
    files["scripts/run_m33b_temporal_campaign.py"] = sha256_file(root / "scripts/run_m33b_temporal_campaign.py")
    combined = sha256_text("\n".join(f"{k}:{files[k]}" for k in sorted(files)))
    return {"implementation_version": M33B_IMPLEMENTATION_VERSION, "files": files, "combined_sha256": combined}

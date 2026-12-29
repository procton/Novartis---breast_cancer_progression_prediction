"""Locked ECOG two-window contrast, controls, support and stress geometry."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Mapping, Sequence

import numpy as np
import pandas as pd

from novartis_pfs.features.m5_factory import _day_series_map
from novartis_pfs.modeling.m7_augmentation import _thin_table

from .config import (
    B_MIN, B_MAX, MIN_SUPPORT_DISTINCT_VALUES, MIN_SUPPORT_EVENTS,
    MIN_SUPPORT_OBSERVED, ECOG_NOISE_SEED, STRESS_THINNING_SEED,
)

EARLY_LOWER, EARLY_UPPER = 0.0, 30.0
LATE_LOWER, LATE_UPPER = 31.0, 99.0
VALID_GRADES = {0.0, 1.0, 2.0, 3.0, 4.0}
CLIP_LOW, CLIP_HIGH = -3.0, 3.0


class ECOGError(RuntimeError):
    """Invalid ECOG input, support failure or contrast builder violation."""


class ECOSupportError(ECOGError):
    """Insufficient support for an arm in an outer-training fold."""

    def __init__(self, arm: str, reasons: list[str], details: dict[str, Any]):
        self.arm = str(arm)
        self.reasons = list(reasons)
        self.details = dict(details)
        super().__init__(f"Insufficient M27B support for {arm}: {reasons}")


def validate_ecog_table(table: pd.DataFrame) -> dict[str, Any]:
    """Fail-closed validation of the patient-local ECOG observation table.

    Required columns: USUBJID, ECOGDAY, ECOG. Day values must be finite numeric
    and <= 99 inclusive (Day-100+ and blank days rejected). Nonblank ECOG
    grades must be documented 0-4. Blank missing grades are rejected here to
    match the accepted fail-closed longitudinal contract used by M5/M16.
    """
    if not isinstance(table, pd.DataFrame):
        raise ECOGError("ECOG table must be a pandas DataFrame")
    missing = [c for c in ("USUBJID", "ECOGDAY", "ECOG") if c not in table.columns]
    if missing:
        raise ECOGError(f"ECOG table missing required columns: {missing}")
    n = len(table)
    if n == 0:
        return {"rows": 0, "patients": 0, "max_day": None, "min_day": None,
                "conflict_patient_days": 0, "duplicate_identical_rows_collapsed": 0}
    ids = table["USUBJID"].astype(str)
    if bool((ids.str.strip() == "").any()):
        raise ECOGError("ECOG table contains blank USUBJID")
    day_text = table["ECOGDAY"].astype(str).str.strip()
    if bool((day_text == "").any()):
        raise ECOGError("ECOGDAY contains blank values")
    days = pd.to_numeric(day_text, errors="coerce")
    if bool(days.isna().any()) or not bool(np.isfinite(days.to_numpy(dtype=float)).all()):
        raise ECOGError("ECOGDAY contains non-numeric or non-finite values")
    if bool((days.to_numpy(dtype=float) > 99.0).any()):
        raise ECOGError("ECOGDAY contains values > 99 (Day-100 excluded/rejected)")
    grade_text = table["ECOG"].astype(str).str.strip()
    if bool((grade_text == "").any()):
        raise ECOGError("ECOG contains blank values")
    grade_num = pd.to_numeric(grade_text, errors="coerce")
    if bool(grade_num.isna().any()) or not bool(np.isfinite(grade_num.to_numpy(dtype=float)).all()):
        raise ECOGError("ECOG contains non-numeric or non-finite values")
    gvals = set(float(x) for x in grade_num.unique().tolist())
    if not gvals.issubset(VALID_GRADES):
        raise ECOGError(f"ECOG contains impossible grade values: {sorted(gvals - VALID_GRADES)}")
    return {
        "rows": int(n),
        "patients": int(ids.nunique()),
        "min_day": float(days.min()),
        "max_day": float(days.max()),
    }


def parse_valid_patient_days(table: pd.DataFrame) -> tuple[dict[str, list[tuple[float, float]]], dict[str, Any]]:
    """Return valid patient-day grade points using accepted ordinal_conflict rule.

    Uses the accepted M5 `_day_series_map` definition; conflicting same-day
    grades are unavailable for that day and identical duplicates collapse.
    """
    validate_ecog_table(table)
    stats = {
        "raw_rows": int(len(table)),
        "raw_patients": int(table["USUBJID"].astype(str).nunique()) if len(table) else 0,
        "rows_outside_0_99_windows": 0,
        "identical_duplicate_rows_collapsed": 0,
        "conflicting_same_day_groups_unavailable": 0,
    }
    if len(table) == 0:
        return {}, stats
    work = table.loc[:, ["USUBJID", "ECOGDAY", "ECOG"]].copy(deep=True)
    work["USUBJID"] = work["USUBJID"].astype(str)
    work["__day__"] = pd.to_numeric(work["ECOGDAY"].astype(str).str.strip(), errors="raise")
    work["__grade__"] = work["ECOG"].astype(str).str.strip()
    stats["rows_outside_0_99_windows"] = int(((work["__day__"] < 0.0) | (work["__day__"] > 99.0)).sum())
    # Detect duplicates/conflicts exactly as accepted ordinal_conflict aggregation.
    for (_pid, _day), grp in work.groupby(["USUBJID", "__day__"], sort=True):
        uniq = set(grp["__grade__"].astype(str).tolist())
        if len(uniq) > 1:
            stats["conflicting_same_day_groups_unavailable"] += 1
        elif len(grp) > 1:
            stats["identical_duplicate_rows_collapsed"] += int(len(grp) - 1)
    points = _day_series_map(
        table,
        "ECOGDAY",
        "ECOG",
        "ordinal_conflict",
        allowed_values={"0", "1", "2", "3", "4"},
    )
    # Cross-check independent validation equivalence on every patient/day.
    cleaned = work.groupby(["USUBJID", "__day__"], sort=True)["__grade__"].agg(
        lambda values: values.iloc[0] if values.nunique() == 1 else None
    ).reset_index()
    cleaned = cleaned.loc[cleaned["__grade__"].notna()].copy()
    cleaned["__grade__"] = pd.to_numeric(cleaned["__grade__"], errors="raise")
    independent: dict[str, list[tuple[float, float]]] = {}
    for pid, sub in cleaned.groupby("USUBJID", sort=True):
        independent[str(pid)] = [(float(d), float(v)) for d, v in zip(sub["__day__"], sub["__grade__"])]
    normalized = {str(k): [(float(d), float(v)) for d, v in sorted(v)] for k, v in points.items()}
    if normalized != independent:
        raise ECOGError("ECOG patient-day parsing diverged from independent accepted conflict rule")
    return normalized, stats


def select_two_window_points(points: Sequence[tuple[float, float]]) -> dict[str, float]:
    """Latest valid distinct-day grade in [0,30] and [31,99]."""
    early_candidates = [(float(d), float(v)) for d, v in points if EARLY_LOWER <= float(d) <= EARLY_UPPER]
    late_candidates = [(float(d), float(v)) for d, v in points if LATE_LOWER <= float(d) <= LATE_UPPER]
    early = max(early_candidates, key=lambda x: x[0]) if early_candidates else (float("nan"), float("nan"))
    late = max(late_candidates, key=lambda x: x[0]) if late_candidates else (float("nan"), float("nan"))
    return {
        "early_day": float(early[0]),
        "early_grade": float(early[1]),
        "late_day": float(late[0]),
        "late_grade": float(late[1]),
    }


def build_contrast_frame(table: pd.DataFrame, patient_ids: Sequence[str]) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Build aggregate-only indexed contrast frame aligned to patient_ids."""
    ids = [str(p) for p in patient_ids]
    if len(ids) != len(set(ids)):
        raise ECOGError("Duplicate patient IDs requested for contrast frame")
    points, parse_stats = parse_valid_patient_days(table)
    rows = []
    for pid in ids:
        sel = select_two_window_points(points.get(pid, []))
        e_ok = bool(np.isfinite(sel["early_grade"]))
        l_ok = bool(np.isfinite(sel["late_grade"]))
        both = bool(e_ok and l_ok)
        change = float(sel["late_grade"] - sel["early_grade"]) if both else float("nan")
        latest_masked = float(sel["late_grade"]) if both else float("nan")
        rows.append({
            **sel,
            "early_available": e_ok,
            "late_available": l_ok,
            "both_available": both,
            "change": change,
            "latest_masked": latest_masked,
        })
    frame = pd.DataFrame(rows, index=ids)
    return frame, parse_stats


def ecog_availability_summary(frame: pd.DataFrame) -> dict[str, Any]:
    early = frame["early_available"].to_numpy(dtype=bool)
    late = frame["late_available"].to_numpy(dtype=bool)
    both = early & late
    chg = frame["change"].to_numpy(dtype=float)
    valid_chg = chg[np.isfinite(chg)]
    diff_counts: dict[str, int] = {}
    for v in valid_chg.tolist():
        key = str(int(v)) if float(v).is_integer() else f"{float(v):g}"
        diff_counts[key] = diff_counts.get(key, 0) + 1
    def _frac(mask: np.ndarray) -> float:
        return float(mask.mean()) if len(mask) else 0.0
    return {
        "n_patients": int(len(frame)),
        "valid_early_observation_count": int(early.sum()),
        "valid_late_observation_count": int(late.sum()),
        "both_observations_count": int(both.sum()),
        "early_only_count": int((early & ~late).sum()),
        "late_only_count": int((~early & late).sum()),
        "neither_count": int((~early & ~late).sum()),
        "early_available_fraction": _frac(early),
        "late_available_fraction": _frac(late),
        "both_available_fraction": _frac(both),
        "improvement_count": int((valid_chg < 0.0).sum()),
        "stable_count": int((valid_chg == 0.0).sum()),
        "deterioration_count": int((valid_chg > 0.0).sum()),
        "change_distribution_counts": dict(sorted(diff_counts.items(), key=lambda kv: float(kv[0]))),
        "change_min": float(valid_chg.min()) if len(valid_chg) else None,
        "change_max": float(valid_chg.max()) if len(valid_chg) else None,
        "change_mean": float(valid_chg.mean()) if len(valid_chg) else None,
        "change_sd_ddof0": float(valid_chg.std(ddof=0)) if len(valid_chg) else None,
        "change_median": float(np.median(valid_chg)) if len(valid_chg) else None,
        "endpoint_day_separation": {
            "n_both": int(len(valid_chg)),
            "min": float((frame.loc[frame["both_available"], "late_day"] - frame.loc[frame["both_available"], "early_day"]).min()) if len(valid_chg) else None,
            "max": float((frame.loc[frame["both_available"], "late_day"] - frame.loc[frame["both_available"], "early_day"]).max()) if len(valid_chg) else None,
            "mean": float((frame.loc[frame["both_available"], "late_day"] - frame.loc[frame["both_available"], "early_day"]).mean()) if len(valid_chg) else None,
            "median": float((frame.loc[frame["both_available"], "late_day"] - frame.loc[frame["both_available"], "early_day"]).median()) if len(valid_chg) else None,
        },
    }


def generate_noise_map(patient_ids_sorted: Sequence[str], *, seed: int = ECOG_NOISE_SEED) -> dict[str, float]:
    """Pre-generate fixed independent standard-normal draws by canonical sorted ID index."""
    ids = sorted(str(p) for p in patient_ids_sorted)
    if len(ids) != len(set(ids)):
        raise ECOGError("Duplicate patient IDs for noise map")
    rng = np.random.default_rng(int(seed))
    draws = rng.standard_normal(len(ids))
    out = {pid: float(val) for pid, val in zip(ids, draws)}
    if not bool(np.isfinite(draws).all()):
        raise ECOGError("Non-finite noise map")
    return out


def build_arm_raw_values(
    base_frame: pd.DataFrame,
    noise_map: Mapping[str, float] | None = None,
) -> dict[str, np.ndarray]:
    """Return raw pre-standardization values per arm aligned to base_frame index."""
    ids = [str(x) for x in base_frame.index.tolist()]
    both = base_frame["both_available"].to_numpy(dtype=bool)
    change = base_frame["change"].to_numpy(dtype=float)
    latest = base_frame["latest_masked"].to_numpy(dtype=float)
    if noise_map is not None:
        noise = np.asarray([float(noise_map[pid]) for pid in ids], dtype=float)
        if not bool(np.isfinite(noise).all()):
            raise ECOGError("Noise map has non-finite values")
        noise_masked = np.where(both, noise, np.nan)
    else:
        noise_masked = np.full(len(ids), np.nan)
    return {
        "M27B_ECOG_CHANGE": change,
        "M27B_ECOG_LATEST_CONTROL": latest,
        "M27B_ECOG_NOISE_CONTROL": noise_masked,
    }


@dataclass
class ContrastStandardizer:
    median_: float
    sd_: float
    clip_low: float = CLIP_LOW
    clip_high: float = CLIP_HIGH
    fitted_present_count_: int = 0

    @classmethod
    def fit(cls, raw_values: np.ndarray) -> "ContrastStandardizer":
        arr = np.asarray(raw_values, dtype=float).reshape(-1)
        present = arr[np.isfinite(arr)]
        if len(present) == 0:
            raise ECOGError("Cannot fit contrast standardizer: no present values")
        med = float(np.median(present))
        sd = float(np.std(present, ddof=0))
        if not np.isfinite(med) or not np.isfinite(sd) or sd <= 0.0:
            raise ECOGError("Cannot fit contrast standardizer: non-positive/non-finite SD")
        return cls(median_=med, sd_=sd, fitted_present_count_=int(len(present)))

    def transform(self, raw_values: np.ndarray) -> np.ndarray:
        arr = np.asarray(raw_values, dtype=float).reshape(-1)
        if bool(np.isinf(arr).any()):
            raise ECOGError("Contrast values contain infinity")
        present = np.isfinite(arr)
        out = np.zeros(len(arr), dtype=float)
        if bool(present.any()):
            z = (arr[present] - self.median_) / self.sd_
            out[present] = np.clip(z, self.clip_low, self.clip_high)
        if not bool(np.isfinite(out).all()):
            raise ECOGError("Non-finite standardized contrast")
        return out

    def as_dict(self) -> dict[str, Any]:
        return {
            "median": self.median_,
            "sd_population_ddof0": self.sd_,
            "clip": [self.clip_low, self.clip_high],
            "fitted_present_count": self.fitted_present_count_,
        }


def check_arm_support(
    arm: str,
    raw_values: np.ndarray,
    events: np.ndarray,
    *,
    min_observed: int = MIN_SUPPORT_OBSERVED,
    min_events: int = MIN_SUPPORT_EVENTS,
    min_distinct: int = MIN_SUPPORT_DISTINCT_VALUES,
) -> dict[str, Any]:
    arr = np.asarray(raw_values, dtype=float).reshape(-1)
    ev = np.asarray(events, dtype=int).reshape(-1)
    if arr.shape != ev.shape:
        raise ECOGError("Support event/value shape mismatch")
    if not bool(np.isfinite(ev[(ev != 0) & (ev != 1)]).all()) or not set(np.unique(ev).tolist()).issubset({0, 1}):
        raise ECOGError("Support event indicators must be 0/1")
    present = np.isfinite(arr)
    present_vals = arr[present]
    n_obs = int(present.sum())
    n_ev = int(ev[present].sum()) if n_obs else 0
    distinct = int(len(np.unique(present_vals))) if n_obs else 0
    sd = float(np.std(present_vals, ddof=0)) if n_obs else float("nan")
    reasons = []
    if n_obs < int(min_observed):
        reasons.append(f"observed_count_{n_obs}_lt_{int(min_observed)}")
    if n_ev < int(min_events):
        reasons.append(f"observed_events_{n_ev}_lt_{int(min_events)}")
    if distinct < int(min_distinct):
        reasons.append(f"distinct_values_{distinct}_lt_{int(min_distinct)}")
    if not (np.isfinite(sd) and sd > 0.0):
        reasons.append("nonpositive_or_nonfinite_sd")
    return {
        "arm": arm,
        "observed_count": n_obs,
        "observed_events": n_ev,
        "present_fraction": float(present.mean()) if len(arr) else 0.0,
        "distinct_values": distinct,
        "sd_population_ddof0": float(sd) if np.isfinite(sd) else None,
        "median": float(np.median(present_vals)) if n_obs else None,
        "min_observed_required": int(min_observed),
        "min_events_required": int(min_events),
        "min_distinct_required": int(min_distinct),
        "supported": not reasons,
        "failure_reasons": reasons,
    }


def require_support(arm: str, raw_values: np.ndarray, events: np.ndarray) -> dict[str, Any]:
    res = check_arm_support(arm, raw_values, events)
    if not res["supported"]:
        raise ECOSupportError(arm, list(res["failure_reasons"]), res)
    return res


def thin_ecog_table_dev(table: pd.DataFrame, *, retention_percent: int, seed: int = STRESS_THINNING_SEED) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Apply accepted seed-3101 S02 thinning geometry exclusively to ECOG rows."""
    if not isinstance(table, pd.DataFrame):
        raise ECOGError("ECOG thinning requires a DataFrame")
    required = ["USUBJID", "ECOGDAY", "ECOG"]
    if len(table) and any(c not in table.columns for c in required):
        raise ECOGError("ECOG thinning table missing required columns")
    if len(table) == 0:
        return table.copy(deep=True), {"rows_before": 0, "rows_after": 0, "retention_percent": int(retention_percent), "seed": int(seed)}
    before = int(len(table))
    out = _thin_table(
        table,
        "ECOG",
        retention_percent=int(retention_percent),
        seed=int(seed),
        context=f"m27b_ecog_only_{retention_percent}",
    )
    return out.reset_index(drop=True), {
        "rows_before": before,
        "rows_after": int(len(out)),
        "actual_retained_fraction": float(len(out) / before),
        "retention_percent": int(retention_percent),
        "seed": int(seed),
        "hash_rule": "retain iff int(sha256(f'{seed}:ECOG:{USUBJID}:{ordinal}').hexdigest()[:8],16) % 100 < retention_percent; canonical sort (USUBJID,numeric ECOGDAY,lexicographic all raw columns)",
        "applied_exclusively_to_table": "ECOG",
    }


def empty_ecog_table(table: pd.DataFrame) -> tuple[pd.DataFrame, dict[str, Any]]:
    out = table.iloc[0:0].copy(deep=True)
    return out, {"rows_before": int(len(table)), "rows_after": 0, "operator": "complete ECOG patient-local observation table dropout; no fabricated observations"}

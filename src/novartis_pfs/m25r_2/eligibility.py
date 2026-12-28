"""Pure, versioned PriorMED Day-99 temporal eligibility layer (M25R.2).

This module deliberately depends only on NumPy, pandas and the Python standard
library so its authoritative source can be exported verbatim and executed in an
isolated runtime. Historical M5/K05 code is never imported or modified here.

Policy IDs for corrected paths:
  P1_EXPLICIT_FUTURE_GUARD
  P2_CONSERVATIVE_PROVENANCE
  P3_COMPLETE_LINKED_EXCLUSION

P0_HISTORICAL is an exact replay of the accepted K05 implementation and is not
implemented as a corrected transformation; callers must use unmodified
historical K05/M5 code for P0.
"""

from __future__ import annotations

import hashlib
from typing import Any, Mapping, Sequence

import numpy as np
import pandas as pd

PRIOR_MED_TABLE = "PriorMED"
PRIOR_MED_REQUIRED_COLUMNS = (
    "USUBJID",
    "PTMEDNAM",
    "PTMEDSTARTDAY",
    "PTMEDENDDAY",
    "PTMEDSET",
    "PTMEDBRESP",
    "PTMEDREAS",
)
LINKED_FIELDS = ("PTMEDBRESP", "PTMEDREAS")
P1_POLICY_ID = "P1_EXPLICIT_FUTURE_GUARD"
P2_POLICY_ID = "P2_CONSERVATIVE_PROVENANCE"
P3_POLICY_ID = "P3_COMPLETE_LINKED_EXCLUSION"
CORRECTED_POLICY_IDS = (P1_POLICY_ID, P2_POLICY_ID, P3_POLICY_ID)
P0_POLICY_ID = "P0_HISTORICAL"
ALL_POLICY_IDS = (P0_POLICY_ID, P1_POLICY_ID, P2_POLICY_ID, P3_POLICY_ID)
DAY_LIMIT = 99.0
ELIGIBILITY_LAYER_VERSION = "m25r2-priormed-eligibility-v1"


class PriorMedEligibilityError(ValueError):
    """Explicit prohibited PriorMED temporal input rejected before features."""


def clean_text_series(series: pd.Series) -> pd.Series:
    """Return stripped string values with missing markers mapped to empty text."""
    obj = series.astype(object)
    return obj.where(obj.notna(), "").astype(str).str.strip()


def parse_prior_day_series(series: pd.Series, column: str) -> pd.Series:
    """Parse documented prior day values; blank -> NaN; invalid/nonfinite rejected.

    This function never rounds, fabricates or imputes dates. It mirrors the
    fail-closed numeric parsing enforced by the accepted K05 validator, except
    that future-end masking remains a downstream policy decision.
    """
    text = clean_text_series(series)
    nonblank = text != ""
    numeric = pd.to_numeric(text.where(nonblank, np.nan), errors="coerce")
    bad_numeric = nonblank & numeric.isna()
    if bool(bad_numeric.any()):
        raise PriorMedEligibilityError(
            f"{column} contains {int(bad_numeric.sum())} non-numeric or invalid numeric nonblank values"
        )
    out = numeric.astype(float)
    nonfinite = nonblank & (~np.isfinite(out))
    if bool(nonfinite.any()):
        raise PriorMedEligibilityError(
            f"{column} contains {int(nonfinite.sum())} non-finite values"
        )
    return out.where(nonblank, np.nan)


def _require_table(table_df: pd.DataFrame) -> pd.DataFrame:
    if not isinstance(table_df, pd.DataFrame):
        raise PriorMedEligibilityError("PriorMED input must be a pandas DataFrame")
    missing = [c for c in PRIOR_MED_REQUIRED_COLUMNS if c not in table_df.columns]
    if missing:
        raise PriorMedEligibilityError(f"PriorMED missing required columns: {missing}")
    return table_df


def prior_med_temporal_status(table_df: pd.DataFrame) -> dict[str, Any]:
    """Return boolean row classifications and aggregate counts (no identifiers)."""
    _require_table(table_df)
    n = len(table_df)
    start_text = clean_text_series(table_df["PTMEDSTARTDAY"]) if n else pd.Series(dtype=object)
    end_text = clean_text_series(table_df["PTMEDENDDAY"]) if n else pd.Series(dtype=object)
    start = parse_prior_day_series(table_df["PTMEDSTARTDAY"], "PTMEDSTARTDAY") if n else pd.Series(dtype=float)
    end = parse_prior_day_series(table_df["PTMEDENDDAY"], "PTMEDENDDAY") if n else pd.Series(dtype=float)
    resp = clean_text_series(table_df["PTMEDBRESP"]) if n else pd.Series(dtype=object)
    reas = clean_text_series(table_df["PTMEDREAS"]) if n else pd.Series(dtype=object)
    start_arr = start.to_numpy(dtype=float)
    end_arr = end.to_numpy(dtype=float)
    blob_start = start_text.to_numpy(dtype=bool) if n else np.zeros(0, dtype=bool)
    blob_end = end_text.to_numpy(dtype=bool) if n else np.zeros(0, dtype=bool)
    blank_start = ~blob_start
    blank_end = ~blob_end
    finite_start = np.isfinite(start_arr)
    finite_end = np.isfinite(end_arr)
    future_start = finite_start & (start_arr > DAY_LIMIT)
    future_end = finite_end & (end_arr > DAY_LIMIT)
    end_before_start = finite_start & finite_end & (end_arr < start_arr)
    eligible_start = finite_start & (start_arr <= DAY_LIMIT)
    eligible_end = finite_end & (end_arr <= DAY_LIMIT)
    eligible_completed = eligible_start & eligible_end & (start_arr <= end_arr)
    resp_nonblank = resp.to_numpy(dtype=object).astype(str) != ""
    reas_nonblank = reas.to_numpy(dtype=object).astype(str) != ""
    linked_nonblank = resp_nonblank | reas_nonblank
    unknown_end_with_response = blank_end & resp_nonblank
    unknown_end_with_reason = blank_end & reas_nonblank
    unknown_start_with_response = blank_start & resp_nonblank
    unknown_start_with_reason = blank_start & reas_nonblank
    unknown_start_with_linked = blank_start & linked_nonblank
    future_end_with_response = future_end & resp_nonblank
    future_end_with_reason = future_end & reas_nonblank
    future_end_with_linked = future_end & linked_nonblank
    ambiguous_timing = (~eligible_completed) & (~future_start)
    patients_all = int(table_df["USUBJID"].astype(str).nunique()) if n else 0
    patients_future_start = int(table_df.loc[future_start, "USUBJID"].astype(str).nunique()) if future_start.any() else 0
    patients_future_end = int(table_df.loc[future_end, "USUBJID"].astype(str).nunique()) if future_end.any() else 0
    patients_linked_nonblank = int(table_df.loc[linked_nonblank, "USUBJID"].astype(str).nunique()) if linked_nonblank.any() else 0
    counts = {
        "rows": int(n),
        "patients": patients_all,
        "future_start_rows": int(future_start.sum()),
        "future_start_patients": patients_future_start,
        "future_end_rows": int(future_end.sum()),
        "future_end_patients": patients_future_end,
        "blank_start_rows": int(blank_start.sum()),
        "blank_end_rows": int(blank_end.sum()),
        "end_before_start_rows": int(end_before_start.sum()),
        "eligible_completed_rows": int(eligible_completed.sum()),
        "ambiguous_timing_rows": int(ambiguous_timing.sum()),
        "ambiguous_treatment_rows": int(ambiguous_timing.sum()),
        "future_end_with_response_rows": int(future_end_with_response.sum()),
        "future_end_with_reason_rows": int(future_end_with_reason.sum()),
        "future_end_with_linked_rows": int(future_end_with_linked.sum()),
        "unknown_end_with_response_rows": int(unknown_end_with_response.sum()),
        "unknown_end_with_reason_rows": int(unknown_end_with_reason.sum()),
        "unknown_start_with_response_rows": int(unknown_start_with_response.sum()),
        "unknown_start_with_reason_rows": int(unknown_start_with_reason.sum()),
        "unknown_start_with_response_or_reason_rows": int(unknown_start_with_linked.sum()),
        "linked_response_nonblank_rows": int(resp_nonblank.sum()),
        "linked_reason_nonblank_rows": int(reas_nonblank.sum()),
        "linked_any_nonblank_rows": int(linked_nonblank.sum()),
        "linked_any_nonblank_patients": patients_linked_nonblank,
    }
    booleans = {
        "future_start": future_start,
        "future_end": future_end,
        "blank_start": blank_start,
        "blank_end": blank_end,
        "end_before_start": end_before_start,
        "eligible_completed": eligible_completed,
        "ambiguous_timing": ambiguous_timing,
        "linked_response_nonblank": resp_nonblank,
        "linked_reason_nonblank": reas_nonblank,
        "linked_any_nonblank": linked_nonblank,
        "future_end_with_linked": future_end_with_linked,
        "start_values": start_arr,
        "end_values": end_arr,
    }
    return {"counts": counts, "booleans": booleans, "start_numeric": start, "end_numeric": end}


def validate_prior_med_eligibility(
    table_df: pd.DataFrame,
    policy_id: str,
) -> dict[str, Any]:
    """Strict fail-closed validator applied before any corrected feature build or transform."""
    if policy_id not in CORRECTED_POLICY_IDS:
        raise PriorMedEligibilityError(
            f"Unsupported corrected policy_id: {policy_id!r}; corrected paths require one of {CORRECTED_POLICY_IDS}"
        )
    _require_table(table_df)
    status = prior_med_temporal_status(table_df)
    counts = status["counts"]
    if counts["future_start_rows"] > 0:
        raise PriorMedEligibilityError(
            f"{policy_id}: explicit future PriorMED start >{DAY_LIMIT:g} rejected before feature construction "
            f"(rows={counts['future_start_rows']}, patients={counts['future_start_patients']})"
        )
    if policy_id == P1_POLICY_ID and counts["future_end_with_linked_rows"] > 0:
        raise PriorMedEligibilityError(
            f"{policy_id}: explicit future PriorMED end >{DAY_LIMIT:g} with nonblank linked "
            f"PTMEDBRESP/PTMEDREAS rejected before feature construction "
            f"(rows={counts['future_end_with_linked_rows']})"
        )
    return {
        "policy_id": policy_id,
        "eligibility_layer_version": ELIGIBILITY_LAYER_VERSION,
        "status": "PASS",
        "rejected_future_start_rows": 0,
        "rejected_future_end_with_linked_rows": 0,
        "observed_future_end_rows_permitted_under_policy": int(counts["future_end_rows"]),
        "observed_future_end_with_linked_rows_permitted_for_masking": (
            int(counts["future_end_with_linked_rows"]) if policy_id in (P2_POLICY_ID, P3_POLICY_ID) else 0
        ),
        "source_row_count": int(counts["rows"]),
    }


def apply_prior_med_policy(
    table_df: pd.DataFrame,
    policy_id: str,
) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Validate and transform a PriorMED table under a corrected policy.

    Eligibility is evaluated row-by-row on the raw documented fields before any
    grouping/aggregation. No row is silently deleted, no date is fabricated, and
    class/setting/start/end columns are preserved for all corrected policies.
    """
    validation = validate_prior_med_eligibility(table_df, policy_id)
    status = prior_med_temporal_status(table_df)
    counts = status["counts"]
    booleans = status["booleans"]
    out = table_df.copy(deep=True)
    masked_rows = np.zeros(len(table_df), dtype=bool)
    if policy_id == P1_POLICY_ID:
        # Correctness guard only: valid permitted inputs are preserved exactly.
        pass
    elif policy_id == P2_POLICY_ID:
        eligible = booleans["eligible_completed"]
        mask = ~eligible
        for col in LINKED_FIELDS:
            if len(out):
                out.loc[mask, col] = ""
        masked_rows = mask & booleans["linked_any_nonblank"]
    elif policy_id == P3_POLICY_ID:
        for col in LINKED_FIELDS:
            if len(out):
                out[col] = ""
        masked_rows = booleans["linked_any_nonblank"]
    else:  # pragma: no cover - validate_prior_med_eligibility already blocks
        raise PriorMedEligibilityError(f"Unsupported corrected policy_id: {policy_id!r}")
    if len(out):
        out = out.loc[:, list(table_df.columns)].copy(deep=True)
    patients_masked = (
        int(table_df.loc[masked_rows, "USUBJID"].astype(str).nunique())
        if bool(np.any(masked_rows))
        else 0
    )
    metadata = {
        "policy_id": policy_id,
        "eligibility_layer_version": ELIGIBILITY_LAYER_VERSION,
        "validation": validation,
        "status": "PASS",
        "source_row_count": int(len(table_df)),
        "output_row_count": int(len(out)),
        "rows_removed": 0,
        "patients_removed": 0,
        "linked_nonblank_rows_masked": int(np.sum(masked_rows)),
        "linked_nonblank_patients_masked": int(patients_masked),
        "linked_rows_masked_total": int(
            np.sum((~booleans["eligible_completed"]) & (booleans["linked_any_nonblank"]))
            if policy_id == P2_POLICY_ID else
            (np.sum(booleans["linked_any_nonblank"]) if policy_id == P3_POLICY_ID else 0)
        ),
        "nondependent_columns_preserved": ["USUBJID", "PTMEDNAM", "PTMEDSTARTDAY", "PTMEDENDDAY", "PTMEDSET"],
        "future_end_alone_unavailable_to_features": True,
        "no_fabricated_dates_or_outcomes": True,
        "no_silent_rows_or_patients_dropped": True,
        "outcomes_unchanged": True,
    }
    return out, metadata


def combine_n07_risk(
    a_normalized: np.ndarray,
    b_normalized: np.ndarray,
    c_raw: np.ndarray,
) -> np.ndarray:
    """Exact unbounded N07 arithmetic: no clipping or second normalization."""
    a = np.asarray(a_normalized, dtype=np.float64)
    b = np.asarray(b_normalized, dtype=np.float64)
    c = np.asarray(c_raw, dtype=np.float64)
    if a.shape != b.shape or a.shape != c.shape or a.ndim != 1:
        raise PriorMedEligibilityError("N07 component arrays must be same-length 1-D arrays")
    if not (bool(np.isfinite(a).all()) and bool(np.isfinite(b).all()) and bool(np.isfinite(c).all())):
        raise PriorMedEligibilityError("N07 component arrays must be finite")
    return (a + b + c) / 3.0


def policy_source_sha256() -> str:
    """Return SHA-256 of this authoritative eligibility source file when available."""
    try:
        data = open(__file__, "rb").read()
    except OSError:
        return ""
    return hashlib.sha256(data).hexdigest()

PRIOR_MED_FEATURE_ORDER = (
    "priormed_class_1",
    "priormed_class_2",
    "priormed_class_3",
    "priormed_class_4",
    "priormed_class_5",
    "priormed_class_6",
    "priormed_recorded_class_count",
    "priormed_setting_adjuvant",
    "priormed_setting_neoadjuvant",
    "priormed_setting_other",
    "priormed_response_favorable",
    "priormed_response_progression",
    "priormed_response_stable",
    "priormed_reason_progression_induced",
    "priormed_valid_duration_max_days",
    "priormed_valid_duration_median_days",
    "priormed_days_since_latest_known_end",
    "priormed_days_since_earliest_known_start",
)


def _group_status_pure(values: list[Any]) -> str | None:
    normalized: list[str | None] = []
    for v in values:
        if v is None or (isinstance(v, float) and np.isnan(v)) or pd.isna(v):
            normalized.append(None)
        else:
            text = str(v).strip()
            normalized.append(text if text else None)
    nonblank = {v for v in normalized if v is not None}
    has_blank = any(v is None for v in normalized)
    if len(nonblank) == 0:
        return None
    if len(nonblank) > 1:
        return None
    if has_blank and len(normalized) > 1:
        return None
    return next(iter(nonblank))


def build_prior_med_block_with_policy(
    patient_ids: Sequence[str],
    table_df: pd.DataFrame,
    policy_id: str,
) -> pd.DataFrame:
    """Versioned PriorMED feature block with explicit pre-grouping eligibility.

    P2/P3 only: linked response/reason consensus is computed over rows that are
    eligible for linked completion information, so an ineligible duplicate row
    cannot conflict with or override an eligible row's linked information.
    All nonlinked class/setting/start/end/duration/recency logic is identical to
    the historical M5 PriorMED block. P1/historical callers must use historical
    M5 builder directly for exact replay.
    """
    if policy_id not in (P2_POLICY_ID, P3_POLICY_ID):
        raise PriorMedEligibilityError("Versioned eligible-linked block supports P2/P3 only")
    _require_table(table_df)
    status = prior_med_temporal_status(table_df)
    n = len(patient_ids)
    feature_names = list(PRIOR_MED_FEATURE_ORDER)
    arrays: dict[str, list[float]] = {name: [np.nan] * n for name in feature_names}
    if len(table_df) == 0:
        return pd.DataFrame(arrays, index=pd.RangeIndex(n), columns=feature_names)
    cls_txt = clean_text_series(table_df["PTMEDNAM"])
    if bool((cls_txt == "").any()):
        raise PriorMedEligibilityError("PTMEDNAM contains unexpected blank values")
    invalid_cls = ~cls_txt.isin({str(i) for i in range(1, 7)})
    if bool(invalid_cls.any()):
        raise PriorMedEligibilityError("PTMEDNAM contains values outside documented encoding")
    start = status["start_numeric"].astype(float)
    end = status["end_numeric"].astype(float)
    # Historical M5 behavior masks >99 endpoints; corrected future starts are already rejected above.
    start = start.where(np.isfinite(start) & (start <= DAY_LIMIT), np.nan)
    end = end.where(np.isfinite(end) & (end <= DAY_LIMIT), np.nan)
    setting = clean_text_series(table_df["PTMEDSET"])
    resp = clean_text_series(table_df["PTMEDBRESP"])
    reas = clean_text_series(table_df["PTMEDREAS"])
    for name, series, allowed in (
        ("PTMEDSET", setting, {"1", "2", "3"}),
        ("PTMEDBRESP", resp, {"1", "2", "3", "4"}),
        ("PTMEDREAS", reas, {"1", "2"}),
    ):
        nonmissing = series[series != ""]
        if bool((~nonmissing.isin(allowed)).any()):
            raise PriorMedEligibilityError(f"{name} contains values outside documented encoding")
    eligible_linked = (
        status["booleans"]["eligible_completed"].copy()
        if policy_id == P2_POLICY_ID
        else np.zeros(len(table_df), dtype=bool)
    )
    by_patient: dict[str, list[dict[str, Any]]] = {}
    for i in range(len(table_df)):
        pid = str(table_df["USUBJID"].iloc[i])
        by_patient.setdefault(pid, []).append({
            "class": str(cls_txt.iloc[i]),
            "start": float(start.iloc[i]) if np.isfinite(start.iloc[i]) else np.nan,
            "end": float(end.iloc[i]) if np.isfinite(end.iloc[i]) else np.nan,
            "setting": setting.iloc[i] if setting.iloc[i] != "" else None,
            "resp": resp.iloc[i] if resp.iloc[i] != "" else None,
            "reason": reas.iloc[i] if reas.iloc[i] != "" else None,
            "linked_eligible": bool(eligible_linked[i]),
        })
    for idx, pid in enumerate(patient_ids):
        rows = by_patient.get(str(pid), [])
        if not rows:
            continue
        classes = {str(r["class"]) for r in rows}
        for i in range(1, 7):
            arrays[f"priormed_class_{i}"][idx] = 1.0 if str(i) in classes else 0.0
        arrays["priormed_recorded_class_count"][idx] = float(len(classes))
        groups: dict[str, list[dict[str, Any]]] = {}
        for r in rows:
            token = f"{r['class']}|" + (f"{r['start']:.10g}" if np.isfinite(r["start"]) else "__BLANK__")
            groups.setdefault(token, []).append(r)
        setting_known: list[str] = []
        resp_known: list[str] = []
        reason_known: list[str] = []
        start_days: list[float] = []
        end_days: list[float] = []
        valid_durations: list[float] = []
        for grp in groups.values():
            start_nums = [float(r["start"]) for r in grp if np.isfinite(r["start"])]
            s_val_num = start_nums[0] if len(start_nums) == len(grp) and len(set(start_nums)) == 1 else None
            for r in grp:
                if np.isfinite(r["start"]):
                    start_days.append(float(r["start"]))
            setting_val = _group_status_pure([r["setting"] for r in grp])
            if setting_val is not None:
                setting_known.append(setting_val)
            eligible_rows = [r for r in grp if r["linked_eligible"]]
            if eligible_rows:
                resp_val = _group_status_pure([r["resp"] for r in eligible_rows])
                if resp_val is not None:
                    resp_known.append(resp_val)
                reason_val = _group_status_pure([r["reason"] for r in eligible_rows])
                if reason_val is not None:
                    reason_known.append(reason_val)
            end_raw = [r["end"] for r in grp]
            if all(np.isfinite(v) for v in end_raw) and len(set(float(v) for v in end_raw)) == 1:
                end_val = float(end_raw[0])
                end_days.append(end_val)
                if s_val_num is not None:
                    duration = end_val - float(s_val_num)
                    if duration >= 0:
                        valid_durations.append(duration)
        if setting_known:
            arrays["priormed_setting_adjuvant"][idx] = 1.0 if "1" in setting_known else 0.0
            arrays["priormed_setting_neoadjuvant"][idx] = 1.0 if "2" in setting_known else 0.0
            arrays["priormed_setting_other"][idx] = 1.0 if "3" in setting_known else 0.0
        if resp_known:
            arrays["priormed_response_favorable"][idx] = 1.0 if any(v in {"1", "2"} for v in resp_known) else 0.0
            arrays["priormed_response_progression"][idx] = 1.0 if "4" in resp_known else 0.0
            arrays["priormed_response_stable"][idx] = 1.0 if "3" in resp_known else 0.0
        if reason_known:
            arrays["priormed_reason_progression_induced"][idx] = 1.0 if "1" in reason_known else 0.0
        if valid_durations:
            arrays["priormed_valid_duration_max_days"][idx] = float(max(valid_durations))
            arrays["priormed_valid_duration_median_days"][idx] = float(np.median(valid_durations))
        if end_days:
            arrays["priormed_days_since_latest_known_end"][idx] = -float(max(end_days))
        if start_days:
            arrays["priormed_days_since_earliest_known_start"][idx] = -float(min(start_days))
    return pd.DataFrame(arrays, index=pd.RangeIndex(n), columns=feature_names)


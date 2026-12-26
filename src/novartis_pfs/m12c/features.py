"""M12C clinically motivated feature blocks built from documented raw fields.

Blocks:
- T: toxicity burden from CTCCOUNT/SAECOUNT, AEACNRIB and supported masked
  CTCSOC/CTCHLG/SAESOC/SAEHLG category counts. CTCCOUNT/CTCSOC/CTCHLG are the
  documented observation-window CTCAE Grade >= 3 adverse-event total/category
  counts (M12A.1 semantic erratum). Exact individual grades, onset dates and
  masked category identities are NOT inferred.
- P: ordered prior-treatment representation from PriorMED/PriorRAD/PriorSUR.
  Masked treatment class codes 1-6 are kept as opaque classes; RADIOLOC uses
  only its documented anatomical categories 1-6 (M12A.1). No confirmed
  treatment-line number is invented and no missing prior record is treated as
  confirmed absence.
- H: supported masked medical-history/concomitant-medication category count
  columns (MHSOC/MHHLG/CMATC) beyond coarse aggregates; masked identities are
  never mapped.
- I: fixed small panel of clinically motivated cross-block interactions.

All features are fixed deterministic formulas, temporally restricted to
observations available through Day 99 inclusive, outcome-independent,
row-order invariant and patient-identifier free.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Mapping, Sequence

import numpy as np
import pandas as pd

from novartis_pfs.features.m5_factory import (
    CMATC_COLUMNS,
    CTCSOC_COLUMNS,
    CTCHLG_COLUMNS,
    MHSOC_COLUMNS,
    MHHLG_COLUMNS,
    SAEHLG_COLUMNS,
    SAESOC_COLUMNS,
)

M12C_FEATURE_VERSION = "m12c-features-v1"
M12C_FEATURE_MANIFEST_VERSION = "m12c-feature-manifest-v1"

BASE_COMPACT_COLUMNS: tuple[str, ...] = (
    "age_group",
    "menopausal_status",
    "ethnicity",
    "stage_initial",
    "stage_baseline",
    "time_since_initial_diagnosis_days",
    "metastatic_indicator",
    "locoregional_indicator",
    "metastatic_location_slot_1",
    "metastatic_location_slot_2",
    "metastatic_location_slot_3",
    "metastatic_location_slot_4",
    "metastatic_location_slot_5",
    "metastatic_location_slot_6",
    "receptor_status_slot_1",
    "receptor_status_slot_2",
    "receptor_status_slot_3",
    "histologic_grade_ordinal",
    "histologic_grade_unknown",
    "therapy_class_serd",
    "therapy_class_nsai",
    "therapy_class_sai",
    "therapy_class_chemotherapy",
    "ecog_baseline",
    "ecog_latest",
    "ecog_change",
    "ecog_best",
    "ecog_worst",
    "ecog_improved",
    "ecog_worsened",
)

SAEHLG_SUPPORTED_INDICES: tuple[int, ...] = tuple(
    int(c.split("_")[1]) for c in SAEHLG_COLUMNS
)
CMATC_SUPPORTED_INDICES: tuple[int, ...] = tuple(
    int(c.split("_")[1]) for c in CMATC_COLUMNS
)

TOX_COMPACT_COLUMNS: tuple[str, ...] = (
    "m12c_tox_ctc_total",
    "m12c_tox_sae_total",
    "m12c_tox_ctc_log1p",
    "m12c_tox_sae_log1p",
    "m12c_tox_ctc_multi",
    "m12c_tox_sae_multi",
    "m12c_tox_any_burden",
    "m12c_tox_ctc_soc_nonzero_slot_count",
    "m12c_tox_ctc_hlg_nonzero_slot_count",
    "m12c_tox_sae_soc_nonzero_slot_count",
    "m12c_tox_sae_hlg_nonzero_slot_count",
    "m12c_tox_ctc_soc_detail_sum",
    "m12c_tox_ctc_hlg_detail_sum",
    "m12c_tox_sae_soc_detail_sum",
    "m12c_tox_sae_hlg_detail_sum",
    "m12c_tox_aeacnrib_1",
    "m12c_tox_aeacnrib_2",
    "m12c_tox_ctc_positive_without_detail",
    "m12c_tox_ctc_positive_without_hlg",
    "m12c_tox_sae_positive_without_detail",
    "m12c_tox_sae_positive_without_hlg",
)

TOX_DOCUMENTATION_SENSITIVE_COLUMNS: tuple[str, ...] = (
    "m12c_tox_ctc_positive_without_detail",
    "m12c_tox_ctc_positive_without_hlg",
    "m12c_tox_sae_positive_without_detail",
    "m12c_tox_sae_positive_without_hlg",
)

TOX_CODED_COLUMNS: tuple[str, ...] = (
    tuple(f"m12c_tox_ctcsoc_slot_{i:02d}" for i in range(1, 18))
    + tuple(f"m12c_tox_ctchlg_slot_{i:02d}" for i in range(1, 26))
    + tuple(f"m12c_tox_saesoc_slot_{i:02d}" for i in range(1, 18))
    + tuple(f"m12c_tox_saehlg_slot_{i:02d}" for i in SAEHLG_SUPPORTED_INDICES)
)

HISTORY_SUMMARY_COLUMNS: tuple[str, ...] = (
    "m12c_mh_count_total",
    "m12c_cm_count_total",
    "m12c_mh_soc_nonzero_slot_count",
    "m12c_mh_hlg_nonzero_slot_count",
    "m12c_cm_atc_nonzero_slot_count",
    "m12c_mh_soc_detail_sum",
    "m12c_mh_hlg_detail_sum",
    "m12c_cm_atc_detail_sum",
    "m12c_mh_positive_without_any_detail",
    "m12c_mh_positive_without_hlg",
)

HISTORY_DOCUMENTATION_SENSITIVE_COLUMNS: tuple[str, ...] = (
    "m12c_mh_positive_without_any_detail",
    "m12c_mh_positive_without_hlg",
)

HISTORY_SLOT_COLUMNS: tuple[str, ...] = (
    tuple(f"m12c_mh_soc_slot_{i:02d}" for i in range(1, 25))
    + tuple(f"m12c_mh_hlg_slot_{i:02d}" for i in range(1, 73))
    + tuple(f"m12c_cm_atc_slot_{i:02d}" for i in CMATC_SUPPORTED_INDICES)
)

HISTORY_COLUMNS: tuple[str, ...] = HISTORY_SUMMARY_COLUMNS + HISTORY_SLOT_COLUMNS

PRIOR_MED_COLUMNS: tuple[str, ...] = (
    "m12c_prior_med_record_count",
    "m12c_prior_med_class_count",
    "m12c_prior_med_episode_count",
    "m12c_prior_med_same_day_multi_class_day_count",
    "m12c_prior_med_start_day_count",
    "m12c_prior_med_orderable_start_day_count",
    "m12c_prior_med_latest_start_days_before_baseline",
    "m12c_prior_med_recent_180d",
    "m12c_prior_med_remote_365d",
    *tuple(f"m12c_prior_med_latest_class_{i}" for i in range(1, 7)),
    "m12c_prior_med_latest_multi_class_flag",
    *tuple(f"m12c_prior_med_earliest_class_{i}" for i in range(1, 7)),
    "m12c_prior_med_ordered_transition_count",
    "m12c_prior_med_class_switch_count",
    "m12c_prior_med_class_switch_fraction",
    "m12c_prior_med_same_class_repeat_count",
    "m12c_prior_med_any_class_switch",
    "m12c_prior_med_episodes_recent_180d",
    "m12c_prior_med_episodes_remote_365d",
    "m12c_prior_med_completed_episode_count",
    "m12c_prior_med_completed_duration_total",
    "m12c_prior_med_completed_duration_mean",
    "m12c_prior_med_completed_duration_max",
    "m12c_prior_med_latest_completed_duration",
    "m12c_prior_med_latest_regimen_duration",
    "m12c_prior_med_known_treatment_free_interval_count",
    "m12c_prior_med_treatment_free_interval_latest",
    "m12c_prior_med_treatment_free_interval_max",
    "m12c_prior_med_treatment_free_interval_mean",
    "m12c_prior_med_any_positive_treatment_free_interval",
    "m12c_prior_med_latest_response_favorable",
    "m12c_prior_med_latest_response_stable",
    "m12c_prior_med_latest_response_progression",
    "m12c_prior_med_latest_reason_progression_induced",
    "m12c_prior_med_progression_reason_documented_count",
    "m12c_prior_med_other_reason_documented_count",
    "m12c_prior_med_progression_reason_fraction",
    "m12c_prior_med_progression_response_documented_count",
    "m12c_prior_med_favorable_response_documented_count",
    "m12c_prior_med_progression_response_and_reason_group_count",
)

PRIOR_RAD_COLUMNS: tuple[str, ...] = (
    "m12c_prior_rad_record_count",
    "m12c_prior_rad_distinct_start_day_count",
    "m12c_prior_rad_latest_start_days_before_baseline",
    "m12c_prior_rad_recent_180d",
    "m12c_prior_rad_remote_365d",
    "m12c_prior_rad_same_start_multi_location_day_count",
    *tuple(f"m12c_prior_rad_latest_location_{i}" for i in range(1, 7)),
    *tuple(f"m12c_prior_rad_earliest_location_{i}" for i in range(1, 7)),
    "m12c_prior_rad_latest_setting_adjuvant",
    "m12c_prior_rad_latest_setting_neoadjuvant",
    "m12c_prior_rad_latest_setting_other",
    "m12c_prior_rad_completed_course_count",
    "m12c_prior_rad_completed_duration_total",
    "m12c_prior_rad_completed_duration_mean",
    "m12c_prior_rad_completed_duration_max",
    "m12c_prior_rad_latest_completed_duration",
    "m12c_prior_rad_courses_recent_180d",
    "m12c_prior_rad_courses_remote_365d",
)

PRIOR_SUR_COLUMNS: tuple[str, ...] = (
    "m12c_prior_sur_record_count",
    "m12c_prior_sur_distinct_day_count",
    "m12c_prior_sur_latest_day_before_baseline",
    "m12c_prior_sur_recent_365d",
    "m12c_prior_sur_multiple_distinct_days",
    "m12c_prior_sur_latest_residual_0",
    "m12c_prior_sur_latest_residual_1",
    "m12c_prior_sur_latest_residual_98",
    "m12c_prior_sur_latest_residual_99",
)

PRIOR_COLUMNS: tuple[str, ...] = PRIOR_MED_COLUMNS + PRIOR_RAD_COLUMNS + PRIOR_SUR_COLUMNS

INTERACTION_COLUMNS: tuple[str, ...] = (
    "m12c_inter_tox_ctc_x_ecog_baseline",
    "m12c_inter_tox_sae_x_ecog_worst",
    "m12c_inter_tox_ctc_x_prior_episode_count",
    "m12c_inter_ecog_worst_x_prior_episode_count",
    "m12c_inter_tox_ctc_x_cm_burden",
    "m12c_inter_tox_ctc_x_baseline_therapy_class_count",
    "m12c_inter_tox_sae_x_baseline_therapy_class_count",
    "m12c_inter_prior_switch_count_x_ecog_worst",
    "m12c_inter_prior_episode_count_x_baseline_therapy_class_count",
    "m12c_inter_cm_burden_x_ecog_worst",
)

ALL_NEW_COLUMNS: tuple[str, ...] = (
    TOX_COMPACT_COLUMNS
    + TOX_CODED_COLUMNS
    + PRIOR_COLUMNS
    + HISTORY_COLUMNS
    + INTERACTION_COLUMNS
)

ACQUISITION_DOCUMENTATION_SENSITIVE_COLUMNS: frozenset[str] = frozenset(
    TOX_DOCUMENTATION_SENSITIVE_COLUMNS + HISTORY_DOCUMENTATION_SENSITIVE_COLUMNS
)

CANDIDATE_BLOCKS: dict[str, tuple[str, ...]] = {
    "REF_K03_CLEAN": (),
    "M12C_TOXICITY_COMPACT": ("T_COMPACT",),
    "M12C_TOXICITY_CODED": ("T_COMPACT", "T_CODED"),
    "M12C_PRIOR_SEQUENCE": ("P",),
    "M12C_HISTORY_MEDICATION": ("H",),
    "M12C_COMBINED_CLINICAL": ("T_COMPACT", "T_CODED", "P", "H"),
    "M12C_COMBINED_INTERACTIONS": ("T_COMPACT", "T_CODED", "P", "H", "I"),
}

BLOCK_COLUMN_MAP: dict[str, tuple[str, ...]] = {
    "BASE": BASE_COMPACT_COLUMNS,
    "T_COMPACT": TOX_COMPACT_COLUMNS,
    "T_CODED": TOX_CODED_COLUMNS,
    "P": PRIOR_COLUMNS,
    "H": HISTORY_COLUMNS,
    "I": INTERACTION_COLUMNS,
}


class M12CFeatureError(RuntimeError):
    """Invalid M12C feature input, encoding or contract violation."""


def candidate_feature_columns(candidate_id: str) -> tuple[str, ...]:
    if candidate_id not in CANDIDATE_BLOCKS:
        raise M12CFeatureError(f"Unknown M12C candidate: {candidate_id}")
    cols: list[str] = list(BASE_COMPACT_COLUMNS)
    for block in CANDIDATE_BLOCKS[candidate_id]:
        cols.extend(BLOCK_COLUMN_MAP[block])
    if len(cols) != len(set(cols)):
        raise M12CFeatureError(f"Duplicate M12C candidate feature columns for {candidate_id}")
    return tuple(cols)


# ---------------------------------------------------------------------------
# Parsing helpers
# ---------------------------------------------------------------------------


def _strip_series(series: pd.Series) -> pd.Series:
    obj = series.astype(object)
    missing = obj.isna()
    text = obj.where(~missing, "").astype(str).str.strip()
    return text.mask(text.eq(""), pd.NA)


def _parse_numeric(series: pd.Series, column: str) -> np.ndarray:
    text = _strip_series(series)
    parsed = pd.to_numeric(text, errors="coerce")
    if bool((text.notna() & parsed.isna()).any()):
        raise M12CFeatureError(f"{column} contains non-numeric nonblank values")
    arr = parsed.to_numpy(dtype=float)
    if bool((text.notna().to_numpy() & ~np.isfinite(arr)).any()):
        raise M12CFeatureError(f"{column} contains non-finite values")
    arr[text.isna().to_numpy()] = np.nan
    return arr


def _parse_codes(series: pd.Series, column: str, allowed: set[str]) -> np.ndarray:
    text = _strip_series(series)
    nonmissing = text.dropna()
    invalid = ~nonmissing.isin(allowed)
    if bool(invalid.any()):
        raise M12CFeatureError(f"{column} contains values outside documented encoding")
    out = np.empty(len(series), dtype=object)
    vals = text.to_numpy(dtype=object)
    for i, v in enumerate(vals):
        out[i] = None if (pd.isna(v) or str(v) == "") else str(v)
    return out


def _parse_day_prior(series: pd.Series, column: str) -> np.ndarray:
    text = _strip_series(series)
    parsed = pd.to_numeric(text, errors="coerce")
    if bool((text.notna() & parsed.isna()).any()):
        raise M12CFeatureError(f"{column} contains non-numeric nonblank values")
    arr = parsed.to_numpy(dtype=float)
    if bool((text.notna().to_numpy() & ~np.isfinite(arr)).any()):
        raise M12CFeatureError(f"{column} contains non-finite values")
    arr[text.isna().to_numpy()] = np.nan
    # Future / post-landmark masked endpoints are unavailable, never extrapolated.
    arr[arr > 99.0] = np.nan
    return arr


def _sort_key_rows(frame: pd.DataFrame) -> list[tuple[str, ...]]:
    return [
        tuple("" if (pd.isna(v)) else str(v).strip() for v in row)
        for row in frame.astype(object).itertuples(index=False, name=None)
    ]


def _canonical_row_order(frame: pd.DataFrame) -> np.ndarray:
    keys = _sort_key_rows(frame)
    order = sorted(range(len(keys)), key=lambda i: keys[i])
    return np.asarray(order, dtype=int)


def _safe_log1p(arr: np.ndarray) -> np.ndarray:
    out = np.full(len(arr), np.nan, dtype=float)
    finite = np.isfinite(arr)
    if bool(np.any(finite & (arr < 0.0))):
        raise M12CFeatureError("Negative count encountered before log1p")
    out[finite] = np.log1p(arr[finite])
    return out


def _detail_summary(
    slots: pd.DataFrame,
    total: np.ndarray,
    *,
    prefix: str,
    any_pos: np.ndarray,
    any_nonblank: np.ndarray,
    slot_positive_counts: np.ndarray,
    slot_sums: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Return nonzero-slot count, detail sum, positive-without-detail flag.

    Blank slots encode unavailable detail; literal 0 is a known zero category
    count. If a positive documented total has no nonzero detail, detail
    summaries remain NaN while the documentation flag records the pruned/
    missing category state. For a zero total with blank details, zero summary
    is semantically known (no events).
    """
    n = len(total)
    slot_count = np.full(n, np.nan, dtype=float)
    detail_sum = np.full(n, np.nan, dtype=float)
    flag = np.full(n, np.nan, dtype=float)
    finite_total = np.isfinite(total)
    total_zero = finite_total & (total == 0.0)
    total_pos = finite_total & (total > 0.0)
    have_any_slot = any_nonblank
    slot_count[have_any_slot] = slot_positive_counts[have_any_slot]
    detail_sum[have_any_slot] = slot_sums[have_any_slot]
    slot_count[~have_any_slot & total_zero] = 0.0
    detail_sum[~have_any_slot & total_zero] = 0.0
    flag[finite_total] = 0.0
    flag[total_pos & ~any_pos] = 1.0
    return slot_count, detail_sum, flag


# ---------------------------------------------------------------------------
# Block T — toxicity burden
# ---------------------------------------------------------------------------


def build_toxicity_block(raw_main: pd.DataFrame, patient_ids: Sequence[str]) -> pd.DataFrame:
    ids = [str(x) for x in patient_ids]
    if "USUBJID" not in raw_main.columns:
        raise M12CFeatureError("Toxicity block requires USUBJID in raw main source")
    work = raw_main.copy(deep=True)
    work["USUBJID"] = work["USUBJID"].astype(str)
    if len(set(work["USUBJID"])) != len(work):
        raise M12CFeatureError("Raw main source contains duplicate USUBJID")
    if set(work["USUBJID"]) != set(ids):
        raise M12CFeatureError("Raw main source IDs differ from patient IDs")
    work = work.set_index("USUBJID").loc[ids].reset_index()

    required = ["CTCCOUNT", "SAECOUNT", "AEACNRIB", *CTCSOC_COLUMNS, *CTCHLG_COLUMNS, *SAESOC_COLUMNS, *SAEHLG_COLUMNS]
    missing = [c for c in required if c not in work.columns]
    if missing:
        raise M12CFeatureError(f"Missing toxicity columns: {missing[:8]}")

    ctc = _parse_numeric(work["CTCCOUNT"], "CTCCOUNT")
    sae = _parse_numeric(work["SAECOUNT"], "SAECOUNT")
    if bool(np.any((ctc < 0) | (sae < 0))):
        raise M12CFeatureError("Negative toxicity totals")
    ae_code = _strip_series(work["AEACNRIB"])
    bad_ae = ae_code.dropna()[~ae_code.dropna().isin({"1", "2"})]
    if len(bad_ae):
        raise M12CFeatureError("AEACNRIB values outside documented codes 1/2")

    def slots(columns: Sequence[str]) -> tuple[pd.DataFrame, np.ndarray]:
        raw = work.loc[:, list(columns)].copy()
        parsed = raw.apply(lambda s: _parse_numeric(s, str(s.name)))
        if bool(np.any(parsed.to_numpy(dtype=float) < 0)):
            raise M12CFeatureError("Negative toxicity slot count")
        nonblank = np.array(
            [
                any((not pd.isna(v)) and str(v).strip() != "" for v in row)
                for row in raw.astype(object).itertuples(index=False, name=None)
            ],
            dtype=bool,
        )
        return parsed, nonblank

    ctc_soc, ctc_soc_nb = slots(CTCSOC_COLUMNS)
    ctc_hlg, ctc_hlg_nb = slots(CTCHLG_COLUMNS)
    sae_soc, sae_soc_nb = slots(SAESOC_COLUMNS)
    sae_hlg, sae_hlg_nb = slots(SAEHLG_COLUMNS)

    def pos_summary(df: pd.DataFrame, nb: np.ndarray):
        arr = df.to_numpy(dtype=float)
        pos = arr > 0.0
        any_pos = np.any(pos, axis=1)
        pos_count = pos.sum(axis=1).astype(float)
        sums = np.where(np.isfinite(arr), arr, 0.0)
        # Only finite sums when at least one slot value is known.
        row_finite = np.isfinite(arr).any(axis=1)
        total_sum = np.where(row_finite, np.nansum(arr, axis=1), np.nan)
        return any_pos, nb, pos_count, total_sum

    ctc_soc_any, ctc_soc_nb2, ctc_soc_cnt, ctc_soc_sum = pos_summary(ctc_soc, ctc_soc_nb)
    ctc_hlg_any, ctc_hlg_nb2, ctc_hlg_cnt, ctc_hlg_sum = pos_summary(ctc_hlg, ctc_hlg_nb)
    sae_soc_any, sae_soc_nb2, sae_soc_cnt, sae_soc_sum = pos_summary(sae_soc, sae_soc_nb)
    sae_hlg_any, sae_hlg_nb2, sae_hlg_cnt, sae_hlg_sum = pos_summary(sae_hlg, sae_hlg_nb)

    out: dict[str, np.ndarray] = {}
    out["m12c_tox_ctc_total"] = ctc
    out["m12c_tox_sae_total"] = sae
    out["m12c_tox_ctc_log1p"] = _safe_log1p(ctc)
    out["m12c_tox_sae_log1p"] = _safe_log1p(sae)
    out["m12c_tox_ctc_multi"] = np.where(np.isfinite(ctc), (ctc >= 2).astype(float), np.nan)
    out["m12c_tox_sae_multi"] = np.where(np.isfinite(sae), (sae >= 2).astype(float), np.nan)
    any_burden = np.full(len(ids), np.nan, dtype=float)
    both_finite = np.isfinite(ctc) & np.isfinite(sae)
    any_burden[both_finite] = ((ctc[both_finite] > 0) | (sae[both_finite] > 0)).astype(float)
    any_burden[np.isfinite(ctc) & ~np.isfinite(sae) & (ctc > 0)] = 1.0
    any_burden[np.isfinite(sae) & ~np.isfinite(ctc) & (sae > 0)] = 1.0
    out["m12c_tox_any_burden"] = any_burden

    ctc_soc_cnt_f, ctc_soc_sum_f, ctc_soc_flag = _detail_summary(
        ctc_soc, ctc, prefix="ctc_soc", any_pos=ctc_soc_any, any_nonblank=ctc_soc_nb2,
        slot_positive_counts=ctc_soc_cnt, slot_sums=ctc_soc_sum,
    )
    ctc_hlg_cnt_f, ctc_hlg_sum_f, ctc_hlg_flag = _detail_summary(
        ctc_hlg, ctc, prefix="ctc_hlg", any_pos=ctc_hlg_any, any_nonblank=ctc_hlg_nb2,
        slot_positive_counts=ctc_hlg_cnt, slot_sums=ctc_hlg_sum,
    )
    sae_soc_cnt_f, sae_soc_sum_f, sae_soc_flag = _detail_summary(
        sae_soc, sae, prefix="sae_soc", any_pos=sae_soc_any, any_nonblank=sae_soc_nb2,
        slot_positive_counts=sae_soc_cnt, slot_sums=sae_soc_sum,
    )
    sae_hlg_cnt_f, sae_hlg_sum_f, sae_hlg_flag = _detail_summary(
        sae_hlg, sae, prefix="sae_hlg", any_pos=sae_hlg_any, any_nonblank=sae_hlg_nb2,
        slot_positive_counts=sae_hlg_cnt, slot_sums=sae_hlg_sum,
    )
    out["m12c_tox_ctc_soc_nonzero_slot_count"] = ctc_soc_cnt_f
    out["m12c_tox_ctc_hlg_nonzero_slot_count"] = ctc_hlg_cnt_f
    out["m12c_tox_sae_soc_nonzero_slot_count"] = sae_soc_cnt_f
    out["m12c_tox_sae_hlg_nonzero_slot_count"] = sae_hlg_cnt_f
    out["m12c_tox_ctc_soc_detail_sum"] = ctc_soc_sum_f
    out["m12c_tox_ctc_hlg_detail_sum"] = ctc_hlg_sum_f
    out["m12c_tox_sae_soc_detail_sum"] = sae_soc_sum_f
    out["m12c_tox_sae_hlg_detail_sum"] = sae_hlg_sum_f

    ac = np.array([None if pd.isna(text) else str(text) for text in ae_code.tolist()], dtype=object)
    out["m12c_tox_aeacnrib_1"] = np.array([np.nan if v is None else (1.0 if v == "1" else 0.0) for v in ac], dtype=float)
    out["m12c_tox_aeacnrib_2"] = np.array([np.nan if v is None else (1.0 if v == "2" else 0.0) for v in ac], dtype=float)
    out["m12c_tox_ctc_positive_without_detail"] = ctc_soc_flag
    out["m12c_tox_ctc_positive_without_hlg"] = ctc_hlg_flag
    out["m12c_tox_sae_positive_without_detail"] = sae_soc_flag
    out["m12c_tox_sae_positive_without_hlg"] = sae_hlg_flag

    for i in range(1, 18):
        out[f"m12c_tox_ctcsoc_slot_{i:02d}"] = ctc_soc[f"CTCSOC_{i}"].to_numpy(dtype=float)
    for i in range(1, 26):
        out[f"m12c_tox_ctchlg_slot_{i:02d}"] = ctc_hlg[f"CTCHLG_{i}"].to_numpy(dtype=float)
    for i in range(1, 18):
        out[f"m12c_tox_saesoc_slot_{i:02d}"] = sae_soc[f"SAESOC_{i}"].to_numpy(dtype=float)
    for i in SAEHLG_SUPPORTED_INDICES:
        out[f"m12c_tox_saehlg_slot_{i:02d}"] = sae_hlg[f"SAEHLG_{i}"].to_numpy(dtype=float)

    ordered = {**{c: out[c] for c in TOX_COMPACT_COLUMNS}, **{c: out[c] for c in TOX_CODED_COLUMNS}}
    return pd.DataFrame(ordered, index=pd.RangeIndex(len(ids)))


# ---------------------------------------------------------------------------
# Block H — supported history / concomitant-medication patterns
# ---------------------------------------------------------------------------


def build_history_medication_block(raw_main: pd.DataFrame, patient_ids: Sequence[str]) -> pd.DataFrame:
    ids = [str(x) for x in patient_ids]
    work = raw_main.copy(deep=True)
    work["USUBJID"] = work["USUBJID"].astype(str)
    if unit_issue := (len(set(work["USUBJID"])) != len(work)):
        raise M12CFeatureError("Raw main source contains duplicate USUBJID")
    if set(work["USUBJID"]) != set(ids):
        raise M12CFeatureError("Raw main source IDs differ from patient IDs")
    work = work.set_index("USUBJID").loc[ids].reset_index()
    required = ["MHCOUNT", "CMCOUNT", *MHSOC_COLUMNS, *MHHLG_COLUMNS, *CMATC_COLUMNS]
    missing = [c for c in required if c not in work.columns]
    if missing:
        raise M12CFeatureError(f"Missing history/medication columns: {missing[:8]}")

    mh = _parse_numeric(work["MHCOUNT"], "MHCOUNT")
    cm = _parse_numeric(work["CMCOUNT"], "CMCOUNT")
    if bool(np.any((mh < 0) | (cm < 0))):
        raise M12CFeatureError("Negative history/medication totals")

    def slots(columns: Sequence[str]) -> tuple[pd.DataFrame, np.ndarray, np.ndarray]:
        raw = work.loc[:, list(columns)].copy()
        parsed = raw.apply(lambda s: _parse_numeric(s, str(s.name)))
        arr = parsed.to_numpy(dtype=float)
        if bool(np.any(arr < 0)):
            raise M12CFeatureError("Negative masked category count slot")
        nonblank = np.array(
            [
                any((not pd.isna(v)) and str(v).strip() != "" for v in row)
                for row in raw.astype(object).itertuples(index=False, name=None)
            ],
            dtype=bool,
        )
        any_pos = np.any(arr > 0.0, axis=1)
        return parsed, nonblank, any_pos

    mh_soc, mh_soc_nb, mh_soc_any = slots(MHSOC_COLUMNS)
    mh_hlg, mh_hlg_nb, mh_hlg_any = slots(MHHLG_COLUMNS)
    cm_atc, cm_atc_nb, cm_atc_any = slots(CMATC_COLUMNS)

    def pos_count_sum(df: pd.DataFrame) -> tuple[np.ndarray, np.ndarray]:
        arr = df.to_numpy(dtype=float)
        pos = arr > 0
        cnt = pos.sum(axis=1).astype(float)
        row_has = np.isfinite(arr).any(axis=1)
        sm = np.where(row_has, np.nansum(arr, axis=1), np.nan)
        return cnt, sm

    mh_soc_cnt, mh_soc_sum = pos_count_sum(mh_soc)
    mh_hlg_cnt, mh_hlg_sum = pos_count_sum(mh_hlg)
    cm_atc_cnt, cm_atc_sum = pos_count_sum(cm_atc)

    def summary_with_total(
        total: np.ndarray,
        any_pos: np.ndarray,
        any_nb: np.ndarray,
        pos_cnt: np.ndarray,
        detail_sum: np.ndarray,
    ):
        n = len(total)
        cnt = np.full(n, np.nan)
        sm = np.full(n, np.nan)
        flag = np.full(n, np.nan)
        finite = np.isfinite(total)
        pos = finite & (total > 0)
        zero = finite & (total == 0)
        cnt[any_nb] = pos_cnt[any_nb]
        sm[any_nb] = detail_sum[any_nb]
        cnt[~any_nb & zero] = 0.0
        sm[~any_nb & zero] = 0.0
        flag[finite] = 0.0
        flag[pos & ~any_pos] = 1.0
        return cnt, sm, flag

    mh_soc_cnt_f, mh_soc_sum_f, mh_flag_any = summary_with_total(mh, mh_soc_any | mh_hlg_any, mh_soc_nb | mh_hlg_nb, mh_soc_cnt + mh_hlg_cnt, np.where(mh_soc_nb, mh_soc_sum, 0.0) + np.where(mh_hlg_nb, mh_hlg_sum, 0.0))
    mh_hlg_cnt_f, mh_hlg_sum_f, mh_flag_hlg = summary_with_total(mh, mh_hlg_any, mh_hlg_nb, mh_hlg_cnt, mh_hlg_sum)
    cm_atc_cnt_f, cm_atc_sum_f, _ = summary_with_total(cm, cm_atc_any, cm_atc_nb, cm_atc_cnt, cm_atc_sum)

    out: dict[str, np.ndarray] = {
        "m12c_mh_count_total": mh,
        "m12c_cm_count_total": cm,
        "m12c_mh_soc_nonzero_slot_count": summary_with_total(mh, mh_soc_any, mh_soc_nb, mh_soc_cnt, mh_soc_sum)[0],
        "m12c_mh_hlg_nonzero_slot_count": mh_hlg_cnt_f,
        "m12c_cm_atc_nonzero_slot_count": cm_atc_cnt_f,
        "m12c_mh_soc_detail_sum": mh_soc_sum,
        "m12c_mh_hlg_detail_sum": mh_hlg_sum,
        "m12c_cm_atc_detail_sum": cm_atc_sum,
        "m12c_mh_positive_without_any_detail": mh_flag_any,
        "m12c_mh_positive_without_hlg": mh_flag_hlg,
    }
    # Preserve NaN (unavailable) for slots whose parsed value is missing.
    for i in range(1, 25):
        out[f"m12c_mh_soc_slot_{i:02d}"] = mh_soc[f"MHSOC_{i}"].to_numpy(dtype=float)
    for i in range(1, 73):
        out[f"m12c_mh_hlg_slot_{i:02d}"] = mh_hlg[f"MHHLG_{i}"].to_numpy(dtype=float)
    for i in CMATC_SUPPORTED_INDICES:
        out[f"m12c_cm_atc_slot_{i:02d}"] = cm_atc[f"CMATC_{i}"].to_numpy(dtype=float)
    ordered = {**{c: out[c] for c in HISTORY_SUMMARY_COLUMNS}, **{c: out[c] for c in HISTORY_SLOT_COLUMNS}}
    return pd.DataFrame(ordered, index=pd.RangeIndex(len(ids)))


# ---------------------------------------------------------------------------
# Block P — prior treatment sequences
# ---------------------------------------------------------------------------


def _unique_nonblank_or_none(values: Sequence[Any]) -> str | None:
    texts: list[str] = []
    has_blank = False
    for v in values:
        if v is None or (isinstance(v, float) and np.isnan(v)):
            has_blank = True
            continue
        s = str(v).strip()
        if s == "":
            has_blank = True
        else:
            texts.append(s)
    nonblank = set(texts)
    if not nonblank:
        return None
    if len(nonblank) > 1:
        return None
    if has_blank and len(values) > 1:
        return None
    return next(iter(nonblank))


def _prior_med_frame(patient_ids: Sequence[str], table: pd.DataFrame | None) -> pd.DataFrame:
    ids = [str(x) for x in patient_ids]
    n = len(ids)
    cols = {name: np.full(n, np.nan, dtype=float) for name in PRIOR_MED_COLUMNS}
    if table is None:
        return pd.DataFrame(cols, index=pd.RangeIndex(n))
    if len(table) > 0:
        required = ["USUBJID", "PTMEDNAM", "PTMEDSTARTDAY", "PTMEDENDDAY", "PTMEDSET", "PTMEDBRESP", "PTMEDREAS"]
        missing = [c for c in required if c not in table.columns]
        if missing:
            raise M12CFeatureError(f"PriorMED missing columns: {missing}")
        order = _canonical_row_order(table)
        t = table.iloc[order].reset_index(drop=True)
        cls = _parse_codes(t["PTMEDNAM"], "PTMEDNAM", {"1", "2", "3", "4", "5", "6"})
        start = _parse_day_prior(t["PTMEDSTARTDAY"], "PTMEDSTARTDAY")
        end = _parse_day_prior(t["PTMEDENDDAY"], "PTMEDENDDAY")
        setting = _parse_codes(t["PTMEDSET"], "PTMEDSET", {"1", "2", "3"})
        resp = _parse_codes(t["PTMEDBRESP"], "PTMEDBRESP", {"1", "2", "3", "4"})
        reason = _parse_codes(t["PTMEDREAS"], "PTMEDREAS", {"1", "2"})
        pids = t["USUBJID"].astype(str).to_numpy()
        by_pid: dict[str, list[dict[str, Any]]] = {}
        for row in range(len(t)):
            by_pid.setdefault(str(pids[row]), []).append(
                {
                    "cls": None if cls[row] is None else str(cls[row]),
                    "start": float(start[row]) if np.isfinite(start[row]) else np.nan,
                    "end": float(end[row]) if np.isfinite(end[row]) else np.nan,
                    "setting": setting[row],
                    "resp": resp[row],
                    "reason": reason[row],
                }
            )
        for idx, pid in enumerate(ids):
            rows = by_pid.get(pid, [])
            if not rows:
                continue  # all NaN: absent record is not confirmed untreated
            vals = cols
            vals["m12c_prior_med_record_count"][idx] = float(len(rows))
            classes = {r["cls"] for r in rows if r["cls"] is not None}
            if classes:
                vals["m12c_prior_med_class_count"][idx] = float(len(classes))
            # Candidate-key episodes: (class, start) where blank start is its own group.
            groups: dict[tuple[str, str], list[dict[str, Any]]] = {}
            for r in rows:
                st = f"{r['start']:.10g}" if np.isfinite(r["start"]) else "__BLANK__"
                groups.setdefault((r["cls"] or "__BLANK__", st), []).append(r)
            episode_vals = vals["m12c_prior_med_episode_count"]
            episode_vals[idx] = float(len(groups))
            group_info = []
            for (cls_key, st_token), grp in groups.items():
                starts = [r["start"] for r in grp if np.isfinite(r["start"])]
                g_start = float(starts[0]) if (len(starts) == len(grp) and len(set(starts)) == 1) else np.nan
                ends = [r["end"] for r in grp]
                g_end = None
                if ends and all(np.isfinite(v) for v in ends) and len(set(float(v) for v in ends)) == 1:
                    g_end = float(ends[0])
                g_resp = _unique_nonblank_or_none([r["resp"] for r in grp])
                g_reason = _unique_nonblank_or_none([r["reason"] for r in grp])
                g_setting = _unique_nonblank_or_none([r["setting"] for r in grp])
                group_info.append(
                    {
                        "cls": None if cls_key == "__BLANK__" else cls_key,
                        "start": g_start,
                        "end": g_end,
                        "resp": g_resp,
                        "reason": g_reason,
                        "setting": g_setting,
                    }
                )
            finite_starts = sorted({float(r["start"]) for r in rows if np.isfinite(r["start"])})
            if finite_starts:
                latest_start = float(max(finite_starts))
                earliest_start = float(min(finite_starts))
                vals["m12c_prior_med_start_day_count"][idx] = float(len(finite_starts))
                vals["m12c_prior_med_latest_start_days_before_baseline"][idx] = -latest_start
                vals["m12c_prior_med_recent_180d"][idx] = 1.0 if (-latest_start <= 180.0) else 0.0
                vals["m12c_prior_med_remote_365d"][idx] = 1.0 if (-latest_start > 365.0) else 0.0
                latest_rows = [r for r in rows if np.isfinite(r["start"]) and float(r["start"]) == latest_start]
                earliest_rows = [r for r in rows if np.isfinite(r["start"]) and float(r["start"]) == earliest_start]
                latest_classes = {r["cls"] for r in latest_rows if r["cls"] is not None}
                earliest_classes = {r["cls"] for r in earliest_rows if r["cls"] is not None}
                for i in range(1, 7):
                    vals[f"m12c_prior_med_latest_class_{i}"][idx] = 1.0 if str(i) in latest_classes else 0.0
                    vals[f"m12c_prior_med_earliest_class_{i}"][idx] = 1.0 if str(i) in earliest_classes else 0.0
                vals["m12c_prior_med_latest_multi_class_flag"][idx] = 1.0 if len(latest_classes) > 1 else 0.0
                # start-day class sets and orderable sequence
                day_classes: dict[float, set[str]] = {}
                for r in rows:
                    if np.isfinite(r["start"]):
                        day_classes.setdefault(float(r["start"]), set())
                        if r["cls"] is not None:
                            day_classes[float(r["start"])].add(r["cls"])
                multi_days = sum(1 for s in day_classes.values() if len(s) > 1)
                vals["m12c_prior_med_same_day_multi_class_day_count"][idx] = float(multi_days)
                orderable: list[str] = []
                for d in sorted(day_classes):
                    if len(day_classes[d]) == 1:
                        orderable.append(next(iter(day_classes[d])))
                vals["m12c_prior_med_orderable_start_day_count"][idx] = float(len(orderable))
                transitions = max(len(orderable) - 1, 0)
                switches = sum(1 for a, b in zip(orderable, orderable[1:]) if a != b)
                vals["m12c_prior_med_ordered_transition_count"][idx] = float(transitions)
                vals["m12c_prior_med_class_switch_count"][idx] = float(switches)
                vals["m12c_prior_med_same_class_repeat_count"][idx] = float(transitions - switches)
                vals["m12c_prior_med_class_switch_fraction"][idx] = (
                    float(switches) / float(transitions) if transitions > 0 else np.nan
                )
                vals["m12c_prior_med_any_class_switch"][idx] = (
                    1.0 if switches > 0 else 0.0
                ) if transitions > 0 else np.nan
                # latest documented response/reason across rows at latest start day
                for field, prefix in (("resp", "m12c_prior_med_latest_response"), ("reason", "m12c_prior_med_latest_reason")):
                    val = _unique_nonblank_or_none([r[field] for r in latest_rows])
                    if prefix == "m12c_prior_med_latest_response":
                        vals["m12c_prior_med_latest_response_favorable"][idx] = (
                            1.0 if val in {"1", "2"} else (0.0 if val in {"3", "4"} else np.nan)
                        )
                        vals["m12c_prior_med_latest_response_stable"][idx] = (
                            1.0 if val == "3" else (0.0 if val in {"1", "2", "4"} else np.nan)
                        )
                        vals["m12c_prior_med_latest_response_progression"][idx] = (
                            1.0 if val == "4" else (0.0 if val in {"1", "2", "3"} else np.nan)
                        )
                    else:
                        vals["m12c_prior_med_latest_reason_progression_induced"][idx] = (
                            1.0 if val == "1" else (0.0 if val == "2" else np.nan)
                        )
                # Completed group durations
                durations = []
                group_durations_at_start: dict[float, list[float]] = {}
                for g in group_info:
                    if g["cls"] is not None and np.isfinite(g["start"]) and g["end"] is not None:
                        dur = float(g["end"]) - float(g["start"])
                        if dur >= 0.0:
                            durations.append(dur)
                            group_durations_at_start.setdefault(float(g["start"]), []).append(dur)
                vals["m12c_prior_med_completed_episode_count"][idx] = float(len(durations))
                vals["m12c_prior_med_completed_duration_total"][idx] = float(sum(durations))
                vals["m12c_prior_med_completed_duration_mean"][idx] = (
                    float(np.mean(durations)) if durations else np.nan
                )
                vals["m12c_prior_med_completed_duration_max"][idx] = (
                    float(max(durations)) if durations else np.nan
                )
                if durations:
                    latest_comp_start = max(group_durations_at_start)
                    vals["m12c_prior_med_latest_completed_duration"][idx] = float(
                        max(group_durations_at_start[latest_comp_start])
                    )
                    at_latest = group_durations_at_start.get(latest_start, [])
                    if at_latest and max(at_latest) == min(at_latest):
                        vals["m12c_prior_med_latest_regimen_duration"][idx] = float(at_latest[0])
                # Treatment-free intervals between consecutive start days with known end
                day_end: dict[float, float | None] = {}
                for d in sorted(day_classes):
                    day_rows = [r for r in rows if np.isfinite(r["start"]) and float(r["start"]) == d]
                    ends = [r["end"] for r in day_rows]
                    if ends and all(np.isfinite(v) for v in ends) and len(set(float(v) for v in ends)) == 1:
                        e = float(ends[0])
                        day_end[d] = e if e >= d else None
                    else:
                        day_end[d] = None
                gaps = []
                gap_order = []
                ordered_days = sorted(day_classes)
                for prev_d, next_d in zip(ordered_days, ordered_days[1:]):
                    if next_d <= prev_d:
                        continue
                    pe = day_end.get(prev_d)
                    if pe is not None and next_d >= pe:
                        g = float(next_d - pe)
                        gaps.append(g)
                        gap_order.append(g)
                vals["m12c_prior_med_known_treatment_free_interval_count"][idx] = float(len(gaps))
                if gaps:
                    vals["m12c_prior_med_treatment_free_interval_latest"][idx] = float(gap_order[-1])
                    vals["m12c_prior_med_treatment_free_interval_max"][idx] = float(max(gaps))
                    vals["m12c_prior_med_treatment_free_interval_mean"][idx] = float(np.mean(gaps))
                    vals["m12c_prior_med_any_positive_treatment_free_interval"][idx] = (
                        1.0 if any(g > 0.0 for g in gaps) else 0.0
                    )
                # Recent/remote documented episode counts over candidate-key groups with finite start
                eps_recent = 0
                eps_remote = 0
                for g in group_info:
                    if np.isfinite(g["start"]):
                        if -float(g["start"]) <= 180.0:
                            eps_recent += 1
                        if -float(g["start"]) > 365.0:
                            eps_remote += 1
                vals["m12c_prior_med_episodes_recent_180d"][idx] = float(eps_recent)
                vals["m12c_prior_med_episodes_remote_365d"][idx] = float(eps_remote)
            # All groups (regardless of start) for response/reason pattern counts
            documented_reason = [g for g in group_info if g["reason"] is not None]
            if documented_reason:
                n_prog = sum(1 for g in documented_reason if g["reason"] == "1")
                n_other = sum(1 for g in documented_reason if g["reason"] == "2")
                vals["m12c_prior_med_progression_reason_documented_count"][idx] = float(n_prog)
                vals["m12c_prior_med_other_reason_documented_count"][idx] = float(n_other)
                vals["m12c_prior_med_progression_reason_fraction"][idx] = float(n_prog) / float(n_prog + n_other)
            documented_resp = [g for g in group_info if g["resp"] is not None]
            if documented_resp:
                vals["m12c_prior_med_progression_response_documented_count"][idx] = float(
                    sum(1 for g in documented_resp if g["resp"] == "4")
                )
                vals["m12c_prior_med_favorable_response_documented_count"][idx] = float(
                    sum(1 for g in documented_resp if g["resp"] in {"1", "2"})
                )
            both_doc = [g for g in group_info if g["resp"] is not None and g["reason"] is not None]
            if both_doc:
                vals["m12c_prior_med_progression_response_and_reason_group_count"][idx] = float(
                    sum(1 for g in both_doc if g["resp"] == "4" and g["reason"] == "1")
                )
    return pd.DataFrame({name: cols[name] for name in PRIOR_MED_COLUMNS}, index=pd.RangeIndex(n))


def _prior_rad_frame(patient_ids: Sequence[str], table: pd.DataFrame | None) -> pd.DataFrame:
    ids = [str(x) for x in patient_ids]
    n = len(ids)
    cols = {name: np.full(n, np.nan, dtype=float) for name in PRIOR_RAD_COLUMNS}
    if table is None or len(table) == 0:
        return pd.DataFrame(cols, index=pd.RangeIndex(n))
    required = ["USUBJID", "RADIOSTARTDAY", "RADIOENDDAY", "RADIOSET", "RADIOLOC"]
    missing = [c for c in required if c not in table.columns]
    if missing:
        raise M12CFeatureError(f"PriorRAD missing columns: {missing}")
    order = _canonical_row_order(table)
    t = table.iloc[order].reset_index(drop=True)
    start = _parse_day_prior(t["RADIOSTARTDAY"], "RADIOSTARTDAY")
    end = _parse_day_prior(t["RADIOENDDAY"], "RADIOENDDAY")
    setting = _parse_codes(t["RADIOSET"], "RADIOSET", {"1", "2", "3"})
    loc = _parse_codes(t["RADIOLOC"], "RADIOLOC", {str(i) for i in range(1, 7)})
    pids = t["USUBJID"].astype(str).to_numpy()
    by_pid: dict[str, list[dict[str, Any]]] = {}
    for r in range(len(t)):
        by_pid.setdefault(str(pids[r]), []).append(
            {
                "start": float(start[r]) if np.isfinite(start[r]) else np.nan,
                "end": float(end[r]) if np.isfinite(end[r]) else np.nan,
                "setting": setting[r],
                "loc": loc[r],
            }
        )
    for idx, pid in enumerate(ids):
        rows = by_pid.get(pid, [])
        if not rows:
            continue
        vals = cols
        vals["m12c_prior_rad_record_count"][idx] = float(len(rows))
        finite_starts = sorted({float(r["start"]) for r in rows if np.isfinite(r["start"])})
        if finite_starts:
            latest_start = max(finite_starts)
            earliest_start = min(finite_starts)
            vals["m12c_prior_rad_distinct_start_day_count"][idx] = float(len(finite_starts))
            vals["m12c_prior_rad_latest_start_days_before_baseline"][idx] = -latest_start
            vals["m12c_prior_rad_recent_180d"][idx] = 1.0 if (-latest_start <= 180.0) else 0.0
            vals["m12c_prior_rad_remote_365d"][idx] = 1.0 if (-latest_start > 365.0) else 0.0
            latest_rows = [r for r in rows if np.isfinite(r["start"]) and float(r["start"]) == latest_start]
            earliest_rows = [r for r in rows if np.isfinite(r["start"]) and float(r["start"]) == earliest_start]
            for i in range(1, 7):
                vals[f"m12c_prior_rad_latest_location_{i}"][idx] = (
                    1.0 if any(r["loc"] == str(i) for r in latest_rows) else 0.0
                )
                vals[f"m12c_prior_rad_earliest_location_{i}"][idx] = (
                    1.0 if any(r["loc"] == str(i) for r in earliest_rows) else 0.0
                )
            setting_val = _unique_nonblank_or_none([r["setting"] for r in latest_rows])
            for code, suffix in (("1", "adjuvant"), ("2", "neoadjuvant"), ("3", "other")):
                vals[f"m12c_prior_rad_latest_setting_{suffix}"][idx] = (
                    1.0 if setting_val == code else (0.0 if setting_val in {"1", "2", "3"} else np.nan)
                )
            day_locs: dict[float, set[str]] = {}
            for r in rows:
                if np.isfinite(r["start"]):
                    s = day_locs.setdefault(float(r["start"]), set())
                    if r["loc"] is not None:
                        s.add(r["loc"])
            vals["m12c_prior_rad_same_start_multi_location_day_count"][idx] = float(
                sum(1 for s in day_locs.values() if len(s) > 1)
            )
            courses_recent = 0
            courses_remote = 0
            for d in day_locs:
                if -d <= 180.0:
                    courses_recent += 1
                if -d > 365.0:
                    courses_remote += 1
            vals["m12c_prior_rad_courses_recent_180d"][idx] = float(courses_recent)
            vals["m12c_prior_rad_courses_remote_365d"][idx] = float(courses_remote)
        durations = []
        per_start_durations: dict[float, list[float]] = {}
        for r in rows:
            if np.isfinite(r["start"]) and np.isfinite(r["end"]):
                d = float(r["end"]) - float(r["start"])
                if d >= 0.0:
                    durations.append(d)
                    per_start_durations.setdefault(float(r["start"]), []).append(d)
        vals["m12c_prior_rad_completed_course_count"][idx] = float(len(durations))
        vals["m12c_prior_rad_completed_duration_total"][idx] = float(sum(durations))
        if durations:
            vals["m12c_prior_rad_completed_duration_mean"][idx] = float(np.mean(durations))
            vals["m12c_prior_rad_completed_duration_max"][idx] = float(max(durations))
            latest_dur_start = max(per_start_durations)
            vals["m12c_prior_rad_latest_completed_duration"][idx] = float(
                max(per_start_durations[latest_dur_start])
            )
    return pd.DataFrame({name: cols[name] for name in PRIOR_RAD_COLUMNS}, index=pd.RangeIndex(n))


def _prior_sur_frame(patient_ids: Sequence[str], table: pd.DataFrame | None) -> pd.DataFrame:
    ids = [str(x) for x in patient_ids]
    n = len(ids)
    cols = {name: np.full(n, np.nan, dtype=float) for name in PRIOR_SUR_COLUMNS}
    if table is None or len(table) == 0:
        return pd.DataFrame(cols, index=pd.RangeIndex(n))
    required = ["USUBJID", "SURGERYDAY", "SURGERYRESIDIS"]
    missing = [c for c in required if c not in table.columns]
    if missing:
        raise M12CFeatureError(f"PriorSUR missing columns: {missing}")
    order = _canonical_row_order(table)
    t = table.iloc[order].reset_index(drop=True)
    day = _parse_day_prior(t["SURGERYDAY"], "SURGERYDAY")
    res = _parse_codes(t["SURGERYRESIDIS"], "SURGERYRESIDIS", {"0", "1", "98", "99"})
    pids = t["USUBJID"].astype(str).to_numpy()
    by_pid: dict[str, list[dict[str, Any]]] = {}
    for r in range(len(t)):
        by_pid.setdefault(str(pids[r]), []).append(
            {"day": float(day[r]) if np.isfinite(day[r]) else np.nan, "res": res[r]}
        )
    for idx, pid in enumerate(ids):
        rows = by_pid.get(pid, [])
        if not rows:
            continue
        vals = cols
        vals["m12c_prior_sur_record_count"][idx] = float(len(rows))
        finite_days = sorted({float(r["day"]) for r in rows if np.isfinite(r["day"])})
        if finite_days:
            latest_day = max(finite_days)
            vals["m12c_prior_sur_distinct_day_count"][idx] = float(len(finite_days))
            vals["m12c_prior_sur_latest_day_before_baseline"][idx] = -latest_day
            vals["m12c_prior_sur_recent_365d"][idx] = 1.0 if (-latest_day <= 365.0) else 0.0
            vals["m12c_prior_sur_multiple_distinct_days"][idx] = 1.0 if len(finite_days) >= 2 else 0.0
            latest_rows = [r for r in rows if np.isfinite(r["day"]) and float(r["day"]) == latest_day]
            res_val = _unique_nonblank_or_none([r["res"] for r in latest_rows])
            for code, suffix in (("0", "0"), ("1", "1"), ("98", "98"), ("99", "99")):
                vals[f"m12c_prior_sur_latest_residual_{suffix}"][idx] = (
                    1.0 if res_val == code else (0.0 if res_val in {"0", "1", "98", "99"} else np.nan)
                )
    return pd.DataFrame({name: cols[name] for name in PRIOR_SUR_COLUMNS}, index=pd.RangeIndex(n))


def build_prior_block(
    supplementary_sources: Mapping[str, pd.DataFrame],
    patient_ids: Sequence[str],
) -> pd.DataFrame:
    ids = [str(x) for x in patient_ids]
    med = _prior_med_frame(ids, supplementary_sources.get("PriorMED"))
    rad = _prior_rad_frame(ids, supplementary_sources.get("PriorRAD"))
    sur = _prior_sur_frame(ids, supplementary_sources.get("PriorSUR"))
    out = pd.concat([med, rad, sur], axis=1)
    if list(out.columns) != list(PRIOR_COLUMNS):
        raise M12CFeatureError("Prior block column mismatch")
    return out


# ---------------------------------------------------------------------------
# Block I — fixed cross-block interactions
# ---------------------------------------------------------------------------


def _col_or_nan(frame: pd.DataFrame, name: str) -> np.ndarray:
    if name not in frame.columns:
        return np.full(len(frame), np.nan, dtype=float)
    return pd.to_numeric(frame[name], errors="coerce").to_numpy(dtype=float)


def _mul_nan(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    out = np.full(len(a), np.nan, dtype=float)
    valid = np.isfinite(a) & np.isfinite(b)
    out[valid] = a[valid] * b[valid]
    if bool(np.any(~np.isfinite(out) & valid)):
        raise M12CFeatureError("Non-finite interaction result")
    return out


def build_interaction_block(
    base_compact: pd.DataFrame,
    toxicity: pd.DataFrame,
    prior: pd.DataFrame,
    history: pd.DataFrame,
) -> pd.DataFrame:
    n = len(base_compact)
    if not (len(toxicity) == len(prior) == len(history) == n):
        raise M12CFeatureError("Interaction input row count mismatch")
    ecog_base = _col_or_nan(base_compact, "ecog_baseline")
    ecog_worst = _col_or_nan(base_compact, "ecog_worst")
    tox_ctc = _col_or_nan(toxicity, "m12c_tox_ctc_log1p")
    tox_sae = _col_or_nan(toxicity, "m12c_tox_sae_log1p")
    prior_eps = _col_or_nan(prior, "m12c_prior_med_episode_count")
    prior_sw = _col_or_nan(prior, "m12c_prior_med_class_switch_count")
    cm_total = _col_or_nan(history, "m12c_cm_count_total")
    cm_burden = _safe_log1p(cm_total)
    therapy_cols = ["therapy_class_serd", "therapy_class_nsai", "therapy_class_sai", "therapy_class_chemotherapy"]
    therapy_vals = np.vstack([_col_or_nan(base_compact, c) for c in therapy_cols])
    therapy_finite = np.isfinite(therapy_vals).all(axis=0)
    therapy_count = np.full(n, np.nan, dtype=float)
    therapy_count[therapy_finite] = therapy_vals[:, therapy_finite].sum(axis=0)
    out = {
        "m12c_inter_tox_ctc_x_ecog_baseline": _mul_nan(tox_ctc, ecog_base),
        "m12c_inter_tox_sae_x_ecog_worst": _mul_nan(tox_sae, ecog_worst),
        "m12c_inter_tox_ctc_x_prior_episode_count": _mul_nan(tox_ctc, prior_eps),
        "m12c_inter_ecog_worst_x_prior_episode_count": _mul_nan(ecog_worst, prior_eps),
        "m12c_inter_tox_ctc_x_cm_burden": _mul_nan(tox_ctc, cm_burden),
        "m12c_inter_tox_ctc_x_baseline_therapy_class_count": _mul_nan(tox_ctc, therapy_count),
        "m12c_inter_tox_sae_x_baseline_therapy_class_count": _mul_nan(tox_sae, therapy_count),
        "m12c_inter_prior_switch_count_x_ecog_worst": _mul_nan(prior_sw, ecog_worst),
        "m12c_inter_prior_episode_count_x_baseline_therapy_class_count": _mul_nan(prior_eps, therapy_count),
        "m12c_inter_cm_burden_x_ecog_worst": _mul_nan(cm_burden, ecog_worst),
    }
    if tuple(out.keys()) != INTERACTION_COLUMNS:
        raise M12CFeatureError("Interaction column order mismatch")
    return pd.DataFrame(out, index=pd.RangeIndex(n))


# ---------------------------------------------------------------------------
# Feature manifest
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class FeatureMeta:
    name: str
    block: str
    category: str
    source_table: str
    source_columns: tuple[str, ...]
    formula: str
    rationale: str
    temporal_rule: str
    missingness_rule: str
    acquisition_risk: str
    differences_from_m5: str
    acquisition_sensitive: bool = False
    raw_kind: str = "numeric"


def _meta(name: str, block: str, **kw: Any) -> FeatureMeta:
    category = kw.pop("category", "registry_supported_documented_clinical_uncertain_trial_portability")
    return FeatureMeta(
        name=name,
        block=block,
        category=category,
        source_table=kw.pop("source_table"),
        source_columns=tuple(kw.pop("source_columns")),
        formula=kw.pop("formula"),
        rationale=kw.pop("rationale"),
        temporal_rule=kw.pop("temporal_rule", "Observation window available by Day 99 inclusive; no future observations."),
        missingness_rule=kw.pop("missingness_rule", "Blank/unavailable input -> NaN; no blanket zero fill."),
        acquisition_risk=kw.pop("acquisition_risk", "Documented clinical content; completeness/recording patterns may differ across registry and trial."),
        differences_from_m5=kw.pop("differences_from_m5", "New M12C representation; not present in accepted M5 spaces."),
        acquisition_sensitive=bool(kw.pop("acquisition_sensitive", False)),
        raw_kind=str(kw.pop("raw_kind", "numeric")),
    )


def m12c_feature_manifest() -> list[dict[str, Any]]:
    """Return full aggregate metadata for every feature used by M12C candidates."""

    from novartis_pfs.features.m5_factory import m5_feature_specs

    m5 = m5_feature_specs()
    entries: list[FeatureMeta] = []
    for name in BASE_COMPACT_COLUMNS:
        spec = m5.get(name)
        if spec is None:
            raise M12CFeatureError(f"Missing M5 metadata for base feature {name}")
        entries.append(
            _meta(
                name,
                "BASE_COMPACT",
                category="shared_clinical_value",
                source_table=spec.source_table,
                source_columns=spec.source_columns,
                formula=spec.construction,
                rationale="Unchanged accepted K03 compact clinical baseline + ECOG feature reused as the common base for components A/B.",
                temporal_rule=spec.temporal_eligibility,
                missingness_rule=spec.missingness_handling,
                acquisition_risk="Accepted shared clinical-value feature; see M5 manifest and M12C domain assessment.",
                differences_from_m5="Exact accepted M5 clinical_baseline+ecog feature (unchanged).",
                acquisition_sensitive=bool(spec.acquisition_sensitive),
                raw_kind=str(spec.raw_kind),
            )
        )
    tox_rationale = (
        "Recorded CTCAE Grade >= 3 adverse-event total and SAE burden are clinically meaningful toxicity "
        "burden; counts may also reflect documentation/monitoring patterns and are reported with that limitation."
    )
    tox_coded_rationale = (
        "Supported masked MedDRA SOC/HLG category counts within documented CTCAE Grade >= 3 observation window; "
        "category identities remain opaque and are never mapped."
    )
    tox_compact_defs = {
        "m12c_tox_ctc_total": ("CTCCOUNT", "Direct documented observation-window CTCAE Grade >= 3 adverse-event total (M12A.1 semantic erratum)."),
        "m12c_tox_sae_total": ("SAECOUNT", "Direct documented serious adverse-event total."),
        "m12c_tox_ctc_log1p": ("CTCCOUNT", "log(1+CTCCOUNT)."),
        "m12c_tox_sae_log1p": ("SAECOUNT", "log(1+SAECOUNT)."),
        "m12c_tox_ctc_multi": ("CTCCOUNT", "1 if CTCCOUNT>=2 else 0; multi-event CTCAE Grade >= 3 burden."),
        "m12c_tox_sae_multi": ("SAECOUNT", "1 if SAECOUNT>=2 else 0; multiple SAE burden."),
        "m12c_tox_any_burden": ("CTCCOUNT,SAECOUNT", "1 if any documented toxicity/SAE count >0 else 0."),
        "m12c_tox_ctc_soc_nonzero_slot_count": ("CTCSOC_1..17", "Number of supported CTCSOC category slots with count >0."),
        "m12c_tox_ctc_hlg_nonzero_slot_count": ("CTCHLG_1..25", "Number of supported CTCHLG category slots with count >0."),
        "m12c_tox_sae_soc_nonzero_slot_count": ("SAESOC_1..17", "Number of SAESOC slots with count >0."),
        "m12c_tox_sae_hlg_nonzero_slot_count": ("SAEHLG supported", "Number of supported SAEHLG slots with count >0."),
        "m12c_tox_ctc_soc_detail_sum": ("CTCSOC_1..17", "Sum of documented CTCSOC slot counts."),
        "m12c_tox_ctc_hlg_detail_sum": ("CTCHLG_1..25", "Sum of documented CTCHLG slot counts."),
        "m12c_tox_sae_soc_detail_sum": ("SAESOC_1..17", "Sum of SAESOC slot counts."),
        "m12c_tox_sae_hlg_detail_sum": ("SAEHLG supported", "Sum of supported SAEHLG slot counts."),
        "m12c_tox_aeacnrib_1": ("AEACNRIB", "1 if masked AEACNRIB code=1, 0 if code=2, NaN if blank."),
        "m12c_tox_aeacnrib_2": ("AEACNRIB", "1 if masked AEACNRIB code=2, 0 if code=1, NaN if blank."),
        "m12c_tox_ctc_positive_without_detail": ("CTCCOUNT,CTCSOC,CTCHLG", "1 if CTCCOUNT>0 and no positive CTCSOC/CTCHLG count; 0 if documented detail exists or total=0; NaN total missing."),
        "m12c_tox_ctc_positive_without_hlg": ("CTCCOUNT,CTCHLG", "1 if CTCCOUNT>0 and no positive CTCHLG count; 0 otherwise; NaN total missing."),
        "m12c_tox_sae_positive_without_detail": ("SAECOUNT,SAESOC,SAEHLG", "1 if SAECOUNT>0 and no positive SAESOC/SAEHLG count; 0 otherwise; NaN total missing."),
        "m12c_tox_sae_positive_without_hlg": ("SAECOUNT,SAEHLG", "1 if SAECOUNT>0 and no positive SAEHLG count; 0 otherwise; NaN total missing."),
    }
    for name in TOX_COMPACT_COLUMNS:
        sc, form = tox_compact_defs[name]
        is_doc = name in TOX_DOCUMENTATION_SENSITIVE_COLUMNS
        entries.append(
            _meta(
                name,
                "T_TOXICITY_COMPACT",
                category=("explicit_acquisition_or_documentation_sensitive" if is_doc else "registry_supported_documented_clinical_uncertain_trial_portability"),
                source_table="train.csv",
                source_columns=tuple(sc.split(",")),
                formula=form,
                rationale=("Documentation/pruned-detail coherence flag; exposure to recording/monitoring patterns is explicit." if is_doc else tox_rationale),
                missingness_rule=(
                    "Positive total with no nonzero detail is explicitly flagged; zero-event total uses 0 summary; "
                    "missing total remains NaN."
                ),
                acquisition_risk=(
                    "Directly reflects detail completeness/pruning/recording; must not be interpreted as pure biology."
                    if is_doc else "Clinical toxicity content but documentation/monitoring intensity can influence counts."
                ),
                differences_from_m5=(
                    "New explicit documentation-sensitivity flag; M5 safety block only reported compact counts in acquisition-sensitive spaces."
                    if is_doc else "New expanded toxicity burden representation including log/multi/event/detail-coherence summaries; base K03 compact did not include safety counts."
                ),
                acquisition_sensitive=is_doc,
            )
        )
    for name in TOX_CODED_COLUMNS:
        if "_ctcsoc_" in name:
            i = int(name.rsplit("_", 1)[1]); src = f"CTCSOC_{i}"; reason = "supported masked CTCSOC category count (MedDRA SOC; identity opaque)"
        elif "_ctchlg_" in name:
            i = int(name.rsplit("_", 1)[1]); src = f"CTCHLG_{i}"; reason = "supported masked CTCHLG category count (MedDRA HLG; identity opaque)"
        elif "_saesoc_" in name:
            i = int(name.rsplit("_", 1)[1]); src = f"SAESOC_{i}"; reason = "supported SAESOC category count (identity opaque)"
        else:
            i = int(name.rsplit("_", 1)[1]); src = f"SAEHLG_{i}"; reason = "supported SAEHLG category count (identity opaque)"
        entries.append(
            _meta(
                name,
                "T_TOXICITY_CODED",
                category="registry_supported_documented_clinical_uncertain_trial_portability",
                source_table="train.csv",
                source_columns=(src,),
                formula=f"Direct numeric count in documented supported masked slot {src}.",
                rationale=tox_coded_rationale,
                missingness_rule="Blank slot -> NaN; literal 0 preserved as known zero category count; no coefficient/identity mapping.",
                acquisition_risk="Category slot breadth/counts may reflect coding detail and monitoring patterns; no identity inference permitted.",
                differences_from_m5="New slot-level toxicity counts beyond accepted coarse aggregate safety features.",
            )
        )
    # Prior blocks
    prior_rationale = (
        "Temporal/order features from documented prior treatment tables; masked treatment class codes 1-6 are "
        "kept opaque and RADIOLOC uses only documented anatomical categories without identity inference."
    )
    prior_diffs = "New sequence/recency/response/reason/duration/TFI representation; M5 prior blocks only used unordered aggregates."
    for name in PRIOR_MED_COLUMNS:
        src = ("PriorMED.PTMEDNAM", "PriorMED.PTMEDSTARTDAY", "PriorMED.PTMEDENDDAY", "PriorMED.PTMEDSET", "PriorMED.PTMEDBRESP", "PriorMED.PTMEDREAS")
        entries.append(
            _meta(
                name,
                "P_PRIOR_SEQUENCE",
                source_table="PriorMED.csv",
                source_columns=src,
                formula=f"Deterministic ordered candidate-key-group aggregation: {name.replace('m12c_prior_med_', '')}.",
                rationale=prior_rationale + " Start/end >99 masked unavailable; no treatment-line number invented; same-day conflicts yield ambiguity/NaN.",
                temporal_rule="PriorMED start/end fields <=99 only; >99 masked to unavailable; never extrapolated.",
                missingness_rule="No PriorMED rows for patient -> all PriorMED features NaN (record absence is NOT confirmed no prior therapy); ambiguous same-day values -> NaN.",
                acquisition_risk="Prior-treatment documentation completeness varies; sequence features depend on record availability and detail.",
                differences_from_m5=prior_diffs,
            )
        )
    for name in PRIOR_RAD_COLUMNS:
        entries.append(
            _meta(
                name,
                "P_PRIOR_SEQUENCE",
                source_table="PriorRAD.csv",
                source_columns=("RADIOSTARTDAY", "RADIOENDDAY", "RADIOSET", "RADIOLOC"),
                formula=f"Deterministic prior radiotherapy aggregation: {name.replace('m12c_prior_rad_', '')}.",
                rationale="Documented radiotherapy history; RADIOLOC 1=Lymph nodes,2=Breast,3=Brain,4=Thorax,5=Abdomen(unobserved),6=Other are documented categories (M12A.1) and not inferred identities.",
                temporal_rule="RADIOSTARTDAY/RADIOENDDAY <=99 only; >99 masked unavailable; no future value reconstruction.",
                missingness_rule="No PriorRAD rows -> all PriorRAD features NaN; conflicting same-day setting/end -> NaN; RADIOLOC 5 unobserved preserved as absent/missing.",
                acquisition_risk="Radiotherapy history documentation may differ; anatomical labels documented, no masked identity inference.",
                differences_from_m5="New latest/earliest documented anatomical location, recency, same-start multi-location and ordered course duration features; M5 only had unordered aggregates.",
            )
        )
    for name in PRIOR_SUR_COLUMNS:
        entries.append(
            _meta(
                name,
                "P_PRIOR_SEQUENCE",
                source_table="PriorSUR.csv",
                source_columns=("SURGERYDAY", "SURGERYRESIDIS"),
                formula=f"Deterministic prior surgery aggregation: {name.replace('m12c_prior_sur_', '')}.",
                rationale="Prior breast surgery recency and latest documented residual-disease category (0/1/98/99 documented codes; no code mapping).",
                temporal_rule="SURGERYDAY <=99 only; >99 masked unavailable.",
                missingness_rule="No PriorSUR rows -> all PriorSUR features NaN; same-day conflicting residual codes -> NaN.",
                acquisition_risk="Surgery history completeness may differ across sources.",
                differences_from_m5="New latest-documented residual and recency/multiple-day features; M5 only had unordered any-code flags.",
            )
        )
    # History / medication
    for name in HISTORY_SUMMARY_COLUMNS:
        if "mh_soc" in name:
            sc = ("MHCOUNT", "MHSOC_1..24")
        elif "mh_hlg" in name:
            sc = ("MHCOUNT", "MHHLG_1..72")
        elif "cm_atc" in name:
            sc = ("CMCOUNT", f"CMATC supported {CMATC_SUPPORTED_INDICES}")
        else:
            sc = ("MHCOUNT", "CMCOUNT")
        is_doc = name in HISTORY_DOCUMENTATION_SENSITIVE_COLUMNS
        entries.append(
            _meta(
                name,
                "H_HISTORY_MEDICATION",
                category=("explicit_acquisition_or_documentation_sensitive" if is_doc else "registry_supported_documented_clinical_uncertain_trial_portability"),
                source_table="train.csv",
                source_columns=tuple(sc),
                formula=f"Masked history/concomitant-medication coherent summary: {name.replace('m12c_', '')}.",
                rationale=("Documentation/pruned-detail coherence flag for masked medical-history counts." if is_doc else "Masked medical-history/concomitant-medication burden summary with zero-support columns excluded and no code identity inference."),
                missingness_rule="Blank/unavailable slots -> NaN; literal 0 preserved; zero-support columns excluded.",
                acquisition_risk=("Reflects documentation detail completeness; explicit acquisition/documentation sensitivity." if is_doc else "Medication/history coding/documentation completeness may differ across sources; codes remain opaque."),
                differences_from_m5=("New explicit documentation flag beyond M5 coarse MH aggregates." if is_doc else "Expanded supported slot-pattern representation beyond M5 coarse MH/CM totals."),
                acquisition_sensitive=is_doc,
            )
        )
    for name in HISTORY_SLOT_COLUMNS:
        if "_mh_soc_" in name:
            i = int(name.rsplit("_", 1)[1]); src = f"MHSOC_{i}"; rationale = "Supported masked MHSOC category-count slot; identity opaque."
        elif "_mh_hlg_" in name:
            i = int(name.rsplit("_", 1)[1]); src = f"MHHLG_{i}"; rationale = "Supported masked MHHLG category-count slot; identity opaque."
        else:
            i = int(name.rsplit("_", 1)[1]); src = f"CMATC_{i}"; rationale = "Supported masked CMATC category-count slot; identity opaque."
        entries.append(
            _meta(
                name,
                "H_HISTORY_MEDICATION",
                category="registry_supported_documented_clinical_uncertain_trial_portability",
                source_table="train.csv",
                source_columns=(src,),
                formula=f"Direct numeric count in supported masked slot {src}; zero-support slots excluded; no code mapping.",
                rationale=rationale,
                missingness_rule="Blank slot -> NaN; literal 0 preserved as known zero count; zero-support columns excluded.",
                acquisition_risk="Coding breadth/counts may reflect documentation/monitoring patterns; masked identities are never inferred.",
                differences_from_m5="New supported slot-level representation beyond M5 coarse aggregate counts; no identity mapping.",
            )
        )
    inter_defs = {
        "m12c_inter_tox_ctc_x_ecog_baseline": ("log1p(CTCCOUNT) * ecog_baseline", "Higher Grade >=3 toxicity burden combined with worse baseline performance status may jointly indicate poorer tolerance/prognosis."),
        "m12c_inter_tox_sae_x_ecog_worst": ("log1p(SAECOUNT) * ecog_worst", "SAE burden combined with worst observed ECOG captures cumulative clinical deterioration."),
        "m12c_inter_tox_ctc_x_prior_episode_count": ("log1p(CTCCOUNT) * prior_med_episode_count", "Prior systemic treatment episodes may modify toxicity burden/prognosis relationship."),
        "m12c_inter_ecog_worst_x_prior_episode_count": ("ecog_worst * prior_med_episode_count", "Performance status and prior treatment history jointly reflect disease/functional status."),
        "m12c_inter_tox_ctc_x_cm_burden": ("log1p(CTCCOUNT) * log1p(CMCOUNT)", "Recorded concomitant-medication burden may modify toxicity/tolerance interpretation."),
        "m12c_inter_tox_ctc_x_baseline_therapy_class_count": ("log1p(CTCCOUNT) * baseline_therapy_class_count", "Baseline systemic therapy class burden combined with Grade >=3 toxicity."),
        "m12c_inter_tox_sae_x_baseline_therapy_class_count": ("log1p(SAECOUNT) * baseline_therapy_class_count", "Baseline therapy class burden combined with serious adverse-event count."),
        "m12c_inter_prior_switch_count_x_ecog_worst": ("prior_med_class_switch_count * ecog_worst", "Ordered prior-regimen switches combined with worst ECOG status."),
        "m12c_inter_prior_episode_count_x_baseline_therapy_class_count": ("prior_med_episode_count * baseline_therapy_class_count", "Prior treatment episodes combined with baseline therapy class count."),
        "m12c_inter_cm_burden_x_ecog_worst": ("log1p(CMCOUNT) * ecog_worst", "Recorded concomitant-medication burden combined with worst ECOG status."),
    }
    for name in INTERACTION_COLUMNS:
        formula, rat = inter_defs[name]
        entries.append(
            _meta(
                name,
                "I_INTERACTIONS",
                source_table="train.csv / PriorMED.csv",
                source_columns=("derived_block_inputs",),
                formula=f"Fixed product interaction: {formula}; NaN when either input unavailable.",
                rationale=rat,
                missingness_rule="Nan-propagating product of two available inputs; no imputation before interaction.",
                acquisition_risk="Inherits source feature documentation/acquisition sensitivity; interactions are clinical hypotheses only.",
                differences_from_m5="New fixed cross-block interaction; not present in accepted M5 features.",
            )
        )
    return [
        {
            "name": e.name,
            "block": e.block,
            "category": e.category,
            "source_table": e.source_table,
            "source_columns": list(e.source_columns),
            "formula": e.formula,
            "rationale": e.rationale,
            "temporal_rule": e.temporal_rule,
            "missingness_rule": e.missingness_rule,
            "acquisition_risk": e.acquisition_risk,
            "differences_from_m5": e.differences_from_m5,
            "acquisition_sensitive": e.acquisition_sensitive,
            "raw_kind": e.raw_kind,
            "support_filtering": "fold-local outer-training-only M5 clinical_value_focused support/constant/duplicate/linear-dependence filtering",
            "version": M12C_FEATURE_VERSION,
        }
        for e in entries
    ]

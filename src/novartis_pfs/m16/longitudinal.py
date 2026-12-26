"""Longitudinal measurement loading, accepted conflict handling and support audit for M16.

Primary channels are ECOG, SCORE1..SCORE5 from authorized Day -28 through Day 99
observations only. Actual observation days are preserved; no record is moved,
fabricated or extrapolated. Orientation is a fixed modeling convention only.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any, Mapping, Sequence

import numpy as np
import pandas as pd
from scipy.stats import pearsonr, spearmanr

from novartis_pfs.m16.config import (
    CHANNELS,
    CHANNEL_ORIENTATION,
    DAY_MAX,
    DAY_MIN,
    QOL_CHANNELS,
    REVERSED_QOL_CHANNELS,
)


class LongitudinalDataError(ValueError):
    """Invalid longitudinal table schema/value or temporal contract violation."""


def _as_numeric_day(series: pd.Series, name: str) -> pd.Series:
    values = pd.to_numeric(series.astype(str).str.strip(), errors="coerce")
    if bool(values.isna().any()) or not bool(np.isfinite(values.to_numpy(dtype=float)).all()):
        raise LongitudinalDataError(f"{name} contains missing or non-numeric day values")
    return values.astype(float)


def load_raw_tables(data_root: Path | str, patient_ids: Sequence[str]) -> dict[str, pd.DataFrame]:
    root = Path(data_root) / "train"
    ids = set(str(p) for p in patient_ids)
    specs = {
        "ECOG": ("ECOG.csv", ["USUBJID", "ECOGDAY", "ECOG"]),
        "QS1": ("QS1.csv", ["USUBJID", "QSDAY", "SCORE1", "SCORE2", "SCORE3"]),
        "QS2": ("QS2.csv", ["USUBJID", "QSDAY", "SCORE4", "SCORE5"]),
    }
    out: dict[str, pd.DataFrame] = {}
    for name, (filename, required) in specs.items():
        path = root / filename
        if not path.is_file():
            raise LongitudinalDataError(f"Missing longitudinal table: {filename}")
        frame = pd.read_csv(path, dtype=str, keep_default_na=False)
        missing = [c for c in required if c not in frame.columns]
        if missing:
            raise LongitudinalDataError(f"{filename} missing required columns: {missing}")
        frame = frame.loc[:, required].copy()
        frame["USUBJID"] = frame["USUBJID"].astype(str).str.strip()
        if bool((frame["USUBJID"] == "").any()):
            raise LongitudinalDataError(f"{filename} contains blank USUBJID")
        frame = frame.loc[frame["USUBJID"].isin(ids)].reset_index(drop=True)
        out[name] = frame
    return out


def orient_score(value: float, channel: str) -> float:
    if channel not in CHANNELS:
        raise LongitudinalDataError(f"Unknown channel: {channel}")
    if channel in REVERSED_QOL_CHANNELS:
        return float(100.0 - float(value))
    return float(value)


def build_measurement_observations(
    raw_tables: Mapping[str, pd.DataFrame],
    patient_ids: Sequence[str],
    *,
    day_min: float = DAY_MIN,
    day_max: float = DAY_MAX,
) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Return canonical oriented pure-observation rows and aggregate handling metadata."""

    ids = [str(p) for p in patient_ids]
    rows: list[dict[str, Any]] = []
    meta: dict[str, Any] = {
        "window_day_min": float(day_min),
        "window_day_max": float(day_max),
        "duplicate_identical_ecog_rows_collapsed": 0,
        "conflicting_ecog_patient_days_excluded": 0,
        "qsv_same_day_median_applied_groups": 0,
        "raw_missing_values_ignored": {},
        "records_outside_window_excluded": {},
        "ecog_anchor_records": 0,
    }
    # ECOG ordinal with accepted conflict rule.
    eco = raw_tables["ECOG"].copy()
    for col in ("ECOG", "ECOGDAY"):
        if col not in eco.columns:
            raise LongitudinalDataError("ECOG schema mismatch")
    days = _as_numeric_day(eco["ECOGDAY"], "ECOGDAY")
    values_raw = eco["ECOG"].astype(str).str.strip()
    missing_mask = values_raw.eq("") | values_raw.str.lower().isin(["nan", "none"])
    meta["raw_missing_values_ignored"]["ECOG"] = int(missing_mask.sum())
    valid = eco.loc[~missing_mask].copy()
    valid["day"] = days.loc[~missing_mask].to_numpy(dtype=float)
    valid["value_text"] = values_raw.loc[~missing_mask].to_numpy()
    invalid_values = ~valid["value_text"].isin(["0", "1", "2", "3", "4"])
    if bool(invalid_values.any()):
        raise LongitudinalDataError("ECOG contains values outside documented 0-4 encoding")
    in_window = (valid["day"] >= day_min) & (valid["day"] <= day_max)
    meta["records_outside_window_excluded"]["ECOG"] = int((~in_window).sum())
    valid = valid.loc[in_window].copy()
    if len(valid):
        grouped = valid.groupby(["USUBJID", "day"], sort=True)
        for (pid, day), grp in grouped:
            uniq = sorted(set(grp["value_text"].astype(str).tolist()))
            if len(uniq) > 1:
                meta["conflicting_ecog_patient_days_excluded"] += 1
                continue
            if len(grp) > 1:
                meta["duplicate_identical_ecog_rows_collapsed"] += int(len(grp) - 1)
            rows.append(
                {
                    "USUBJID": str(pid),
                    "modality": "ECOG",
                    "channel": "ECOG",
                    "day": float(day),
                    "oriented_value": orient_score(float(uniq[0]), "ECOG"),
                    "raw_value": float(uniq[0]),
                }
            )
    meta["ecog_anchor_records"] = len(valid)
    # QS1/QS2 continuous median per patient-day.
    for modality, cols in (("QS1", ["SCORE1", "SCORE2", "SCORE3"]), ("QS2", ["SCORE4", "SCORE5"])):
        frame = raw_tables[modality].copy()
        if "QSDAY" not in frame.columns:
            raise LongitudinalDataError(f"{modality} missing QSDAY")
        days = _as_numeric_day(frame["QSDAY"], f"{modality}.QSDAY")
        for col in cols:
            if col not in frame.columns:
                raise LongitudinalDataError(f"{modality} missing {col}")
            text = frame[col].astype(str).str.strip()
            missing = text.eq("") | text.str.lower().isin(["nan", "none"])
            meta["raw_missing_values_ignored"][col] = int(missing.sum())
            vals = pd.to_numeric(text, errors="coerce")
            bad = (~missing) & vals.isna()
            if bool(bad.any()):
                raise LongitudinalDataError(f"{col} contains non-numeric values")
            nonmiss = ~missing & vals.notna()
            work = pd.DataFrame(
                {
                    "USUBJID": frame.loc[nonmiss, "USUBJID"].astype(str).to_numpy(),
                    "day": days.loc[nonmiss].to_numpy(dtype=float),
                    "value": vals.loc[nonmiss].astype(float).to_numpy(),
                }
            )
            if bool(((work["value"] < 0) | (work["value"] > 100)).any()):
                raise LongitudinalDataError(f"{col} values outside documented 0-100 range")
            in_w = (work["day"] >= day_min) & (work["day"] <= day_max)
            meta["records_outside_window_excluded"][col] = int((~in_w).sum())
            work = work.loc[in_w].copy()
            if len(work):
                grp_sizes = work.groupby(["USUBJID", "day"], sort=False).size()
                meta["qsv_same_day_median_applied_groups"] += int((grp_sizes > 1).sum())
                agg = work.groupby(["USUBJID", "day"], sort=True)["value"].median().reset_index()
                for rec in agg.to_dict("records"):
                    raw_v = float(rec["value"])
                    rows.append(
                        {
                            "USUBJID": str(rec["USUBJID"]),
                            "modality": modality,
                            "channel": col,
                            "day": float(rec["day"]),
                            "oriented_value": orient_score(raw_v, col),
                            "raw_value": raw_v,
                        }
                    )
    obs = pd.DataFrame(rows, columns=["USUBJID", "modality", "channel", "day", "oriented_value", "raw_value"])
    if len(obs):
        obs["channel"] = pd.Categorical(obs["channel"], categories=list(CHANNELS), ordered=True)
        obs = obs.sort_values(["USUBJID", "channel", "day"], kind="mergesort").reset_index(drop=True)
        obs["channel"] = obs["channel"].astype(str)
    obs = obs.loc[obs["USUBJID"].isin(set(ids))].reset_index(drop=True)
    if bool((obs["day"] < day_min).any()) or bool((obs["day"] > day_max).any()):
        raise LongitudinalDataError("Invalid observation day escaped window filter")
    meta["valid_aggregated_observations"] = int(len(obs))
    meta["valid_patients_with_any_observation"] = int(obs["USUBJID"].nunique()) if len(obs) else 0
    meta["valid_patients_total"] = int(len(ids))
    return obs, meta


def fit_standardization(
    observations: pd.DataFrame,
    training_ids: Sequence[str],
) -> dict[str, dict[str, float]]:
    train_set = set(str(p) for p in training_ids)
    sub = observations.loc[observations["USUBJID"].isin(train_set)]
    out: dict[str, dict[str, float]] = {}
    for ch in CHANNELS:
        vals = np.sort(sub.loc[sub["channel"].eq(ch), "oriented_value"].to_numpy(dtype=float))
        if len(vals) == 0:
            out[ch] = {"mean": 0.0, "std": 1.0, "n_training_observations": 0, "floor_applied": False}
            continue
        mean = float(np.mean(vals))
        std = float(np.std(vals, ddof=0))
        floor_applied = bool(std < 1e-8)
        if floor_applied:
            std = 1e-8
        out[ch] = {
            "mean": mean,
            "std": std,
            "n_training_observations": int(len(vals)),
            "floor_applied": floor_applied,
        }
    return out


def add_standardized_values(
    observations: pd.DataFrame,
    standardization: Mapping[str, Mapping[str, float]],
) -> pd.DataFrame:
    out = observations.copy(deep=True)
    y = np.empty(len(out), dtype=float)
    for i, rec in enumerate(out.itertuples(index=False)):
        ch = str(rec.channel)
        par = standardization[ch]
        y[i] = (float(rec.oriented_value) - float(par["mean"])) / float(par["std"])
    out["y_std"] = y
    out["t"] = out["day"].astype(float) / 99.0
    return out


def patient_series(
    observations: pd.DataFrame,
    patient_ids: Sequence[str],
    *,
    standardized: bool = True,
) -> dict[str, list[tuple[int, float, float, float]]]:
    """Return pid -> canonical list of (channel_index, t, y, oriented_raw)."""

    ch_index = {c: i for i, c in enumerate(CHANNELS)}
    grouped: dict[str, list[tuple[int, float, float, float]]] = {str(p): [] for p in patient_ids}
    cols = ["USUBJID", "channel", "t", "y_std", "oriented_value"] if standardized else [
        "USUBJID", "channel", "t", "oriented_value"
    ]
    for rec in observations[cols].itertuples(index=False, name=None):
        pid = str(rec[0])
        if pid not in grouped:
            continue
        ch = str(rec[1])
        t = float(rec[2])
        y = float(rec[3]) if standardized else float(rec[3])
        raw_oriented = float(rec[4]) if standardized else float(rec[3])
        grouped[pid].append((ch_index[ch], t, y, raw_oriented))
    for pid in grouped:
        grouped[pid].sort(key=lambda item: (item[0], item[1]))
    return grouped


# ---------------------------------------------------------------------------
# Stage A outcome-independent longitudinal support audit
# ---------------------------------------------------------------------------


def _numeric_summary(values: Sequence[float]) -> dict[str, Any]:
    arr = pd.to_numeric(pd.Series(list(values)), errors="coerce").dropna().to_numpy(dtype=float)
    if len(arr) == 0:
        return {"count": 0, "min": None, "q25": None, "median": None, "q75": None, "max": None, "mean": None, "sd": None}
    return {
        "count": int(len(arr)),
        "min": float(np.min(arr)),
        "q25": float(np.quantile(arr, 0.25)),
        "median": float(np.median(arr)),
        "q75": float(np.quantile(arr, 0.75)),
        "max": float(np.max(arr)),
        "mean": float(np.mean(arr)),
        "sd": float(np.std(arr, ddof=1)) if len(arr) > 1 else 0.0,
    }


def _consecutive_interval_stats(days_by_patient: Mapping[str, Sequence[float]]) -> dict[str, Any]:
    gaps: list[float] = []
    for days in days_by_patient.values():
        d = sorted({float(x) for x in days})
        for a, b in zip(d[:-1], d[1:]):
            gaps.append(float(b - a))
    arr = np.asarray(gaps, dtype=float)
    bins = {
        "le_28_days": int(np.sum(arr <= 28.0)),
        "29_to_56_days": int(np.sum((arr > 28.0) & (arr <= 56.0))),
        "57_to_84_days": int(np.sum((arr > 56.0) & (arr <= 84.0))),
        "gt_84_days": int(np.sum(arr > 84.0)),
    }
    return {"interval_count": int(len(arr)), **_numeric_summary(arr.tolist()), "bins": bins}


def build_longitudinal_support_audit(
    *,
    raw_tables: Mapping[str, pd.DataFrame],
    observations: pd.DataFrame,
    dev_ids: Sequence[str],
    handling_meta: Mapping[str, Any],
) -> dict[str, Any]:
    ids = [str(p) for p in dev_ids]
    n_dev = len(ids)
    raw_section: dict[str, Any] = {}
    for modality, frame in raw_tables.items():
        day_col = "ECOGDAY" if modality == "ECOG" else "QSDAY"
        days = pd.to_numeric(frame[day_col].astype(str).str.strip(), errors="coerce")
        col_names = [c for c in frame.columns if c not in ("USUBJID", day_col)]
        missing_counts = {}
        for c in col_names:
            text = frame[c].astype(str).str.strip()
            missing_counts[c] = int((text.eq("") | text.str.lower().isin(["nan", "none"])).sum())
        raw_section[modality] = {
            "raw_rows_dev_patients": int(len(frame)),
            "patients_with_any_raw_row": int(frame["USUBJID"].nunique()),
            "day_summary": _numeric_summary(days.dropna().tolist()),
            "raw_day_lt_minus28_count": int((days < DAY_MIN).sum()),
            "raw_day_gt_99_count": int((days > DAY_MAX).sum()),
            "raw_day_outside_window_count": int(((days < DAY_MIN) | (days > DAY_MAX)).sum()),
            "raw_negative_day_count": int((days < 0).sum()),
            "raw_missing_values_by_column": missing_counts,
            "duplicate_patient_day_groups": int((frame.assign(__d=days).groupby(["USUBJID", "__d"]).size() > 1).sum()),
            "exact_duplicate_full_rows": int(frame.duplicated().sum()),
        }
    # Observed channels per patient.
    by_patient_channel: dict[tuple[str, str], list[tuple[float, float]]] = {}
    for rec in observations.itertuples(index=False):
        by_patient_channel.setdefault((str(rec.USUBJID), str(rec.channel)), []).append(
            (float(rec.day), float(rec.oriented_value))
        )
    modality_coverage = {}
    for modality in ("ECOG", "QS1", "QS2"):
        sub = observations.loc[observations["modality"].eq(modality)]
        pats = sub["USUBJID"].unique().tolist() if len(sub) else []
        days_by_patient = {
            str(pid): sorted(set(sub.loc[sub["USUBJID"].eq(pid), "day"].astype(float).tolist()))
            for pid in pats
        }
        days_counts = [len(v) for v in days_by_patient.values()]
        obs_counts = [int((sub["USUBJID"] == pid).sum()) for pid in pats]
        n_ge2 = sum(1 for v in days_counts if v >= 2)
        n_ge3 = sum(1 for v in days_counts if v >= 3)
        base_pats = [pid for pid, d in days_by_patient.items() if any(x <= 0.0 for x in d)]
        day0_pats = [pid for pid, d in days_by_patient.items() if any(abs(x) <= 1e-12 for x in d)]
        neg_pats = [pid for pid, d in days_by_patient.items() if any(x < 0.0 for x in d)]
        fu_pats = [pid for pid, d in days_by_patient.items() if any(x > 0.0 for x in d)]
        both_pats = [pid for pid in base_pats if pid in set(fu_pats)]
        modality_coverage[modality] = {
            "patients_with_any_valid_observation": int(len(pats)),
            "patients_without_any_valid_observation": int(n_dev - len(pats)),
            "valid_patient_day_observations": int(len(sub)),
            "distinct_patient_days": int(len(days_by_patient)),
            "distinct_observation_days_per_patient": {
                "distribution": {str(k): int(v) for k, v in pd.Series(days_counts, dtype=int).value_counts().sort_index().items()},
                **_numeric_summary(days_counts),
                "patients_ge2_distinct_days": int(n_ge2),
                "patients_ge3_distinct_days": int(n_ge3),
            },
            "observations_per_patient": {
                **_numeric_summary(obs_counts),
                "patients_ge2_observations": int(sum(1 for v in obs_counts if v >= 2)),
            },
            "baseline_and_followup_availability": {
                "baseline_day_le0_patients": int(len(base_pats)),
                "day0_exact_patients": int(len(day0_pats)),
                "negative_day_patients": int(len(neg_pats)),
                "followup_day_gt0_patients": int(len(fu_pats)),
                "both_baseline_and_followup_patients": int(len(both_pats)),
                "followup_only_patients": int(len(set(fu_pats) - set(base_pats))),
                "baseline_only_patients": int(len(set(base_pats) - set(fu_pats))),
            },
            "consecutive_distinct_day_intervals": _consecutive_interval_stats(days_by_patient),
        }
    # Channel-level coverage/support (six channels).
    channel_section = {}
    for ch in CHANNELS:
        sub = observations.loc[observations["channel"].eq(ch)]
        pats = sub["USUBJID"].unique().tolist() if len(sub) else []
        days_by_patient = {
            str(pid): sorted(set(sub.loc[sub["USUBJID"].eq(pid), "day"].astype(float).tolist()))
            for pid in pats
        }
        counts = [len(days_by_patient[pid]) for pid in pats]
        vals = sub["oriented_value"].to_numpy(dtype=float)
        patient_means = [float(np.mean([v for _, v in by_patient_channel[(pid, ch)]])) for pid in pats if (pid, ch) in by_patient_channel]
        within_stds = []
        within_mad = []
        for pid in pats:
            vv = [v for _, v in sorted(by_patient_channel[(pid, ch)])]
            if len(vv) >= 2:
                within_stds.append(float(np.std(vv, ddof=1)))
                within_mad.append(float(np.mean(np.abs(np.diff(vv)))))
        channel_section[ch] = {
            "orientation": CHANNEL_ORIENTATION[ch],
            "patients_with_any_observation": int(len(pats)),
            "patients_without_observation": int(n_dev - len(pats)),
            "valid_observations": int(len(sub)),
            "distinct_days_per_patient": {
                **_numeric_summary(counts),
                "patients_ge2_distinct_days": int(sum(1 for c in counts if c >= 2)),
                "patients_ge3_distinct_days": int(sum(1 for c in counts if c >= 3)),
            },
            "oriented_value_summary": _numeric_summary(vals.tolist()),
            "between_patient_sd_of_patient_means": float(np.std(patient_means, ddof=1)) if len(patient_means) > 1 else 0.0,
            "within_patient_variability": {
                "patients_with_ge2_observations": int(len(within_stds)),
                "within_patient_sd_summary": _numeric_summary(within_stds),
                "within_patient_mean_absolute_successive_difference_summary": _numeric_summary(within_mad),
            },
        }
    # Number of channels observed per patient.
    channels_per_patient = []
    for pid in ids:
        present = {
            ch for ch in CHANNELS if (pid, ch) in by_patient_channel and len(by_patient_channel[(pid, ch)]) > 0
        }
        channels_per_patient.append(len(present))
    # Cross-modality temporal overlap (ECOG vs QS1 and QS2, and QS1 vs QS2).
    def _mod_days(modality: str, pid: str) -> set[float]:
        sub = observations.loc[
            observations["USUBJID"].eq(pid) & observations["modality"].eq(modality)
        ]
        return set(float(x) for x in sub["day"].to_numpy())
    overlap_pairs = {}
    for a, b in (("ECOG", "QS1"), ("ECOG", "QS2"), ("QS1", "QS2")):
        patients_both = 0
        same_day_groups = 0
        baseline_same_day = 0
        baseline_both = 0
        all_overlap_days = 0
        for pid in ids:
            da = _mod_days(a, pid)
            db = _mod_days(b, pid)
            if da and db:
                patients_both += 1
                ov = da & db
                all_overlap_days += len(ov)
                same_day_groups += len(ov)
                if any(d <= 0.0 for d in da) and any(d <= 0.0 for d in db):
                    baseline_both += 1
                    if any((d <= 0.0) for d in ov):
                        baseline_same_day += 1
        overlap_pairs[f"{a}__vs__{b}"] = {
            "patients_with_any_both_modalities": int(patients_both),
            "same_day_patient_overlap_groups": int(same_day_groups),
            "total_overlapping_distinct_patient_days": int(all_overlap_days),
            "patients_with_baseline_le0_both_modalities": int(baseline_both),
            "patients_with_same_day_baseline_overlap": int(baseline_same_day),
        }
    # Cross-channel correlations on same-day paired observations and patient means.
    same_day_corr = {}
    patient_mean_corr = {}
    for i, c1 in enumerate(CHANNELS):
        for c2 in CHANNELS[i + 1:]:
            xs, ys = [], []
            for pid in ids:
                d1 = dict(by_patient_channel.get((pid, c1), []))
                d2 = dict(by_patient_channel.get((pid, c2), []))
                for day in sorted(set(d1) & set(d2)):
                    xs.append(d1[day])
                    ys.append(d2[day])
            if len(xs) >= 3 and np.std(xs) > 0 and np.std(ys) > 0:
                same_day_corr[f"{c1}__vs__{c2}"] = {
                    "n_same_day_pairs": int(len(xs)),
                    "pearson": float(pearsonr(xs, ys).statistic),
                    "spearman": float(spearmanr(xs, ys).statistic),
                }
            else:
                same_day_corr[f"{c1}__vs__{c2}"] = {"n_same_day_pairs": int(len(xs)), "pearson": None, "spearman": None}
            m1, m2 = [], []
            for pid in ids:
                if (pid, c1) in by_patient_channel and (pid, c2) in by_patient_channel:
                    v1 = [v for _, v in by_patient_channel[(pid, c1)]]
                    v2 = [v for _, v in by_patient_channel[(pid, c2)]]
                    if v1 and v2:
                        m1.append(float(np.mean(v1)))
                        m2.append(float(np.mean(v2)))
            if len(m1) >= 3 and np.std(m1) > 0 and np.std(m2) > 0:
                patient_mean_corr[f"{c1}__vs__{c2}"] = {
                    "n_patients_both": int(len(m1)),
                    "pearson": float(pearsonr(m1, m2).statistic),
                    "spearman": float(spearmanr(m1, m2).statistic),
                }
            else:
                patient_mean_corr[f"{c1}__vs__{c2}"] = {"n_patients_both": int(len(m1)), "pearson": None, "spearman": None}
    return {
        "schema_version": "m16-longitudinal-support-audit-v1",
        "milestone": "M16",
        "date": "2026-12-28",
        "development_patients": n_dev,
        "no_survival_outcomes_used": True,
        "authorized_pre_landmark_records_only": True,
        "raw_tables_review": raw_section,
        "conflict_and_missing_handling": dict(handling_meta),
        "modality_coverage": modality_coverage,
        "channel_support": channel_section,
        "channels_observed_per_patient": {
            "distribution": {str(k): int(v) for k, v in pd.Series(channels_per_patient, dtype=int).value_counts().sort_index().items()},
            **_numeric_summary(channels_per_patient),
        },
        "cross_modality_temporal_overlap": overlap_pairs,
        "cross_channel_correlations": {
            "same_day_observation_pairs": same_day_corr,
            "patient_mean_observations": patient_mean_corr,
        },
        "primary_model_policy": {
            "channels": list(CHANNELS),
            "window_days": [DAY_MIN, DAY_MAX],
            "orientation": dict(CHANNEL_ORIENTATION),
            "orientation_note": "Direction convention only: higher oriented values represent poorer functional health or greater symptom burden; this is a modeling convention, not proof of clinical equivalence or causality.",
            "actual_days_preserved": True,
            "no_moved_fabricated_or_extrapolated_records": True,
        },
        "limitations": [
            "Audit is outcome-independent and uses only the frozen 974 development patients and pre-landmark records.",
            "QoL channels are sparse and irregular; missing records are not clinical normality and no missingness/visit-count proxies are admitted as primary predictors.",
            "ECOG is ordinal and its continuous longitudinal treatment is an explicit modeling approximation; reconstructed ECOG evaluations preserve valid ordinal bounds.",
        ],
        "aggregate_only_no_patient_identifiers": True,
    }

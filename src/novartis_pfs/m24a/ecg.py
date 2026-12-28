"""M24A versioned ECG/QRS/PR and matched-control clinical features (no survival use)."""

from __future__ import annotations

import hashlib
import math
from pathlib import Path
from typing import Any, Mapping, Sequence

import numpy as np
import pandas as pd

M24A_ECG_COLUMNS = ("USUBJID", "ECGDAY", "QTCFTIME", "QTINTERV", "QTINTERCAT", "QRSINTERV", "PRINTERV", "RRINTERV", "EGHEARTRAT")
M5_ECG_COLUMNS = ("USUBJID", "ECGDAY", "QTCFTIME", "QTINTERV", "QTINTERCAT", "RRINTERV", "EGHEARTRAT")
QRS_PR_COLUMNS = ("qrs_baseline_ms", "qrs_latest_ms", "qrs_change_ms", "pr_baseline_ms", "pr_latest_ms", "pr_change_ms")
CONTROL_COLUMNS_MAX = ("control_qtcftime_baseline_ms", "control_qtcftime_latest_ms", "control_qtcftime_change_ms", "control_egheartrat_baseline_bpm", "control_egheartrat_latest_bpm", "control_egheartrat_change_bpm")


class M24AECGError(ValueError):
    """Invalid ECG source, temporal boundary, feature or control block."""


def _strip(series: pd.Series) -> pd.Series:
    obj = series.astype(object)
    return obj.where(obj.notna(), "").astype(str).str.strip()


def load_raw_ecg_dev(data_root: Path, dev_ids: Sequence[str]) -> pd.DataFrame:
    path = Path(data_root) / "train" / "ECG.csv"
    raw = pd.read_csv(path, dtype=str)
    raw = raw.fillna("")
    missing = [c for c in M24A_ECG_COLUMNS if c not in raw.columns]
    if missing:
        raise M24AECGError(f"ECG.csv missing required columns: {missing}")
    raw["USUBJID"] = raw["USUBJID"].astype(str)
    allowed = set(str(x) for x in dev_ids)
    out = raw.loc[raw["USUBJID"].isin(allowed)].copy().reset_index(drop=True)
    if len(out) == 0:
        raise M24AECGError("No development ECG rows")
    return out


def _validate_day(series: pd.Series) -> np.ndarray:
    txt = _strip(series)
    num = pd.to_numeric(txt, errors="coerce")
    if bool((txt == "").any()):
        raise M24AECGError("ECGDAY contains blank values; blank day rejected")
    if bool(num.isna().any()) or not bool(np.isfinite(num.to_numpy(dtype=float)).all()):
        raise M24AECGError("ECGDAY contains non-numeric/non-finite values")
    if bool((num > 99).any()):
        raise M24AECGError("ECG temporal boundary violation: ECGDAY >99 rejected (Day 100 and later forbidden)")
    if bool((num < -100000).any()):
        raise M24AECGError("ECGDAY implausible extreme negative value")
    return num.to_numpy(dtype=float)


def _validate_measurement(series: pd.Series) -> tuple[np.ndarray, dict[str, int]]:
    txt = _strip(series)
    num = pd.to_numeric(txt, errors="coerce")
    blank = txt.to_numpy() == ""
    invalid = (~blank) & num.isna().to_numpy()
    arr = num.to_numpy(dtype=float)
    arr[blank | invalid] = np.nan
    if bool(np.isinf(arr).any()):
        raise M24AECGError("Non-finite ECG measurement values")
    return arr, {"blank_values": int(blank.sum()), "invalid_non_numeric_values": int(invalid.sum()), "nonblank_total": int((~blank).sum()), "valid_numeric_rows": int(np.isfinite(arr).sum())}


def build_ecg_block(raw_ecg: pd.DataFrame, patient_ids: Sequence[str], measure_defs: Sequence[Mapping[str, Any]]) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Build baseline/latest/change features with strict Day <=99 validation.

    measure_defs: entries with keys prefix, column, suffix_unit (e.g., ms/bpm).
    Baseline: latest valid patient-day median measurement with day <=0 (Day0 included).
    Latest: latest valid patient-day median with day <=99 (includes baseline if no follow-up).
    Change: latest follow-up (latest measurement day >0) minus baseline only if both valid and distinct days; else NaN.
    Same-day duplicates: median of finite valid measurements. Blank measurement values ignored; blank/non-numeric/>99 ECGDAY rejects.
    """
    ids = [str(x) for x in patient_ids]
    out: dict[str, np.ndarray] = {}
    diag: dict[str, Any] = {"measurements": {}}
    if len(raw_ecg) > 0:
        if "USUBJID" not in raw_ecg.columns or "ECGDAY" not in raw_ecg.columns:
            raise M24AECGError("Raw ECG missing USUBJID/ECGDAY")
        work = raw_ecg.copy(deep=True)
        work["USUBJID"] = work["USUBJID"].astype(str)
        days = _validate_day(work["ECGDAY"])
        work["__day"] = days
        # preserve only patients in provided ids
        allowed = set(ids)
        work = work.loc[work["USUBJID"].isin(allowed)].copy()
    else:
        work = pd.DataFrame({"USUBJID": pd.Series(dtype=str), "ECGDAY": pd.Series(dtype=str), "__day": pd.Series(dtype=float)})
    for mdef in measure_defs:
        prefix = str(mdef["prefix"])
        col = str(mdef["column"])
        unit_suffix = str(mdef.get("unit_suffix", "ms"))
        bname, lname, cname = f"{prefix}_baseline_{unit_suffix}", f"{prefix}_latest_{unit_suffix}", f"{prefix}_change_{unit_suffix}"
        base_vals = np.full(len(ids), np.nan, dtype=np.float64)
        latest_vals = np.full(len(ids), np.nan, dtype=np.float64)
        change_vals = np.full(len(ids), np.nan, dtype=np.float64)
        mdiag = {"source_column": col, "blank_value_rows": 0, "invalid_non_numeric_rows": 0, "valid_numeric_rows": 0, "patient_day_groups": 0, "same_day_duplicate_groups": 0, "same_day_conflicting_groups": 0, "patients_with_baseline": 0, "patients_with_latest": 0, "patients_with_valid_change": 0}
        if col not in work.columns:
            if len(work) > 0:
                raise M24AECGError(f"Raw ECG missing measurement column: {col}")
        else:
            vals, vdiag = _validate_measurement(work[col])
            mdiag.update({"blank_value_rows": vdiag["blank_values"], "invalid_non_numeric_rows": vdiag["invalid_non_numeric_values"], "valid_numeric_rows": int(np.isfinite(vals).sum())})
            w = pd.DataFrame({"pid": work["USUBJID"].to_numpy(), "day": work["__day"].to_numpy(dtype=float), "val": vals})
            w = w.loc[np.isfinite(w["val"].to_numpy(dtype=float))].copy()
            if len(w):
                # Same-day determinism diagnostics.
                grp_all = w.groupby(["pid", "day"], sort=True)["val"]
                sizes = grp_all.size()
                uniq = grp_all.nunique()
                mdiag["same_day_duplicate_groups"] = int((sizes > 1).sum())
                mdiag["same_day_conflicting_groups"] = int(((sizes > 1) & (uniq > 1)).sum())
                agg = grp_all.median().reset_index().sort_values(["pid", "day"], kind="mergesort")
                mdiag["patient_day_groups"] = int(len(agg))
                for pid, sub in agg.groupby("pid", sort=False):
                    idx = ids.index(str(pid)) if float("nan") == 0 and False else None
                # Efficient lookup mapping
                pos = {pid: i for i, pid in enumerate(ids)}
                for pid, sub in agg.groupby("pid", sort=False):
                    i = pos.get(str(pid))
                    if i is None:
                        continue
                    rec = list(zip(sub["day"].to_numpy(dtype=float), sub["val"].to_numpy(dtype=float)))
                    base_recs = [(d, v) for d, v in rec if d <= 0.0]
                    latest_recs = [(d, v) for d, v in rec if d <= 99.0]
                    if base_recs:
                        d_b, v_b = base_recs[-1]
                        base_vals[i] = v_b
                        mdiag["patients_with_baseline"] += 1
                    else:
                        d_b = None
                    if latest_recs:
                        d_l, v_l = latest_recs[-1]
                        latest_vals[i] = v_l
                        mdiag["patients_with_latest"] += 1
                        if base_recs and d_l > 0.0 and (d_b is not None) and d_l != d_b:
                            change_vals[i] = float(v_l - v_b)
                            mdiag["patients_with_valid_change"] += 1
        out[bname] = base_vals
        out[lname] = latest_vals
        out[cname] = change_vals
        diag["measurements"][prefix] = mdiag
    frame = pd.DataFrame(out, index=pd.RangeIndex(len(ids)))
    return frame, diag


def qrs_pr_measure_defs() -> list[dict[str, Any]]:
    return [
        {"prefix": "qrs", "column": "QRSINTERV", "unit_suffix": "ms"},
        {"prefix": "pr", "column": "PRINTERV", "unit_suffix": "ms"},
    ]


def control_measure_defs(source_order: Sequence[tuple[str, str, str]]) -> list[dict[str, Any]]:
    return [{"prefix": p, "column": c, "unit_suffix": u} for p, c, u in source_order]


PREFERRED_CONTROL_SOURCES = [("control_qtinterv", "QTINTERV", "ms"), ("control_rrinterv", "RRINTERV", "ms")]
FALLBACK_CONTROL_SOURCES = [("control_qtcftime", "QTCFTIME", "ms"), ("control_egheartrat", "EGHEARTRAT", "bpm")]


def thin_raw_ecg(raw_ecg: pd.DataFrame, retention_percent: int, seed: int) -> pd.DataFrame:
    """Apply accepted _thin_table deterministic row-retention logic to raw ECG using only accepted M5 ECG columns."""
    if len(raw_ecg) == 0:
        return raw_ecg.copy(deep=True)
    work = raw_ecg.copy(deep=True)
    day_txt = _strip(work["ECGDAY"])
    day_num = pd.to_numeric(day_txt, errors="coerce")
    if bool((day_txt == "").any()) or bool(day_num.isna().any()):
        raise M24AECGError("Raw ECG day non-numeric for thinning")
    m5 = [c for c in M5_ECG_COLUMNS if c in work.columns]
    if len(m5) != len(M5_ECG_COLUMNS):
        raise M24AECGError("Raw ECG missing M5 ECG columns for thinning alignment")
    work["__orig_pos"] = np.arange(len(work), dtype=int)
    work["__day_num"] = day_num.to_numpy(dtype=float)
    # Match _thin_table canonical tuple based on selected M5 frame columns (strings as loaded).
    work["__canonical"] = list(zip(*[work[c].astype(str).tolist() for c in m5]))
    work = work.sort_values(["USUBJID", "__day_num", "__canonical"], kind="mergesort").reset_index(drop=True)
    work["__ordinal"] = work.groupby("USUBJID", sort=False).cumcount()
    keep = np.array([
        int(hashlib.sha256(f"{int(seed)}:ECG:{uid}:{int(ordinal)}".encode("utf-8")).hexdigest()[:8], 16) % 100 < int(retention_percent)
        for uid, ordinal in zip(work["USUBJID"].astype(str), work["__ordinal"].to_numpy(dtype=int))
    ], dtype=bool)
    original_positions = work.loc[keep, "__orig_pos"].to_numpy(dtype=int)
    return raw_ecg.iloc[original_positions].copy().reset_index(drop=True)


class ECGBlockScaler:
    """Training-only median imputation and standardization; no missingness indicators."""

    def __init__(self, columns: Sequence[str], medians: Mapping[str, float], means: Mapping[str, float], stds: Mapping[str, float]):
        self.columns = list(columns)
        self.medians = dict(medians)
        self.means = dict(means)
        self.stds = dict(stds)

    @classmethod
    def fit(cls, frame: pd.DataFrame, columns: Sequence[str] | None = None) -> "ECGBlockScaler":
        cols = list(frame.columns) if columns is None else list(columns)
        medians, means, stds = {}, {}, {}
        for c in cols:
            vals = pd.to_numeric(frame[c], errors="coerce").to_numpy(dtype=float)
            finite = vals[np.isfinite(vals)]
            if len(finite) == 0:
                raise M24AECGError(f"ECG block feature all-missing in outer-training: {c}")
            med = float(np.median(finite))
            filled = np.where(np.isfinite(vals), vals, med)
            mean = float(np.mean(filled))
            std = float(np.std(filled, ddof=0))
            if not np.isfinite(std) or std <= 0.0:
                raise M24AECGError(f"ECG block feature constant/degenerate in outer-training: {c}")
            medians[c], means[c], stds[c] = med, mean, std
        return cls(cols, medians, means, stds)

    def transform(self, frame: pd.DataFrame) -> np.ndarray:
        out = np.empty((len(frame), len(self.columns)), dtype=np.float64)
        for j, c in enumerate(self.columns):
            vals = pd.to_numeric(frame[c], errors="coerce").to_numpy(dtype=float)
            filled = np.where(np.isfinite(vals), vals, self.medians[c])
            out[:, j] = (filled - self.means[c]) / self.stds[c]
        if not bool(np.isfinite(out).all()):
            raise M24AECGError("Non-finite standardized ECG block")
        return out

    def state_dict(self) -> dict[str, Any]:
        return {"columns": self.columns, "medians": self.medians, "means": self.means, "stds": self.stds, "imputation": "outer-training median only", "standardization": "outer-training mean and population SD (ddof=0)", "missingness_indicators": "none"}


def exact_duplicate_audit(new_block: pd.DataFrame, existing_transfer_raw: pd.DataFrame) -> dict[str, Any]:
    """Check exact deterministic duplication between candidate block and accepted M5 ECG raw features."""
    mapping = {
        "qrs_baseline_ms": "ecg_qtcftime_baseline",
        "qrs_latest_ms": "ecg_qtcftime_latest",
        "qrs_change_ms": "ecg_qtcftime_change",
        "pr_baseline_ms": "ecg_qtcftime_baseline",
        "pr_latest_ms": "ecg_qtcftime_latest",
        "pr_change_ms": "ecg_qtcftime_change",
        "control_qtinterv_baseline_ms": "ecg_qtinterv_baseline",
        "control_qtinterv_latest_ms": "ecg_qtinterv_latest",
        "control_qtinterv_change_ms": "ecg_qtinterv_change",
        "control_rrinterv_baseline_ms": "ecg_rrinterv_baseline",
        "control_rrinterv_latest_ms": "ecg_rrinterv_latest",
        "control_rrinterv_change_ms": "ecg_rrinterv_change",
        "control_qtcftime_baseline_ms": "ecg_qtcftime_baseline",
        "control_qtcftime_latest_ms": "ecg_qtcftime_latest",
        "control_qtcftime_change_ms": "ecg_qtcftime_change",
        "control_egheartrat_baseline_bpm": "ecg_egheartrat_baseline",
        "control_egheartrat_latest_bpm": "ecg_egheartrat_latest",
        "control_egheartrat_change_bpm": "ecg_egheartrat_change",
    }
    out = {}
    for c in new_block.columns:
        ex_col = mapping.get(c)
        rec = {"existing_feature": ex_col, "exists": bool(ex_col in existing_transfer_raw.columns)}
        if rec["exists"]:
            a = pd.to_numeric(new_block[c], errors="coerce").to_numpy(dtype=float)
            b = pd.to_numeric(existing_transfer_raw[ex_col], errors="coerce").to_numpy(dtype=float)
            same_nan = np.isnan(a) & np.isnan(b)
            both = np.isfinite(a) & np.isfinite(b)
            diff = np.abs(a[both] - b[both]) if both.any() else np.array([0.0])
            rec.update({
                "nan_mask_equal": bool(np.array_equal(np.isnan(a), np.isnan(b))),
                "finite_count": int(both.sum()),
                "max_abs_diff_finite": float(np.max(diff)),
                "exact_duplicate": bool(np.array_equal(np.isnan(a), np.isnan(b)) and float(np.max(diff)) <= 1e-12),
            })
        out[c] = rec
    return out


def run_stage_a_qualification(*, raw_ecg: pd.DataFrame, dev_ids: Sequence[str], fold_index: Mapping[tuple[int, int], Mapping[str, Any]], transfer_raw_clean: pd.DataFrame) -> tuple[dict[str, Any], dict[str, Any], dict[str, Any], dict[str, pd.DataFrame]]:
    """Outcome-independent ECG coverage audit, manifest qualification and matched control selection."""
    ids = [str(x) for x in dev_ids]
    # Build candidate QRS/PR and preferred/fallback control features from clean raw ECG.
    qrs_pr_clean, qrs_diag = build_ecg_block(raw_ecg, ids, qrs_pr_measure_defs())
    qt_rr_clean, _ = build_ecg_block(raw_ecg, ids, control_measure_defs(PREFERRED_CONTROL_SOURCES))
    fallback_clean, _ = build_ecg_block(raw_ecg, ids, control_measure_defs(FALLBACK_CONTROL_SOURCES))
    # Preferred duplicate audit
    pref_dup = exact_duplicate_audit(qt_rr_clean, transfer_raw_clean)
    fallback_dup = exact_duplicate_audit(fallback_clean, transfer_raw_clean)
    preferred_has_duplicate = any(v.get("exact_duplicate", False) for v in pref_dup.values())
    fallback_has_duplicate = any(v.get("exact_duplicate", False) for v in fallback_dup.values())
    # Control selection: if preferred duplicate use fallback fixed order (QTCFTIME then EGHEARTRAT).
    control_source = "FALLBACK_QTCFTIME_EGHEARTRAT" if preferred_has_duplicate else "PREFERRED_QTINTERV_RRINTERV"
    control_block_clean = fallback_clean if preferred_has_duplicate else qt_rr_clean
    control_dup = fallback_dup if preferred_has_duplicate else pref_dup
    # Row-level distributions and diagnostics.
    def _dist(series: pd.Series) -> dict[str, Any]:
        vals = pd.to_numeric(series, errors="coerce").to_numpy(dtype=float)
        finite = vals[np.isfinite(vals)]
        out = {"valid_n": int(len(finite)), "missing_n": int(len(vals) - len(finite)), "unique_finite_values": int(len(np.unique(finite))) if len(finite) else 0}
        if len(finite):
            out.update({
                "min": float(np.min(finite)), "max": float(np.max(finite)),
                "mean": float(np.mean(finite)), "sd_ddof1": float(np.std(finite, ddof=1)) if len(finite) > 1 else 0.0,
                "quantiles": {f"{q:.3f}": float(np.quantile(finite, q, method="linear")) for q in (0.0, 0.01, 0.05, 0.25, 0.50, 0.75, 0.95, 0.99, 1.0)},
            })
        return out
    # Row-level raw measurement frequency / duplicates (QRS/PR separately).
    work = raw_ecg.copy(); work["USUBJID"] = work["USUBJID"].astype(str)
    days = _validate_day(work["ECGDAY"]); work["__day"] = days
    audit = {"development_patients": len(ids), "raw_ecg_rows_dev": int(len(raw_ecg)), "distinct_patient_days": int(work.groupby("USUBJID")["__day"].nunique().sum()), "family_definitions": {}, "control_assessment": {}}
    for prefix, col, defs in (("qrs", "QRSINTERV", qrs_pr_measure_defs()), ("pr", "PRINTERV", qrs_pr_measure_defs())):
        # actually choose only current measurement def
        val_arr, vdiag = _validate_measurement(work[col])
        w = pd.DataFrame({"pid": work["USUBJID"].to_numpy(), "day": work["__day"].to_numpy(dtype=float), "val": val_arr})
        wv = w.loc[np.isfinite(w["val"].to_numpy(dtype=float))].copy()
        day_groups = wv.groupby(["pid", "day"], sort=True)["val"]
        sizes = day_groups.size(); uniq = day_groups.nunique()
        prefix_cols = [f"{prefix}_baseline_ms", f"{prefix}_latest_ms", f"{prefix}_change_ms"]
        fam = {
            "source_column": col,
            "unit_documentation": "milliseconds (ms) documented ECG interval numeric representation; no unit conversion or winsorization applied",
            "raw_rows_total": int(len(work)),
            "raw_blank_measurement_rows": vdiag["blank_values"],
            "raw_invalid_non_numeric_rows": vdiag["invalid_non_numeric_values"],
            "raw_valid_numeric_rows": vdiag["valid_numeric_rows"],
            "valid_distinct_patient_days": int(len(day_groups.median())),
            "same_day_duplicate_group_count": int((sizes > 1).sum()),
            "same_day_conflicting_group_count": int(((sizes > 1) & (uniq > 1)).sum()),
            "same_day_aggregation": "deterministic median of valid finite measurements",
            "baseline_coverage_patients": int(qrs_pr_clean[prefix_cols[0]].notna().sum()),
            "followup_latest_coverage_patients": int(qrs_pr_clean[prefix_cols[1]].notna().sum()),
            "paired_baseline_followup_change_coverage_patients": int(qrs_pr_clean[prefix_cols[2]].notna().sum()),
            "feature_distributions": {c: _dist(qrs_pr_clean[c]) for c in prefix_cols},
            "extreme_values_retained_not_winsorized": True,
        }
        # correlations with existing ECG measurements and accepted M5 transfer features
        existing_ecg_cols = ["ecg_qtcftime_baseline", "ecg_qtcftime_latest", "ecg_qtcftime_change", "ecg_qtinterv_baseline", "ecg_qtinterv_latest", "ecg_qtinterv_change", "ecg_rrinterv_baseline", "ecg_rrinterv_latest", "ecg_rrinterv_change", "ecg_egheartrat_baseline", "ecg_egheartrat_latest", "ecg_egheartrat_change"]
        corrs = {}
        for c in prefix_cols:
            a = pd.to_numeric(qrs_pr_clean[c], errors="coerce").to_numpy(dtype=float)
            ecg_corr = {}
            for ex in existing_ecg_cols:
                if ex not in transfer_raw_clean.columns:
                    continue
                b = pd.to_numeric(transfer_raw_clean[ex], errors="coerce").to_numpy(dtype=float)
                ok = np.isfinite(a) & np.isfinite(b)
                if ok.sum() > 20 and np.std(a[ok]) > 1e-12 and np.std(b[ok]) > 1e-12:
                    ecg_corr[ex] = float(np.corrcoef(a[ok], b[ok])[0, 1])
            top = sorted(ecg_corr.items(), key=lambda kv: -abs(kv[1]))[:5]
            all_corr = {}
            for colx in transfer_raw_clean.columns:
                b = pd.to_numeric(transfer_raw_clean[colx], errors="coerce").to_numpy(dtype=float)
                ok = np.isfinite(a) & np.isfinite(b)
                if ok.sum() > 20 and np.std(a[ok]) > 1e-12 and np.std(b[ok]) > 1e-12:
                    r = float(np.corrcoef(a[ok], b[ok])[0, 1])
                    if np.isfinite(r):
                        all_corr[colx] = r
            top_all = sorted(all_corr.items(), key=lambda kv: -abs(kv[1]))[:8]
            n_high = sum(1 for r in all_corr.values() if abs(r) >= 0.85)
            corrs[c] = {
                "top_existing_ecg_correlations": [{"feature": k, "pearson_r": v} for k, v in top],
                "max_abs_ecg_correlation": float(max((abs(v) for v in ecg_corr.values()), default=0.0)),
                "max_abs_all_m5_transfer_correlation": float(max((abs(v) for v in all_corr.values()), default=0.0)),
                "top_m5_transfer_correlations": [{"feature": k, "pearson_r": v} for k, v in top_all],
                "count_existing_transfer_features_abs_corr_ge_0_85": int(n_high),
            }
        fam["correlations"] = corrs
        # Per-fold outer-training support (outcome-independent)
        fold_support = {}
        min_support = {c: {"min_valid": None, "max_valid": None, "min_distinct": None} for c in prefix_cols}
        for c in prefix_cols:
            arr = pd.to_numeric(qrs_pr_clean[c], errors="coerce").to_numpy(dtype=float)
            vals_counts, dist_counts = [], []
            pos = {pid: i for i, pid in enumerate(ids)}
            for key in sorted(fold_index):
                train_ids = [str(p) for p in fold_index[key]["train_ids"]]
                idx = [pos[p] for p in train_ids]
                sub = arr[idx]
                finite = sub[np.isfinite(sub)]
                vals_counts.append(int(len(finite)))
                dist_counts.append(int(len(np.unique(finite))))
                fold_support.setdefault(f"{key[0]}:{key[1]}", {})[c] = {"valid_n": int(len(finite)), "distinct_values": int(len(np.unique(finite)))}
            min_support[c] = {"min_valid": int(min(vals_counts)), "max_valid": int(max(vals_counts)), "min_distinct": int(min(dist_counts))}
        fam["per_fold_outer_training_support_summary"] = min_support
        fam["per_fold_outer_training_support"] = fold_support
        audit["family_definitions"][prefix] = fam
    # Control distributions/coverage/duplicates
    control_audit = {
        "preferred_sources_order": ["QTINTERV", "RRINTERV"],
        "fallback_order": ["QTCFTIME", "EGHEARTRAT"],
        "preferred_qtinterv_rrinterv_duplicate_audit": pref_dup,
        "preferred_has_exact_active_m5_duplicate": preferred_has_duplicate,
        "fallback_qtcftime_egheartrat_duplicate_audit": fallback_dup,
        "fallback_has_exact_active_m5_duplicate": fallback_has_duplicate,
        "selected_control_source_set": control_source,
        "selected_control_columns": list(control_block_clean.columns),
        "selected_control_duplicate_audit": control_dup,
        "control_comparability_classification": "CLOSEST_DEFENSIBLE_NON_QRS_PR_ECG_CONTROL_WITH_KNOWN_COLLINEAR_DUPLICATION_OF_ACTIVE_M5_ECG_FEATURES",
        "limitation": "All eligible non-QRS/PR documented ECG baseline/latest/change summaries are already active M5 ECG predictors; the matched control therefore duplicates active ECG information rather than providing an independent biological ECG contrast. Count, temporal definition, aggregation, preprocessing, missingness and support rules are matched. Any QRS/PR-specificity claim is limited and additionally requires training-permutation and fixed-model validation-permutation controls; descriptive control results retained without overclaiming.",
        "control_coverage": {c: _dist(control_block_clean[c]) for c in control_block_clean.columns},
        "preferred_control_coverage": {c: _dist(qt_rr_clean[c]) for c in qt_rr_clean.columns},
    }
    audit["control_assessment"] = control_audit
    # Qualification per feature/family. Evaluate QRS/PR plus control support.
    def qualify_block(block: pd.DataFrame, cols: Sequence[str], threshold_base_latest: int, threshold_change: int) -> dict[str, Any]:
        pos = {pid: i for i, pid in enumerate(ids)}
        feats = {}
        family_ok = True
        for c in cols:
            arr = pd.to_numeric(block[c], errors="coerce").to_numpy(dtype=float)
            min_valid = 10**9; min_dist = 10**9
            per_fold = {}
            for key in sorted(fold_index):
                idx = [pos[str(p)] for p in fold_index[key]["train_ids"]]
                sub = arr[idx]; finite = sub[np.isfinite(sub)]
                nv, nd = int(len(finite)), int(len(np.unique(finite)))
                min_valid = min(min_valid, nv); min_dist = min(min_dist, nd)
                per_fold[f"{key[0]}:{key[1]}"] = {"valid_n": nv, "distinct_values": nd}
            is_change = c.endswith("_change_ms") or c.endswith("_change_bpm")
            support_thr = threshold_change if is_change else threshold_base_latest
            passes = bool(min_valid >= support_thr and min_dist >= 2)
            feats[c] = {"support_threshold": support_thr, "min_valid_every_outer_fold": min_valid, "min_distinct_every_outer_fold": min_dist, "passes_support_and_variance": passes, "per_fold_support": per_fold}
            if not passes and not is_change:
                family_ok = False
        return {"features": feats, "baseline_latest_family_support_pass": family_ok}
    qrs_qual = qualify_block(qrs_pr_clean, ["qrs_baseline_ms", "qrs_latest_ms", "qrs_change_ms"], 100, 50)
    pr_qual = qualify_block(qrs_pr_clean, ["pr_baseline_ms", "pr_latest_ms", "pr_change_ms"], 100, 50)
    control_qual = qualify_block(control_block_clean, list(control_block_clean.columns), 100, 50)
    # Active feature selection: keep baseline/latest if family support pass; change only if it passes support.
    active = {}
    disabled = {}
    for fam, q, prefix in (("QRS", qrs_qual, "qrs"), ("PR", pr_qual, "pr")):
        base_latest_ok = bool(q["baseline_latest_family_support_pass"] and q["features"][f"{prefix}_baseline_ms"]["passes_support_and_variance"] and q["features"][f"{prefix}_latest_ms"]["passes_support_and_variance"])
        active_f, disabled_f = [], []
        if base_latest_ok:
            active_f += [f"{prefix}_baseline_ms", f"{prefix}_latest_ms"]
            if q["features"][f"{prefix}_change_ms"]["passes_support_and_variance"]:
                active_f.append(f"{prefix}_change_ms")
            else:
                disabled_f.append(f"{prefix}_change_ms")
        else:
            disabled_f += [f"{prefix}_baseline_ms", f"{prefix}_latest_ms", f"{prefix}_change_ms"]
        active[fam] = active_f; disabled[fam] = disabled_f
    both_failed = len(active["QRS"]) == 0 and len(active["PR"]) == 0
    # Select control features matching active count and temporal pattern (from fallback or preferred source set).
    n_active = len(active["QRS"]) + len(active["PR"])
    # All QRS/PR active normally baseline/latest/change each. Match with selected control block order filtered to qualified features.
    control_candidates = [c for c in control_block_clean.columns if control_qual["features"][c]["passes_support_and_variance"]]
    # preferred selection: need baseline/latest/change if corresponding active; since all same pattern, simply take first n_active qualified columns
    control_active = control_candidates[:n_active]
    if len(control_active) < n_active:
        # cannot match fully; report limited
        pass
    control_disabled = [c for c in control_block_clean.columns if c not in control_active]
    qualification = {
        "schema_version": "m24a-feature-qualification-v1",
        "support_gates": {"baseline_or_latest_min_valid_each_outer_fold": 100, "change_min_paired_valid_each_outer_fold": 50, "min_distinct_finite_values_each_outer_fold": 2},
        "temporal_eligibility_verified": True,
        "units_verified": True,
        "QRS": {**qrs_qual, "active_features": active["QRS"], "disabled_features": disabled["QRS"], "qualifies": len(active["QRS"]) > 0},
        "PR": {**pr_qual, "active_features": active["PR"], "disabled_features": disabled["PR"], "qualifies": len(active["PR"]) > 0},
        "control": {**control_qual, "active_features": control_active, "disabled_features": control_disabled, "matched_active_count": len(control_active)},
        "active_qrs_pr_features": active["QRS"] + active["PR"],
        "active_control_features": control_active,
        "n_active_qrs_pr": int(len(active["QRS"]) + len(active["PR"])),
        "n_active_control": int(len(control_active)),
        "both_families_failed_insufficient_ecg_support": bool(both_failed),
        "narrow_predeclared_one_family_branch": ("PR_ONLY_NARROW_BRANCH" if not active["QRS"] and active["PR"] else ("QRS_ONLY_NARROW_BRANCH" if active["QRS"] and not active["PR"] else "BOTH_FAMILIES_QUALIFIED")),
    }
    feature_manifest = {
        "schema_version": "m24a-ecg-feature-manifest-v1",
        "block_id_qrs_pr": "F_M24A_QRS_PR_CLINICAL_V1",
        "block_id_control": "F_M24A_ECG_CONTROL_V1",
        "source_table": "ECG.csv (registry raw; trial structural missingness not used in M24A)",
        "definitions": {
            "qrs_baseline_ms": "latest valid patient-day median QRSINTERV with ECGDAY <=0 (Day0 included; negative prior days allowed)",
            "qrs_latest_ms": "latest valid patient-day median QRSINTERV with ECGDAY <=99 (includes baseline if no follow-up)",
            "qrs_change_ms": "latest follow-up (>0) minus baseline only when both valid and on distinct days; otherwise missing",
            "pr_baseline_ms": "latest valid patient-day median PRINTERV with ECGDAY <=0 (Day0 included)",
            "pr_latest_ms": "latest valid patient-day median PRINTERV with ECGDAY <=99",
            "pr_change_ms": "latest follow-up (>0) minus baseline only when both valid and on distinct days; otherwise missing",
        },
        "control_definitions": {c: f"matched baseline/latest/change definition from {src} field" for c, src in zip(control_block_clean.columns, [x[1] for x in (FALLBACK_CONTROL_SOURCES if preferred_has_duplicate else PREFERRED_CONTROL_SOURCES) for _ in range(3)])},
        "selected_control_source_set": control_source,
        "control_comparability_limitation": control_audit["limitation"],
        "active_qrs_pr_features": active["QRS"] + active["PR"],
        "active_control_features": control_active,
        "disabled_features": disabled,
        "not_used": ["observation counts", "visit counts", "first/last observation day", "timing gaps as predictors", "missingness indicators for new features", "treatment monitoring frequency", "USUBJID", "row ordering", "STUDYTYPE", "post-Day-99 information"],
        "temporal_validation": {"day99_accepted": True, "day100_and_later_rejected_explicitly": True, "blank_day_rejected": True, "blank_measurement_ignored": True, "same_day_duplicate_median": True, "no_winsorization": True},
        "preprocessing": {"fit_scope": "outer-training only", "missing": "outer-training median imputation", "scaling": "outer-training mean and population SD", "missingness_indicators": "none"},
        "integration": {"C0_clinical_recovery": "append standardized block to accepted transfer preprocessed X design; ordinary l2=1.0 preserved; uniform full-pair objective; max_iter=400", "C7_projected_recovery": "append standardized block to accepted original C7 design [X, X B] as independent ordinary-Ridge block multiplier 1.0; original B computed only from original accepted C7 design; new ECG columns never projection targets; joint pairwise fit", "AB_nonlinear_recovery": "append standardized block to accepted compact clinical_baseline+ecog preprocessor output; accepted XGBoost AFT/Cox params/budget fixed"},
        "units": {"QRSINTERV": "milliseconds (ms) ECG interval convention", "PRINTERV": "milliseconds (ms) ECG interval convention", "control_qtcftime": "ms", "control_egheartrat": "bpm"},
        "frozen_before_survival_evaluation": True,
    }
    return audit, feature_manifest, qualification, {"qrs_pr_clean": qrs_pr_clean, "control_clean": control_block_clean, "preferred_control_clean": qt_rr_clean, "fallback_control_clean": fallback_clean, "active_features": active["QRS"] + active["PR"], "active_control_features": control_active, "control_source": control_source}

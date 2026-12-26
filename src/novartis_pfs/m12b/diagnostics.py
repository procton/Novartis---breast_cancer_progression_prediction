"""Aggregate-only synthetic-data quality diagnostics for M12B."""

from __future__ import annotations

import hashlib
import math
from typing import Any, Mapping, Sequence

import numpy as np
import pandas as pd

from novartis_pfs.m12b.generators import (
    FeatureSemantics,
    evaluate_constraints,
    missingness_diagnostics,
)


class M12BDiagnosticsError(RuntimeError):
    """Quality diagnostic failure (e.g., non-finite or invalid inputs)."""


def summarize_event_time(event: Sequence[int] | np.ndarray, time: Sequence[float] | np.ndarray) -> dict[str, Any]:
    ev = np.asarray(event, dtype=int).reshape(-1)
    tm = np.asarray(time, dtype=float).reshape(-1)
    if len(ev) != len(tm) or len(ev) == 0 or not bool(np.isfinite(tm).all()):
        raise M12BDiagnosticsError("Invalid event/time arrays")
    return {
        "count": int(len(ev)),
        "events": int(np.sum(ev == 1)),
        "censored": int(np.sum(ev == 0)),
        "event_fraction": float(np.mean(ev == 1)),
        "time_min": float(np.min(tm)),
        "time_p05": float(np.quantile(tm, 0.05)),
        "time_median": float(np.median(tm)),
        "time_mean": float(np.mean(tm)),
        "time_sd_ddof1": float(np.std(tm, ddof=1)) if len(tm) > 1 else 0.0,
        "time_p95": float(np.quantile(tm, 0.95)),
        "time_max": float(np.max(tm)),
        "all_times_gt_day99": bool(np.all(tm > 99.0)),
    }


def kaplan_meier_at_horizons(
    event: Sequence[int] | np.ndarray,
    time: Sequence[float] | np.ndarray,
    horizons: Sequence[float] = (365.0, 730.0, 1095.0),
) -> dict[str, float]:
    ev = np.asarray(event, dtype=int).reshape(-1)
    tm = np.asarray(time, dtype=float).reshape(-1)
    out: dict[str, float] = {}
    unique_times = np.unique(tm[ev == 1])
    survival = 1.0
    prev = 0.0
    for h in horizons:
        # Recompute step safely for each horizon.
        s = 1.0
        for t in unique_times:
            if t > float(h):
                break
            n_at_risk = int(np.sum(tm >= t))
            d = int(np.sum((tm == t) & (ev == 1)))
            if n_at_risk > 0 and d > 0:
                s *= (1.0 - d / n_at_risk)
        out[f"km_survival_day{int(round(float(h)))}"] = float(s)
    return out


def numeric_matrix_for_distance(
    frame: pd.DataFrame, sem: FeatureSemantics
) -> np.ndarray:
    cols = [c for c in sem.names if sem.kinds[c] != "categorical"]
    mat = frame.loc[:, cols].apply(pd.to_numeric, errors="coerce").to_numpy(dtype=float)
    return mat


def marginal_and_correlation_diagnostics(
    syn: pd.DataFrame, real: pd.DataFrame, sem: FeatureSemantics
) -> dict[str, Any]:
    # Standardization from real training only.
    std_diffs: list[float] = []
    cat_tv: list[float] = []
    q_abs_diffs: list[float] = []
    continuous_cols: list[str] = []
    for name in sem.names:
        if sem.kinds[name] == "categorical":
            real_vals = real[name].dropna().astype(str)
            syn_vals = syn[name].dropna().astype(str)
            all_cats = sorted(set(real_vals.unique()) | set(syn_vals.unique()))
            pr = np.array([np.mean(real_vals == c) if len(real_vals) else 0.0 for c in all_cats])
            ps = np.array([np.mean(syn_vals == c) if len(syn_vals) else 0.0 for c in all_cats])
            tv = 0.5 * float(np.sum(np.abs(pr - ps))) if len(all_cats) else 0.0
            cat_tv.append(tv)
            continue
        rv = pd.to_numeric(real[name], errors="coerce").dropna().to_numpy(dtype=float)
        sv = pd.to_numeric(syn[name], errors="coerce").dropna().to_numpy(dtype=float)
        if len(rv) == 0 or len(sv) == 0:
            continue
        rstd = float(np.std(rv))
        if rstd <= 1e-12:
            rstd = 1.0
        std_diffs.append(abs(float(np.mean(sv) - np.mean(rv))) / rstd)
        for q in (0.05, 0.25, 0.5, 0.75, 0.95):
            q_abs_diffs.append(abs(float(np.quantile(sv, q) - np.quantile(rv, q))))
        if sem.kinds[name] == "continuous":
            continuous_cols.append(name)
    # Correlation preservation on continuous standardize numeric matrix (real median/std).
    corr_diag: dict[str, Any] = {}
    if len(continuous_cols) >= 2:
        rnum = real[continuous_cols].apply(pd.to_numeric, errors="coerce")
        snum = syn[continuous_cols].apply(pd.to_numeric, errors="coerce")
        med = rnum.median(axis=0, skipna=True).fillna(0.0)
        std = rnum.std(axis=0, ddof=0, skipna=True).replace(0.0, 1.0).fillna(1.0)
        rmat = ((rnum.fillna(med) - med) / std).to_numpy(dtype=float)
        smat = ((snum.fillna(med) - med) / std).to_numpy(dtype=float)
        if np.std(rmat) > 0 and np.std(smat) > 0:
            rc = np.corrcoef(rmat, rowvar=False)
            sc = np.corrcoef(smat, rowvar=False)
            rc = np.nan_to_num(rc)
            sc = np.nan_to_num(sc)
            diff = np.abs(rc - sc)
            corr_diag = {
                "continuous_column_count": len(continuous_cols),
                "median_abs_correlation_difference": float(np.median(diff)),
                "mean_abs_correlation_difference": float(np.mean(diff)),
                "max_abs_correlation_difference": float(np.max(diff)),
            }
        else:
            corr_diag = {"continuous_column_count": len(continuous_cols), "correlation_unavailable_constant_matrix": True}
    return {
        "numeric_standardized_mean_difference_median": float(np.median(std_diffs)) if std_diffs else None,
        "numeric_standardized_mean_difference_max": float(np.max(std_diffs)) if std_diffs else None,
        "numeric_quantile_absolute_difference_median": float(np.median(q_abs_diffs)) if q_abs_diffs else None,
        "numeric_quantile_absolute_difference_max": float(np.max(q_abs_diffs)) if q_abs_diffs else None,
        "categorical_total_variation_mean": float(np.mean(cat_tv)) if cat_tv else None,
        "categorical_total_variation_max": float(np.max(cat_tv)) if cat_tv else None,
        "correlation_diagnostics": corr_diag,
    }


def nearest_neighbor_and_duplicate_diagnostics(
    syn: pd.DataFrame,
    real: pd.DataFrame,
    sem: FeatureSemantics,
    *,
    near_duplicate_threshold: float = 1e-3,
) -> dict[str, Any]:
    rmat = numeric_matrix_for_distance(real, sem)
    smat = numeric_matrix_for_distance(syn, sem)
    med = np.nanmedian(rmat, axis=0)
    med = np.where(np.isfinite(med), med, 0.0)
    std = np.nanstd(rmat, axis=0)
    std = np.where(np.isfinite(std) & (std > 1e-12), std, 1.0)
    rz = (np.where(np.isfinite(rmat), rmat, med) - med) / std
    sz = (np.where(np.isfinite(smat), smat, med) - med) / std
    # Nearest real distance per synthetic row in chunks.
    nn = np.empty(len(sz), dtype=float)
    for start in range(0, len(sz), 128):
        block = sz[start : start + 128]
        d2 = np.sum((block[:, None, :] - rz[None, :, :]) ** 2, axis=2)
        nn[start : start + len(block)] = np.sqrt(np.min(d2, axis=1))
    exact_dup = int(np.sum(nn <= 1e-12))
    near_dup = int(np.sum(nn <= float(near_duplicate_threshold)))
    # exact equality with any real row using all columns
    real_tuples = {tuple(str(x) for x in row) for row in real.astype(object).itertuples(index=False, name=None)}
    enc_dup = 0
    for row in syn.astype(object).itertuples(index=False, name=None):
        if tuple(str(x) for x in row) in real_tuples:
            enc_dup += 1
    return {
        "synthetic_count": int(len(sz)),
        "real_count": int(len(rz)),
        "nearest_real_standardized_euclidean_min": float(np.min(nn)) if len(nn) else None,
        "nearest_real_standardized_euclidean_median": float(np.median(nn)) if len(nn) else None,
        "nearest_real_standardized_euclidean_mean": float(np.mean(nn)) if len(nn) else None,
        "nearest_real_standardized_euclidean_max": float(np.max(nn)) if len(nn) else None,
        "exact_duplicate_count_by_distance": exact_dup,
        "exact_duplicate_count_by_encoded_row": enc_dup,
        "exact_duplicate_rate": float(enc_dup / len(syn)) if len(syn) else 0.0,
        "near_duplicate_count": near_dup,
        "near_duplicate_rate": float(near_dup / len(syn)) if len(syn) else 0.0,
        "near_duplicate_threshold_standardized_euclidean": float(near_duplicate_threshold),
        "privacy_note": "Near-duplicate diagnostics are heuristic sanity checks, not formal differential-privacy or anonymization guarantees.",
    }


def _auc_score(labels: np.ndarray, scores: np.ndarray) -> float:
    y = np.asarray(labels, dtype=int)
    s = np.asarray(scores, dtype=float)
    n_pos = int(np.sum(y == 1))
    n_neg = int(np.sum(y == 0))
    if n_pos == 0 or n_neg == 0:
        return float("nan")
    order = np.argsort(s, kind="mergesort")
    sorted_s = s[order]
    ranks = np.empty(len(s), dtype=float)
    i = 0
    while i < len(s):
        j = i + 1
        while j < len(s) and sorted_s[j] == sorted_s[i]:
            j += 1
        mid = 0.5 * (i + j - 1) + 1.0
        ranks[order[i:j]] = mid
        i = j
    rank_sum_pos = float(np.sum(ranks[y == 1]))
    return float((rank_sum_pos - n_pos * (n_pos + 1) / 2.0) / (n_pos * n_neg))


def real_vs_synthetic_discriminator_diagnostics(
    syn: pd.DataFrame,
    real: pd.DataFrame,
    syn_provenance: Sequence[int] | np.ndarray,
    real_provenance: Sequence[int] | np.ndarray,
    sem: FeatureSemantics,
    *,
    seed: int,
    n_folds: int = 3,
) -> dict[str, Any]:
    """Grouped-CV XGBoost discriminator using fold-local real+synthetic training rows."""

    import xgboost as xgb

    # Encode categoricals deterministically using combined observed categories; numeric as-is.
    frames = []
    for is_syn, frame in ((1, syn), (0, real)):
        cols_data: dict[str, Any] = {}
        for name in sem.names:
            if sem.kinds[name] == "categorical":
                cats = sorted(set(real[name].dropna().astype(str).unique()) | set(syn[name].dropna().astype(str).unique()))
                map_ = {c: i for i, c in enumerate(cats)}
                vals = frame[name].astype(object)
                cols_data[name] = np.asarray([float(map_[str(v)]) if pd.notna(v) else np.nan for v in vals], dtype=float)
            else:
                cols_data[name] = pd.to_numeric(frame[name], errors="coerce").to_numpy(dtype=float)
        cols_data["__label__"] = np.full(len(frame), int(is_syn), dtype=int)
        frames.append(pd.DataFrame(cols_data))
    data = pd.concat(frames, axis=0, ignore_index=True)
    provenance = np.concatenate([
        np.asarray(syn_provenance, dtype=np.int64),
        np.asarray(real_provenance, dtype=np.int64),
    ])
    groups = np.array([
        int(hashlib.sha256(f"{int(seed)}:{int(g)}".encode()).hexdigest()[:8], 16) % int(n_folds)
        for g in provenance
    ])
    y = data["__label__"].to_numpy(dtype=int)
    X = data.drop(columns=["__label__"])
    fold_aucs = []
    oof = np.full(len(data), np.nan, dtype=float)
    for fold in range(int(n_folds)):
        test = groups == fold
        train = ~test
        if not np.any(test) or not np.any(train):
            continue
        if len(np.unique(y[train])) < 2 or len(np.unique(y[test])) < 2:
            continue
        dtr = xgb.DMatrix(X.iloc[train], label=y[train])
        dte = xgb.DMatrix(X.iloc[test])
        params = {
            "objective": "binary:logistic",
            "eval_metric": "logloss",
            "max_depth": 2,
            "eta": 0.1,
            "subsample": 0.8,
            "colsample_bytree": 0.8,
            "tree_method": "hist",
            "device": "cpu",
            "seed": int(seed) + fold,
            "nthread": 1,
            "verbosity": 0,
        }
        booster = xgb.train(params, dtr, num_boost_round=40, verbose_eval=False)
        pred = np.asarray(booster.predict(dte), dtype=float)
        oof[test] = pred
        auc = _auc_score(y[test], pred)
        if math.isfinite(auc):
            fold_aucs.append(float(auc))
    valid = np.isfinite(oof)
    oof_auc = _auc_score(y[valid], oof[valid]) if valid.any() else float("nan")
    return {
        "method": "grouped_provenance_3fold_xgboost_binary_discriminator",
        "fold_count_evaluated": len(fold_aucs),
        "mean_fold_auc": float(np.mean(fold_aucs)) if fold_aucs else None,
        "min_fold_auc": float(np.min(fold_aucs)) if fold_aucs else None,
        "max_fold_auc": float(np.max(fold_aucs)) if fold_aucs else None,
        "pooled_oof_auc": float(oof_auc) if math.isfinite(oof_auc) else None,
        "warning_threshold_auc": 0.80,
        "review_threshold_auc": 0.90,
        "warning": bool(oof_auc >= 0.80) if math.isfinite(oof_auc) else False,
        "interpretation": "AUC near 0.5 indicates indistinguishability; high AUC flags distribution/duplication artifacts; not a formal privacy guarantee.",
    }


def full_synthetic_quality_diagnostics(
    syn_X: pd.DataFrame,
    syn_event: np.ndarray,
    syn_time: np.ndarray,
    real_X: pd.DataFrame,
    real_event: np.ndarray,
    real_time: np.ndarray,
    sem: FeatureSemantics,
    *,
    syn_provenance_primary: np.ndarray,
    real_provenance: np.ndarray,
    seed: int,
    is_duplication_control: bool = False,
) -> dict[str, Any]:
    constraints = evaluate_constraints(syn_X, sem, event=syn_event, time=syn_time)
    real_constraints = evaluate_constraints(real_X, sem, event=real_event, time=real_time)
    miss = missingness_diagnostics(syn_X, real_X)
    marg = marginal_and_correlation_diagnostics(syn_X, real_X, sem)
    nn = nearest_neighbor_and_duplicate_diagnostics(syn_X, real_X, sem)
    evt_syn = summarize_event_time(syn_event, syn_time)
    evt_real = summarize_event_time(real_event, real_time)
    km_syn = kaplan_meier_at_horizons(syn_event, syn_time)
    km_real = kaplan_meier_at_horizons(real_event, real_time)
    disc = real_vs_synthetic_discriminator_diagnostics(
        syn_X, real_X, syn_provenance_primary, real_provenance, sem, seed=seed
    )
    # Donor concentration and weight diagnostics
    prov = np.asarray(syn_provenance_primary, dtype=np.int64)
    unique_donors, counts = np.unique(prov, return_counts=True)
    donor_conc = {
        "n_synthetic": int(len(prov)),
        "unique_provenance_count": int(len(unique_donors)),
        "max_records_per_provenance": int(counts.max()) if len(counts) else 0,
        "mean_records_per_provenance": float(counts.mean()) if len(counts) else 0.0,
        "effective_provenance_count": float((counts.sum() ** 2) / np.sum(counts ** 2)) if len(counts) and np.sum(counts ** 2) > 0 else 0.0,
        "effective_provenance_fraction_of_real": float(((counts.sum() ** 2) / np.sum(counts ** 2)) / len(real_X)) if len(counts) and np.sum(counts ** 2) > 0 else 0.0,
    }
    return {
        "constraints": constraints,
        "real_reference_constraints": real_constraints,
        "missingness": miss,
        "marginals_and_dependence": marg,
        "nearest_neighbor_and_duplicates": nn,
        "event_time_synthetic": evt_syn,
        "event_time_real": evt_real,
        "kaplan_meier": {
            "synthetic": km_syn,
            "real": km_real,
            "abs_difference_by_horizon": {
                k: abs(km_syn[k] - km_real[k]) for k in km_syn
            },
        },
        "donor_concentration": donor_conc,
        "discriminator": disc,
        "is_duplication_control": bool(is_duplication_control),
    }

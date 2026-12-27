"""Aggregate diagnostics for M22 feature blocks (no patient-level values)."""

from __future__ import annotations

from typing import Any, Mapping

import numpy as np
import pandas as pd

from .config import VIEW_NAMES


def _summary_matrix(df: pd.DataFrame) -> dict[str, Any]:
    arr = df.to_numpy(dtype=float)
    finite = np.isfinite(arr)
    vals = arr[finite]
    per_col_finite = finite.mean(axis=0) if arr.shape[1] else np.zeros(0)
    return {
        "n_columns": int(arr.shape[1]),
        "n_rows": int(arr.shape[0]),
        "finite_fraction_mean": float(finite.mean()) if arr.size else 0.0,
        "finite_fraction_min_col": float(per_col_finite.min()) if len(per_col_finite) else 0.0,
        "finite_fraction_max_col": float(per_col_finite.max()) if len(per_col_finite) else 0.0,
        "all_missing_columns": int(sum(1 for c in df.columns if not np.isfinite(arr[:, list(df.columns).index(c)]).any())),
        "zero_value_fraction_finite": float(np.mean(vals == 0.0)) if len(vals) else 0.0,
        "value_summary": (
            {
                "n": int(len(vals)),
                "mean": float(vals.mean()),
                "std_ddof0": float(vals.std(ddof=0)),
                "min": float(vals.min()),
                "max": float(vals.max()),
                "quantiles_05_25_50_75_95": [float(v) for v in np.quantile(vals, [0.05, 0.25, 0.5, 0.75, 0.95])],
            }
            if len(vals)
            else {"n": 0, "mean": None, "std_ddof0": None, "min": None, "max": None, "quantiles_05_25_50_75_95": None}
        ),
    }


def summarize_feature_blocks(
    blocks_train: Mapping[str, pd.DataFrame],
    blocks_val_clean: Mapping[str, pd.DataFrame],
) -> dict[str, Any]:
    out: dict[str, Any] = {}
    for name in ("burden", "breadth", "pooling", "composition", "tf", "tfidf", "shrunk", "svd2", "doc"):
        if name in blocks_train and name in blocks_val_clean:
            out[name] = {
                "training": _summary_matrix(blocks_train[name]),
                "clean_validation": _summary_matrix(blocks_val_clean[name]),
            }
    # Per-view pooling summaries on clean validation.
    pool = blocks_val_clean["pooling"]
    out["pooling_by_view"] = {}
    for g in VIEW_NAMES:
        gl = g.lower()
        cols = [c for c in pool.columns if c.startswith(f"m22_tox_{gl}_")]
        sub: dict[str, Any] = {}
        for c in cols:
            arr = pool[c].to_numpy(dtype=float)
            fin = arr[np.isfinite(arr)]
            if c.endswith("_rare_mass_log1p") or c.endswith("_rare_breadth"):
                sub[c] = {
                    "finite_fraction": float(np.isfinite(arr).mean()),
                    "mean": float(fin.mean()) if len(fin) else None,
                    "max": float(fin.max()) if len(fin) else None,
                    "zero_fraction_among_finite": float(np.mean(fin == 0.0)) if len(fin) else None,
                }
        out["pooling_by_view"][g] = sub
    # TF / TF-IDF per-view row norms.
    for name, prefix in (("tf", "tf"), ("tfidf", "tfidf")):
        df = blocks_val_clean[name]
        norms = {}
        for g in VIEW_NAMES:
            gl = g.lower()
            cols = [c for c in df.columns if c.startswith(f"m22_tox_{gl}_{prefix}_")]
            arr = df[cols].to_numpy(dtype=float)
            ss = np.nansum(arr * arr, axis=1)
            has = np.isfinite(arr).any(axis=1)
            pos = has & (ss > 1e-18)
            finite_rows = np.isfinite(arr).all(axis=1) | has
            norms[g] = {
                "rows_observed": int(has.sum()),
                "rows_unobserved_all_nan": int((~has).sum()),
                "rows_positive_norm": int(pos.sum()),
                "rows_zero_norm_observed": int((has & ~pos).sum()),
                "fraction_unit_norm_among_positive": float(np.mean(np.abs(ss[pos] - 1.0) <= 1e-9)) if pos.any() else None,
                "norm_squared_mean_positive": float(ss[pos].mean()) if pos.any() else None,
                "norm_squared_min_positive": float(ss[pos].min()) if pos.any() else None,
                "norm_squared_max_positive": float(ss[pos].max()) if pos.any() else None,
            }
        out[f"{name}_view_norm_diagnostics"] = norms
    # Empirical vs shrunken share distance on observed positive-mass validation rows.
    comp = blocks_val_clean["composition"]
    shr = blocks_val_clean["shrunk"]
    bucket: dict[str, Any] = {}
    for g in VIEW_NAMES:
        gl = g.lower()
        ccols = [c for c in comp.columns if c.startswith(f"m22_tox_{gl}_share_")]
        scols = [c for c in shr.columns if c.startswith(f"m22_tox_{gl}_shrunk_share_")]
        # map by trailing coordinate token
        cmap = {c.split("_share_")[-1]: c for c in ccols}
        smap = {c.split("_shrunk_share_")[-1]: c for c in scols}
        keys = sorted(set(cmap) & set(smap))
        if not keys:
            bucket[g] = {"rows_comparable": 0}
            continue
        ca = comp[[cmap[k] for k in keys]].to_numpy(dtype=float)
        sa = shr[[smap[k] for k in keys]].to_numpy(dtype=float)
        finite = np.isfinite(ca).all(axis=1) & np.isfinite(sa).all(axis=1)
        # also require at least one finite empirical share
        l1 = np.abs(ca[finite] - sa[finite]).sum(axis=1) if finite.any() else np.array([])
        emp_sums = ca.sum(axis=1)
        shr_sums = sa.sum(axis=1)
        eligible_emp = np.isfinite(emp_sums) & (emp_sums > 0.0)
        eligible_shr = np.isfinite(shr_sums) & (emp_sums > 0.0) & np.isfinite(emp_sums)
        bucket[g] = {
            "rows_comparable": int(finite.sum()),
            "mean_l1_absolute_share_shift": float(l1.mean()) if len(l1) else None,
            "max_l1_absolute_share_shift": float(l1.max()) if len(l1) else None,
            "negative_shrunk_share_rows": int(np.sum(np.any(sa[finite] < 0.0, axis=1))) if finite.any() else 0,
            "empirical_share_sum_max_abs_deviation_from_one": float(np.max(np.abs(emp_sums[eligible_emp] - 1.0))) if eligible_emp.any() else None,
            "shrunk_share_sum_max_abs_deviation_from_one": float(np.max(np.abs(shr_sums[eligible_shr] - 1.0))) if eligible_shr.any() else None,
            "rows_empirical_share_sum_nonunit": int(np.sum(np.abs(emp_sums[eligible_emp] - 1.0) > 1e-10)) if eligible_emp.any() else 0,
            "rows_shrunk_share_sum_nonunit": int(np.sum(np.abs(shr_sums[eligible_shr] - 1.0) > 1e-10)) if eligible_shr.any() else 0,
        }
    out["empirical_vs_shrunk_share_diagnostics"] = bucket
    # Burden summaries clean validation by family.
    burden = blocks_val_clean["burden"]
    out["burden_clean_validation"] = {}
    for fam in ("ctc", "sae"):
        cols = [c for c in burden.columns if c.startswith(f"m22_tox_{fam}_")]
        out["burden_clean_validation"][fam] = {
            c: {
                "finite_fraction": float(np.isfinite(burden[c].to_numpy(dtype=float)).mean()),
                "mean": float(np.nanmean(burden[c].to_numpy(dtype=float))) if np.isfinite(burden[c].to_numpy(dtype=float)).any() else None,
                "max": float(np.nanmax(burden[c].to_numpy(dtype=float))) if np.isfinite(burden[c].to_numpy(dtype=float)).any() else None,
            }
            for c in cols
        }
    return out

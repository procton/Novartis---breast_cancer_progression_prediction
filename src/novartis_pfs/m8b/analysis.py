"""Aggregate-only analysis helpers for M8B research results and Phase 4 prep."""

from __future__ import annotations

from typing import Any, Mapping, Sequence

import numpy as np

from novartis_pfs.validation.metric import fold_registry_concordance


class M8BAnalysisError(RuntimeError):
    """Invalid M8B aggregate analysis input."""


def rankdata(values: Sequence[float] | np.ndarray) -> np.ndarray:
    arr = np.asarray(values, dtype=float).reshape(-1)
    if len(arr) == 0 or not bool(np.isfinite(arr).all()):
        raise M8BAnalysisError("rankdata requires non-empty finite values")
    order = np.argsort(arr, kind="mergesort")
    ranks = np.empty(len(arr), dtype=float)
    sorted_vals = arr[order]
    i = 0
    while i < len(arr):
        j = i + 1
        while j < len(arr) and sorted_vals[j] == sorted_vals[i]:
            j += 1
        ranks[order[i:j]] = 0.5 * ((i + 1) + j)
        i = j
    return ranks


def spearman_correlation(a: Sequence[float] | np.ndarray, b: Sequence[float] | np.ndarray) -> float:
    x = np.asarray(a, dtype=float).reshape(-1)
    y = np.asarray(b, dtype=float).reshape(-1)
    if len(x) != len(y) or len(x) < 2:
        raise M8BAnalysisError("Spearman correlation requires aligned vectors length >= 2")
    if not bool(np.isfinite(x).all() and np.isfinite(y).all()):
        raise M8BAnalysisError("Spearman inputs must be finite")
    rx = rankdata(x)
    ry = rankdata(y)
    rx = rx - rx.mean()
    ry = ry - ry.mean()
    denom = float(np.sqrt(np.sum(rx * rx) * np.sum(ry * ry)))
    if denom <= 0.0:
        return 0.0
    return float(np.sum(rx * ry) / denom)


def fold_spearman_complementarity(
    candidate_predictions_by_fold: Mapping[tuple[int, int], Sequence[float] | np.ndarray],
    reference_predictions_by_fold: Mapping[tuple[int, int], Sequence[float] | np.ndarray],
) -> dict[str, Any]:
    """Within-fold Spearman rank complementarity; never pools raw OOF scores."""

    if set(candidate_predictions_by_fold) != set(reference_predictions_by_fold):
        raise M8BAnalysisError("Candidate and reference fold sets differ")
    rows = []
    for key in sorted(candidate_predictions_by_fold):
        a = np.asarray(candidate_predictions_by_fold[key], dtype=float).reshape(-1)
        b = np.asarray(reference_predictions_by_fold[key], dtype=float).reshape(-1)
        if len(a) != len(b) or len(a) < 2:
            raise M8BAnalysisError(f"Fold {key}: prediction length mismatch")
        rho = spearman_correlation(a, b)
        rows.append(
            {
                "repeat_seed": int(key[0]),
                "outer_fold": int(key[1]),
                "validation_patient_count": int(len(a)),
                "spearman_rho": float(rho),
                "rank_disagreement": float(1.0 - rho),
            }
        )
    if not rows:
        raise M8BAnalysisError("No comparable folds supplied")
    rhos = [row["spearman_rho"] for row in rows]
    return {
        "fold_count": len(rows),
        "mean_spearman_rho": float(np.mean(rhos)),
        "sd_spearman_rho_ddof1": float(np.std(rhos, ddof=1)) if len(rhos) > 1 else 0.0,
        "mean_rank_disagreement": float(1.0 - np.mean(rhos)),
        "per_fold": rows,
        "note": "Within-fold Spearman only; no pooled raw OOF C-index; complementarity probe not promotion evidence.",
    }


def aggregate_repeat_means(
    fold_scores: Mapping[tuple[int, int], float],
    folds: Sequence[tuple[int, int]],
) -> dict[str, Any]:
    """Frozen M3 primary summary: mean over repeats of per-repeat fold means."""

    fold_list = [(int(seed), int(fold)) for seed, fold in folds]
    if not fold_list:
        raise M8BAnalysisError("No folds supplied for aggregate summary")
    if set(fold_list) != set(fold_scores):
        raise M8BAnalysisError("Fold score keys differ from requested folds")
    repeat_rows = []
    for seed in sorted({k[0] for k in fold_list}):
        vals = [float(fold_scores[k]) for k in fold_list if k[0] == seed]
        if any(not np.isfinite(v) or v < 0.0 or v > 1.0 for v in vals):
            raise M8BAnalysisError("Fold C-index must be finite in [0,1]")
        repeat_rows.append(
            {
                "repeat_seed": int(seed),
                "fold_count": len(vals),
                "mean_outer_fold_c_index": float(np.mean(vals)),
                "sd_ddof1": float(np.std(vals, ddof=1)) if len(vals) > 1 else 0.0,
            }
        )
    all_vals = np.asarray([float(fold_scores[k]) for k in fold_list], dtype=float)
    primary = float(np.mean([row["mean_outer_fold_c_index"] for row in repeat_rows]))
    return {
        "fold_count": len(fold_list),
        "repeat_count": len(repeat_rows),
        "primary_mean_outer_fold_c_index": primary,
        "fold_mean": float(np.mean(all_vals)),
        "fold_sd_ddof1": float(np.std(all_vals, ddof=1)) if len(all_vals) > 1 else 0.0,
        "fold_min": float(np.min(all_vals)),
        "fold_max": float(np.max(all_vals)),
        "repeat_means": repeat_rows,
    }


def subgroup_fold_c_index(
    predictions: Sequence[float] | np.ndarray,
    times: Sequence[float] | np.ndarray,
    events: Sequence[int] | np.ndarray,
    mask: Sequence[bool] | np.ndarray,
) -> dict[str, Any]:
    """Within-fold registry C-index restricted to a subgroup mask; no pooled OOF."""

    pred = np.asarray(predictions, dtype=float).reshape(-1)
    t = np.asarray(times, dtype=float).reshape(-1)
    e = np.asarray(events, dtype=int).reshape(-1)
    m = np.asarray(mask, dtype=bool).reshape(-1)
    if len(pred) != len(t) or len(t) != len(e) or len(e) != len(m):
        raise M8BAnalysisError("Subgroup diagnostic input length mismatch")
    n = int(m.sum())
    if n == 0:
        return {"n_patients": 0, "events": 0, "censored": 0, "comparable_pairs": 0, "c_index": None, "status": "no_subgroup_patients_in_fold"}
    try:
        score = fold_registry_concordance(t[m], pred[m], e[m])
    except Exception as exc:
        return {
            "n_patients": n,
            "events": int(np.sum(e[m] == 1)),
            "censored": int(np.sum(e[m] == 0)),
            "comparable_pairs": 0,
            "c_index": None,
            "status": f"unavailable:{type(exc).__name__}",
        }
    return {
        "n_patients": n,
        "events": int(score.events),
        "censored": int(score.censored),
        "comparable_pairs": int(score.comparable_pairs),
        "c_index": float(score.c_index),
        "status": "computed",
    }

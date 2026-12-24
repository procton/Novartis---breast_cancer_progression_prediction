"""Pure support functions for M9.2 variance-reduced ensemble research."""

from __future__ import annotations

import math
from typing import Any, Mapping, Sequence

import numpy as np
from scipy.stats import rankdata

from novartis_pfs.m9.support import (
    M9SupportError,
    assess_candidate_routes,
    fit_and_apply_ecdf,
    pair_complementarity_metrics,
    paired_fold_delta_summary,
    within_fold_spearman,
)
from novartis_pfs.validation.metric import fold_registry_concordance


class M92SupportError(ValueError):
    """Invalid M9.2 calculation or contract."""


def generate_stratified_subsample(
    training_ids: Sequence[str],
    strata_by_id: Mapping[str, str],
    *,
    seed: int,
    fraction: float = 0.8,
) -> dict[str, Any]:
    """Deterministic row-order-invariant patient subsample stratified by M3 strata.

    Patient IDs within each stratum are sorted before deterministic sampling without
    replacement; no row is duplicated and no outcome is modified. Sampling uses seed
    directly for that member and depends only on sorted IDs / sorted stratum labels.
    """

    ids = [str(pid) for pid in training_ids]
    if len(ids) == 0 or len(set(ids)) != len(ids):
        raise M92SupportError("Subsampling requires non-empty unique training IDs")
    if not (0.0 < float(fraction) <= 1.0):
        raise M92SupportError("Subsampling fraction must be in (0, 1]")
    missing = [pid for pid in ids if pid not in strata_by_id]
    if missing:
        raise M92SupportError("Subsampling strata missing for some training patient(s)")
    strata_values = [str(strata_by_id[pid]) for pid in ids]
    if any(s.strip() == "" for s in strata_values):
        raise M92SupportError("Subsampling strata contain blank label")
    groups: dict[str, list[str]] = {}
    for pid in sorted(ids):
        groups.setdefault(str(strata_by_id[pid]), []).append(pid)
    rng = np.random.default_rng(int(seed))
    selected: list[str] = []
    stratum_counts: dict[str, dict[str, int]] = {}
    for stratum in sorted(groups):
        group = sorted(groups[stratum])
        n = len(group)
        k = max(1, min(n, int(math.floor(float(fraction) * n + 0.5))))
        chosen_idx = rng.choice(n, size=k, replace=False)
        chosen = sorted(group[int(i)] for i in chosen_idx)
        selected.extend(chosen)
        stratum_counts[stratum] = {"available": n, "selected": k}
    selected = sorted(selected)
    if len(selected) != len(set(selected)):
        raise M92SupportError("Subsampling produced duplicate patient IDs")
    if not set(selected).issubset(set(ids)):
        raise M92SupportError("Subsampling selected unknown patient ID")
    return {
        "seed": int(seed),
        "fraction": float(fraction),
        "selected_ids": selected,
        "selected_count": len(selected),
        "available_count": len(ids),
        "realized_fraction": float(len(selected) / len(ids)),
        "stratum_counts": stratum_counts,
        "all_strata_represented": bool(all(v["selected"] >= 1 for v in stratum_counts.values())),
    }


def panel_predictions_from_components(
    panel_specs: Mapping[str, Mapping[str, Any]],
    component_predictions: Mapping[str, Sequence[float] | np.ndarray],
) -> dict[str, np.ndarray]:
    """Compute fixed-weight panel predictions from normalized component predictions."""

    arrays: dict[str, np.ndarray] = {}
    length: int | None = None
    for key, values in component_predictions.items():
        arr = np.asarray(values, dtype=float).reshape(-1)
        if arr.size == 0 or not bool(np.isfinite(arr).all()):
            raise M92SupportError(f"Component prediction {key} must be non-empty and finite")
        if length is None:
            length = len(arr)
        elif len(arr) != length:
            raise M92SupportError("Component prediction lengths differ")
        arrays[str(key)] = arr
    for cid, spec in panel_specs.items():
        weights = {str(k): float(v) for k, v in spec["component_weights"].items()}
        if abs(sum(weights.values()) - 1.0) > 1e-12 or any(w < 0.0 for w in weights.values()):
            raise M92SupportError(f"Invalid panel weights for {cid}")
        if set(weights) != set(arrays):
            raise M92SupportError(f"Panel component keys mismatch for {cid}")
    # Evaluate exact frozen formulas using explicit arithmetic so that shared
    # normalized ECDF ties are not spuriously broken by different summation orders.
    a0, c0, r0 = arrays["A0"], arrays["C0"], arrays["R0"]
    a16, c16, r16 = arrays["A16"], arrays["C16"], arrays["R16"]
    t730 = arrays["T730"]
    k03 = (a0 + c0 + r0) / 3.0
    seed16 = (a16 + c16 + r0) / 3.0
    rank16 = (a0 + c0 + r16) / 3.0
    full16 = (a16 + c16 + r16) / 3.0
    exact = {
        "REF_K03": k03,
        "REF_M9_1_W10": 0.90 * k03 + 0.10 * t730,
        "M9_2_SEED16": seed16,
        "M9_2_RANK16": rank16,
        "M9_2_FULL16": full16,
        "M9_2_SEED16_TABICL": 0.90 * seed16 + 0.10 * t730,
        "M9_2_FULL16_TABICL": 0.90 * full16 + 0.10 * t730,
    }
    out: dict[str, np.ndarray] = {}
    for cid in panel_specs:
        if cid not in exact:
            raise M92SupportError(f"Unsupported panel candidate formula: {cid}")
        pred = np.asarray(exact[cid], dtype=float)
        if not bool(np.isfinite(pred).all()):
            raise M92SupportError(f"Panel prediction non-finite for {cid}")
        out[cid] = pred
    return out


def average_member_predictions(member_predictions: Sequence[Sequence[float] | np.ndarray]) -> np.ndarray:
    if len(member_predictions) == 0:
        raise M92SupportError("At least one member prediction vector required")
    arrays = [np.asarray(v, dtype=float).reshape(-1) for v in member_predictions]
    n = len(arrays[0])
    if n == 0 or any(len(a) != n for a in arrays):
        raise M92SupportError("Member prediction lengths differ or are empty")
    for a in arrays:
        if not bool(np.isfinite(a).all()):
            raise M92SupportError("Member prediction contains non-finite values")
    return np.mean(np.vstack(arrays), axis=0)


def member_variance_summary(member_predictions: Sequence[Sequence[float] | np.ndarray]) -> dict[str, Any]:
    """Between-member prediction variance distribution across validation patients."""

    arrays = [np.asarray(v, dtype=float).reshape(-1) for v in member_predictions]
    if len(arrays) < 2:
        raise M92SupportError("Member variance requires at least two members")
    n = len(arrays[0])
    if n == 0 or any(len(a) != n for a in arrays) or any(not bool(np.isfinite(a).all()) for a in arrays):
        raise M92SupportError("Member prediction matrix invalid")
    mat = np.vstack(arrays)
    patient_var = np.var(mat, axis=0, ddof=0)
    patient_sd = np.std(mat, axis=0, ddof=0)
    return {
        "member_count": int(mat.shape[0]),
        "patient_count": int(n),
        "mean_member_variance_across_patients": float(np.mean(patient_var)),
        "median_member_variance_across_patients": float(np.median(patient_var)),
        "max_member_variance_across_patients": float(np.max(patient_var)),
        "mean_member_sd_across_patients": float(np.mean(patient_sd)),
        "max_member_sd_across_patients": float(np.max(patient_sd)),
        "mean_across_members_patient_mean": float(np.mean(np.mean(mat, axis=0))),
    }


def member_rank_correlation_summary(member_predictions: Sequence[Sequence[float] | np.ndarray]) -> dict[str, Any]:
    """Within-fold pairwise Spearman rank correlations among member predictions."""

    arrays = [np.asarray(v, dtype=float).reshape(-1) for v in member_predictions]
    if len(arrays) < 2:
        raise M92SupportError("Member rank correlation requires at least two members")
    n = len(arrays[0])
    if n == 0 or any(len(a) != n for a in arrays) or any(not bool(np.isfinite(a).all()) for a in arrays):
        raise M92SupportError("Member prediction matrix invalid")
    ranks = np.vstack([rankdata(a, method="average") for a in arrays])
    corr = np.corrcoef(ranks)
    vals: list[float] = []
    for i in range(len(arrays)):
        for j in range(i + 1, len(arrays)):
            v = float(corr[i, j])
            if math.isfinite(v):
                vals.append(v)
    if not vals:
        return {
            "pair_count": 0,
            "mean_pairwise_spearman": None,
            "median_pairwise_spearman": None,
            "min_pairwise_spearman": None,
            "max_pairwise_spearman": None,
        }
    arr = np.asarray(vals, dtype=float)
    return {
        "pair_count": int(len(vals)),
        "mean_pairwise_spearman": float(np.mean(arr)),
        "median_pairwise_spearman": float(np.median(arr)),
        "min_pairwise_spearman": float(np.min(arr)),
        "max_pairwise_spearman": float(np.max(arr)),
    }


def member_concordance_summary(
    member_predictions: Sequence[Sequence[float] | np.ndarray],
    *,
    times: Sequence[float] | np.ndarray,
    events: Sequence[int] | np.ndarray,
) -> dict[str, Any]:
    """Individual member within-fold registry concordance distribution."""

    arrays = [np.asarray(v, dtype=float).reshape(-1) for v in member_predictions]
    t = np.asarray(times, dtype=float).reshape(-1)
    e = np.asarray(events, dtype=int).reshape(-1)
    if not arrays:
        raise M92SupportError("Member concordance requires at least one member")
    n = len(t)
    if any(len(a) != n for a in arrays) or len(e) != n:
        raise M92SupportError("Member/target alignment mismatch")
    values = [float(fold_registry_concordance(t, a, e).c_index) for a in arrays]
    arr = np.asarray(values, dtype=float)
    return {
        "member_count": int(len(values)),
        "member_c_indices_in_member_order": values,
        "mean": float(np.mean(arr)),
        "sd_ddof1": float(np.std(arr, ddof=1)) if len(arr) > 1 else 0.0,
        "median": float(np.median(arr)),
        "min": float(np.min(arr)),
        "max": float(np.max(arr)),
        "range": float(np.max(arr) - np.min(arr)),
    }


def validate_subpanel_weights(
    panel_specs: Mapping[str, Mapping[str, Any]],
    *,
    expected_components: Sequence[str],
) -> None:
    for cid, spec in panel_specs.items():
        w = {str(k): float(v) for k, v in spec["component_weights"].items()}
        if set(w) != set(map(str, expected_components)):
            raise M92SupportError(f"Panel component set mismatch for {cid}")
        if abs(sum(w.values()) - 1.0) > 1e-12 or any(v < 0.0 for v in w.values()):
            raise M92SupportError(f"Invalid panel weights for {cid}")


__all__ = [
    "M9SupportError",
    "M92SupportError",
    "assess_candidate_routes",
    "average_member_predictions",
    "fit_and_apply_ecdf",
    "generate_stratified_subsample",
    "member_concordance_summary",
    "member_rank_correlation_summary",
    "member_variance_summary",
    "pair_complementarity_metrics",
    "paired_fold_delta_summary",
    "panel_predictions_from_components",
    "validate_subpanel_weights",
    "within_fold_spearman",
]

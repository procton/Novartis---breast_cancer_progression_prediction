"""Training-reference ECDF normalization, ensemble arithmetic and tie diagnostics (M26)."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Mapping, Sequence

import numpy as np

from novartis_pfs.modeling.m7_models import TrainingReferenceECDF

from .config import ENSEMBLE_BASE_WEIGHT, ENSEMBLE_NEW_WEIGHT


class M26NormalizationError(ValueError):
    """Invalid training-reference normalization or ensemble arithmetic."""


def fit_ecdf_reference(training_scores: Sequence[float] | np.ndarray) -> TrainingReferenceECDF:
    arr = np.asarray(training_scores, dtype=np.float64).reshape(-1)
    if len(arr) == 0 or not bool(np.isfinite(arr).all()):
        raise M26NormalizationError("ECDF reference requires non-empty finite training scores")
    return TrainingReferenceECDF.fit(arr)


def ecdf_reference_fingerprint(reference_sorted: np.ndarray) -> str:
    import hashlib

    arr = np.ascontiguousarray(np.asarray(reference_sorted, dtype=np.float64).reshape(-1))
    if len(arr) == 0 or not bool(np.isfinite(arr).all()):
        raise M26NormalizationError("Invalid frozen ECDF reference for fingerprint")
    return hashlib.sha256(arr.tobytes()).hexdigest()


def combine_ensemble(
    base_prediction: Sequence[float] | np.ndarray,
    new_training_scores: Sequence[float] | np.ndarray,
    new_query_scores: Sequence[float] | np.ndarray,
    *,
    base_weight: float = ENSEMBLE_BASE_WEIGHT,
    new_weight: float = ENSEMBLE_NEW_WEIGHT,
) -> dict[str, Any]:
    base = np.asarray(base_prediction, dtype=np.float64).reshape(-1)
    ref = fit_ecdf_reference(new_training_scores)
    query_raw = np.asarray(new_query_scores, dtype=np.float64).reshape(-1)
    if len(base) == 0 or len(base) != len(query_raw):
        raise M26NormalizationError("Ensemble input length mismatch")
    if not bool(np.isfinite(base).all()) or not bool(np.isfinite(query_raw).all()):
        raise M26NormalizationError("Non-finite ensemble input prediction")
    if float(base_weight) + float(new_weight) <= 0.0:
        raise M26NormalizationError("Ensemble weights must sum to positive")
    new_norm = np.asarray(ref.transform(query_raw), dtype=np.float64).reshape(-1)
    if not bool(np.isfinite(new_norm).all()):
        raise M26NormalizationError("Non-finite normalized component score")
    if bool((new_norm < -1e-15).any()) or bool((new_norm > 1.0 + 1e-15).any()):
        raise M26NormalizationError("Normalized ECDF score outside [0,1]")
    ensemble = float(base_weight) * base + float(new_weight) * new_norm
    if not bool(np.isfinite(ensemble).all()):
        raise M26NormalizationError("Non-finite ensemble prediction")
    return {
        "base_prediction": base,
        "new_query_raw": query_raw,
        "new_query_ecdf": new_norm,
        "ensemble_prediction": ensemble,
        "ecdf_reference": ref,
        "ecdf_reference_fingerprint": ecdf_reference_fingerprint(ref.reference_sorted),
        "ecdf_reference_size": int(ref.reference_size),
        "weights": {"base": float(base_weight), "new_normalized": float(new_weight)},
    }


def _stats(values: np.ndarray) -> dict[str, Any]:
    arr = np.asarray(values, dtype=np.float64).reshape(-1)
    if len(arr) == 0 or not bool(np.isfinite(arr).all()):
        raise M26NormalizationError("Invalid values for empirical stats")
    q = np.quantile(arr, [0.25, 0.5, 0.75])
    return {
        "n": int(len(arr)),
        "mean": float(np.mean(arr)),
        "std_population": float(np.std(arr, ddof=0)),
        "std_sample": float(np.std(arr, ddof=1)) if len(arr) > 1 else 0.0,
        "min": float(np.min(arr)),
        "max": float(np.max(arr)),
        "median": float(q[1]),
        "q25": float(q[0]),
        "q75": float(q[2]),
        "iqr": float(q[2] - q[0]),
    }


def ensemble_contribution_diagnostics(
    base_prediction: Sequence[float] | np.ndarray,
    new_raw: Sequence[float] | np.ndarray,
    new_ecdf: Sequence[float] | np.ndarray,
    ensemble_prediction: Sequence[float] | np.ndarray,
    *,
    base_weight: float = ENSEMBLE_BASE_WEIGHT,
    new_weight: float = ENSEMBLE_NEW_WEIGHT,
) -> dict[str, Any]:
    b = np.asarray(base_prediction, dtype=np.float64).reshape(-1)
    raw = np.asarray(new_raw, dtype=np.float64).reshape(-1)
    e = np.asarray(new_ecdf, dtype=np.float64).reshape(-1)
    ens = np.asarray(ensemble_prediction, dtype=np.float64).reshape(-1)
    if not (len(b) == len(raw) == len(e) == len(ens)) or len(b) == 0:
        raise M26NormalizationError("Ensemble contribution inputs shape mismatch")
    base_term = float(base_weight) * b
    new_term = float(new_weight) * e
    total_var = float(np.var(ens, ddof=0))
    if total_var <= 1e-18:
        raise M26NormalizationError("Degenerate ensemble variance")
    out = {
        "base_raw": _stats(b),
        "new_raw": _stats(raw),
        "new_ecdf_normalized": _stats(e),
        "ensemble": _stats(ens),
        "base_weighted_term": _stats(base_term),
        "new_weighted_term": _stats(new_term),
        "std_ratio_new_term_over_base_term": float(np.std(new_term, ddof=0) / np.std(base_term, ddof=0)) if np.std(base_term, ddof=0) > 0 else None,
        "std_fraction_base_term": float(np.std(base_term, ddof=0) / np.std(ens, ddof=0)) if np.std(ens, ddof=0) > 0 else None,
        "std_fraction_new_term": float(np.std(new_term, ddof=0) / np.std(ens, ddof=0)) if np.std(ens, ddof=0) > 0 else None,
        "variance_share_base_plus_new_ignoring_covariance": float((np.var(base_term, ddof=0) + np.var(new_term, ddof=0)) / total_var),
        "covariance_share_base_term_with_ensemble": float(np.mean((base_term - base_term.mean()) * (ens - ens.mean())) / total_var),
        "covariance_share_new_term_with_ensemble": float(np.mean((new_term - new_term.mean()) * (ens - ens.mean())) / total_var),
        "correlation_base_new_ecdf": float(np.corrcoef(b, e)[0, 1]) if np.std(b) > 0 and np.std(e) > 0 else None,
        "effective_contribution_note": "covariance shares sum to 1; term std ratio quantifies actual dispersion influence despite nominal 0.80/0.20 weights",
    }
    return out


def tie_statistics(
    prediction: Sequence[float] | np.ndarray,
    *,
    comparable_pairs: tuple[np.ndarray, np.ndarray] | None = None,
    raw_new: Sequence[float] | np.ndarray | None = None,
    ecdf_new: Sequence[float] | np.ndarray | None = None,
) -> dict[str, Any]:
    """Exact prediction tie fraction and normalization-induced tie fraction."""
    pred = np.asarray(prediction, dtype=np.float64).reshape(-1)
    n = len(pred)
    if n < 2:
        return {
            "all_pair_count": 0,
            "tied_all_pairs": 0,
            "prediction_tie_fraction": 0.0,
            "comparable_pair_count": 0,
            "comparable_tie_count": 0,
            "comparable_prediction_tie_fraction": 0.0,
            "normalization_induced_tie_count_all_pairs": 0,
            "normalization_induced_tie_fraction_all_pairs": 0.0,
            "normalization_induced_tie_count_comparable": 0,
            "normalization_induced_tie_fraction_comparable": 0.0,
        }
    iu, ju = np.triu_indices(n, k=1)
    tied = pred[iu] == pred[ju]
    total = int(len(iu))
    out: dict[str, Any] = {
        "all_pair_count": total,
        "tied_all_pairs": int(tied.sum()),
        "prediction_tie_fraction": float(tied.sum() / total),
    }
    if comparable_pairs is not None:
        a, b = comparable_pairs
        a = np.asarray(a, dtype=np.int64)
        b = np.asarray(b, dtype=np.int64)
        if len(a) == 0:
            out["comparable_pair_count"] = 0
            out["comparable_tie_count"] = 0
            out["comparable_prediction_tie_fraction"] = 0.0
            comp_tie_mask = np.zeros(0, dtype=bool)
        else:
            comp_tie = pred[a] == pred[b]
            out["comparable_pair_count"] = int(len(a))
            out["comparable_tie_count"] = int(comp_tie.sum())
            out["comparable_prediction_tie_fraction"] = float(comp_tie.sum() / len(a))
    else:
        comp_tie_mask = np.zeros(0, dtype=bool)
    if raw_new is not None and ecdf_new is not None:
        raw = np.asarray(raw_new, dtype=np.float64).reshape(-1)
        ecdf = np.asarray(ecdf_new, dtype=np.float64).reshape(-1)
        if len(raw) != n or len(ecdf) != n:
            raise M26NormalizationError("Tie diagnostic raw/ecdf length mismatch")
        induced_all = (ecdf[iu] == ecdf[ju]) & (raw[iu] != raw[ju])
        out["normalization_induced_tie_count_all_pairs"] = int(induced_all.sum())
        out["normalization_induced_tie_fraction_all_pairs"] = float(induced_all.sum() / total)
        if comparable_pairs is not None:
            a, b = comparable_pairs
            a = np.asarray(a, dtype=np.int64)
            b = np.asarray(b, dtype=np.int64)
            if len(a):
                induced_comp = (ecdf[a] == ecdf[b]) & (raw[a] != raw[b])
                out["normalization_induced_tie_count_comparable"] = int(induced_comp.sum())
                out["normalization_induced_tie_fraction_comparable"] = float(induced_comp.sum() / len(a))
            else:
                out["normalization_induced_tie_count_comparable"] = 0
                out["normalization_induced_tie_fraction_comparable"] = 0.0
    else:
        out["normalization_induced_tie_count_all_pairs"] = 0
        out["normalization_induced_tie_fraction_all_pairs"] = 0.0
        out["normalization_induced_tie_count_comparable"] = 0
        out["normalization_induced_tie_fraction_comparable"] = 0.0
    return out

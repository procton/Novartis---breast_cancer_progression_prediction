"""Exact integrated pairwise survival functional, RMST and PH identity (M26)."""

from __future__ import annotations

from typing import Any, Sequence

import numpy as np

from .config import FINITE_HORIZON_DAYS, RMST_HORIZON_DAYS, TIME_BOUNDARY_DAYS
from .exposure import INTERVAL_LOWERS, INTERVAL_UPPERS

INTERVAL_WIDTHS_FINITE = (266.0, 365.0)
PAIR_CHUNK_SIZE = 128


class M26PairwiseError(ValueError):
    """Invalid hazard input or pairwise functional state."""


def _validate_hazards(lam: np.ndarray, name: str) -> np.ndarray:
    arr = np.asarray(lam, dtype=np.float64)
    if arr.ndim != 2 or arr.shape[1] != 3:
        raise M26PairwiseError(f"{name} hazards must have shape (n, 3)")
    if arr.shape[0] == 0:
        raise M26PairwiseError(f"{name} hazards must be non-empty")
    if not bool(np.isfinite(arr).all()):
        raise M26PairwiseError(f"{name} hazards contain non-finite values")
    if bool((arr < 0.0).any()):
        raise M26PairwiseError(f"{name} hazards must be non-negative")
    return arr


def interval_start_survival(lam: np.ndarray) -> np.ndarray:
    """Survival probabilities at interval starts 0, 266, 631 days.

    S_i(0)=1 exactly; S_i(266)=exp(-lambda_i1*266);
    S_i(631)=exp(-lambda_i1*266 - lambda_i2*365).
    """
    lam = _validate_hazards(lam, "query")
    n = lam.shape[0]
    cum1 = lam[:, 0] * INTERVAL_WIDTHS_FINITE[0]
    cum2 = cum1 + lam[:, 1] * INTERVAL_WIDTHS_FINITE[1]
    S = np.empty((n, 3), dtype=np.float64)
    S[:, 0] = 1.0
    with np.errstate(under="ignore", over="ignore", invalid="ignore"):
        S[:, 1] = np.exp(-cum1)
        S[:, 2] = np.exp(-cum2)
    if not bool(np.isfinite(S).all()):
        raise M26PairwiseError("Non-finite interval-start survival")
    return S


def survival_at_time(lam: np.ndarray, t: float) -> np.ndarray:
    """Exact piecewise-exponential survival probability S_i(t) for t >= 0."""
    lam = _validate_hazards(lam, "query")
    tt = float(t)
    if not np.isfinite(tt) or tt < 0.0:
        raise M26PairwiseError("Evaluation time must be finite and >= 0")
    cum = np.zeros(lam.shape[0], dtype=np.float64)
    remaining = tt
    for k, w in enumerate((266.0, 365.0, None)):
        if remaining <= 0.0:
            break
        if w is None:
            cum += lam[:, k] * remaining
            remaining = 0.0
        else:
            used = min(remaining, w)
            cum += lam[:, k] * used
            remaining -= used
    if remaining > 0.0:
        raise M26PairwiseError("Uncovered survival time")
    with np.errstate(under="ignore", over="ignore", invalid="ignore"):
        S = np.exp(-cum)
    if not bool(np.isfinite(S).all()):
        raise M26PairwiseError("Non-finite survival_at_time value")
    return S


def _interval_component(
    lam_q: np.ndarray,
    lam_r: np.ndarray,
    S_q: np.ndarray,
    S_r: np.ndarray,
    k: int,
) -> np.ndarray:
    """D component for interval index k (0,1 finite; 2 infinite)."""
    lq = lam_q[:, k][:, None]
    lr = lam_r[:, k][None, :]
    h = lq + lr
    diff = lq - lr
    h_positive = h > 0.0
    h_safe = np.where(h_positive, h, 1.0)
    ratio = np.where(h_positive, diff / h_safe, 0.0)
    if k < 2:
        w = INTERVAL_WIDTHS_FINITE[k]
        with np.errstate(over="ignore", under="ignore", invalid="ignore"):
            expm1_term = -np.expm1(-h_safe * w)
        finite_factor = np.where(h_positive, ratio * expm1_term, diff * w)
        prefactor = S_q[:, k][:, None] * S_r[:, k][None, :]
        return prefactor * finite_factor
    prefactor = S_q[:, k][:, None] * S_r[:, k][None, :]
    return prefactor * ratio


def pair_component_matrix(
    lam_query: np.ndarray,
    lam_ref: np.ndarray,
    *,
    finite_horizon: bool = False,
    chunk_size: int = PAIR_CHUNK_SIZE,
) -> np.ndarray:
    """Exact D(i,j) matrix for all query i and reference j (rows query)."""
    q = _validate_hazards(lam_query, "query")
    r = _validate_hazards(lam_ref, "reference")
    if chunk_size < 1:
        raise M26PairwiseError("chunk_size must be >= 1")
    S_q = interval_start_survival(q)
    S_r = interval_start_survival(r)
    n_components = 2 if finite_horizon else 3
    D = np.empty((q.shape[0], r.shape[0]), dtype=np.float64)
    for start in range(0, q.shape[0], chunk_size):
        stop = min(start + chunk_size, q.shape[0])
        block = np.zeros((stop - start, r.shape[0]), dtype=np.float64)
        for k in range(n_components):
            block += _interval_component(q[start:stop], r, S_q[start:stop], S_r, k)
        D[start:stop, :] = block
    if not bool(np.isfinite(D).all()):
        raise M26PairwiseError("Non-finite pairwise D matrix")
    if bool((D < -1.0 - 1e-9).any()) or bool((D > 1.0 + 1e-9).any()):
        raise M26PairwiseError("Pairwise D outside [-1, 1] bounds")
    return D


def pair_score_against_reference(
    lam_query: np.ndarray,
    lam_ref: np.ndarray,
    *,
    finite_horizon: bool = False,
    chunk_size: int = PAIR_CHUNK_SIZE,
    return_matrix: bool = False,
) -> tuple[np.ndarray, np.ndarray | None]:
    """Reference-averaged R_PAIR(i) = mean_j D(i,j) and optional D matrix."""
    q = _validate_hazards(lam_query, "query")
    r = _validate_hazards(lam_ref, "reference")
    scores = np.empty(q.shape[0], dtype=np.float64)
    full_matrix = np.empty((q.shape[0], r.shape[0]), dtype=np.float64) if return_matrix else None
    for start in range(0, q.shape[0], chunk_size):
        stop = min(start + chunk_size, q.shape[0])
        D = pair_component_matrix(q[start:stop], r, finite_horizon=finite_horizon, chunk_size=chunk_size)
        scores[start:stop] = D.mean(axis=1)
        if full_matrix is not None:
            full_matrix[start:stop, :] = D
    if not bool(np.isfinite(scores).all()):
        raise M26PairwiseError("Non-finite reference-averaged pairwise score")
    if bool((scores < -1.0 - 1e-12).any()) or bool((scores > 1.0 + 1e-12).any()):
        raise M26PairwiseError("Reference-averaged pairwise score outside [-1, 1]")
    return scores, full_matrix


def ph_analytic_pair_matrix(lp_query: np.ndarray, lp_ref: np.ndarray) -> np.ndarray:
    """Analytic PH identity D(i,j) = tanh((lp_i - lp_j)/2)."""
    lq = np.asarray(lp_query, dtype=np.float64).reshape(-1)
    lr = np.asarray(lp_ref, dtype=np.float64).reshape(-1)
    if len(lq) == 0 or len(lr) == 0 or not bool(np.isfinite(lq).all()) or not bool(np.isfinite(lr).all()):
        raise M26PairwiseError("Invalid PH linear predictors")
    return np.tanh((lq[:, None] - lr[None, :]) / 2.0)


def ph_identity_ratio_matrix(lp_query: np.ndarray, lp_ref: np.ndarray) -> np.ndarray:
    """Stable alternative PH identity form (r_i - r_j)/(r_i + r_j)."""
    lq = np.asarray(lp_query, dtype=np.float64).reshape(-1)
    lr = np.asarray(lp_ref, dtype=np.float64).reshape(-1)
    shift = max(float(np.max(lq)), float(np.max(lr)))
    rq = np.exp(lq - shift)[:, None]
    rr = np.exp(lr - shift)[None, :]
    return (rq - rr) / (rq + rr)


def rmst_exact(lam: np.ndarray, horizon: float = RMST_HORIZON_DAYS) -> np.ndarray:
    """Exact integral_0^horizon S(t) dt for piecewise-exponential hazards."""
    lam = _validate_hazards(lam, "query")
    h = float(horizon)
    if not np.isfinite(h) or h < 0.0:
        raise M26PairwiseError("RMST horizon must be finite and non-negative")
    if h > 631.0:
        raise M26PairwiseError("Exact RMST helper supports horizon <= 631 days for intervention-time integrals")
    n = lam.shape[0]
    out = np.zeros(n, dtype=np.float64)
    remaining = h
    # Survival at interval starts.
    S = np.ones(n, dtype=np.float64)
    for k, w in enumerate((266.0, 365.0)):
        if remaining <= 0.0:
            break
        used = min(remaining, w)
        rate = lam[:, k]
        with np.errstate(over="ignore", under="ignore", invalid="ignore", divide="ignore"):
            positive = rate > 0.0
            rate_safe = np.where(positive, rate, 1.0)
            integral_unit = np.where(
                positive,
                -np.expm1(-rate_safe * used) / rate_safe,
                used,
            )
        out += S * integral_unit
        S = S * np.exp(-rate * used)
        remaining -= used
    if remaining > 0.0:
        # Horizon extends beyond 631 days: include infinite final interval.
        rate = lam[:, 2]
        positive = rate > 0.0
        rate_safe = np.where(positive, rate, 1.0)
        with np.errstate(over="ignore", divide="ignore"):
            integral_unit = np.where(positive, 1.0 / rate_safe, np.inf)
        out += S * integral_unit
    if not bool(np.isfinite(out).all()):
        raise M26PairwiseError("Non-finite exact RMST")
    return out


def negative_rmst_score(lam: np.ndarray, horizon: float = RMST_HORIZON_DAYS) -> np.ndarray:
    values = -rmst_exact(lam, horizon=horizon)
    if not bool(np.isfinite(values).all()):
        raise M26PairwiseError("Non-finite negative RMST risk score")
    return values


def unresolved_pair_mass(
    lam_query: np.ndarray,
    lam_ref: np.ndarray,
    horizon: float = FINITE_HORIZON_DAYS,
) -> dict[str, Any]:
    """P(T_i > H and T_j > H) = S_i(H) * S_j(H) diagnostic."""
    sq = survival_at_time(lam_query, horizon)
    sr = survival_at_time(lam_ref, horizon)
    matrix = sq[:, None] * sr[None, :]
    per_query = matrix.mean(axis=1)
    return {
        "horizon_days": float(horizon),
        "definition": "P(T_i > horizon and T_j > horizon) = S_i(horizon) * S_j(horizon)",
        "mean_over_query_reference_pairs": float(matrix.mean()),
        "median_over_query_reference_pairs": float(np.median(matrix)),
        "min_over_query_reference_pairs": float(matrix.min()),
        "max_over_query_reference_pairs": float(matrix.max()),
        "mean_remaining_event_free_probability_query_at_horizon": float(sq.mean()),
        "mean_remaining_event_free_probability_reference_at_horizon": float(sr.mean()),
        "query_min_survival_at_horizon": float(sq.min()),
        "query_max_survival_at_horizon": float(sq.max()),
        "reference_min_survival_at_horizon": float(sr.min()),
        "reference_max_survival_at_horizon": float(sr.max()),
    }

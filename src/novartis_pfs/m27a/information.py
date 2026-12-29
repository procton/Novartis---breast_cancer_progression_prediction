"""Estimand definitions, method wrappers and invariant information summaries for M27A."""

from __future__ import annotations

from typing import Any

import numpy as np
from scipy.optimize import brentq
from scipy.stats import chi2, ncx2

from .cox import (
    CoxError,
    cox_ll_grad_info,
    efficient_score_test,
    fit_cox,
    harrell_c,
    nested_lrt,
)

NOMINAL_ALPHA = 0.05
DEFAULT_EVENTS_D = 515


def analytical_lrt_power(
    effect_size: float,
    df: int,
    *,
    events: int = DEFAULT_EVENTS_D,
    alpha: float = NOMINAL_ALPHA,
) -> float:
    """Approximate analytical power via noncentral chi-square LRT.

    Uses lambda = events * effect_size^2 for a simple standardized one-direction
    conditional effect whose total conditional linear-predictor variance is
    effect_size^2. The same lambda is used across df for matched total variance.
    """
    if df <= 0:
        raise ValueError("df must be positive")
    lam = float(events) * float(effect_size) ** 2
    crit = float(chi2.ppf(1.0 - alpha, df))
    return float(ncx2.sf(crit, df, lam))


def analytical_mde(
    df: int,
    *,
    events: int = DEFAULT_EVENTS_D,
    alpha: float = NOMINAL_ALPHA,
    target_power: float = 0.80,
) -> float:
    """Analytical standardized log-HR MDE at target power."""
    if df <= 0:
        raise ValueError("df must be positive")

    def root_fn(eff: float) -> float:
        return analytical_lrt_power(eff, df, events=events, alpha=alpha) - target_power

    lo, hi = 0.0, 2.0
    while root_fn(hi) < 0.0 and hi < 10.0:
        hi *= 1.5
    return float(brentq(root_fn, lo, hi))


def analytical_mde_table(
    dims: tuple[int, ...] = (1, 2, 3, 6, 8),
    *,
    events: int = DEFAULT_EVENTS_D,
) -> dict[str, Any]:
    return {
        "events": int(events),
        "alpha": NOMINAL_ALPHA,
        "target_power": 0.80,
        "mde_log_hr_by_df": {str(int(d)): analytical_mde(int(d), events=events) for d in dims},
        "mde_hr_by_df": {
            str(int(d)): float(np.exp(analytical_mde(int(d), events=events))) for d in dims
        },
    }


def analytical_power_benchmarks(
    gamma: float,
    dims: tuple[int, ...] = (1, 2, 3, 6, 8),
    *,
    events: int = DEFAULT_EVENTS_D,
) -> dict[str, Any]:
    return {
        "gamma_log_hr": float(gamma),
        "events": int(events),
        "lambda_noncentrality": float(events) * float(gamma) ** 2,
        "power_by_df": {
            str(int(d)): analytical_lrt_power(float(gamma), int(d), events=events)
            for d in dims
        },
    }


def conditional_covariance(block: np.ndarray, baseline: np.ndarray) -> np.ndarray:
    """Empirical residual covariance Cov(Z | 1, S) using least-squares projection."""
    Z = np.asarray(block, dtype=np.float64)
    S = np.asarray(baseline, dtype=np.float64).reshape(-1, 1)
    if Z.ndim == 1:
        Z = Z.reshape(-1, 1)
    if Z.shape[0] != S.shape[0]:
        raise ValueError("block/baseline length mismatch")
    X = np.column_stack([np.ones(S.shape[0]), S])
    coef, *_ = np.linalg.lstsq(X, Z, rcond=None)
    resid = Z - X @ coef
    return (resid.T @ resid) / max(1, Z.shape[0] - 2)


def conditional_linear_predictor_variance(
    block: np.ndarray,
    baseline: np.ndarray,
    gamma: np.ndarray,
) -> float:
    g = np.asarray(gamma, dtype=np.float64).reshape(-1)
    V = conditional_covariance(block, baseline)
    if g.size != V.shape[0]:
        raise ValueError("gamma/block dimension mismatch")
    val = float(g @ V @ g)
    return max(0.0, val)


def method_a_oracle_lrt(
    time: Any,
    event: Any,
    baseline: Any,
    block: Any,
    **kwargs: Any,
) -> dict[str, Any]:
    out = nested_lrt(time, event, baseline, block, **kwargs)
    out["method_id"] = "A_oracle_classical_lrt"
    return out


def method_b_pooled_crossfitted_lrt(
    time: Any,
    event: Any,
    pooled_score: Any,
    block: Any,
    **kwargs: Any,
) -> dict[str, Any]:
    out = nested_lrt(time, event, pooled_score, block, **kwargs)
    out["method_id"] = "B_pooled_crossfitted_lrt"
    out["diagnostic_only_not_real_data_authorization"] = True
    return out


def method_d_sample_split_test(
    test_time: Any,
    test_event: Any,
    test_score: Any,
    test_block: Any,
    **kwargs: Any,
) -> dict[str, Any]:
    """Held-out sample-split nested Cox LRT with secondary efficient score."""
    lrt = nested_lrt(test_time, test_event, test_score, test_block, **kwargs)
    try:
        score = efficient_score_test(test_time, test_event, test_score, test_block, **kwargs)
    except Exception as exc:  # diagnostic; preserve primary LRT status
        score = {"status": "FAILED", "error": f"{type(exc).__name__}: {exc}"}
    return {
        "method_id": "D_predeclared_sample_split_lrt",
        "status": lrt.get("status"),
        "statistic": lrt.get("statistic"),
        "df": lrt.get("df"),
        "p_value": lrt.get("p_value"),
        "lrt": lrt,
        "secondary_efficient_score": score,
    }


def partial_loglik_at_fixed_beta(
    time: Any,
    event: Any,
    X: Any,
    beta: Any,
) -> float:
    return float(cox_ll_grad_info(time, event, X, beta)["loglik"])


def heldout_ll_contributions(
    time: Any,
    event: Any,
    X: Any,
    beta: Any,
) -> dict[str, Any]:
    """Per-observation partial-loglik contributions and summary for uncertainty records.

    The vector has one contribution per observed event (tied events each get their
    Breslow term); the complete array is private synthetic-only diagnostic material.
    """
    t = np.asarray(time, dtype=np.float64)
    e = np.asarray(event, dtype=np.int8)
    arr = np.asarray(X, dtype=np.float64)
    if arr.ndim == 1:
        arr = arr.reshape(-1, 1)
    b = np.asarray(beta, dtype=np.float64).reshape(-1)
    eta = arr @ b
    max_eta = float(np.max(eta))
    w = np.exp(eta - max_eta)
    contrib = np.zeros(t.size, dtype=np.float64)
    for i in range(t.size):
        if e[i] == 1:
            risk = t >= t[i]
            s0 = float(np.sum(w[risk]))
            contrib[i] = float(eta[i] - max_eta - np.log(s0))
    n_events = int(np.sum(e == 1))
    event_vals = contrib[e == 1]
    return {
        "contributions_by_observation": contrib,
        "n_events": n_events,
        "sum": float(np.sum(event_vals)),
        "mean": float(np.mean(event_vals)) if n_events else None,
        "sd": float(np.std(event_vals, ddof=1)) if n_events > 1 else None,
        "min": float(np.min(event_vals)) if n_events else None,
        "max": float(np.max(event_vals)) if n_events else None,
    }


def method_c_heldout_metrics(
    test_time: Any,
    test_event: Any,
    test_score: Any,
    test_block: Any,
    *,
    beta_null: np.ndarray,
    beta_alt: np.ndarray,
    gamma_alt: np.ndarray,
    include_contributions: bool = True,
) -> dict[str, Any]:
    """Evaluate frozen null/expanded models on held-out patients (no p-value claim)."""
    S = np.asarray(test_score, dtype=np.float64).reshape(-1, 1)
    Z = np.asarray(test_block, dtype=np.float64)
    if Z.ndim == 1:
        Z = Z.reshape(-1, 1)
    b0 = np.asarray(beta_null, dtype=np.float64).reshape(-1)
    b1 = np.asarray(beta_alt, dtype=np.float64).reshape(-1)
    g = np.asarray(gamma_alt, dtype=np.float64).reshape(-1)
    if b0.size != 1 or b1.size != 1 + Z.shape[1] or g.size != Z.shape[1]:
        raise CoxError("method C coefficient shapes do not match design")
    X0 = S
    X1 = np.column_stack([S, Z])
    ll0_info = cox_ll_grad_info(test_time, test_event, X0, b0)
    ll1_info = cox_ll_grad_info(test_time, test_event, X1, b1)
    ll0 = float(ll0_info["loglik"])
    ll1 = float(ll1_info["loglik"])
    score0 = S[:, 0] * float(b0[0])
    score1 = score0 + Z @ g
    c0 = harrell_c(test_time, test_event, score0)
    c1 = harrell_c(test_time, test_event, score1)
    out: dict[str, Any] = {
        "held_out_loglik_null": ll0,
        "held_out_loglik_expanded": ll1,
        "held_out_loglik_improvement": float(ll1 - ll0),
        "held_out_c_baseline": c0,
        "held_out_c_expanded": c1,
        "held_out_delta_c": float(c1 - c0),
    }
    if include_contributions:
        c_null = heldout_ll_contributions(test_time, test_event, X0, b0)
        c_alt = heldout_ll_contributions(test_time, test_event, X1, b1)
        out["contribution_summary"] = {
            "null": {k: v for k, v in c_null.items() if k != "contributions_by_observation"},
            "expanded": {k: v for k, v in c_alt.items() if k != "contributions_by_observation"},
            "delta_sum": float(c_alt["sum"] - c_null["sum"]),
            "contributions_recorded_in_private_checkpoint": True,
        }
    return out


def power_calibration_summary(
    power_rows: list[dict[str, Any]],
) -> dict[str, Any]:
    return {"n_cells": len(power_rows), "rows": power_rows}

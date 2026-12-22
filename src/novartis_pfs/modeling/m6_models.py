"""M6 alternative survival objectives and compact nonlinear models.

Implements:
- exact-comparable-pair regularized linear/spline/MLP pairwise ranking,
- lognormal AFT parametric model,
- piecewise exponential survival model with optional late-interval ECOG effects,
- spline-expanded Ridge Cox,
- shallow regularized XGBoost AFT wrapper.

All models preserve the competition risk orientation: higher prediction means
greater progression risk / shorter expected survival. Fitting never sees
validation outcomes; transformations are fit on the training matrix only.
"""

from __future__ import annotations

import math
import warnings
from dataclasses import dataclass
from typing import Any, Mapping, Sequence

import numpy as np
import pandas as pd
from scipy.optimize import minimize
from scipy.special import expit
from scipy.stats import norm

from .cox_numpy import fit_ridge_cox_numpy
from .models import (
    MODEL_WRAPPER_VERSION,
    FittedCoxModel,
    ModelFitError,
    ModelPredictionError,
    _validate_X,
    _validate_targets,
)
from .types import SurvivalTargets

M6_MODEL_VERSION = "m6-survival-models-v1"
POST_LANDMARK_OFFSET_DAYS = 99.0


# ---------------------------------------------------------------------------
# Exact comparable-pair construction (matches official Harrell metric oracle)
# ---------------------------------------------------------------------------


def build_comparable_pairs(
    event: Sequence[int] | np.ndarray,
    time: Sequence[float] | np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """Return ordered (earlier-event i, longer-survivor j) comparable pairs.

    Exact oracle convention: i must be an observed event; j is either an event
    strictly later than i, or a censored observation at time >= time_i. Event/event
    ties and censored/censored pairs are excluded. No pair is fabricated.
    """

    ev = np.asarray(event, dtype=int).reshape(-1)
    ti = np.asarray(time, dtype=float).reshape(-1)
    if len(ev) != len(ti):
        raise ModelFitError("Pair construction event/time length mismatch")
    if not np.all(np.isin(ev, [0, 1])):
        raise ModelFitError("Pair construction event indicator must be 0/1")
    if not np.all(np.isfinite(ti)):
        raise ModelFitError("Pair construction time contains non-finite values")
    observed = ev == 1
    admissible = observed[:, None] & (
        ((ev[None, :] == 1) & (ti[None, :] > ti[:, None]))
        | ((ev[None, :] == 0) & (ti[None, :] >= ti[:, None]))
    )
    a_idx, b_idx = np.nonzero(admissible)
    return a_idx.astype(np.int64), b_idx.astype(np.int64)


# ---------------------------------------------------------------------------
# Spline basis expansion (training-only knots)
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class SplineSpec:
    base_columns: tuple[str, ...]
    knots: tuple[tuple[str, tuple[float, ...]], ...]

    def expanded_columns(self) -> tuple[str, ...]:
        extra = []
        for column, values in self.knots:
            for k_i in range(len(values)):
                extra.append(f"{column}__spline_{k_i + 1}")
        return tuple(self.base_columns) + tuple(extra)


def fit_spline_spec(
    X: pd.DataFrame,
    spline_columns: Sequence[str],
    *,
    quantiles: Sequence[float] = (1.0 / 3.0, 2.0 / 3.0),
) -> SplineSpec:
    frame = _validate_X(X, "spline_fit")
    base_columns = tuple(str(c) for c in frame.columns)
    knots: list[tuple[str, tuple[float, ...]]] = []
    for column in spline_columns:
        if column not in frame.columns:
            continue
        values = frame[column].to_numpy(dtype=float)
        if len(np.unique(values)) < 3:
            continue
        q_values = [float(v) for v in np.quantile(values, list(quantiles))]
        nonconstant_knots = []
        for knot in sorted(set(q_values)):
            hinge = np.maximum(0.0, values - knot)
            if float(np.std(hinge)) > 1e-12 and np.all(np.isfinite(hinge)):
                nonconstant_knots.append(float(knot))
        unique_knots = tuple(nonconstant_knots)
        if len(unique_knots) < 1:
            continue
        knots.append((column, unique_knots))
    return SplineSpec(base_columns=base_columns, knots=tuple(knots))


def apply_spline_spec(X: pd.DataFrame, spec: SplineSpec) -> pd.DataFrame:
    frame = _validate_X(X, "spline_transform")
    if tuple(str(c) for c in frame.columns) != spec.base_columns:
        raise ModelPredictionError("Spline feature columns/order mismatch")
    out = {str(c): frame[c].to_numpy(dtype=float).copy() for c in frame.columns}
    for column, knots in spec.knots:
        values = frame[column].to_numpy(dtype=float)
        for k_i, knot in enumerate(knots):
            out[f"{column}__spline_{k_i + 1}"] = np.maximum(0.0, values - knot)
    return pd.DataFrame(out, index=frame.index)


@dataclass
class FittedSplineCoxModel:
    config_id: str
    feature_columns: tuple[str, ...]
    spline_spec: SplineSpec
    model: FittedCoxModel
    diagnostics: dict[str, Any]

    def predict(self, X: pd.DataFrame) -> np.ndarray:
        frame = _validate_X(X, "spline_cox_predict")
        if tuple(str(c) for c in frame.columns) != self.feature_columns:
            raise ModelPredictionError("Spline Cox feature columns/order mismatch")
        expanded = apply_spline_spec(frame, self.spline_spec)
        return self.model.predict(expanded)


def fit_spline_ridge_cox(
    X: pd.DataFrame,
    targets: SurvivalTargets,
    *,
    model_id: str,
    config_id: str,
    penalizer: float,
    l1_ratio: float = 0.0,
    spline_columns: Sequence[str],
    quantiles: Sequence[float] = (1.0 / 3.0, 2.0 / 3.0),
) -> FittedSplineCoxModel:
    frame = _validate_X(X, "spline_cox_fit")
    _validate_targets(targets, len(frame))
    if float(l1_ratio) != 0.0:
        raise ModelFitError("Spline Ridge Cox supports l1_ratio=0.0 only")
    spec = fit_spline_spec(frame, spline_columns, quantiles=quantiles)
    expanded = apply_spline_spec(frame, spec)
    model = fit_ridge_cox_numpy(
        expanded,
        targets,
        model_id=model_id,
        config_id=config_id,
        penalizer=penalizer,
        l1_ratio=0.0,
    )
    diagnostics = dict(model.diagnostics)
    diagnostics.update(
        {
            "library": "numpy_scipy_spline_cox",
            "model_variant": "spline_expanded_ridge_cox",
            "base_feature_count": len(spec.base_columns),
            "expanded_feature_count": len(spec.expanded_columns()),
            "spline_expanded": True,
            "spline_columns_used": [col for col, _k in spec.knots],
            "spline_knots": {col: list(k) for col, k in spec.knots},
            "spline_basis": "hinge_at_training_quantiles_plus_linear_base",
            "model_version": M6_MODEL_VERSION,
        }
    )
    fitted = FittedSplineCoxModel(
        config_id=config_id,
        feature_columns=tuple(str(c) for c in frame.columns),
        spline_spec=spec,
        model=model,
        diagnostics=diagnostics,
    )
    fitted.predict(frame)
    return fitted


# ---------------------------------------------------------------------------
# Pairwise survival ranking: linear, spline, and compact MLP
# ---------------------------------------------------------------------------


def pairwise_linear_objective_gradient(
    weights: np.ndarray,
    X: np.ndarray,
    a_idx: np.ndarray,
    b_idx: np.ndarray,
    l2: float,
) -> tuple[float, np.ndarray]:
    """Mean softplus(r_j-r_i) + 0.5*l2*||w||^2 and analytic gradient."""

    weights = np.asarray(weights, dtype=float)
    scores = X @ weights
    margins = scores[b_idx] - scores[a_idx]
    loss = float(np.mean(np.logaddexp(0.0, margins))) + 0.5 * float(l2) * float(
        weights @ weights
    )
    probs = expit(margins) / float(len(a_idx))
    accum_b = np.bincount(b_idx, weights=probs, minlength=X.shape[0])
    accum_a = np.bincount(a_idx, weights=probs, minlength=X.shape[0])
    gradient = X.T @ (accum_b - accum_a) + float(l2) * weights
    return loss, gradient


@dataclass
class FittedPairwiseRankingModel:
    config_id: str
    feature_columns: tuple[str, ...]
    coef_: pd.Series
    diagnostics: dict[str, Any]
    spline_spec: SplineSpec | None = None

    def predict(self, X: pd.DataFrame) -> np.ndarray:
        frame = _validate_X(X, "pairwise_ranking_predict")
        if tuple(str(c) for c in frame.columns) != self.feature_columns:
            raise ModelPredictionError("Pairwise ranking feature columns/order mismatch")
        expanded = (
            apply_spline_spec(frame, self.spline_spec)
            if self.spline_spec is not None
            else frame
        )
        values = expanded.to_numpy(dtype=float) @ self.coef_.to_numpy(dtype=float)
        values = np.asarray(values, dtype=float).reshape(-1)
        if not np.all(np.isfinite(values)):
            raise ModelPredictionError("Pairwise ranking produced non-finite risk scores")
        return values


def _prepare_ranking_training(
    X: pd.DataFrame,
    targets: SurvivalTargets,
    *,
    context: str,
) -> tuple[pd.DataFrame, np.ndarray, np.ndarray]:
    frame = _validate_X(X, context)
    _validate_targets(targets, len(frame))
    matrix = frame.to_numpy(dtype=float)
    if not np.all(np.isfinite(matrix)):
        raise ModelFitError("Ranking feature matrix contains non-finite values")
    a_idx, b_idx = build_comparable_pairs(targets.event, targets.time)
    if len(a_idx) == 0:
        raise ModelFitError("Ranking model requires at least one comparable training pair")
    return frame, a_idx, b_idx


def fit_pairwise_ranking_linear(
    X: pd.DataFrame,
    targets: SurvivalTargets,
    *,
    model_id: str,
    config_id: str,
    l2: float,
    spline_columns: Sequence[str] | None = None,
    spline_quantiles: Sequence[float] = (1.0 / 3.0, 2.0 / 3.0),
    max_iter: int = 400,
) -> FittedPairwiseRankingModel:
    frame, a_idx, b_idx = _prepare_ranking_training(
        X, targets, context="pairwise_ranking_linear_fit"
    )
    if not np.isfinite(float(l2)) or float(l2) < 0.0:
        raise ModelFitError("Pairwise ranking l2 must be finite non-negative")
    base_columns = tuple(str(c) for c in frame.columns)
    spec: SplineSpec | None = None
    fit_frame = frame
    if spline_columns:
        spec = fit_spline_spec(frame, spline_columns, quantiles=spline_quantiles)
        fit_frame = apply_spline_spec(frame, spec)
    matrix = fit_frame.to_numpy(dtype=float)
    d = matrix.shape[1]
    result = minimize(
        pairwise_linear_objective_gradient,
        np.zeros(d, dtype=float),
        args=(matrix, a_idx, b_idx, float(l2)),
        method="L-BFGS-B",
        jac=True,
        options={"maxiter": int(max_iter), "ftol": 1e-13, "gtol": 1e-8, "maxls": 50},
    )
    if not np.all(np.isfinite(result.x)) or not np.isfinite(float(result.fun)):
        raise ModelFitError("Pairwise linear ranking produced non-finite parameters")
    feature_columns = tuple(str(c) for c in fit_frame.columns)
    coef = pd.Series(result.x, index=feature_columns, name="coef")
    objective = pairwise_linear_objective_gradient(result.x, matrix, a_idx, b_idx, float(l2))
    if len(a_idx) < 10:
        raise ModelFitError("Too few comparable training pairs for ranking fit")
    converged = bool(result.success) and np.all(np.isfinite(objective[1]))
    if not converged:
        raise ModelFitError(
            f"Pairwise linear ranking did not converge: {result.message}"
        )
    diagnostics: dict[str, Any] = {
        "library": "numpy_scipy_pairwise_ranking",
        "library_version": M6_MODEL_VERSION,
        "objective": "mean softplus(r_j-r_i) over exact comparable pairs + 0.5*l2*||w||^2",
        "pair_construction": "all exact oracle-comparable training pairs; deterministic row-major order; no sampling",
        "n_pairs": int(len(a_idx)),
        "comparable_pair_count": int(len(a_idx)),
        "pair_weighting": "uniform_unweighted_official_metric_pairs",
        "l2": float(l2),
        "n_features": int(d),
        "n_base_features": len(base_columns),
        "n_rows": int(len(frame)),
        "iterations": int(getattr(result, "nit", 0)),
        "optimizer_success": bool(result.success),
        "optimizer_message": str(result.message)[:200],
        "objective_value": float(result.fun),
        "convergence_status": "converged",
        "prediction_scale": "linear risk score; higher = greater progression risk",
        "spline_expanded": spec is not None,
        "spline_columns_used": [col for col, _ in spec.knots] if spec is not None else [],
        "spline_knots": {col: list(k) for col, k in spec.knots} if spec is not None else {},
        "model_version": M6_MODEL_VERSION,
    }
    fitted = FittedPairwiseRankingModel(
        config_id=config_id,
        feature_columns=base_columns,
        coef_=coef,
        diagnostics=diagnostics,
        spline_spec=spec,
    )
    fitted.predict(frame)
    return fitted


@dataclass
class FittedPairwiseMLPRankingModel:
    config_id: str
    feature_columns: tuple[str, ...]
    W1_: np.ndarray
    b1_: np.ndarray
    v_: np.ndarray
    diagnostics: dict[str, Any]

    def predict(self, X: pd.DataFrame) -> np.ndarray:
        frame = _validate_X(X, "pairwise_mlp_predict")
        if tuple(str(c) for c in frame.columns) != self.feature_columns:
            raise ModelPredictionError("Pairwise MLP feature columns/order mismatch")
        hidden = np.tanh(frame.to_numpy(dtype=float) @ self.W1_ + self.b1_)
        values = np.asarray(hidden @ self.v_, dtype=float).reshape(-1)
        if not np.all(np.isfinite(values)):
            raise ModelPredictionError("Pairwise MLP produced non-finite risk scores")
        return values


def _mlp_unpack(
    params: np.ndarray, d: int, hidden: int
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    w_len = d * hidden
    W1 = params[:w_len].reshape(d, hidden)
    b1 = params[w_len : w_len + hidden]
    v = params[w_len + hidden :]
    return W1, b1, v


def pairwise_mlp_objective_gradient(
    params: np.ndarray,
    X: np.ndarray,
    a_idx: np.ndarray,
    b_idx: np.ndarray,
    hidden: int,
    l2: float,
) -> tuple[float, np.ndarray]:
    n, d = X.shape
    W1, b1, v = _mlp_unpack(params, d, hidden)
    H = np.tanh(X @ W1 + b1)
    scores = H @ v
    margins = scores[b_idx] - scores[a_idx]
    loss = float(np.mean(np.logaddexp(0.0, margins))) + 0.5 * float(l2) * float(
        params @ params
    )
    probs = expit(margins) / float(len(a_idx))
    accum_b = np.bincount(b_idx, weights=probs, minlength=n)
    accum_a = np.bincount(a_idx, weights=probs, minlength=n)
    g_scores = accum_b - accum_a
    g_v = H.T @ g_scores + float(l2) * v
    g_H = np.outer(g_scores, v) * (1.0 - H * H)
    g_W1 = X.T @ g_H + float(l2) * W1
    g_b1 = g_H.sum(axis=0) + float(l2) * b1
    gradient = np.concatenate([g_W1.reshape(-1), g_b1, g_v])
    return loss, gradient


def fit_pairwise_ranking_mlp(
    X: pd.DataFrame,
    targets: SurvivalTargets,
    *,
    model_id: str,
    config_id: str,
    hidden_size: int,
    l2: float,
    seed: int = 0,
    max_iter: int = 500,
) -> FittedPairwiseMLPRankingModel:
    frame, a_idx, b_idx = _prepare_ranking_training(
        X, targets, context="pairwise_mlp_fit"
    )
    if hidden_size < 1 or hidden_size > 64:
        raise ModelFitError("Pairwise MLP hidden_size must be in [1, 64]")
    if not np.isfinite(float(l2)) or float(l2) < 0.0:
        raise ModelFitError("Pairwise MLP l2 must be finite non-negative")
    matrix = frame.to_numpy(dtype=float)
    d = matrix.shape[1]
    rng = np.random.default_rng(int(seed))
    W1_init = rng.normal(scale=1.0 / math.sqrt(max(d, 1)), size=(d, hidden_size))
    b1_init = np.zeros(hidden_size, dtype=float)
    v_init = rng.normal(scale=1.0 / math.sqrt(hidden_size), size=hidden_size)
    init = np.concatenate([W1_init.reshape(-1), b1_init, v_init])
    result = minimize(
        pairwise_mlp_objective_gradient,
        init,
        args=(matrix, a_idx, b_idx, int(hidden_size), float(l2)),
        method="L-BFGS-B",
        jac=True,
        options={"maxiter": int(max_iter), "ftol": 1e-11, "gtol": 1e-7, "maxls": 40},
    )
    if not np.all(np.isfinite(result.x)) or not np.isfinite(float(result.fun)):
        raise ModelFitError("Pairwise MLP produced non-finite parameters")
    # Accept convergence if optimizer reports success or final gradient norm is tiny.
    loss, grad = pairwise_mlp_objective_gradient(
        result.x, matrix, a_idx, b_idx, int(hidden_size), float(l2)
    )
    grad_norm = float(np.linalg.norm(grad))
    converged = bool(result.success) or grad_norm <= 1e-6
    if not converged:
        raise ModelFitError(f"Pairwise MLP did not converge: {result.message}")
    W1, b1, v = _mlp_unpack(result.x, d, int(hidden_size))
    feature_columns = tuple(str(c) for c in frame.columns)
    # Reject the degenerate all-zero saddle solution (tanh network collapsed to zero score).
    if float(np.max(np.abs(v))) < 1e-10 or float(np.max(np.abs(W1))) < 1e-10:
        raise ModelFitError("Pairwise MLP converged to degenerate zero-weight solution")
    test_scores = np.tanh(matrix @ W1 + b1) @ v
    if float(np.std(test_scores)) < 1e-12:
        raise ModelFitError("Pairwise MLP produced constant degenerate risk scores")
    diagnostics = {
        "library": "numpy_scipy_pairwise_ranking_mlp",
        "library_version": M6_MODEL_VERSION,
        "objective": "one-hidden-layer tanh pairwise ranking mean softplus(r_j-r_i) + 0.5*l2*||params||^2",
        "pair_construction": "all exact oracle-comparable training pairs; deterministic row-major order; no sampling",
        "n_pairs": int(len(a_idx)),
        "pair_weighting": "uniform_unweighted_official_metric_pairs",
        "hidden_size": int(hidden_size),
        "l2": float(l2),
        "seed": int(seed),
        "n_features": int(d),
        "n_rows": int(len(frame)),
        "iterations": int(getattr(result, "nit", 0)),
        "optimizer_success": bool(result.success),
        "optimizer_message": str(result.message)[:200],
        "objective_value": float(loss),
        "gradient_norm": grad_norm,
        "convergence_status": "converged",
        "prediction_scale": "compact nonlinear risk score; higher = greater progression risk",
        "model_version": M6_MODEL_VERSION,
    }
    fitted = FittedPairwiseMLPRankingModel(
        config_id=config_id,
        feature_columns=feature_columns,
        W1_=W1,
        b1_=b1,
        v_=v,
        diagnostics=diagnostics,
    )
    fitted.predict(frame)
    return fitted


# ---------------------------------------------------------------------------
# Parametric lognormal AFT
# ---------------------------------------------------------------------------


def lognormal_aft_objective_gradient(
    params: np.ndarray,
    X: np.ndarray,
    log_time: np.ndarray,
    event: np.ndarray,
    penalizer: float,
) -> tuple[float, np.ndarray]:
    alpha = float(params[0])
    beta = params[1:-1]
    log_sigma = float(params[-1])
    sigma = math.exp(log_sigma)
    mu = alpha + X @ beta
    z = (log_time - mu) / sigma
    ev = event.astype(bool)
    n = len(log_time)
    ll = 0.0
    grad_mu = np.zeros(n, dtype=float)
    grad_log_sigma = 0.0
    if np.any(ev):
        z_ev = z[ev]
        ll += float(np.sum(-0.5 * z_ev * z_ev - log_sigma - 0.5 * math.log(2.0 * math.pi)))
        grad_mu[ev] += z_ev / sigma
        grad_log_sigma += float(np.sum(-1.0 + z_ev * z_ev))
    if np.any(~ev):
        z_c = z[~ev]
        log_sf = norm.logsf(z_c)
        ll += float(np.sum(log_sf))
        hazard = np.exp(norm.logpdf(z_c) - log_sf)  # phi(z)/sf(z), stable positive
        grad_mu[~ev] += hazard / sigma
        # d log sf / d log_sigma: d/dz log sf = -h; dz/dlog_sigma = -z => h*z
        grad_log_sigma += float(np.sum(hazard * z_c))
    nll = -ll + 0.5 * float(penalizer) * float(beta @ beta)
    grad_alpha = -float(np.sum(grad_mu))
    grad_beta = -(X.T @ grad_mu) + float(penalizer) * beta
    grad_log_sigma = -grad_log_sigma
    return float(nll), np.concatenate(
        [np.array([grad_alpha]), grad_beta, np.array([grad_log_sigma])]
    )


@dataclass
class FittedLognormalAFTModel:
    config_id: str
    feature_columns: tuple[str, ...]
    alpha_: float
    beta_: pd.Series
    sigma_: float
    diagnostics: dict[str, Any]

    def predict(self, X: pd.DataFrame) -> np.ndarray:
        frame = _validate_X(X, "lognormal_aft_predict")
        if tuple(str(c) for c in frame.columns) != self.feature_columns:
            raise ModelPredictionError("Lognormal AFT feature columns/order mismatch")
        log_time = self.alpha_ + frame.to_numpy(dtype=float) @ self.beta_.to_numpy(dtype=float)
        risk = -np.asarray(log_time, dtype=float).reshape(-1)
        if not np.all(np.isfinite(risk)):
            raise ModelPredictionError("Lognormal AFT produced non-finite risk scores")
        return risk


def fit_lognormal_aft(
    X: pd.DataFrame,
    targets: SurvivalTargets,
    *,
    model_id: str,
    config_id: str,
    penalizer: float,
    offset_days: float = POST_LANDMARK_OFFSET_DAYS,
    max_iter: int = 400,
) -> FittedLognormalAFTModel:
    frame = _validate_X(X, "lognormal_aft_fit")
    _validate_targets(targets, len(frame))
    if not np.isfinite(float(penalizer)) or float(penalizer) < 0.0:
        raise ModelFitError("Lognormal AFT penalizer must be finite non-negative")
    tau = np.asarray(targets.time, dtype=float) - float(offset_days)
    if np.any(tau <= 0.0) or not np.all(np.isfinite(tau)):
        raise ModelFitError("Post-landmark survival times must be finite and > 0")
    log_time = np.log(tau)
    event = np.asarray(targets.event, dtype=int)
    matrix = frame.to_numpy(dtype=float)
    init = np.concatenate(
        [
            np.array([float(np.mean(log_time))]),
            np.zeros(matrix.shape[1], dtype=float),
            np.array([float(np.log(max(np.std(log_time), 1e-3)))]),
        ]
    )
    bounds = [(None, None)] * (matrix.shape[1] + 1) + [(-4.0, 3.0)]
    result = minimize(
        lognormal_aft_objective_gradient,
        init,
        args=(matrix, log_time, event, float(penalizer)),
        method="L-BFGS-B",
        jac=True,
        bounds=bounds,
        options={"maxiter": int(max_iter), "ftol": 1e-12, "gtol": 1e-8, "maxls": 50},
    )
    if not np.all(np.isfinite(result.x)) or not np.isfinite(float(result.fun)):
        raise ModelFitError("Lognormal AFT produced non-finite parameters")
    nll, grad = lognormal_aft_objective_gradient(
        result.x, matrix, log_time, event, float(penalizer)
    )
    grad_norm = float(np.linalg.norm(grad))
    if not (bool(result.success) or grad_norm <= 1e-5):
        raise ModelFitError(f"Lognormal AFT did not converge: {result.message}")
    alpha = float(result.x[0])
    beta = result.x[1:-1]
    sigma = math.exp(float(result.x[-1]))
    feature_columns = tuple(str(c) for c in frame.columns)
    diagnostics = {
        "library": "numpy_scipy_lognormal_aft",
        "library_version": M6_MODEL_VERSION,
        "objective": "right-censored lognormal AFT negative log-likelihood (events pdf, censored survival) + 0.5*penalizer*||beta||^2",
        "censoring_handling": "event=1 uses density; event=0 uses survival function; no event labels after censoring",
        "time_transform": f"tau = PROGRESSDAY - {offset_days:g}; log(tau) modeled; finite positive tau required",
        "time_offset_days": float(offset_days),
        "penalizer": float(penalizer),
        "sigma": float(sigma),
        "n_events": int(np.sum(event == 1)),
        "n_censored": int(np.sum(event == 0)),
        "n_features": int(matrix.shape[1]),
        "n_rows": int(len(frame)),
        "iterations": int(getattr(result, "nit", 0)),
        "optimizer_success": bool(result.success),
        "optimizer_message": str(result.message)[:200],
        "objective_value": float(nll),
        "gradient_norm": grad_norm,
        "convergence_status": "converged",
        "prediction_scale": "negative predicted log survival time; higher = greater progression risk",
        "model_version": M6_MODEL_VERSION,
    }
    fitted = FittedLognormalAFTModel(
        config_id=config_id,
        feature_columns=feature_columns,
        alpha_=alpha,
        beta_=pd.Series(beta, index=feature_columns, name="beta"),
        sigma_=sigma,
        diagnostics=diagnostics,
    )
    fitted.predict(frame)
    return fitted


# ---------------------------------------------------------------------------
# Piecewise exponential survival model with RMST risk score
# ---------------------------------------------------------------------------


def _pwe_structure(
    tau: np.ndarray,
    event: np.ndarray,
    cutoff_days: Sequence[float],
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    cutoffs = np.asarray([float(v) for v in cutoff_days], dtype=float)
    if cutoffs.size == 0 or np.any(np.diff(cutoffs) <= 0.0):
        raise ModelFitError("PWE cutoff days must be strictly increasing non-empty")
    n = len(tau)
    k = cutoffs.size + 1
    bounds = np.concatenate([[0.0], cutoffs, [np.inf]])
    exposures = np.zeros((n, k), dtype=float)
    for j in range(k):
        lower = bounds[j]
        upper = bounds[j + 1]
        exposures[:, j] = np.maximum(0.0, np.minimum(tau, upper) - lower)
    event_idx = np.searchsorted(cutoffs, tau, side="left").astype(int)
    event_idx = np.clip(event_idx, 0, k - 1)
    return exposures, event_idx, bounds


def piecewise_exponential_objective_gradient(
    theta: np.ndarray,
    X: np.ndarray,
    X_tv: np.ndarray | None,
    exposures: np.ndarray,
    event_flags: np.ndarray,
    event_idx: np.ndarray,
    penalizer: float,
    late_interval_start: int,
) -> tuple[float, np.ndarray]:
    n, d = X.shape
    k = exposures.shape[1]
    alpha = theta[:k]
    beta = theta[k : k + d]
    gamma = theta[k + d :] if X_tv is not None else np.zeros(0, dtype=float)
    xb = X @ beta
    eta = alpha[None, :] + xb[:, None]
    tv_present = X_tv is not None and X_tv.shape[1] > 0
    if tv_present:
        xg = X_tv @ gamma
        eta[:, int(late_interval_start) :] += xg[:, None]
    eta_clipped = np.clip(eta, -30.0, 30.0)
    rates = np.exp(eta_clipped)
    exposure_loss = float(np.sum(exposures * rates))
    event_rows = np.flatnonzero(event_flags == 1)
    event_counts = np.bincount(event_idx[event_rows], minlength=k).astype(float)
    event_eta = float(np.sum(eta[event_rows, event_idx[event_rows]]))
    ll = event_eta - exposure_loss - 0.5 * float(penalizer) * float(
        beta @ beta + (gamma @ gamma if tv_present else 0.0)
    )
    nll = -ll
    weighted_exposure = exposures * rates
    grad_alpha = -event_counts + weighted_exposure.sum(axis=0)
    grad_beta = -X[event_rows].sum(axis=0) + X.T @ weighted_exposure.sum(axis=1)
    grad_beta += float(penalizer) * beta
    if tv_present:
        late = int(late_interval_start)
        late_weight = weighted_exposure[:, late:].sum(axis=1)
        late_event_rows = event_rows[event_idx[event_rows] >= late]
        grad_gamma = (
            -X_tv[late_event_rows].sum(axis=0)
            + X_tv.T @ late_weight
            + float(penalizer) * gamma
        )
        grad = np.concatenate([grad_alpha, grad_beta, grad_gamma])
    else:
        grad = np.concatenate([grad_alpha, grad_beta])
    return float(nll), grad


@dataclass
class FittedPiecewiseExponentialModel:
    config_id: str
    feature_columns: tuple[str, ...]
    time_varying_columns: tuple[str, ...]
    cutoff_days: tuple[float, ...]
    alpha_: np.ndarray
    beta_: pd.Series
    gamma_: pd.Series | None
    late_interval_start: int
    horizon_days: float
    offset_days: float
    diagnostics: dict[str, Any]

    def _rates(self, frame: pd.DataFrame) -> np.ndarray:
        xb = frame.to_numpy(dtype=float) @ self.beta_.to_numpy(dtype=float)
        eta = self.alpha_[None, :] + xb[:, None]
        if self.gamma_ is not None and len(self.time_varying_columns) > 0:
            tv = frame.loc[:, list(self.time_varying_columns)].to_numpy(dtype=float)
            xg = tv @ self.gamma_.to_numpy(dtype=float)
            eta[:, int(self.late_interval_start) :] += xg[:, None]
        return np.exp(np.clip(eta, -30.0, 30.0))

    def predict(self, X: pd.DataFrame) -> np.ndarray:
        frame = _validate_X(X, "pwe_predict")
        if tuple(str(c) for c in frame.columns) != self.feature_columns:
            raise ModelPredictionError("PWE feature columns/order mismatch")
        rates = self._rates(frame)
        bounds = np.concatenate([[0.0], np.asarray(self.cutoff_days, dtype=float), [np.inf]])
        n = len(frame)
        survival = np.ones(n, dtype=float)
        rmst = np.zeros(n, dtype=float)
        for j in range(rates.shape[1]):
            lower = float(bounds[j])
            upper = float(bounds[j + 1])
            end = min(float(self.horizon_days), upper)
            duration = end - lower
            if duration <= 0.0:
                continue
            rate = rates[:, j]
            small = rate * duration < 1e-8
            integral = np.where(
                small,
                survival * duration,
                survival * (-np.expm1(-rate * duration)) / np.where(small, 1.0, rate),
            )
            rmst += integral
            survival = survival * np.exp(-rate * duration)
        risk = -rmst
        if not np.all(np.isfinite(risk)):
            raise ModelPredictionError("PWE produced non-finite RMST risk scores")
        return risk


def fit_piecewise_exponential(
    X: pd.DataFrame,
    targets: SurvivalTargets,
    *,
    model_id: str,
    config_id: str,
    penalizer: float,
    cutoff_days: Sequence[float],
    horizon_days: float,
    time_varying_columns: Sequence[str] | None = None,
    late_interval_start: int = 2,
    offset_days: float = POST_LANDMARK_OFFSET_DAYS,
    max_iter: int = 300,
) -> FittedPiecewiseExponentialModel:
    frame = _validate_X(X, "pwe_fit")
    _validate_targets(targets, len(frame))
    if not np.isfinite(float(penalizer)) or float(penalizer) < 0.0:
        raise ModelFitError("PWE penalizer must be finite non-negative")
    if not np.isfinite(float(horizon_days)) or float(horizon_days) <= 0.0:
        raise ModelFitError("PWE RMST horizon must be finite positive")
    tau = np.asarray(targets.time, dtype=float) - float(offset_days)
    if np.any(tau <= 0.0) or not np.all(np.isfinite(tau)):
        raise ModelFitError("Post-landmark survival times must be finite and > 0")
    event = np.asarray(targets.event, dtype=int)
    cutoffs = [float(c) for c in cutoff_days]
    exposures, event_idx, _bounds = _pwe_structure(tau, event, cutoffs)
    k = len(cutoffs) + 1
    matrix = frame.to_numpy(dtype=float)
    d = matrix.shape[1]
    tv_columns: list[str] = []
    X_tv: np.ndarray | None = None
    if time_varying_columns:
        tv_columns = [str(c) for c in time_varying_columns if str(c) in frame.columns]
        if tv_columns:
            X_tv = frame.loc[:, tv_columns].to_numpy(dtype=float)
    late = int(late_interval_start)
    if late < 0 or late >= k:
        raise ModelFitError("PWE late_interval_start must refer to a valid interval")
    event_counts = np.bincount(event_idx[event == 1], minlength=k).astype(float)
    total_exposure = exposures.sum(axis=0)
    init_alpha = np.log(np.maximum(event_counts, 1.0) / np.maximum(total_exposure, 1.0))
    init = np.concatenate(
        [
            init_alpha,
            np.zeros(d, dtype=float),
            np.zeros(X_tv.shape[1] if X_tv is not None else 0, dtype=float),
        ]
    )
    result = minimize(
        piecewise_exponential_objective_gradient,
        init,
        args=(matrix, X_tv, exposures, event, event_idx, float(penalizer), late),
        method="L-BFGS-B",
        jac=True,
        options={"maxiter": int(max_iter), "ftol": 1e-12, "gtol": 1e-8, "maxls": 50},
    )
    if not np.all(np.isfinite(result.x)) or not np.isfinite(float(result.fun)):
        raise ModelFitError("PWE produced non-finite parameters")
    nll, grad = piecewise_exponential_objective_gradient(
        result.x, matrix, X_tv, exposures, event, event_idx, float(penalizer), late
    )
    grad_norm = float(np.linalg.norm(grad))
    if not (bool(result.success) or grad_norm <= 1e-5):
        raise ModelFitError(f"PWE did not converge: {result.message}")
    alpha = result.x[:k]
    beta = result.x[k : k + d]
    gamma = result.x[k + d :] if X_tv is not None else None
    feature_columns = tuple(str(c) for c in frame.columns)
    diagnostics = {
        "library": "numpy_scipy_piecewise_exponential",
        "library_version": M6_MODEL_VERSION,
        "objective": "right-censored piecewise-constant hazard Poisson likelihood: event hazard minus cumulative exposure hazard + 0.5*penalizer*(||beta||^2+||gamma||^2)",
        "censoring_handling": "event hazard added only for observed events; censored patients contribute exposure only up to observed time; no post-censoring event labels",
        "time_transform": f"tau = PROGRESSDAY - {offset_days:g}",
        "time_offset_days": float(offset_days),
        "interval_cutoff_days": [float(c) for c in cutoffs],
        "n_intervals": int(k),
        "events_per_interval": [int(v) for v in event_counts],
        "exposure_days_per_interval": [float(v) for v in total_exposure],
        "time_varying_columns": tv_columns,
        "late_interval_start": late,
        "rmst_horizon_days": float(horizon_days),
        "risk_orientation": "negative restricted mean survival time over horizon; higher = greater risk / shorter expected survival",
        "penalizer": float(penalizer),
        "n_features": int(d),
        "n_rows": int(len(frame)),
        "iterations": int(getattr(result, "nit", 0)),
        "optimizer_success": bool(result.success),
        "optimizer_message": str(result.message)[:200],
        "objective_value": float(nll),
        "gradient_norm": grad_norm,
        "convergence_status": "converged",
        "prediction_scale": "negative RMST over prespecified horizon; higher = greater progression risk",
        "model_version": M6_MODEL_VERSION,
    }
    fitted = FittedPiecewiseExponentialModel(
        config_id=config_id,
        feature_columns=feature_columns,
        time_varying_columns=tuple(tv_columns),
        cutoff_days=tuple(cutoffs),
        alpha_=alpha,
        beta_=pd.Series(beta, index=feature_columns, name="beta"),
        gamma_=pd.Series(gamma, index=tv_columns, name="gamma") if gamma is not None else None,
        late_interval_start=late,
        horizon_days=float(horizon_days),
        offset_days=float(offset_days),
        diagnostics=diagnostics,
    )
    fitted.predict(frame)
    return fitted


# ---------------------------------------------------------------------------
# XGBoost native AFT wrapper
# ---------------------------------------------------------------------------


@dataclass
class FittedXGBoostAFTModel:
    config_id: str
    feature_columns: tuple[str, ...]
    booster: Any
    diagnostics: dict[str, Any]

    def predict(self, X: pd.DataFrame) -> np.ndarray:
        import xgboost as xgb

        frame = _validate_X(X, "xgboost_aft_predict")
        if tuple(str(c) for c in frame.columns) != self.feature_columns:
            raise ModelPredictionError("XGBoost AFT feature columns/order mismatch")
        dmat = xgb.DMatrix(
            frame.to_numpy(dtype=float),
            feature_names=list(frame.columns),
        )
        try:
            predicted_time = np.asarray(self.booster.predict(dmat), dtype=float).reshape(-1)
        except Exception as exc:
            raise ModelPredictionError(
                f"XGBoost AFT prediction failed ({type(exc).__name__})"
            ) from exc
        if len(predicted_time) != len(frame):
            raise ModelPredictionError("XGBoost AFT prediction length mismatch")
        # Native AFT predicts survival time; higher risk means shorter predicted time.
        risk = -predicted_time
        if not np.all(np.isfinite(risk)):
            raise ModelPredictionError("XGBoost AFT produced non-finite risk scores")
        return risk


def fit_xgboost_aft_model(
    X_train: pd.DataFrame,
    targets: SurvivalTargets,
    *,
    model_id: str,
    config_id: str,
    params: Mapping[str, Any],
    offset_days: float = POST_LANDMARK_OFFSET_DAYS,
) -> FittedXGBoostAFTModel:
    import xgboost as xgb

    frame = _validate_X(X_train, "xgboost_aft_fit")
    _validate_targets(targets, len(frame))
    tau = np.asarray(targets.time, dtype=float) - float(offset_days)
    if np.any(tau <= 0.0) or not np.all(np.isfinite(tau)):
        raise ModelFitError("XGBoost AFT post-landmark times must be finite and > 0")
    event = np.asarray(targets.event, dtype=int)
    num_boost_round = int(params.get("num_boost_round", 100))
    distribution = str(params.get("aft_loss_distribution", "normal"))
    scale = float(params.get("aft_loss_distribution_scale", 1.0))
    if num_boost_round <= 0 or scale <= 0.0:
        raise ModelFitError("Invalid XGBoost AFT rounds/scale")
    raw_params = {
        "objective": "survival:aft",
        "eval_metric": "aft-nloglik",
        "aft_loss_distribution": distribution,
        "aft_loss_distribution_scale": scale,
        "tree_method": str(params.get("tree_method", "hist")),
        "device": str(params.get("device", "cpu")),
        "seed": int(params.get("seed", 0)),
        "nthread": int(params.get("nthread", 2)),
        "verbosity": 0,
        "max_depth": int(params["max_depth"]),
        "eta": float(params["eta"]),
        "min_child_weight": float(params.get("min_child_weight", 5.0)),
        "subsample": float(params.get("subsample", 1.0)),
        "colsample_bytree": float(params.get("colsample_bytree", 1.0)),
        "reg_lambda": float(params.get("reg_lambda", 1.0)),
        "reg_alpha": float(params.get("reg_alpha", 0.0)),
    }
    dmat = xgb.DMatrix(
        frame.to_numpy(dtype=float),
        feature_names=list(frame.columns),
    )
    lower = tau.astype(float)
    upper = np.where(event == 1, tau, np.inf).astype(float)
    dmat.set_float_info("label_lower_bound", lower)
    dmat.set_float_info("label_upper_bound", upper)
    caught: list[warnings.WarningMessage] = []
    try:
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            booster = xgb.train(
                raw_params,
                dmat,
                num_boost_round=num_boost_round,
                verbose_eval=False,
            )
    except Exception as exc:
        raise ModelFitError(
            f"{model_id}/{config_id}: XGBoost AFT fit failed ({type(exc).__name__}: {str(exc)[:200]})"
        ) from exc
    try:
        build_info = xgb.build_info()
    except Exception:
        build_info = {}
    diagnostics = {
        "library": "xgboost-cpu",
        "library_version": str(xgb.__version__),
        "objective": "survival:aft",
        "aft_loss_distribution": distribution,
        "aft_loss_distribution_scale": scale,
        "censoring_handling": "event: label_lower_bound=label_upper_bound=tau; right-censored: label_lower_bound=tau, label_upper_bound=+inf",
        "label_bound_convention": "lower=observed follow-up tau; upper=tau for events and +inf for right-censored",
        "time_transform": f"tau = PROGRESSDAY - {offset_days:g}",
        "time_offset_days": float(offset_days),
        "prediction_semantics": "native AFT predicts survival time; risk = negative predicted survival time; higher = greater progression risk",
        "num_boost_round": num_boost_round,
        "fixed_train_budget_no_early_stopping": True,
        "early_stopping_used": False,
        "tree_method": raw_params["tree_method"],
        "device": raw_params["device"],
        "build_use_cuda": bool(build_info.get("USE_CUDA", False)),
        "warnings": [
            {"type": type(item.message).__name__, "message": str(item.message)[:200]}
            for item in caught
        ],
        "convergence_status": "completed_fixed_rounds",
        "n_features": int(frame.shape[1]),
        "n_rows": int(len(frame)),
        "n_events": int(np.sum(event == 1)),
        "n_censored": int(np.sum(event == 0)),
        "model_params": {
            key: raw_params[key]
            for key in (
                "max_depth",
                "eta",
                "min_child_weight",
                "subsample",
                "colsample_bytree",
                "reg_lambda",
                "reg_alpha",
                "seed",
                "nthread",
            )
        },
        "wrapper_version": MODEL_WRAPPER_VERSION,
        "model_version": M6_MODEL_VERSION,
    }
    fitted = FittedXGBoostAFTModel(
        config_id=config_id,
        feature_columns=tuple(str(c) for c in frame.columns),
        booster=booster,
        diagnostics=diagnostics,
    )
    fitted.predict(frame)
    return fitted

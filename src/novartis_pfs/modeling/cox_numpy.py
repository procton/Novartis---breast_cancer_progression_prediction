"""Pure NumPy/SciPy Ridge Cox regression with Efron ties for K01 deployment.

This is an authoritative local implementation of the locked K01 Cox model
objective: Cox partial likelihood with Efron's tie approximation and an L2
ridge penalty (``penalizer``, ``l1_ratio=0.0``).  It requires only NumPy,
pandas and SciPy (no lifelines/autograd-gamma dependency).

The optimization follows the same Newton-Raphson scheme and covariate
normalization convention as the previously verified Cox fitter so that the
locked K01 model can run unchanged in Kaggle environments where lifelines is
not installed.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np
import pandas as pd
from scipy.linalg import solve as _scipy_solve

from .models import (
    MODEL_WRAPPER_VERSION,
    FittedCoxModel,
    ModelFitError,
    ModelPredictionError,
    _validate_X,
    _validate_targets,
)
from .types import SurvivalTargets

NUMPY_COX_SOLVER_VERSION = "numpy-scipy-efron-cox-v1"
_DEFAULT_STEP_SIZE = 0.95
_DEFAULT_PRECISION = 1e-7
_DEFAULT_R_PRECISION = 1e-9
_DEFAULT_MAX_STEPS = 500


class _StepSizer:
    """Lifelines-compatible adaptive Newton step sizing."""

    def __init__(self, initial_step_size: float) -> None:
        self.initial_step_size = float(initial_step_size)
        self.step_size = float(initial_step_size)
        self.temper_back_up = False
        self.norm_of_deltas: list[float] = []

    def update(self, norm_of_delta: float) -> "_StepSizer":
        scale = 1.3
        lookback = 3
        self.norm_of_deltas.append(float(norm_of_delta))
        if self.temper_back_up:
            self.step_size = min(self.step_size * scale, self.initial_step_size)
        if norm_of_delta >= 15.0:
            self.step_size *= 0.1
            self.temper_back_up = True
        elif 15.0 > norm_of_delta > 5.0:
            self.step_size *= 0.25
            self.temper_back_up = True
        if len(self.norm_of_deltas) >= lookback:
            recent = self.norm_of_deltas[-lookback:]
            monotone = bool(np.all(np.diff(recent) < 0))
            if not monotone:
                self.step_size *= 0.98
            else:
                self.step_size = min(self.step_size * scale, 1.0)
        return self

    def next(self) -> float:
        return self.step_size


def _efron_values_batch(
    X_sorted: np.ndarray,
    time_sorted: np.ndarray,
    event_sorted: np.ndarray,
    beta: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, float]:
    """Return Hessian, gradient and Efron partial log-likelihood at beta."""

    n, d = X_sorted.shape
    hessian = np.zeros((d, d), dtype=float)
    gradient = np.zeros(d, dtype=float)
    log_lik = 0.0
    risk_phi = 0.0
    tie_phi = 0.0
    risk_phi_x = np.zeros(d, dtype=float)
    tie_phi_x = np.zeros(d, dtype=float)
    risk_phi_x_x = np.zeros((d, d), dtype=float)
    tie_phi_x_x = np.zeros((d, d), dtype=float)

    linear_predictor = X_sorted @ beta
    if not np.all(np.isfinite(linear_predictor)) or np.max(linear_predictor) > 709.0:
        raise ModelFitError("Cox linear predictor overflowed or is non-finite")
    scores = np.exp(linear_predictor)
    phi_x = scores[:, None] * X_sorted

    # Group boundaries by unique sorted times (ascending).
    unique_times, counts = np.unique(time_sorted, return_counts=True)
    pos = n
    for count in counts[::-1]:
        start = pos - int(count)
        X_at_t = X_sorted[start:pos]
        E_at_t = event_sorted[start:pos].astype(bool)
        tie_count = int(E_at_t.sum())
        risk_phi += float(scores[start:pos].sum())
        risk_phi_x += phi_x[start:pos].sum(axis=0)
        risk_phi_x_x += X_at_t.T @ phi_x[start:pos]
        if tie_count == 0:
            pos = start
            continue
        xi_deaths = X_at_t[-tie_count:]
        x_death_sum = xi_deaths.sum(axis=0)
        if tie_count > 1:
            phi_x_deaths = phi_x[start:pos][-tie_count:]
            tie_phi = float(scores[start:pos][-tie_count:].sum())
            tie_phi_x = phi_x_deaths.sum(axis=0)
            tie_phi_x_x = xi_deaths.T @ phi_x_deaths
            increasing = np.arange(tie_count, dtype=float) / float(tie_count)
            denominators = risk_phi - increasing * tie_phi
            if np.any(denominators <= 0.0) or not np.all(np.isfinite(denominators)):
                raise ModelFitError("Non-positive risk set denominator in Efron likelihood")
            inv_denom = 1.0 / denominators
            numer = risk_phi_x[None, :] - increasing[:, None] * tie_phi_x[None, :]
            summand = numer * inv_denom[:, None]
            a1 = (
                risk_phi_x_x * inv_denom.sum()
                - tie_phi_x_x * (increasing * inv_denom).sum()
            )
            a2 = summand.T @ summand
            gradient += x_death_sum - summand.sum(axis=0)
            log_lik += float(x_death_sum @ beta) + float(np.log(inv_denom).sum())
            hessian += a2 - a1
        else:
            if risk_phi <= 0.0 or not np.isfinite(risk_phi):
                raise ModelFitError("Non-positive risk set denominator in Efron likelihood")
            inv_denom = 1.0 / risk_phi
            summand = risk_phi_x * inv_denom
            gradient += x_death_sum - summand
            log_lik += float(x_death_sum @ beta) + float(np.log(inv_denom))
            hessian += np.outer(summand, summand) - risk_phi_x_x * inv_denom
        tie_phi = 0.0
        tie_phi_x = np.zeros(d, dtype=float)
        tie_phi_x_x = np.zeros((d, d), dtype=float)
        pos = start
    return hessian, gradient, float(log_lik)


def _fit_normalized_cox(
    X_norm: np.ndarray,
    time_sorted: np.ndarray,
    event_sorted: np.ndarray,
    *,
    penalizer: float,
    initial_point: np.ndarray | None = None,
    step_size: float = _DEFAULT_STEP_SIZE,
    precision: float = _DEFAULT_PRECISION,
    r_precision: float = _DEFAULT_R_PRECISION,
    max_steps: int = _DEFAULT_MAX_STEPS,
) -> tuple[np.ndarray, np.ndarray, float, bool, int, float]:
    n, d = X_norm.shape
    beta = (
        np.zeros(d, dtype=float)
        if initial_point is None
        else np.array(initial_point, dtype=float).reshape(d)
    )
    step_sizer = _StepSizer(step_size)
    current_step = step_sizer.next()
    delta = np.zeros(d, dtype=float)
    previous_ll = 0.0
    ll_ = 0.0
    hessian = np.zeros((d, d), dtype=float)
    success = False
    iteration = 0
    norm_delta = float("inf")
    while True:
        beta = beta + current_step * delta
        iteration += 1
        hessian, gradient, ll_ = _efron_values_batch(
            X_norm, time_sorted, event_sorted, beta
        )
        if not np.isfinite(ll_) or not np.all(np.isfinite(gradient)):
            raise ModelFitError("Non-finite Cox partial likelihood or gradient")
        if penalizer > 0.0:
            ll_ -= float(n) * penalizer * 0.5 * float(beta @ beta)
            gradient -= float(n) * penalizer * beta
            hessian[np.diag_indices(d)] -= float(n) * penalizer
        try:
            inv_h_dot_g = _scipy_solve(
                -hessian, gradient, assume_a="pos", check_finite=False
            )
        except Exception as exc:
            raise ModelFitError(
                f"Cox Hessian solve failed ({type(exc).__name__})"
            ) from exc
        delta = np.asarray(inv_h_dot_g, dtype=float)
        if np.any(np.isnan(delta)):
            raise ModelFitError("Cox Newton step contains NaN")
        norm_delta = float(np.linalg.norm(delta)) if delta.size else 0.0
        newton_decrement = float(gradient @ inv_h_dot_g) / 2.0
        if norm_delta < precision:
            success = True
            break
        if previous_ll != 0.0 and abs(ll_ - previous_ll) / (-previous_ll) < r_precision:
            success = True
            break
        if newton_decrement < precision:
            success = True
            break
        if iteration >= max_steps:
            break
        if current_step <= 0.00001:
            break
        if abs(ll_) < 0.0001 and norm_delta > 1.0:
            raise ModelFitError("Suspected complete separation in Cox fit")
        previous_ll = ll_
        current_step = step_sizer.update(norm_delta).next()
    if not success:
        raise ModelFitError(
            f"Cox-Newton-Raphson did not converge within {iteration} iterations"
        )
    return beta, hessian, ll_, success, iteration, norm_delta


@dataclass
class _PureNumpyCoxEstimator:
    feature_columns: tuple[str, ...]
    params_: pd.Series
    _norm_mean: pd.Series
    _norm_std: pd.Series
    log_likelihood_: float

    def predict_log_partial_hazard(self, X: pd.DataFrame) -> pd.Series:
        frame = _validate_X(X, "cox_predict")
        if tuple(frame.columns) != self.feature_columns:
            raise ModelPredictionError("COX prediction feature columns/order mismatch")
        centered = frame.to_numpy(dtype=float) - self._norm_mean.to_numpy(dtype=float)
        values = centered @ self.params_.to_numpy(dtype=float)
        values = np.asarray(values, dtype=float).reshape(-1)
        if not np.all(np.isfinite(values)):
            raise ModelPredictionError("COX linear predictor contains non-finite values")
        return pd.Series(values, index=frame.index, name="log_partial_hazard")

    def predict_partial_hazard(self, X: pd.DataFrame) -> pd.Series:
        log_hazard = self.predict_log_partial_hazard(X)
        values = np.exp(log_hazard.to_numpy(dtype=float))
        if not np.all(np.isfinite(values)) or not np.all(values > 0):
            raise ModelPredictionError(
                "Cox produced non-finite or non-positive partial hazards"
            )
        return pd.Series(values, index=log_hazard.index, name="partial_hazard")


def fit_ridge_cox_numpy(
    X_train: pd.DataFrame,
    targets: SurvivalTargets,
    *,
    model_id: str,
    config_id: str,
    penalizer: float,
    l1_ratio: float = 0.0,
) -> FittedCoxModel:
    """Fit locked Ridge Cox (Efron ties, L2 penalty) without external survival libraries."""

    if not isinstance(penalizer, (int, float)) or isinstance(penalizer, bool):
        raise ModelFitError("penalizer must be finite numeric")
    penalizer = float(penalizer)
    if not np.isfinite(penalizer) or penalizer < 0.0:
        raise ModelFitError("Invalid Cox regularization parameters")
    if not np.isfinite(float(l1_ratio)) or float(l1_ratio) != 0.0:
        raise ModelFitError("Pure NumPy Ridge Cox supports l1_ratio=0.0 only")
    frame = _validate_X(X_train, "cox_fit")
    _validate_targets(targets, len(frame))
    if len(frame) < 2:
        raise ModelFitError("Ridge Cox fit requires at least two rows")
    feature_columns = tuple(str(column) for column in frame.columns)
    if not feature_columns:
        raise ModelFitError("Ridge Cox fit requires at least one feature")
    X_raw = frame.to_numpy(dtype=float)
    time = np.asarray(targets.time, dtype=float).reshape(-1)
    event = np.asarray(targets.event, dtype=int).reshape(-1)
    if len(time) != len(frame) or len(event) != len(frame):
        raise ModelFitError("Cox input/target length mismatch")
    if not np.all(np.isfinite(X_raw)) or not np.all(np.isfinite(time)):
        raise ModelFitError("Cox input/time contains non-finite values")
    if not np.all(np.isin(event, [0, 1])):
        raise ModelFitError("Cox event indicator must contain only 0/1")
    mean = X_raw.mean(axis=0)
    std = X_raw.std(axis=0, ddof=1)
    if np.any(~np.isfinite(std)) or np.any(std <= 0.0):
        raise ModelFitError("Cox feature has zero or non-finite variance")
    X_norm = (X_raw - mean) / std
    # Same ordering convention as the reference Cox fitter: duration then event ascending.
    order = np.lexsort((event.astype(int), time))
    X_sorted = X_norm[order]
    time_sorted = time[order]
    event_sorted = event[order]
    beta_norm, hessian, log_lik, _success, iterations, _norm_delta = _fit_normalized_cox(
        X_sorted,
        time_sorted,
        event_sorted,
        penalizer=penalizer,
    )
    if not np.all(np.isfinite(beta_norm)):
        raise ModelFitError("Cox fit produced non-finite coefficients")
    if np.any(~np.isfinite(hessian)) or np.any(~np.isfinite(log_lik)):
        raise ModelFitError("Cox fit produced non-finite diagnostics")
    params = beta_norm / std
    params_series = pd.Series(params, index=pd.Index(feature_columns, name="covariate"), name="coef")
    estimator = _PureNumpyCoxEstimator(
        feature_columns=feature_columns,
        params_=params_series,
        _norm_mean=pd.Series(mean, index=feature_columns),
        _norm_std=pd.Series(std, index=feature_columns),
        log_likelihood_=float(log_lik),
    )
    active = int(np.sum(np.abs(params) > 1e-8))
    l1_norm = float(np.sum(np.abs(params)))
    l2_norm = float(np.sqrt(np.sum(params ** 2)))
    diagnostics = {
        "library": "numpy_scipy_efron",
        "library_version": NUMPY_COX_SOLVER_VERSION,
        "implementation_version": NUMPY_COX_SOLVER_VERSION,
        "objective": "Cox partial likelihood (Newton-Raphson, Efron ties, L2 ridge penalty)",
        "penalizer": penalizer,
        "l1_ratio": 0.0,
        "convergence_status": "converged",
        "iterations": int(iterations),
        "convergence_warnings": 0,
        "other_warnings": 0,
        "n_features": int(len(feature_columns)),
        "n_rows": int(len(frame)),
        "active_coefficients_abs_gt_1e-8": active,
        "coefficient_l1_norm": l1_norm,
        "coefficient_l2_norm": l2_norm,
        "log_likelihood": float(log_lik),
        "prediction_scale": "partial hazard exp((x - train_mean) @ coef); higher = greater progression risk",
        "wrapper_version": MODEL_WRAPPER_VERSION,
    }
    fitted = FittedCoxModel(
        config_id=config_id,
        estimator=estimator,
        feature_columns=feature_columns,
        diagnostics=diagnostics,
    )
    # Validate prediction path immediately; failure invalidates fit.
    fitted.predict(frame)
    return fitted

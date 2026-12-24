"""M8C prior-centered and soft directional-constraint Efron Cox extension.

This separate module preserves the accepted K01 ``cox_numpy.py`` file byte-unchanged.
It reuses the accepted Efron partial-likelihood evaluation and Newton machinery while
adding prior-centered weighted ridge regularization, soft directional violation
penalties and optional hard active-set directional constraints.
"""

from __future__ import annotations

from typing import Any, Mapping

import numpy as np
import pandas as pd
from scipy.linalg import solve as _scipy_solve

from .cox_numpy import (
    NUMPY_COX_SOLVER_VERSION,
    _DEFAULT_MAX_STEPS,
    _DEFAULT_PRECISION,
    _DEFAULT_R_PRECISION,
    _DEFAULT_STEP_SIZE,
    _PureNumpyCoxEstimator,
    _StepSizer,
    _efron_values_batch,
    _fit_normalized_cox,
)
from .models import (
    MODEL_WRAPPER_VERSION,
    FittedCoxModel,
    ModelFitError,
    ModelPredictionError,
    _validate_X,
    _validate_targets,
)
from .types import SurvivalTargets


# ---------------------------------------------------------------------------
# M8C clinical-prior and soft directional-constraint Efron Cox extension
# ---------------------------------------------------------------------------

NUMPY_COX_PRIOR_SOLVER_VERSION = "numpy-scipy-efron-prior-cox-v1"


def _build_regularization_vectors(
    feature_columns: tuple[str, ...],
    *,
    prior_center: Mapping[str, float] | None,
    prior_weights: Mapping[str, float] | None,
    directional_constraints: Mapping[str, float] | None,
    direction_penalty: float,
    hard_directional_constraints: Mapping[str, float] | None,
) -> dict[str, Any]:
    n_features = len(feature_columns)
    feature_index = {name: i for i, name in enumerate(feature_columns)}
    mu = np.zeros(n_features, dtype=float)
    weights = np.ones(n_features, dtype=float)
    if prior_center is not None:
        for name, value in prior_center.items():
            if name not in feature_index:
                raise ModelFitError(f"Prior center references unknown feature: {name}")
            val = float(value)
            if not np.isfinite(val):
                raise ModelFitError(f"Prior center for {name} is not finite")
            mu[feature_index[name]] = val
    if prior_weights is not None:
        for name, value in prior_weights.items():
            if name not in feature_index:
                raise ModelFitError(f"Prior weight references unknown feature: {name}")
            val = float(value)
            if not np.isfinite(val) or val < 0.0:
                raise ModelFitError(f"Prior weight for {name} must be finite and >= 0")
            weights[feature_index[name]] = val
    dir_sign = np.zeros(n_features, dtype=float)
    if directional_constraints is not None:
        for name, sign in directional_constraints.items():
            if name not in feature_index:
                raise ModelFitError(f"Directional constraint references unknown feature: {name}")
            s = float(sign)
            if s not in (-1.0, 1.0):
                raise ModelFitError(f"Directional constraint for {name} must be +1 or -1")
            dir_sign[feature_index[name]] = s
    hard_sign = np.zeros(n_features, dtype=float)
    if hard_directional_constraints is not None:
        for name, sign in hard_directional_constraints.items():
            if name not in feature_index:
                raise ModelFitError(f"Hard directional constraint references unknown feature: {name}")
            s = float(sign)
            if s not in (-1.0, 1.0):
                raise ModelFitError(f"Hard directional constraint for {name} must be +1 or -1")
            hard_sign[feature_index[name]] = s
    if not np.isfinite(float(direction_penalty)) or float(direction_penalty) < 0.0:
        raise ModelFitError("direction_penalty must be finite and >= 0")
    has_prior = bool(
        np.any(~np.isclose(mu, 0.0)) or np.any(~np.isclose(weights, 1.0))
    )
    has_direction = bool(np.any(dir_sign != 0.0) and float(direction_penalty) > 0.0)
    has_hard = bool(np.any(hard_sign != 0.0))
    return {
        "mu": mu,
        "weights": weights,
        "dir_sign": dir_sign,
        "direction_penalty": float(direction_penalty),
        "hard_sign": hard_sign,
        "has_prior": has_prior,
        "has_direction": has_direction,
        "has_hard": has_hard,
    }


def _regularized_penalty_terms(
    beta: np.ndarray,
    *,
    n: int,
    penalizer: float,
    mu: np.ndarray,
    weights: np.ndarray,
    dir_sign: np.ndarray,
    direction_penalty: float,
) -> tuple[float, np.ndarray, np.ndarray]:
    """Return (log-likelihood penalty to subtract, gradient to subtract, Hessian to subtract).

    The minimized objective is:
      negative_partial_log_likelihood
      + 0.5 * n * penalizer * sum_j w_j * (beta_j - mu_j)^2
      + 0.5 * n * direction_penalty * sum_j max(0, -sign_j * beta_j)^2

    With ``w=1, mu=0, direction_penalty=0`` the ridge term is exactly the
    accepted K01 solver's ``n * penalizer * 0.5 * beta @ beta`` term.
    """

    ridge_diff = beta - mu
    weighted = weights * ridge_diff
    penalty_ll = float(0.5 * n * penalizer * np.sum(weights * ridge_diff ** 2))
    grad_sub = float(n * penalizer) * weighted
    hess_sub = np.zeros((len(beta), len(beta)), dtype=float)
    diag = float(n * penalizer) * weights
    if np.any(dir_sign != 0.0) and direction_penalty > 0.0:
        violations = np.maximum(0.0, -dir_sign * beta)
        active = (violations > 0.0) & (dir_sign != 0.0)
        if np.any(active):
            penalty_ll += float(
                0.5 * n * direction_penalty * np.sum(violations ** 2)
            )
            # d penalty / d beta = -n*direction_penalty*sign*violation
            grad_sub = grad_sub - (
                float(n * direction_penalty) * dir_sign * violations
            )
            diag = diag + float(n * direction_penalty) * active.astype(float)
    hess_sub[np.diag_indices(len(beta))] = diag
    return penalty_ll, grad_sub, hess_sub


def _fit_normalized_cox_regularized(
    X_norm: np.ndarray,
    time_sorted: np.ndarray,
    event_sorted: np.ndarray,
    *,
    penalizer: float,
    mu: np.ndarray | None = None,
    prior_weights: np.ndarray | None = None,
    dir_sign: np.ndarray | None = None,
    direction_penalty: float = 0.0,
    hard_sign: np.ndarray | None = None,
    initial_point: np.ndarray | None = None,
    step_size: float = _DEFAULT_STEP_SIZE,
    precision: float = _DEFAULT_PRECISION,
    r_precision: float = _DEFAULT_R_PRECISION,
    max_steps: int = _DEFAULT_MAX_STEPS,
) -> tuple[np.ndarray, np.ndarray, float, bool, int, float]:
    n, d = X_norm.shape
    mu_v = np.zeros(d, dtype=float) if mu is None else np.asarray(mu, dtype=float).reshape(d)
    weights_v = (
        np.ones(d, dtype=float)
        if prior_weights is None
        else np.asarray(prior_weights, dtype=float).reshape(d)
    )
    dir_v = (
        np.zeros(d, dtype=float)
        if dir_sign is None
        else np.asarray(dir_sign, dtype=float).reshape(d)
    )
    hard_v = (
        np.zeros(d, dtype=float)
        if hard_sign is None
        else np.asarray(hard_sign, dtype=float).reshape(d)
    )
    zero_prior = bool(
        np.all(mu_v == 0.0)
        and np.all(weights_v == 1.0)
        and not (np.any(dir_v != 0.0) and direction_penalty > 0.0)
        and not np.any(hard_v != 0.0)
    )
    if zero_prior:
        # Exact bit-for-bit path through the accepted K01 solver arithmetic.
        beta, hessian, ll_, success, iteration, norm_delta = _fit_normalized_cox(
            X_norm,
            time_sorted,
            event_sorted,
            penalizer=penalizer,
            initial_point=initial_point,
            step_size=step_size,
            precision=precision,
            r_precision=r_precision,
            max_steps=max_steps,
        )
        return beta, hessian, ll_, success, iteration, norm_delta

    def solve_free(fixed_mask: np.ndarray, start_beta: np.ndarray) -> tuple[np.ndarray, np.ndarray, float, bool, int, float]:
        free = np.flatnonzero(~fixed_mask)
        beta_full = np.array(start_beta, dtype=float).reshape(d).copy()
        beta_full[fixed_mask] = 0.0
        if free.size == 0:
            hess0, grad0, ll_pl0 = _efron_values_batch(
                X_norm, time_sorted, event_sorted, beta_full
            )
            pen_ll, pen_grad, pen_hess = _regularized_penalty_terms(
                beta_full,
                n=n,
                penalizer=penalizer,
                mu=mu_v,
                weights=weights_v,
                dir_sign=dir_v,
                direction_penalty=direction_penalty,
            )
            full_ll = float(ll_pl0 - pen_ll)
            gradient = grad0 - pen_grad
            hessian_ll = hess0 - pen_hess
            if np.any(hard_v * beta_full < -1e-12):
                return beta_full, hessian_ll, full_ll, False, 0, float("inf")
            if np.any(np.abs(hard_v * beta_full) > 0.0):
                beta_full = np.where(hard_v != 0.0, 0.0, beta_full)
            return beta_full, hessian_ll, full_ll, True, 0, 0.0
        beta_free = beta_full[free].copy()
        step_sizer = _StepSizer(step_size)
        current_step = step_sizer.next()
        delta = np.zeros(free.size, dtype=float)
        previous_ll = 0.0
        success = False
        iteration = 0
        norm_delta = float("inf")
        while True:
            beta_free = beta_free + current_step * delta
            beta_full = np.zeros(d, dtype=float)
            beta_full[free] = beta_free
            hessian_ll_full, gradient_full, ll_pl = _efron_values_batch(
                X_norm, time_sorted, event_sorted, beta_full
            )
            if not np.isfinite(ll_pl) or not np.all(np.isfinite(gradient_full)):
                raise ModelFitError("Non-finite Cox partial likelihood or gradient")
            pen_ll, pen_grad, pen_hess = _regularized_penalty_terms(
                beta_full,
                n=n,
                penalizer=penalizer,
                mu=mu_v,
                weights=weights_v,
                dir_sign=dir_v,
                direction_penalty=direction_penalty,
            )
            ll_ = float(ll_pl - pen_ll)
            gradient_full = gradient_full - pen_grad
            hessian_ll_full = hessian_ll_full - pen_hess
            gradient = gradient_full[free]
            hessian = hessian_ll_full[np.ix_(free, free)]
            if not np.isfinite(ll_) or not np.all(np.isfinite(gradient)):
                raise ModelFitError("Non-finite regularized Cox objective or gradient")
            try:
                inv_h_dot_g = _scipy_solve(
                    -hessian, gradient, assume_a="pos", check_finite=False
                )
            except Exception as exc:
                raise ModelFitError(
                    f"Cox Hessian solve failed ({type(exc).__name__})"
                ) from exc
            iteration += 1
            delta = np.asarray(inv_h_dot_g, dtype=float)
            if np.any(np.isnan(delta)):
                raise ModelFitError("Cox Newton step contains NaN")
            norm_delta = float(np.linalg.norm(delta)) if delta.size else 0.0
            newton_decrement = float(gradient @ inv_h_dot_g) / 2.0
            if norm_delta < precision:
                success = True
                break
            if previous_ll != 0.0 and abs(ll_ - previous_ll) / max(1.0, abs(previous_ll)) < r_precision:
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
                raise ModelFitError("Suspected complete separation in regularized Cox fit")
            previous_ll = ll_
            current_step = step_sizer.update(norm_delta).next()
        beta_full = np.zeros(d, dtype=float)
        beta_full[free] = beta_free
        hessian_ll_full, gradient_full, ll_pl = _efron_values_batch(
            X_norm, time_sorted, event_sorted, beta_full
        )
        pen_ll, pen_grad, pen_hess = _regularized_penalty_terms(
            beta_full,
            n=n,
            penalizer=penalizer,
            mu=mu_v,
            weights=weights_v,
            dir_sign=dir_v,
            direction_penalty=direction_penalty,
        )
        full_ll = float(ll_pl - pen_ll)
        full_grad = gradient_full - pen_grad
        full_hess_ll = hessian_ll_full - pen_hess
        if not success:
            raise ModelFitError(
                f"Cox-Newton-Raphson did not converge within {iteration} iterations"
            )
        return beta_full, full_hess_ll, full_ll, success, iteration, norm_delta

    if not np.any(hard_v != 0.0):
        beta, hess_ll, ll_, success, iteration, norm_delta = solve_free(
            np.zeros(d, dtype=bool),
            np.zeros(d, dtype=float) if initial_point is None else np.asarray(initial_point, dtype=float),
        )
        return beta, hess_ll, ll_, success, iteration, norm_delta

    # Optional hard sign constraints via deterministic active-set at the zero boundary.
    fixed = np.zeros(d, dtype=bool)
    beta = np.zeros(d, dtype=float) if initial_point is None else np.asarray(initial_point, dtype=float).copy()
    total_iterations = 0
    for _outer in range(max(4, d + 2)):
        beta_sol, hess_ll, ll_, success, iteration, norm_delta = solve_free(fixed, beta)
        beta = beta_sol
        total_iterations += iteration
        violations = (hard_v != 0.0) & (~fixed) & (hard_v * beta < -1e-12)
        if np.any(violations):
            fixed = fixed | violations
            beta[violations] = 0.0
            continue
        # KKT release check for fixed variables: feasible direction increases objective.
        hess_ll_full, gradient_full, ll_pl = _efron_values_batch(
            X_norm, time_sorted, event_sorted, beta
        )
        pen_ll, pen_grad, pen_hess = _regularized_penalty_terms(
            beta,
            n=n,
            penalizer=penalizer,
            mu=mu_v,
            weights=weights_v,
            dir_sign=dir_v,
            direction_penalty=direction_penalty,
        )
        gradient_full = gradient_full - pen_grad
        release = fixed & (hard_v != 0.0) & (hard_v * gradient_full > 1e-9)
        if np.any(release):
            fixed = fixed & (~release)
            continue
        return beta, hess_ll, ll_, success, total_iterations, norm_delta
    raise ModelFitError("Hard directional active-set did not converge")


def regularized_cox_objective_gradient_hessian(
    X_norm: np.ndarray,
    time: np.ndarray,
    event: np.ndarray,
    beta: np.ndarray,
    *,
    penalizer: float,
    prior_center: np.ndarray | None = None,
    prior_weights: np.ndarray | None = None,
    directional_constraints: np.ndarray | None = None,
    direction_penalty: float = 0.0,
) -> tuple[float, np.ndarray, np.ndarray]:
    """Expose minimized objective/gradient/Hessian on already-normalized X."""

    X_arr = np.asarray(X_norm, dtype=float)
    if X_arr.ndim != 2:
        raise ModelFitError("X_norm must be 2D")
    n, d = X_arr.shape
    beta_v = np.asarray(beta, dtype=float).reshape(d)
    time_v = np.asarray(time, dtype=float).reshape(-1)
    event_v = np.asarray(event, dtype=int).reshape(-1)
    if len(time_v) != n or len(event_v) != n:
        raise ModelFitError("X/time/event length mismatch")
    mu_v = np.zeros(d, dtype=float) if prior_center is None else np.asarray(prior_center, dtype=float).reshape(d)
    weights_v = np.ones(d, dtype=float) if prior_weights is None else np.asarray(prior_weights, dtype=float).reshape(d)
    if np.any(weights_v < 0.0) or not np.all(np.isfinite(weights_v)):
        raise ModelFitError("Invalid prior weights")
    dir_v = np.zeros(d, dtype=float) if directional_constraints is None else np.asarray(directional_constraints, dtype=float).reshape(d)
    if np.any(~np.isin(dir_v, [-1.0, 0.0, 1.0])):
        raise ModelFitError("Directional constraint signs must be -1, 0 or +1")
    if not np.isfinite(float(penalizer)) or float(penalizer) < 0.0:
        raise ModelFitError("penalizer must be >= 0")
    if not np.isfinite(float(direction_penalty)) or float(direction_penalty) < 0.0:
        raise ModelFitError("direction_penalty must be >= 0")
    order = np.lexsort((event_v, time_v))
    hess_ll, grad_ll, ll_pl = _efron_values_batch(
        X_arr[order], time_v[order], event_v[order], beta_v
    )
    pen_ll, pen_grad, pen_hess = _regularized_penalty_terms(
        beta_v,
        n=n,
        penalizer=float(penalizer),
        mu=mu_v,
        weights=weights_v,
        dir_sign=dir_v,
        direction_penalty=float(direction_penalty),
    )
    objective = float(-(ll_pl - pen_ll))
    gradient = -(grad_ll - pen_grad)
    hessian = -(hess_ll - pen_hess)
    return objective, gradient, hessian


def fit_clinically_regularized_cox_numpy(
    X_train: pd.DataFrame,
    targets: SurvivalTargets,
    *,
    model_id: str,
    config_id: str,
    penalizer: float,
    l1_ratio: float = 0.0,
    prior_center: Mapping[str, float] | None = None,
    prior_weights: Mapping[str, float] | None = None,
    directional_constraints: Mapping[str, float] | None = None,
    direction_penalty: float = 0.0,
    hard_directional_constraints: Mapping[str, float] | None = None,
) -> FittedCoxModel:
    """Fit Efron Cox with prior-centered ridge and/or soft direction penalties.

    Priors and directional constraints are defined on coefficients in the
    fold-local training-standardized feature space. No external hazard ratios
    are imported; callers supply weak sign/magnitude priors explicitly.

    For exact parity with ``fit_ridge_cox_numpy`` when all prior centers are
    zero, all weights are one and no directional/hard constraints are active,
    the accepted solver path is invoked unchanged.
    """

    if not isinstance(penalizer, (int, float)) or isinstance(penalizer, bool):
        raise ModelFitError("penalizer must be finite numeric")
    penalizer = float(penalizer)
    if not np.isfinite(penalizer) or penalizer < 0.0:
        raise ModelFitError("Invalid Cox regularization parameters")
    if not np.isfinite(float(l1_ratio)) or float(l1_ratio) != 0.0:
        raise ModelFitError("Prior/directional Cox supports l1_ratio=0.0 only")
    frame = _validate_X(X_train, "cox_fit")
    _validate_targets(targets, len(frame))
    if len(frame) < 2:
        raise ModelFitError("Regularized Cox fit requires at least two rows")
    feature_columns = tuple(str(column) for column in frame.columns)
    if not feature_columns:
        raise ModelFitError("Regularized Cox fit requires at least one feature")
    reg = _build_regularization_vectors(
        feature_columns,
        prior_center=prior_center,
        prior_weights=prior_weights,
        directional_constraints=directional_constraints,
        direction_penalty=direction_penalty,
        hard_directional_constraints=hard_directional_constraints,
    )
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
    order = np.lexsort((event.astype(int), time))
    X_sorted = X_norm[order]
    time_sorted = time[order]
    event_sorted = event[order]
    beta_norm, hessian_ll, ll_total, _success, iterations, _norm_delta = (
        _fit_normalized_cox_regularized(
            X_sorted,
            time_sorted,
            event_sorted,
            penalizer=penalizer,
            mu=reg["mu"],
            prior_weights=reg["weights"],
            dir_sign=reg["dir_sign"],
            direction_penalty=reg["direction_penalty"],
            hard_sign=reg["hard_sign"] if reg["has_hard"] else None,
        )
    )
    if not np.all(np.isfinite(beta_norm)):
        raise ModelFitError("Regularized Cox fit produced non-finite coefficients")
    if np.any(~np.isfinite(hessian_ll)) or not np.isfinite(ll_total):
        raise ModelFitError("Regularized Cox fit produced non-finite diagnostics")
    # Keep parameterization of predictions identical to the K01 solver:
    # params are on raw input scale, while regularized beta is standardized.
    params = beta_norm / std
    params_series = pd.Series(
        params, index=pd.Index(feature_columns, name="covariate"), name="coef"
    )
    estimator = _PureNumpyCoxEstimator(
        feature_columns=feature_columns,
        params_=params_series,
        _norm_mean=pd.Series(mean, index=feature_columns),
        _norm_std=pd.Series(std, index=feature_columns),
        log_likelihood_=float(ll_total),
    )
    active = int(np.sum(np.abs(params) > 1e-8))
    l1_norm = float(np.sum(np.abs(params)))
    l2_norm = float(np.sqrt(np.sum(params ** 2)))
    n = len(frame)
    effective_ridge_lambda = float(0.5 * n * penalizer)
    effective_direction_lambda = float(
        0.5 * n * reg["direction_penalty"]
    )
    prior_records = {
        name: {
            "prior_center_standardized": float(reg["mu"][i]),
            "prior_weight": float(reg["weights"][i]),
            "directional_sign": float(reg["dir_sign"][i])
            if reg["dir_sign"][i] != 0.0
            else None,
            "hard_directional_sign": float(reg["hard_sign"][i])
            if reg["hard_sign"][i] != 0.0
            else None,
        }
        for i, name in enumerate(feature_columns)
        if (
            reg["mu"][i] != 0.0
            or reg["weights"][i] != 1.0
            or reg["dir_sign"][i] != 0.0
            or reg["hard_sign"][i] != 0.0
        )
    }
    diagnostics = {
        "library": "numpy_scipy_efron",
        "library_version": NUMPY_COX_PRIOR_SOLVER_VERSION,
        "implementation_version": NUMPY_COX_PRIOR_SOLVER_VERSION,
        "objective": (
            "Cox partial log-likelihood with Efron ties, prior-centered weighted "
            "ridge penalty and optional soft/hard directional directional penalty"
        ),
        "objective_formula": (
            "minimize -partial_log_likelihood(beta_norm) + "
            "0.5*n*penalizer*sum_j(w_j*(beta_j-mu_j)^2) + "
            "0.5*n*direction_penalty*sum_j max(0,-sign_j*beta_j)^2"
        ),
        "coefficient_space": "fold-local training-standardized features",
        "penalizer": penalizer,
        "ridge_lambda_effective": effective_ridge_lambda,
        "direction_penalty": float(reg["direction_penalty"]),
        "direction_lambda_effective": effective_direction_lambda,
        "l1_ratio": 0.0,
        "convergence_status": "converged",
        "iterations": int(iterations),
        "convergence_warnings": 0,
        "other_warnings": 0,
        "n_features": int(len(feature_columns)),
        "n_rows": int(n),
        "active_coefficients_abs_gt_1e-8": active,
        "coefficient_l1_norm": l1_norm,
        "coefficient_l2_norm": l2_norm,
        "log_likelihood_penalized": float(ll_total),
        "prior_center_standardized": {
            name: float(reg["mu"][i]) for i, name in enumerate(feature_columns)
        },
        "prior_weights": {
            name: float(reg["weights"][i]) for i, name in enumerate(feature_columns)
        },
        "directional_constraints": {
            name: float(reg["dir_sign"][i])
            for i, name in enumerate(feature_columns)
            if reg["dir_sign"][i] != 0.0
        },
        "hard_directional_constraints": {
            name: float(reg["hard_sign"][i])
            for i, name in enumerate(feature_columns)
            if reg["hard_sign"][i] != 0.0
        },
        "prior_records": prior_records,
        "standardized_beta": {
            name: float(beta_norm[i]) for i, name in enumerate(feature_columns)
        },
        "prediction_scale": "partial hazard exp((x - train_mean) @ coef); higher = greater progression risk",
        "wrapper_version": MODEL_WRAPPER_VERSION,
    }
    fitted = FittedCoxModel(
        config_id=config_id,
        estimator=estimator,
        feature_columns=feature_columns,
        diagnostics=diagnostics,
    )
    fitted.predict(frame)
    return fitted


def fit_prior_centered_ridge_cox_numpy(
    X_train: pd.DataFrame,
    targets: SurvivalTargets,
    *,
    model_id: str,
    config_id: str,
    penalizer: float,
    prior_center: Mapping[str, float] | None = None,
    prior_weights: Mapping[str, float] | None = None,
) -> FittedCoxModel:
    """Prior-centered Ridge Cox convenience wrapper (Efron ties)."""

    return fit_clinically_regularized_cox_numpy(
        X_train,
        targets,
        model_id=model_id,
        config_id=config_id,
        penalizer=penalizer,
        prior_center=prior_center,
        prior_weights=prior_weights,
    )


def fit_directional_constraint_cox_numpy(
    X_train: pd.DataFrame,
    targets: SurvivalTargets,
    *,
    model_id: str,
    config_id: str,
    penalizer: float,
    directional_constraints: Mapping[str, float] | None = None,
    direction_penalty: float = 0.1,
    hard_directional_constraints: Mapping[str, float] | None = None,
) -> FittedCoxModel:
    """Soft directional-constraint Cox convenience wrapper (optional hard constraints)."""

    return fit_clinically_regularized_cox_numpy(
        X_train,
        targets,
        model_id=model_id,
        config_id=config_id,
        penalizer=penalizer,
        directional_constraints=directional_constraints,
        direction_penalty=direction_penalty,
        hard_directional_constraints=hard_directional_constraints,
    )

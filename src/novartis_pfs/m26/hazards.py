"""Matched proportional and time-varying piecewise-exponential hazard models (M26)."""

from __future__ import annotations

import time
from dataclasses import dataclass
from typing import Any, Mapping, Sequence

import numpy as np
import pandas as pd
from scipy.optimize import minimize

from .config import (
    AXIS_NAMES,
    LAMBDA_BETA,
    LAMBDA_GAMMA,
    METASTATIC_SLOT_COLUMNS,
)
from .exposure import PiecewiseData

# Orthonormal zero-sum contrast basis for the three intervals:
# columns are orthogonal to (1,1,1) and orthonormal.
CONTRAST_BASIS = np.asarray(
    [
        [1.0 / np.sqrt(2.0), 1.0 / np.sqrt(6.0)],
        [-1.0 / np.sqrt(2.0), 1.0 / np.sqrt(6.0)],
        [0.0, -2.0 / np.sqrt(6.0)],
    ],
    dtype=np.float64,
)
N_INTERVALS = 3
N_AXES = 2
N_CONTRASTS = 2


class M26HazardError(RuntimeError):
    """Invalid hazard model input, optimization, or prediction."""


def verify_contrast_basis() -> dict[str, Any]:
    ortho = float(np.max(np.abs(CONTRAST_BASIS.T @ CONTRAST_BASIS - np.eye(N_CONTRASTS))))
    zero_sum = float(np.max(np.abs(CONTRAST_BASIS.sum(axis=0))))
    rank = int(np.linalg.matrix_rank(CONTRAST_BASIS))
    return {
        "basis": CONTRAST_BASIS.tolist(),
        "orthonormality_max_abs_error": ortho,
        "zero_sum_column_max_abs": zero_sum,
        "rank": rank,
        "passed": bool(ortho <= 1e-15 and zero_sum <= 1e-15 and rank == 2),
    }


def extract_axis_raw_values(frame: pd.DataFrame) -> tuple[np.ndarray, dict[str, Any]]:
    """Extract the two predeclared axes from compact raw features.

    ecog_worst is a direct compact column. metastatic_site_count is computed
    with the exact authoritative M5 definition: sum of the six binary
    METALOC1..6 location slot columns, NaN if any slot is missing.
    """
    if not isinstance(frame, pd.DataFrame):
        raise M26HazardError("Axis source frame must be a pandas DataFrame")
    if "ecog_worst" not in frame.columns:
        raise M26HazardError("Missing predeclared axis feature ecog_worst in compact frame")
    missing_slots = [c for c in METASTATIC_SLOT_COLUMNS if c not in frame.columns]
    if missing_slots:
        raise M26HazardError(f"Missing compact metastatic-location slot columns: {missing_slots}")
    ecog = pd.to_numeric(frame["ecog_worst"], errors="coerce").to_numpy(dtype=np.float64)
    slots = frame.loc[:, list(METASTATIC_SLOT_COLUMNS)].apply(pd.to_numeric, errors="coerce")
    meta_count = slots.sum(axis=1, skipna=False).to_numpy(dtype=np.float64)
    raw = np.column_stack([ecog, meta_count])
    if raw.shape[1] != 2:
        raise M26HazardError("Axis extraction produced wrong shape")
    info = {
        "axis_names": list(AXIS_NAMES),
        "ecog_worst_missing_fraction": float(np.mean(~np.isfinite(ecog))) if len(ecog) else None,
        "metastatic_site_count_missing_fraction": float(np.mean(~np.isfinite(meta_count))) if len(meta_count) else None,
        "metastatic_site_count_definition": "sum of six binary compact metastatic_location_slot_1..6 columns; NaN if any slot missing (authoritative M5 definition)",
    }
    return raw, info


@dataclass
class AxisPreprocessor:
    medians_: np.ndarray
    means_: np.ndarray
    stds_: np.ndarray
    imputed_values_: np.ndarray | None = None

    @classmethod
    def fit(cls, raw: np.ndarray) -> "AxisPreprocessor":
        arr = np.asarray(raw, dtype=np.float64)
        if arr.ndim != 2 or arr.shape[1] != N_AXES or arr.shape[0] == 0:
            raise M26HazardError("Axis training matrix invalid shape")
        medians = np.zeros(N_AXES, dtype=np.float64)
        means = np.zeros(N_AXES, dtype=np.float64)
        stds = np.zeros(N_AXES, dtype=np.float64)
        imputed_values = []
        for a in range(N_AXES):
            col = arr[:, a]
            finite = np.isfinite(col)
            if int(finite.sum()) == 0:
                raise M26HazardError(f"Axis {AXIS_NAMES[a]} is entirely missing in outer training")
            median = float(np.median(col[finite]))
            filled = np.where(finite, col, median)
            mean = float(np.mean(filled))
            std = float(np.std(filled, ddof=0))
            if not np.isfinite(std) or std <= 0.0:
                raise M26HazardError(f"Axis {AXIS_NAMES[a]} has zero/non-finite training spread")
            medians[a] = median
            means[a] = mean
            stds[a] = std
            imputed_values.append(filled)
        return cls(medians_=medians, means_=means, stds_=stds, imputed_values_=np.column_stack(imputed_values))

    def transform(self, raw: np.ndarray) -> np.ndarray:
        arr = np.asarray(raw, dtype=np.float64)
        if arr.ndim != 2 or arr.shape[1] != N_AXES:
            raise M26HazardError("Axis transform matrix invalid shape")
        out = np.empty_like(arr, dtype=np.float64)
        for a in range(N_AXES):
            col = arr[:, a]
            filled = np.where(np.isfinite(col), col, self.medians_[a])
            if not bool(np.isfinite(filled).all()):
                raise M26HazardError(f"Non-finite axis values after imputation for {AXIS_NAMES[a]}")
            out[:, a] = (filled - self.means_[a]) / self.stds_[a]
        if not bool(np.isfinite(out).all()):
            raise M26HazardError("Non-finite standardized axes")
        return out

    def describe(self) -> dict[str, Any]:
        return {
            "axis_names": list(AXIS_NAMES),
            "fit_scope": "outer_training_only",
            "imputation": "fold_training_median",
            "scaling": "fold_training_mean_population_std_ddof0",
            "medians": {AXIS_NAMES[i]: float(self.medians_[i]) for i in range(N_AXES)},
            "means": {AXIS_NAMES[i]: float(self.means_[i]) for i in range(N_AXES)},
            "stds": {AXIS_NAMES[i]: float(self.stds_[i]) for i in range(N_AXES)},
            "missingness_indicator_used_as_axis": False,
        }


@dataclass
class FittedHazardModel:
    time_varying: bool
    feature_names: tuple[str, ...]
    alpha: np.ndarray
    beta: np.ndarray
    theta_gamma: np.ndarray | None  # shape (2 axes, 2 contrasts) or None
    lambda_beta: float
    lambda_gamma: float
    diagnostics: dict[str, Any]

    @property
    def effective_dimension(self) -> int:
        base = N_INTERVALS + len(self.beta)
        return int(base + (N_AXES * N_CONTRASTS if self.time_varying else 0))

    def gamma_matrix(self) -> np.ndarray:
        """Return gamma with shape (3 intervals, 2 axes); zero for PH."""
        if not self.time_varying:
            return np.zeros((N_INTERVALS, N_AXES), dtype=np.float64)
        assert self.theta_gamma is not None
        # gamma[k, a] = sum_m C[k, m] * theta_gamma[a, m]
        gamma = CONTRAST_BASIS @ self.theta_gamma.T
        return np.asarray(gamma, dtype=np.float64)

    def linear_predictor(
        self,
        X: np.ndarray,
        z: np.ndarray,
        piecewise_widths: np.ndarray | None = None,
    ) -> np.ndarray:
        arr = np.asarray(X, dtype=np.float64)
        zarr = np.asarray(z, dtype=np.float64)
        if arr.ndim != 2 or arr.shape[1] != len(self.beta):
            raise M26HazardError("Encoded feature matrix shape mismatch for prediction")
        if zarr.ndim != 2 or zarr.shape[0] != arr.shape[0] or zarr.shape[1] != N_AXES:
            raise M26HazardError("Axis matrix shape mismatch for prediction")
        eta = self.alpha[None, :] + (arr @ self.beta)[:, None]
        if self.time_varying:
            gamma = self.gamma_matrix()
            eta = eta + zarr @ gamma.T
        if not bool(np.isfinite(eta).all()):
            raise M26HazardError("Non-finite linear predictor")
        return eta

    def hazards(self, X: np.ndarray, z: np.ndarray) -> np.ndarray:
        eta = self.linear_predictor(X, z)
        max_allowed = float(np.log(np.finfo(np.float64).max)) - 2.0
        if float(np.max(eta)) > max_allowed:
            raise M26HazardError("Hazard exponential overflow in prediction")
        with np.errstate(over="raise", invalid="raise"):
            try:
                lam = np.exp(eta)
            except FloatingPointError as exc:
                raise M26HazardError("Hazard exponential overflow in prediction") from exc
        if not bool(np.isfinite(lam).all()) or bool((lam <= 0.0).any()):
            raise M26HazardError("Hazards must be finite and strictly positive")
        return lam

    def linear_predictor_risk(self, X: np.ndarray) -> np.ndarray:
        arr = np.asarray(X, dtype=np.float64)
        if arr.ndim != 2 or arr.shape[1] != len(self.beta):
            raise M26HazardError("Encoded feature matrix shape mismatch for PH risk")
        values = arr @ self.beta
        if not bool(np.isfinite(values).all()):
            raise M26HazardError("Non-finite PH linear predictor")
        return values


def _unpack(params: np.ndarray, p: int, time_varying: bool) -> tuple[np.ndarray, np.ndarray, np.ndarray | None]:
    alpha = np.asarray(params[:N_INTERVALS], dtype=np.float64)
    beta = np.asarray(params[N_INTERVALS : N_INTERVALS + p], dtype=np.float64)
    if time_varying:
        t = np.asarray(params[N_INTERVALS + p :], dtype=np.float64)
        if len(t) != N_AXES * N_CONTRASTS:
            raise M26HazardError("Time-varying parameter length mismatch")
        theta = t.reshape(N_AXES, N_CONTRASTS)
    else:
        if len(params) != N_INTERVALS + p:
            raise M26HazardError("PH parameter length mismatch")
        theta = None
    return alpha, beta, theta


def _eta_from_params(params: np.ndarray, X: np.ndarray, z: np.ndarray, p: int, time_varying: bool) -> np.ndarray:
    alpha, beta, theta = _unpack(params, p, time_varying)
    eta = alpha[None, :] + (X @ beta)[:, None]
    if time_varying:
        assert theta is not None
        gamma = CONTRAST_BASIS @ theta.T
        eta = eta + z @ gamma.T
    return eta


def piecewise_objective_gradient(
    params: np.ndarray,
    X: np.ndarray,
    z: np.ndarray,
    piecewise: PiecewiseData,
    *,
    time_varying: bool,
    lambda_beta: float = LAMBDA_BETA,
    lambda_gamma: float = LAMBDA_GAMMA,
) -> tuple[float, np.ndarray]:
    """Exact right-censored piecewise-exponential negative log-likelihood objective.

    L = (1/n) sum_i sum_k [exposure_ik*exp(eta_ik) - event_ik*eta_ik]
        + 0.5*lambda_beta*||beta||^2 + 0.5*lambda_gamma*||theta_gamma||^2
    under the orthonormal zero-sum basis where sum_k ||gamma_k||^2 = ||theta||^2.
    Returns (objective, analytical gradient). Raises M26HazardError on overflow.
    """
    X = np.asarray(X, dtype=np.float64)
    z = np.asarray(z, dtype=np.float64)
    exposures = piecewise.exposures
    events = piecewise.interval_events.astype(np.float64)
    n, p = X.shape
    params = np.asarray(params, dtype=np.float64)
    expected_len = N_INTERVALS + p + (N_AXES * N_CONTRASTS if time_varying else 0)
    if len(params) != expected_len:
        raise M26HazardError(f"Parameter vector length mismatch: {len(params)} vs {expected_len}")
    if X.shape[0] != n or z.shape != (n, N_AXES):
        raise M26HazardError("Objective input shapes mismatch")
    eta = _eta_from_params(params, X, z, p, time_varying)
    if not bool(np.isfinite(eta).all()):
        raise M26HazardError("Non-finite linear predictor in objective")
    max_allowed = float(np.log(np.finfo(np.float64).max)) - 2.0
    if float(np.max(eta)) > max_allowed:
        raise M26HazardError("Exponential overflow in piecewise-exponential objective")
    with np.errstate(over="raise", invalid="raise"):
        try:
            mu = exposures * np.exp(eta)
        except FloatingPointError as exc:
            raise M26HazardError("Exponential overflow in piecewise-exponential objective") from exc
    if not bool(np.isfinite(mu).all()):
        raise M26HazardError("Non-finite exposure*hazard in objective")
    alpha, beta, theta = _unpack(params, p, time_varying)
    loss = float(np.sum(mu - events * eta) / n)
    penalty = 0.5 * float(lambda_beta) * float(beta @ beta)
    if time_varying:
        assert theta is not None
        penalty += 0.5 * float(lambda_gamma) * float(np.sum(theta * theta))
    objective = loss + penalty
    if not np.isfinite(objective):
        raise M26HazardError("Non-finite objective value")
    d_eta = (mu - events) / float(n)
    grad_alpha = d_eta.sum(axis=0)
    grad_beta = X.T @ d_eta.sum(axis=1) + float(lambda_beta) * beta
    if time_varying:
        assert theta is not None
        # G[k,a] = sum_i d_eta[i,k] * z[i,a]
        G = d_eta.T @ z
        grad_theta = (CONTRAST_BASIS.T @ G).T + float(lambda_gamma) * theta
        grad = np.concatenate([grad_alpha, grad_beta, grad_theta.reshape(-1)])
    else:
        grad = np.concatenate([grad_alpha, grad_beta])
    if not bool(np.isfinite(grad).all()):
        raise M26HazardError("Non-finite analytical gradient")
    return float(objective), grad


def _jacobian_eta(params: np.ndarray, X: np.ndarray, z: np.ndarray, p: int, time_varying: bool) -> np.ndarray:
    """Dense Jacobian d(eta_flat)/d(params), shape (3n, d)."""
    n = X.shape[0]
    d = len(params)
    J = np.zeros((n * N_INTERVALS, d), dtype=np.float64)
    # interval intercepts: row ordering i*3 + k
    for k in range(N_INTERVALS):
        J[k::N_INTERVALS, k] = 1.0
    # beta columns repeated across intervals
    X_rep = np.repeat(X, N_INTERVALS, axis=0)
    J[:, N_INTERVALS : N_INTERVALS + p] = X_rep
    if time_varying:
        offset = N_INTERVALS + p
        # theta[a,m] coefficient for row (i,k) is z[i,a] * C[k,m]
        C_rep = np.tile(CONTRAST_BASIS, (n, 1))  # (3n, 2)
        for a in range(N_AXES):
            z_rep = np.repeat(z[:, a], N_INTERVALS)
            for m in range(N_CONTRASTS):
                J[:, offset + a * N_CONTRASTS + m] = z_rep * C_rep[:, m]
    return J


def fit_piecewise_exponential(
    X_encoded: np.ndarray,
    z_axes: np.ndarray,
    piecewise: PiecewiseData,
    *,
    feature_names: Sequence[str],
    time_varying: bool,
    lambda_beta: float = LAMBDA_BETA,
    lambda_gamma: float = LAMBDA_GAMMA,
    optimizer_options: Mapping[str, Any] | None = None,
    model_id: str = "M26",
) -> FittedHazardModel:
    X = np.asarray(X_encoded, dtype=np.float64)
    z = np.asarray(z_axes, dtype=np.float64)
    if X.ndim != 2 or z.ndim != 2 or X.shape[0] != len(piecewise.tau) or z.shape != (X.shape[0], N_AXES):
        raise M26HazardError("Fit input shapes mismatch")
    if X.shape[1] != len(feature_names):
        raise M26HazardError("Feature name count mismatch")
    if not bool(np.isfinite(X).all()) or not bool(np.isfinite(z).all()):
        raise M26HazardError("Non-finite training features or axes")
    n, p = X.shape
    event_counts = piecewise.interval_events.sum(axis=0).astype(np.float64)
    exposure_totals = piecewise.exposures.sum(axis=0)
    if bool((exposure_totals <= 0.0).any()) or bool((event_counts <= 0.0).any()):
        raise M26HazardError("Cannot initialize interval intercepts with zero exposure or zero events")
    alpha0 = np.log(event_counts / exposure_totals)
    beta0 = np.zeros(p, dtype=np.float64)
    if time_varying:
        theta0 = np.zeros((N_AXES, N_CONTRASTS), dtype=np.float64)
        x0 = np.concatenate([alpha0, beta0, theta0.reshape(-1)])
    else:
        theta0 = None
        x0 = np.concatenate([alpha0, beta0])

    def objective_safe(theta: np.ndarray) -> tuple[float, np.ndarray]:
        try:
            return piecewise_objective_gradient(
                theta, X, z, piecewise,
                time_varying=time_varying,
                lambda_beta=lambda_beta,
                lambda_gamma=lambda_gamma,
            )
        except M26HazardError:
            # Reject invalid overflow trial steps explicitly; final validation below
            # fails loudly if optimization ends at an invalid point.
            return (np.inf, np.zeros_like(theta))

    opts = {"maxiter": 2000, "ftol": 1e-15, "gtol": 1e-9, "maxls": 50}
    if optimizer_options:
        opts.update({k: v for k, v in optimizer_options.items()})
    t0 = time.perf_counter()
    result = minimize(
        objective_safe,
        x0,
        method="L-BFGS-B",
        jac=True,
        options=dict(opts),
    )
    elapsed = time.perf_counter() - t0
    params = np.asarray(result.x, dtype=np.float64)
    if not bool(np.isfinite(params).all()):
        raise M26HazardError(f"{model_id}: non-finite optimizer parameters")
    try:
        objective, grad = piecewise_objective_gradient(
            params, X, z, piecewise,
            time_varying=time_varying,
            lambda_beta=lambda_beta,
            lambda_gamma=lambda_gamma,
        )
    except M26HazardError as exc:
        raise M26HazardError(f"{model_id}: optimizer returned invalid parameters: {exc}") from exc
    if not bool(result.success):
        raise M26HazardError(f"{model_id}: optimizer did not converge: {result.message}")
    max_grad = float(np.max(np.abs(grad))) if len(grad) else 0.0
    grad_l2 = float(np.linalg.norm(grad))
    if not np.isfinite(max_grad) or max_grad > 1e-4:
        raise M26HazardError(f"{model_id}: post-fit gradient norm too large ({max_grad:.3e})")
    alpha, beta, theta = _unpack(params, p, time_varying)
    # Exact Hessian / information conditioning diagnostic.
    eta = _eta_from_params(params, X, z, p, time_varying)
    mu = piecewise.exposures * np.exp(eta)
    J = _jacobian_eta(params, X, z, p, time_varying)
    d = len(params)
    H = (J.T * mu.reshape(-1)[None, :]) @ J / float(n)
    pen = np.zeros(d, dtype=np.float64)
    pen[N_INTERVALS : N_INTERVALS + p] = float(lambda_beta)
    if time_varying:
        pen[N_INTERVALS + p :] = float(lambda_gamma)
    H = H + np.diag(pen)
    eigvals = np.linalg.eigvalsh(0.5 * (H + H.T))
    min_eig = float(eigvals.min())
    max_eig = float(eigvals.max())
    cond = float(max_eig / min_eig) if min_eig > 0 else float("inf")
    rank = int(np.linalg.matrix_rank(H))
    if not np.isfinite(cond) or min_eig <= 0.0 or rank != d:
        raise M26HazardError(f"{model_id}: non-positive or rank-deficient penalized Hessian (min_eig={min_eig}, rank={rank}/{d})")
    gamma = np.zeros((N_INTERVALS, N_AXES), dtype=np.float64)
    if time_varying:
        assert theta is not None
        gamma = CONTRAST_BASIS @ theta.T
    diagnostics = {
        "model_id": model_id,
        "time_varying": bool(time_varying),
        "optimizer": "scipy.optimize.minimize L-BFGS-B",
        "optimizer_options": dict(opts),
        "initialization": "alpha_k=log(events_k/exposure_k); beta=0; gamma/theta=0",
        "optimizer_success": bool(result.success),
        "optimizer_message": str(result.message),
        "optimizer_iterations": int(getattr(result, "nit", 0)),
        "optimizer_function_evaluations": int(getattr(result, "nfev", 0)),
        "convergence_status": "converged",
        "final_objective": float(objective),
        "gradient_l2_norm": float(grad_l2),
        "gradient_max_abs": float(max_grad),
        "n_patients": int(n),
        "n_features_encoded": int(p),
        "effective_model_dimension": int(d),
        "penalized_dimension": int(p + (N_AXES * N_CONTRASTS if time_varying else 0)),
        "unpenalized_dimension": int(N_INTERVALS),
        "lambda_beta": float(lambda_beta),
        "lambda_gamma": float(lambda_gamma),
        "beta_l2_norm": float(np.linalg.norm(beta)),
        "beta_max_abs": float(np.max(np.abs(beta))) if p else 0.0,
        "gamma_zero_sum_max_abs": float(np.max(np.abs(gamma.sum(axis=0)))) if time_varying else 0.0,
        "gamma_matrix_rows_intervals_cols_axes": gamma.tolist(),
        "gamma_l2_norm_sum_over_k": float(np.linalg.norm(gamma, ord="fro")),
        "theta_gamma_l2_norm": float(np.linalg.norm(theta)) if theta is not None else 0.0,
        "hessian_condition_number": float(cond),
        "hessian_min_eigenvalue": float(min_eig),
        "hessian_max_eigenvalue": float(max_eig),
        "hessian_rank": rank,
        "hessian_dimension": int(d),
        "training_interval_event_counts": [int(x) for x in piecewise.interval_events.sum(axis=0)],
        "training_interval_exposure_days": [float(x) for x in piecewise.exposures.sum(axis=0)],
        "fit_wall_seconds": float(elapsed),
        "numerical_conditioning_status": "PASS",
    }
    return FittedHazardModel(
        time_varying=bool(time_varying),
        feature_names=tuple(str(x) for x in feature_names),
        alpha=alpha.copy(),
        beta=beta.copy(),
        theta_gamma=theta.copy() if theta is not None else None,
        lambda_beta=float(lambda_beta),
        lambda_gamma=float(lambda_gamma),
        diagnostics=diagnostics,
    )

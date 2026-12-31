"""Comparable-pair logistic incremental risk correction for M33B."""

from __future__ import annotations

from typing import Any, Mapping

import numpy as np
from scipy.optimize import minimize
from scipy.special import expit

TEMPERATURE = 0.10
LAMBDA = 0.10


class M33BModelError(RuntimeError):
    """Invalid comparable-pair correction fit or gradient."""


def softplus(x: np.ndarray) -> np.ndarray:
    """Numerically stable log(1 + exp(x))."""
    arr = np.asarray(x, dtype=float)
    return np.logaddexp(0.0, arr)


def objective_gradient(
    beta: np.ndarray,
    d0: np.ndarray,
    dz: np.ndarray,
    *,
    temperature: float = TEMPERATURE,
    lam: float = LAMBDA,
) -> tuple[float, np.ndarray]:
    b = np.asarray(beta, dtype=float).reshape(-1)
    base = np.asarray(d0, dtype=float).reshape(-1)
    diff = np.asarray(dz, dtype=float)
    if diff.ndim == 1:
        diff = diff.reshape(-1, len(b))
    if diff.shape[0] != len(base) or diff.shape[1] != len(b):
        raise M33BModelError("Comparable-pair feature/baseline shape mismatch")
    if len(base) == 0:
        raise M33BModelError("No comparable pairs supplied")
    if not bool(np.isfinite(base).all()) or not bool(np.isfinite(diff).all()) or not bool(np.isfinite(b).all()):
        raise M33BModelError("Non-finite comparable-pair input")
    t = float(temperature)
    if not (np.isfinite(t) and t > 0):
        raise M33BModelError("Invalid temperature")
    d = base + diff @ b
    z = -d / t
    sp = softplus(z)
    loss = float(np.mean(sp) + 0.5 * float(lam) * float(np.dot(b, b)))
    # d softplus(z)/d d = -sigmoid(z)/t
    coef = -expit(z) / t
    grad = (diff.T @ coef) / float(len(base)) + float(lam) * b
    if not (np.isfinite(loss) and bool(np.isfinite(grad).all())):
        raise M33BModelError("Non-finite objective or gradient")
    return loss, grad


def fit_comparable_pair_correction(
    d0: np.ndarray,
    dz: np.ndarray,
    *,
    temperature: float = TEMPERATURE,
    lam: float = LAMBDA,
    gtol: float = 1e-8,
    ftol: float = 1e-14,
    maxiter: int = 1000,
) -> dict[str, Any]:
    base = np.asarray(d0, dtype=float).reshape(-1)
    diff = np.asarray(dz, dtype=float)
    if diff.ndim == 1:
        diff = diff.reshape(-1, 1)
    p = diff.shape[1]
    x0 = np.zeros(p, dtype=float)

    def fun(x):
        return objective_gradient(x, base, diff, temperature=temperature, lam=lam)

    res = minimize(
        fun,
        x0,
        jac=True,
        method="L-BFGS-B",
        options={"gtol": float(gtol), "ftol": float(ftol), "maxiter": int(maxiter)},
    )
    beta = np.asarray(res.x, dtype=float).reshape(-1)
    loss, grad = objective_gradient(beta, base, diff, temperature=temperature, lam=lam)
    grad_inf = float(np.max(np.abs(grad))) if len(grad) else 0.0
    grad_tol = max(float(gtol) * 100.0, 1e-6)
    converged = bool(
        np.isfinite(loss)
        and bool(np.isfinite(beta).all())
        and grad_inf <= grad_tol
    )
    if not converged:
        raise M33BModelError(
            f"Comparable-pair correction did not converge: success={res.success} message={res.message} grad_inf={grad_inf} loss={loss} grad_tol={grad_tol}"
        )
    return {
        "beta": beta,
        "loss": float(loss),
        "grad_inf": grad_inf,
        "converged": converged,
        "optimizer_iterations": int(getattr(res, "nit", -1)),
        "optimizer_success": bool(res.success),
        "optimizer_message": str(res.message),
        "n_pairs": int(len(base)),
        "n_features": int(p),
        "temperature": float(temperature),
        "lambda": float(lam),
    }


def predict_incremental(
    r_k06: np.ndarray,
    z: np.ndarray,
    beta: np.ndarray,
) -> np.ndarray:
    r = np.asarray(r_k06, dtype=float).reshape(-1)
    zz = np.asarray(z, dtype=float)
    b = np.asarray(beta, dtype=float).reshape(-1)
    if zz.ndim == 1:
        zz = zz.reshape(-1, len(b))
    if zz.shape != (len(r), len(b)):
        raise M33BModelError("Prediction feature matrix shape mismatch")
    if not bool(np.isfinite(r).all()) or not bool(np.isfinite(zz).all()) or not bool(np.isfinite(b).all()):
        raise M33BModelError("Non-finite prediction input")
    return r + zz @ b


def fit_standardizer(X: np.ndarray) -> dict[str, Any]:
    """Training-only mean/population-SD standardizer with deterministic zero-variance rule."""
    arr = np.asarray(X, dtype=float)
    if arr.ndim == 1:
        arr = arr.reshape(-1, 1)
    n, p = arr.shape
    mean = np.zeros(p, dtype=float)
    scale = np.ones(p, dtype=float)
    zero_var = np.zeros(p, dtype=bool)
    observed_counts = np.zeros(p, dtype=np.int64)
    for j in range(p):
        col = arr[:, j]
        fin = col[np.isfinite(col)]
        observed_counts[j] = len(fin)
        if len(fin) == 0:
            # no observed values: feature remains deterministic zero contribution
            mean[j] = 0.0
            scale[j] = 1.0
            zero_var[j] = True
            continue
        mu = float(np.mean(fin))
        sd = float(np.std(fin, ddof=0))
        mean[j] = mu
        if not np.isfinite(sd) or sd <= 0.0:
            scale[j] = 1.0
            zero_var[j] = True
        else:
            scale[j] = sd
    return {
        "mean": mean,
        "scale": scale,
        "zero_variance": zero_var,
        "observed_counts": observed_counts,
        "n_train_rows": int(n),
        "n_features": int(p),
    }


def transform_standardizer(X: np.ndarray, std: Mapping[str, Any]) -> np.ndarray:
    arr = np.asarray(X, dtype=float)
    if arr.ndim == 1:
        arr = arr.reshape(-1, 1)
    mean = np.asarray(std["mean"], dtype=float)
    scale = np.asarray(std["scale"], dtype=float)
    zero_var = np.asarray(std["zero_variance"], dtype=bool)
    if arr.shape[1] != len(mean):
        raise M33BModelError("Standardizer transform feature count mismatch")
    out = np.where(np.isfinite(arr), (arr - mean[None, :]) / scale[None, :], 0.0)
    out[:, zero_var] = 0.0
    return out

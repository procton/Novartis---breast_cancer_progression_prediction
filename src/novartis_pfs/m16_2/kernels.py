"""Positive-semidefinite kernel machinery and survival objectives for M16.2."""

from __future__ import annotations

import hashlib
import time as _time
from dataclasses import dataclass
from typing import Any, Mapping, Sequence

import numpy as np
from scipy.optimize import minimize
from scipy.special import expit

from novartis_pfs.modeling.m6_models import build_comparable_pairs
from novartis_pfs.m16_2.config import (
    BALANCED_FTOL,
    BALANCED_GTOL,
    BALANCED_L2,
    BALANCED_MAXLS,
    BALANCED_MAX_ITER,
    KERNEL_EIGEN_THRESHOLD,
    KERNEL_FTOL,
    KERNEL_GTOL,
    KERNEL_L2_COX,
    KERNEL_L2_RANK,
    KERNEL_MAXLS,
    KERNEL_MAX_ITER,
    KERNEL_POLY_COEF,
    compact_canonical_json,
)


class KernelError(RuntimeError):
    """Invalid kernel or objective computation."""


def _validate_matrix(X: Any, name: str) -> np.ndarray:
    arr = np.asarray(X, dtype=float)
    if arr.ndim != 2 or arr.shape[0] == 0 or arr.shape[1] == 0:
        raise KernelError(f"{name} must be a non-empty 2D matrix")
    if not bool(np.isfinite(arr).all()):
        raise KernelError(f"{name} contains non-finite values")
    return arr


def kernel_matrix(Xa: np.ndarray, Xb: np.ndarray, *, kernel_type: str, p: int | None = None, poly_coefficient: float = KERNEL_POLY_COEF) -> np.ndarray:
    A = _validate_matrix(Xa, "Xa")
    B = _validate_matrix(Xb, "Xb")
    if A.shape[1] != B.shape[1]:
        raise KernelError("Kernel inputs have mismatched feature dimension")
    dim = int(A.shape[1] if p is None else p)
    if dim <= 0:
        raise KernelError("p must be positive")
    linear = (A @ B.T) / float(dim)
    if kernel_type == "linear":
        return np.asarray(linear, dtype=float)
    if kernel_type == "polynomial":
        return np.asarray(linear + float(poly_coefficient) * (linear * linear), dtype=float)
    raise KernelError(f"Unknown kernel_type: {kernel_type}")


@dataclass
class KernelEigenBasis:
    kernel_type: str
    polynomial_coefficient: float
    p: int
    X_train: np.ndarray
    col_mean: np.ndarray
    total_mean: float
    eigenvectors: np.ndarray
    eigenvalues: np.ndarray
    Z_train: np.ndarray
    diagnostics: dict[str, Any]

    def transform(self, X_query: np.ndarray) -> np.ndarray:
        Q = _validate_matrix(X_query, "X_query")
        if Q.shape[1] != self.X_train.shape[1]:
            raise KernelError("Query feature dimension mismatch")
        raw_cross = kernel_matrix(
            Q, self.X_train, kernel_type=self.kernel_type, p=self.p,
            poly_coefficient=self.polynomial_coefficient,
        )
        centered_cross = raw_cross - self.col_mean[None, :] - raw_cross.mean(axis=1)[:, None] + self.total_mean
        inv_sqrt = 1.0 / np.sqrt(self.eigenvalues)
        return (centered_cross @ self.eigenvectors) * inv_sqrt[None, :]

    def state_fingerprint(self) -> str:
        h = hashlib.sha256()
        h.update(self.kernel_type.encode())
        h.update(str(self.p).encode())
        h.update(np.asarray(self.col_mean, dtype=float).tobytes())
        h.update(np.asarray(self.eigenvalues, dtype=float).tobytes())
        h.update(np.asarray(self.eigenvectors, dtype=float).tobytes())
        h.update(np.asarray(self.X_train, dtype=float).tobytes())
        return h.hexdigest()


def fit_kernel_basis(
    X_train: np.ndarray,
    *,
    kernel_type: str,
    polynomial_coefficient: float = KERNEL_POLY_COEF,
    eigenvalue_threshold: float = KERNEL_EIGEN_THRESHOLD,
) -> KernelEigenBasis:
    t0 = _time.perf_counter()
    X = _validate_matrix(X_train, "X_train")
    n, p = X.shape
    raw = kernel_matrix(X, X, kernel_type=kernel_type, p=p, poly_coefficient=polynomial_coefficient)
    if raw.shape != (n, n) or not np.allclose(raw, raw.T, rtol=0.0, atol=1e-10):
        raise KernelError("Raw training kernel is not symmetric")
    col_mean = raw.mean(axis=0).astype(float)
    total_mean = float(raw.mean())
    centered = raw - col_mean[None, :] - col_mean[:, None] + total_mean
    centered = 0.5 * (centered + centered.T)
    # Deterministic eigh returns ascending; reverse to descending and canonicalize signs.
    vals, vecs = np.linalg.eigh(centered)
    order = np.argsort(-vals, kind="mergesort")
    vals = vals[order].astype(float)
    vecs = vecs[:, order].astype(float)
    keep = vals > float(eigenvalue_threshold)
    if not bool(keep.any()):
        raise KernelError("No eigenvalues above fixed kernel threshold")
    vals_r = vals[keep]
    vecs_r = vecs[:, keep]
    for j in range(vecs_r.shape[1]):
        col = vecs_r[:, j]
        idx = int(np.argmax(np.abs(col)))
        if col[idx] < 0.0:
            vecs_r[:, j] = -col
    Z_train = vecs_r * np.sqrt(vals_r)[None, :]
    # Verify centered kernel reconstruction (within numerical tolerance).
    reconstruction_max_abs_diff = float(np.max(np.abs(Z_train @ Z_train.T - centered)))
    if not np.isfinite(reconstruction_max_abs_diff) or reconstruction_max_abs_diff > 1e-6:
        raise KernelError(f"Kernel spectral reconstruction failed: {reconstruction_max_abs_diff}")
    diag = {
        "kernel_type": kernel_type,
        "polynomial_coefficient": float(polynomial_coefficient) if kernel_type == "polynomial" else None,
        "n_train": int(n),
        "encoded_feature_dimension_p": int(p),
        "kernel_matrix_shape": [int(n), int(n)],
        "kernel_matrix_bytes": int(n * n * 8),
        "eigenvalue_threshold": float(eigenvalue_threshold),
        "spectral_rank_retained": int(vals_r.size),
        "full_rank": int(n),
        "max_eigenvalue": float(vals_r[0]),
        "min_retained_eigenvalue": float(vals_r[-1]),
        "eigenvalue_sum_retained": float(np.sum(vals_r)),
        "eigenvalue_sum_before_threshold": float(np.sum(vals[vals > 0.0])),
        "reconstruction_max_abs_diff": reconstruction_max_abs_diff,
        "training_centering_col_mean_abs_max": float(np.max(np.abs(col_mean))),
        "training_centering_total_mean": total_mean,
        "deterministic_canonical_eigenvector_sign": True,
        "basis_fit_seconds": float(_time.perf_counter() - t0),
    }
    return KernelEigenBasis(
        kernel_type=kernel_type, polynomial_coefficient=float(polynomial_coefficient), p=int(p),
        X_train=X.copy(), col_mean=col_mean, total_mean=total_mean,
        eigenvectors=vecs_r, eigenvalues=vals_r, Z_train=Z_train, diagnostics=diag,
    )


def breslow_weighted_loss_gradient(
    eta: np.ndarray,
    event: Sequence[int] | np.ndarray,
    time: Sequence[float] | np.ndarray,
    event_weights: Sequence[float] | np.ndarray | None = None,
) -> tuple[float, np.ndarray]:
    """Weighted/uniform negative Breslow partial loglik and gradient wrt eta.

    Event weights must sum to one over observed events (zeros on censored rows).
    When none is supplied, uniform weights 1/n_events are used so the result is
    the standard negative Breslow partial log-likelihood normalized by observed
    event count.
    """

    eta_arr = np.asarray(eta, dtype=float).reshape(-1)
    ev = np.asarray(event, dtype=int).reshape(-1)
    tm = np.asarray(time, dtype=float).reshape(-1)
    n = len(eta_arr)
    if not (len(ev) == len(tm) == n) or n == 0:
        raise KernelError("Breslow objective input lengths mismatch")
    if not bool(np.isfinite(eta_arr).all()) or not bool(np.isfinite(tm).all()):
        raise KernelError("Breslow objective inputs non-finite")
    if not bool(np.isin(ev, [0, 1]).all()):
        raise KernelError("Event indicator must be 0/1")
    observed = ev == 1
    n_events = int(observed.sum())
    if n_events == 0:
        raise KernelError("Breslow objective requires at least one event")
    if event_weights is None:
        weights = np.where(observed, 1.0 / float(n_events), 0.0)
    else:
        weights = np.asarray(event_weights, dtype=float).reshape(-1)
        if len(weights) != n or not bool(np.isfinite(weights).all()) or bool((weights < 0.0).any()):
            raise KernelError("Invalid event weights")
        if bool((weights[~observed] != 0.0).any()):
            raise KernelError("Event weights must be zero on censored rows")
        wsum = float(weights.sum())
        if not np.isfinite(wsum) or abs(wsum - 1.0) > 1e-9:
            raise KernelError("Event weights must sum to one over observed events")
    # Stable computation in time-sorted order.
    order = np.argsort(tm, kind="mergesort")
    eta_s = eta_arr[order]
    ev_s = ev[order]
    tm_s = tm[order]
    w_s = weights[order]
    max_eta = float(np.max(eta_s))
    exp_s = np.exp(eta_s - max_eta)
    suffix = np.cumsum(exp_s[::-1])[::-1]
    event_positions = np.where(ev_s == 1)[0]
    event_times = tm_s[event_positions]
    u_times, inv = np.unique(event_times, return_inverse=True)
    first_idx = np.searchsorted(tm_s, u_times, side="left")
    S_u = suffix[first_idx]
    if bool((S_u <= 0.0).any()):
        raise KernelError("Non-positive risk set sum in Breslow objective")
    W_u = np.zeros(len(u_times), dtype=float)
    np.add.at(W_u, inv, w_s[event_positions])
    loss = -float(np.sum(w_s[event_positions] * eta_s[event_positions])) + float(
        np.sum(W_u * (max_eta + np.log(S_u)))
    )
    coeff_u = W_u / S_u
    cum_coeff = np.cumsum(coeff_u)
    pos = np.searchsorted(u_times, tm_s, side="right") - 1
    c_j = np.where(pos >= 0, cum_coeff[np.maximum(pos, 0)], 0.0)
    grad_s = exp_s * c_j - np.where(ev_s == 1, w_s, 0.0)
    grad = np.empty_like(grad_s)
    grad[order] = grad_s
    return float(loss), grad


def make_uniform_event_weights(event: Sequence[int] | np.ndarray) -> np.ndarray:
    ev = np.asarray(event, dtype=int).reshape(-1)
    n_events = int(np.sum(ev == 1))
    if n_events <= 0:
        raise KernelError("At least one event required")
    return np.where(ev == 1, 1.0 / float(n_events), 0.0)


def make_opponent_event_weights(event: Sequence[int] | np.ndarray, time: Sequence[float] | np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    ev = np.asarray(event, dtype=int).reshape(-1)
    tm = np.asarray(time, dtype=float).reshape(-1)
    a_idx, _b_idx = build_comparable_pairs(ev, tm)
    counts = np.bincount(a_idx, minlength=len(ev)).astype(float)
    observed = ev == 1
    counts[~observed] = 0.0
    total = float(counts.sum())
    if total <= 0.0:
        raise KernelError("No comparable opponents for observed events")
    weights = counts / total
    return weights, counts


def cox_spectral_objective_gradient(
    beta: np.ndarray,
    Z: np.ndarray,
    event: Sequence[int] | np.ndarray,
    time: Sequence[float] | np.ndarray,
    *,
    l2: float,
    event_weights: Sequence[float] | np.ndarray | None = None,
) -> tuple[float, np.ndarray]:
    beta_arr = np.asarray(beta, dtype=float).reshape(-1)
    eta = Z @ beta_arr
    loss, grad_eta = breslow_weighted_loss_gradient(eta, event, time, event_weights)
    grad = Z.T @ grad_eta + float(l2) * beta_arr
    total = float(loss + 0.5 * float(l2) * float(beta_arr @ beta_arr))
    return total, np.asarray(grad, dtype=float)


def pairwise_objective_gradient(
    beta: np.ndarray,
    Z: np.ndarray,
    a_idx: np.ndarray,
    b_idx: np.ndarray,
    *,
    l2: float,
    pair_weights: np.ndarray | None = None,
) -> tuple[float, np.ndarray]:
    beta_arr = np.asarray(beta, dtype=float).reshape(-1)
    scores = Z @ beta_arr
    margins = scores[b_idx] - scores[a_idx]
    if pair_weights is None:
        weights = np.full(len(a_idx), 1.0 / float(len(a_idx)), dtype=float)
    else:
        weights = np.asarray(pair_weights, dtype=float).reshape(-1)
        if len(weights) != len(a_idx) or not bool(np.isfinite(weights).all()) or bool((weights < 0).any()):
            raise KernelError("Invalid pair weights")
        if abs(float(weights.sum()) - 1.0) > 1e-9:
            raise KernelError("Pair weights must sum to one")
    loss_terms = np.logaddexp(0.0, margins)
    loss = float(np.sum(weights * loss_terms)) + 0.5 * float(l2) * float(beta_arr @ beta_arr)
    probs = expit(margins) * weights
    g_scores = np.bincount(b_idx, weights=probs, minlength=Z.shape[0]) - np.bincount(
        a_idx, weights=probs, minlength=Z.shape[0]
    )
    grad = Z.T @ g_scores + float(l2) * beta_arr
    return float(loss), np.asarray(grad, dtype=float)


def pairwise_linear_weighted_objective_gradient(
    beta: np.ndarray,
    X: np.ndarray,
    a_idx: np.ndarray,
    b_idx: np.ndarray,
    *,
    l2: float,
    pair_weights: np.ndarray | None = None,
) -> tuple[float, np.ndarray]:
    return pairwise_objective_gradient(
        beta, X, a_idx, b_idx, l2=l2, pair_weights=pair_weights
    )


def pair_degree_weights(
    n: int, a_idx: np.ndarray, b_idx: np.ndarray
) -> tuple[np.ndarray, np.ndarray]:
    if len(a_idx) == 0:
        raise KernelError("No comparable training pairs")
    if bool((a_idx == b_idx).any()):
        raise KernelError("Self-pair encountered")
    degrees = np.bincount(a_idx, minlength=n).astype(float) + np.bincount(b_idx, minlength=n).astype(float)
    if bool((degrees[a_idx] <= 0.0).any()) or bool((degrees[b_idx] <= 0.0).any()):
        raise KernelError("Non-positive degree on pair endpoint")
    raw = 1.0 / np.sqrt(degrees[a_idx] * degrees[b_idx])
    weights = raw / float(raw.sum())
    return degrees, weights


@dataclass
class KernelCoxModel:
    basis: KernelEigenBasis
    beta: np.ndarray
    l2: float
    event_weights_used: np.ndarray
    optimizer_result: Any
    diagnostics: dict[str, Any]

    @classmethod
    def fit(
        cls,
        X_train: np.ndarray,
        event: Sequence[int] | np.ndarray,
        time: Sequence[float] | np.ndarray,
        *,
        kernel_type: str,
        l2: float = KERNEL_L2_COX,
        event_weights: Sequence[float] | np.ndarray | None = None,
        max_iter: int = KERNEL_MAX_ITER,
        ftol: float = KERNEL_FTOL,
        gtol: float = KERNEL_GTOL,
        maxls: int = KERNEL_MAXLS,
        polynomial_coefficient: float = KERNEL_POLY_COEF,
        basis: KernelEigenBasis | None = None,
    ) -> "KernelCoxModel":
        X_arr = np.asarray(X_train, dtype=float)
        if basis is None:
            basis = fit_kernel_basis(
                X_arr, kernel_type=kernel_type,
                polynomial_coefficient=polynomial_coefficient,
                eigenvalue_threshold=KERNEL_EIGEN_THRESHOLD,
            )
            basis_reused = False
        else:
            if basis.kernel_type != kernel_type or basis.p != X_arr.shape[1]:
                raise KernelError("Provided kernel basis is incompatible with requested model")
            if abs(basis.polynomial_coefficient - float(polynomial_coefficient)) > 1e-12 and kernel_type == "polynomial":
                raise KernelError("Provided polynomial basis coefficient mismatch")
            basis_reused = True
        if event_weights is None:
            weights = make_uniform_event_weights(event)
        else:
            weights = np.asarray(event_weights, dtype=float).reshape(-1)
            if len(weights) != len(np.asarray(event).reshape(-1)):
                raise KernelError("Event weights length mismatch")
        t0 = _time.perf_counter()
        result = minimize(
            lambda b: cox_spectral_objective_gradient(b, basis.Z_train, event, time, l2=l2, event_weights=weights),
            np.zeros(basis.Z_train.shape[1], dtype=float),
            method="L-BFGS-B",
            jac=True,
            options={"maxiter": int(max_iter), "ftol": float(ftol), "gtol": float(gtol), "maxls": int(maxls)},
        )
        fit_seconds = float(_time.perf_counter() - t0)
        beta = np.asarray(result.x, dtype=float)
        if not bool(np.isfinite(beta).all()) or not np.isfinite(float(result.fun)):
            raise KernelError("Kernel Cox produced non-finite parameters/objective")
        final_loss, final_grad = cox_spectral_objective_gradient(
            beta, basis.Z_train, event, time, l2=l2, event_weights=weights
        )
        if not bool(result.success):
            raise KernelError(f"Kernel Cox did not converge: {result.message}")
        diagnostics = {
            **basis.diagnostics,
            "model": "kernel_cox_breslow",
            "basis_reused": bool(basis_reused),
            "l2": float(l2),
            "optimizer": "scipy.optimize.minimize L-BFGS-B",
            "optimizer_options": {"maxiter": int(max_iter), "ftol": float(ftol), "gtol": float(gtol), "maxls": int(maxls)},
            "optimizer_success": bool(result.success),
            "optimizer_message": str(result.message)[:200],
            "iterations": int(getattr(result, "nit", 0)),
            "function_evaluations": int(getattr(result, "nfev", 0)),
            "objective_value": float(final_loss),
            "objective_gradient_norm_inf": float(np.max(np.abs(final_grad))),
            "fit_seconds": fit_seconds,
            "n_events": int(np.sum(np.asarray(event) == 1)),
            "event_weight_sum": float(weights.sum()),
            "event_weight_max": float(weights.max()),
            "event_weight_min_nonzero": float(weights[weights > 0].min()) if bool((weights > 0).any()) else None,
            "event_weight_scheme": "weighted_events" if event_weights is not None else "uniform_1_over_n_events",
            "loss_normalization": "observed_event_count_or_total_event_weight",
            "penalty": "0.5*l2*||beta||^2 RKHS-consistent spectral L2",
            "convention_note": "Breslow partial likelihood objective; distinct from accepted Efron K03 component solver.",
            "prediction_scale": "higher spectral Cox risk score means earlier progression risk",
        }
        return cls(basis=basis, beta=beta, l2=float(l2), event_weights_used=weights, optimizer_result=result, diagnostics=diagnostics)

    def predict_raw(self, X_query: np.ndarray) -> np.ndarray:
        t0 = _time.perf_counter()
        Z = self.basis.transform(np.asarray(X_query, dtype=float))
        out = np.asarray(Z @ self.beta, dtype=float).reshape(-1)
        if not bool(np.isfinite(out).all()):
            raise KernelError("Kernel Cox produced non-finite query predictions")
        self.diagnostics["last_inference_seconds"] = float(_time.perf_counter() - t0)
        return out


@dataclass
class KernelRankingModel:
    basis: KernelEigenBasis
    beta: np.ndarray
    l2: float
    optimizer_result: Any
    diagnostics: dict[str, Any]

    @classmethod
    def fit(
        cls,
        X_train: np.ndarray,
        event: Sequence[int] | np.ndarray,
        time: Sequence[float] | np.ndarray,
        *,
        kernel_type: str,
        l2: float = KERNEL_L2_RANK,
        max_iter: int = KERNEL_MAX_ITER,
        ftol: float = KERNEL_FTOL,
        gtol: float = KERNEL_GTOL,
        maxls: int = KERNEL_MAXLS,
        polynomial_coefficient: float = KERNEL_POLY_COEF,
        basis: KernelEigenBasis | None = None,
    ) -> "KernelRankingModel":
        X = np.asarray(X_train, dtype=float)
        if basis is None:
            basis = fit_kernel_basis(
                X, kernel_type=kernel_type, polynomial_coefficient=polynomial_coefficient,
                eigenvalue_threshold=KERNEL_EIGEN_THRESHOLD,
            )
            basis_reused = False
        else:
            if basis.kernel_type != kernel_type or basis.p != X.shape[1]:
                raise KernelError("Provided kernel basis incompatible with ranking model")
            if abs(basis.polynomial_coefficient - float(polynomial_coefficient)) > 1e-12 and kernel_type == "polynomial":
                raise KernelError("Provided polynomial basis coefficient mismatch")
            basis_reused = True
        ev = np.asarray(event, dtype=int).reshape(-1)
        tm = np.asarray(time, dtype=float).reshape(-1)
        a_idx, b_idx = build_comparable_pairs(ev, tm)
        if len(a_idx) < 10:
            raise KernelError("Too few comparable training pairs for kernel ranking")
        t0 = _time.perf_counter()
        result = minimize(
            lambda beta: pairwise_objective_gradient(beta, basis.Z_train, a_idx, b_idx, l2=l2, pair_weights=None),
            np.zeros(basis.Z_train.shape[1], dtype=float),
            method="L-BFGS-B",
            jac=True,
            options={"maxiter": int(max_iter), "ftol": float(ftol), "gtol": float(gtol), "maxls": int(maxls)},
        )
        fit_seconds = float(_time.perf_counter() - t0)
        beta = np.asarray(result.x, dtype=float)
        if not bool(np.isfinite(beta).all()) or not np.isfinite(float(result.fun)):
            raise KernelError("Kernel ranking produced non-finite parameters/objective")
        final_loss, final_grad = pairwise_objective_gradient(
            beta, basis.Z_train, a_idx, b_idx, l2=l2, pair_weights=None
        )
        if not bool(result.success):
            raise KernelError(f"Kernel ranking did not converge: {result.message}")
        diagnostics = {
            **basis.diagnostics,
            "model": "kernel_pairwise_ranking",
            "basis_reused": bool(basis_reused),
            "l2": float(l2),
            "n_comparable_pairs": int(len(a_idx)),
            "pair_weighting": "uniform_mean_over_officially_comparable_pairs",
            "optimizer": "scipy.optimize.minimize L-BFGS-B",
            "optimizer_options": {"maxiter": int(max_iter), "ftol": float(ftol), "gtol": float(gtol), "maxls": int(maxls)},
            "optimizer_success": bool(result.success),
            "optimizer_message": str(result.message)[:200],
            "iterations": int(getattr(result, "nit", 0)),
            "function_evaluations": int(getattr(result, "nfev", 0)),
            "objective_value": float(final_loss),
            "objective_gradient_norm_inf": float(np.max(np.abs(final_grad))),
            "fit_seconds": fit_seconds,
            "penalty": "0.5*l2*||beta||^2 RKHS-consistent spectral L2",
            "prediction_scale": "higher pairwise score means earlier progression risk",
        }
        return cls(basis=basis, beta=beta, l2=float(l2), optimizer_result=result, diagnostics=diagnostics)

    def predict_raw(self, X_query: np.ndarray) -> np.ndarray:
        t0 = _time.perf_counter()
        Z = self.basis.transform(np.asarray(X_query, dtype=float))
        out = np.asarray(Z @ self.beta, dtype=float).reshape(-1)
        if not bool(np.isfinite(out).all()):
            raise KernelError("Kernel ranking produced non-finite query predictions")
        self.diagnostics["last_inference_seconds"] = float(_time.perf_counter() - t0)
        return out


@dataclass
class BalancedLinearRankingModel:
    feature_dimension: int
    beta: np.ndarray
    l2: float
    diagnostics: dict[str, Any]

    @classmethod
    def fit(
        cls,
        X_train: np.ndarray,
        event: Sequence[int] | np.ndarray,
        time: Sequence[float] | np.ndarray,
        *,
        l2: float = BALANCED_L2,
        max_iter: int = BALANCED_MAX_ITER,
        ftol: float = BALANCED_FTOL,
        gtol: float = BALANCED_GTOL,
        maxls: int = BALANCED_MAXLS,
    ) -> "BalancedLinearRankingModel":
        X = _validate_matrix(X_train, "X_train_balanced_ranking")
        ev = np.asarray(event, dtype=int).reshape(-1)
        tm = np.asarray(time, dtype=float).reshape(-1)
        a_idx, b_idx = build_comparable_pairs(ev, tm)
        if len(a_idx) < 10:
            raise KernelError("Too few comparable training pairs for balanced ranking")
        degrees, weights = pair_degree_weights(X.shape[0], a_idx, b_idx)
        t0 = _time.perf_counter()
        result = minimize(
            lambda beta: pairwise_linear_weighted_objective_gradient(
                beta, X, a_idx, b_idx, l2=l2, pair_weights=weights
            ),
            np.zeros(X.shape[1], dtype=float),
            method="L-BFGS-B",
            jac=True,
            options={"maxiter": int(max_iter), "ftol": float(ftol), "gtol": float(gtol), "maxls": int(maxls)},
        )
        fit_seconds = float(_time.perf_counter() - t0)
        beta = np.asarray(result.x, dtype=float)
        if not bool(np.isfinite(beta).all()) or not np.isfinite(float(result.fun)):
            raise KernelError("Balanced ranking produced non-finite parameters/objective")
        final_loss, final_grad = pairwise_linear_weighted_objective_gradient(
            beta, X, a_idx, b_idx, l2=l2, pair_weights=weights
        )
        if not bool(result.success):
            raise KernelError(f"Balanced ranking did not converge: {result.message}")
        diagnostics = {
            "model": "degree_balanced_linear_pairwise_ranking",
            "feature_space": "F_SHARED_TRANSFER_V2 encoded standard fold-local",
            "l2": float(l2),
            "n_features": int(X.shape[1]),
            "n_rows": int(X.shape[0]),
            "n_comparable_pairs": int(len(a_idx)),
            "pair_weight_formula": "1/sqrt(degree_i*degree_j) normalized sum_one",
            "pair_weight_sum": float(weights.sum()),
            "pair_weight_min": float(weights.min()),
            "pair_weight_max": float(weights.max()),
            "pair_weight_mean": float(weights.mean()),
            "effective_sample_size": float(1.0 / float(np.sum(weights * weights))),
            "optimizer": "scipy.optimize.minimize L-BFGS-B",
            "optimizer_options": {"maxiter": int(max_iter), "ftol": float(ftol), "gtol": float(gtol), "maxls": int(maxls)},
            "optimizer_success": bool(result.success),
            "optimizer_message": str(result.message)[:200],
            "iterations": int(getattr(result, "nit", 0)),
            "function_evaluations": int(getattr(result, "nfev", 0)),
            "objective_value": float(final_loss),
            "objective_gradient_norm_inf": float(np.max(np.abs(final_grad))),
            "fit_seconds": fit_seconds,
            "prediction_scale": "higher linear pairwise score means earlier progression risk",
        }
        return cls(feature_dimension=int(X.shape[1]), beta=beta, l2=float(l2), diagnostics=diagnostics)

    def predict_raw(self, X_query: np.ndarray) -> np.ndarray:
        Q = _validate_matrix(X_query, "X_query_balanced_ranking")
        if Q.shape[1] != self.feature_dimension:
            raise KernelError("Balanced ranking query feature dimension mismatch")
        out = np.asarray(Q @ self.beta, dtype=float).reshape(-1)
        if not bool(np.isfinite(out).all()):
            raise KernelError("Balanced ranking produced non-finite predictions")
        return out


def pair_weight_diagnostics(
    n_patients: int,
    a_idx: np.ndarray,
    b_idx: np.ndarray,
    event: np.ndarray,
    time: np.ndarray,
) -> dict[str, Any]:
    ev = np.asarray(event, dtype=int).reshape(-1)
    tm = np.asarray(time, dtype=float).reshape(-1)
    m = len(a_idx)
    if m == 0:
        raise KernelError("No comparable pairs for pair-weight diagnostics")
    degrees, weights = pair_degree_weights(n_patients, a_idx, b_idx)
    ess = float(1.0 / float(np.sum(weights * weights)))
    # Patient total incident pair weight; each pair split equally across endpoints for concentration.
    patient_weight = 0.5 * (
        np.bincount(a_idx, weights=weights, minlength=n_patients)
        + np.bincount(b_idx, weights=weights, minlength=n_patients)
    )
    patient_share = patient_weight / float(patient_weight.sum())
    share_sorted = np.sort(patient_share)[::-1]
    nz = np.sort(share_sorted[share_sorted > 0])
    gini = 0.0
    if len(nz) > 0:
        ranks = np.arange(1, len(nz) + 1, dtype=float)
        gini = float((2.0 * np.sum(ranks * nz) / (len(nz) * np.sum(nz))) - (len(nz) + 1) / len(nz))
    # Event/event versus event/censor pair contributions.
    is_event_a = ev[a_idx] == 1
    is_event_b = ev[b_idx] == 1
    # by construction all a are events; b may be event later or censored
    ee_mask = is_event_a & is_event_b
    ec_mask = is_event_a & (~is_event_b)
    def wsum(mask):
        return float(np.sum(weights[mask]))
    degree_summary = {
        "min": float(np.min(degrees)), "q25": float(np.quantile(degrees, 0.25)),
        "median": float(np.median(degrees)), "mean": float(np.mean(degrees)),
        "q75": float(np.quantile(degrees, 0.75)), "max": float(np.max(degrees)),
        "zero_degree_patients": int(np.sum(degrees == 0)),
    }
    return {
        "n_patients": int(n_patients),
        "n_comparable_pairs": int(m),
        "degree_distribution": degree_summary,
        "pair_weighting": "degree_balanced_1_over_sqrt_product_normalized_sum_one",
        "pair_weight_sum": float(weights.sum()),
        "pair_weight_min": float(weights.min()),
        "pair_weight_max": float(weights.max()),
        "pair_weight_mean": float(weights.mean()),
        "pair_weight_median": float(np.median(weights)),
        "pair_weight_quantiles": {
            "q01": float(np.quantile(weights, 0.01)), "q10": float(np.quantile(weights, 0.10)),
            "q25": float(np.quantile(weights, 0.25)), "q50": float(np.quantile(weights, 0.50)),
            "q75": float(np.quantile(weights, 0.75)), "q90": float(np.quantile(weights, 0.90)),
            "q99": float(np.quantile(weights, 0.99)),
        },
        "effective_sample_size": ess,
        "uniform_pair_effective_sample_size": float(m),
        "ess_fraction_of_uniform_pairs": float(ess / m),
        "patient_influence_concentration": {
            "patient_weight_share_top1": float(share_sorted[0]) if len(share_sorted) else 0.0,
            "patient_weight_share_top5": float(np.sum(share_sorted[:5])) if len(share_sorted) else 0.0,
            "patient_weight_share_top10pct": float(np.sum(share_sorted[: max(1, int(np.ceil(0.1 * n_patients)))])) if len(share_sorted) else 0.0,
            "patient_weight_sum": 1.0,
            "patient_weight_gini_nonzero": gini,
            "max_patient_incident_pair_weight": float(np.max(patient_weight)) if len(patient_weight) else 0.0,
            "zero_patient_weight_count": int(np.sum(patient_weight == 0.0)),
        },
        "pair_type_contributions": {
            "event_event_pairs": int(np.sum(ee_mask)),
            "event_censor_pairs": int(np.sum(ec_mask)),
            "event_event_weight_sum": wsum(ee_mask),
            "event_censor_weight_sum": wsum(ec_mask),
            "event_event_weight_fraction": float(wsum(ee_mask)),
            "event_censor_weight_fraction": float(wsum(ec_mask)),
        },
        "weighted_vs_uniform_degree_influence_note": "Weights are normalized to sum one; event/event and event/censor contributions are reported without clinical interpretation.",
    }

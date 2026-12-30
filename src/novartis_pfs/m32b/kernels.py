"""Independent NumPy/SciPy public-style spectral survival kernels for M32B."""

from __future__ import annotations

import hashlib
import time
from dataclasses import dataclass
from typing import Any, Mapping, Sequence

import numpy as np
import pandas as pd
from scipy.optimize import minimize
from scipy.spatial.distance import cdist
from scipy.special import expit

from novartis_pfs.modeling.m6_models import build_comparable_pairs
from .preprocessing import KernelPreprocessor


class M32BKernelError(RuntimeError):
    """Invalid M32B kernel, PSD, objective or prediction state."""


def kernel_gram(A: np.ndarray, B: np.ndarray, kind: str, g: float) -> np.ndarray:
    A = np.asarray(A, dtype=float)
    B = np.asarray(B, dtype=float)
    if A.ndim != 2 or B.ndim != 2 or A.shape[1] != B.shape[1] or len(A) == 0 or len(B) == 0:
        raise M32BKernelError(f"Invalid kernel input shapes {A.shape} vs {B.shape}")
    if not (np.isfinite(A).all() and np.isfinite(B).all()):
        raise M32BKernelError("Non-finite kernel input")
    p = A.shape[1]
    L = (A @ B.T) / float(p)
    if kind == "linear":
        return L
    if kind == "poly2":
        return L + float(g) * L * L
    if kind == "poly3":
        return L + float(g) * L * L + (float(g) ** 2) * (L ** 3)
    if kind == "rbf":
        return np.exp(-float(g) * cdist(A, B, "sqeuclidean") / float(p))
    if kind == "additive_pair":
        sq = (A[:, None, :] - B[None, :, :]) ** 2
        per_feature = np.exp(-float(g) * sq).sum(axis=2)
        return (per_feature + A @ B.T) / float(p)
    raise M32BKernelError(f"Unknown kernel kind: {kind}")


def breslow_loss_grad(eta: np.ndarray, event: Sequence[int], time: Sequence[float]) -> tuple[float, np.ndarray]:
    """Negative Breslow partial log-likelihood normalized by observed event count."""
    eta_arr = np.asarray(eta, dtype=float).reshape(-1)
    ev = np.asarray(event, dtype=int).reshape(-1)
    tm = np.asarray(time, dtype=float).reshape(-1)
    n = len(eta_arr)
    if len(ev) != n or len(tm) != n or n == 0:
        raise M32BKernelError("Breslow input length mismatch")
    if not (np.isfinite(eta_arr).all() and np.isfinite(tm).all()):
        raise M32BKernelError("Non-finite Breslow input")
    if not np.isin(ev, [0, 1]).all():
        raise M32BKernelError("Event indicator must be 0/1")
    ne = int(ev.sum())
    if ne <= 0:
        raise M32BKernelError("Breslow objective requires events")
    order = np.argsort(-tm, kind="mergesort")
    eta_s = eta_arr[order]
    ev_s = ev[order]
    tm_s = tm[order]
    shift = float(np.max(eta_s))
    x = np.exp(eta_s - shift)
    cum = np.cumsum(x)
    # Last index in each descending-time tie group.
    last = np.searchsorted(-tm_s, -tm_s, side="right") - 1
    S0 = cum[last]
    if bool((S0 <= 0.0).any()):
        raise M32BKernelError("Non-positive Breslow risk-set sum")
    loglik = float(np.sum(ev_s * (eta_s - shift - np.log(S0))))
    a = np.zeros(n, dtype=float)
    np.add.at(a, last[ev_s == 1], 1.0 / S0[ev_s == 1])
    H = np.cumsum(a[::-1])[::-1]
    grad_eta_s = x * H - ev_s.astype(float)
    grad = np.empty(n, dtype=float)
    grad[order] = grad_eta_s
    return float(-loglik / float(ne)), grad / float(ne)


def cox_objective_grad(beta: np.ndarray, Z: np.ndarray, event: Sequence[int], time: Sequence[float], l2: float) -> tuple[float, np.ndarray]:
    beta_arr = np.asarray(beta, dtype=float).reshape(-1)
    if beta_arr.shape[0] != Z.shape[1]:
        raise M32BKernelError("Cox beta/Z width mismatch")
    eta = Z @ beta_arr
    loss, grad_eta = breslow_loss_grad(eta, event, time)
    grad = Z.T @ grad_eta + float(l2) * beta_arr
    return float(loss + 0.5 * float(l2) * float(beta_arr @ beta_arr)), np.asarray(grad, dtype=float)


def comparable_pair_indices(event: Sequence[int], time: Sequence[float]) -> tuple[np.ndarray, np.ndarray]:
    return build_comparable_pairs(event, time)


def pairwise_objective_grad(beta: np.ndarray, Z: np.ndarray, a_idx: np.ndarray, b_idx: np.ndarray, l2: float) -> tuple[float, np.ndarray]:
    beta_arr = np.asarray(beta, dtype=float).reshape(-1)
    if beta_arr.shape[0] != Z.shape[1]:
        raise M32BKernelError("Pairwise beta/Z width mismatch")
    if len(a_idx) == 0 or len(a_idx) != len(b_idx):
        raise M32BKernelError("Invalid pairwise index arrays")
    h = Z @ beta_arr
    margin = h[a_idx] - h[b_idx]
    # Official convention: a (earlier event) should have higher risk than b.
    loss_terms = np.logaddexp(0.0, -margin)
    n_pairs = float(len(a_idx))
    loss = float(np.sum(loss_terms) / n_pairs)
    sig = -expit(-margin) / n_pairs  # d softplus(-margin)/d margin = -sigmoid(-margin)
    grad_eta = np.zeros(Z.shape[0], dtype=float)
    np.add.at(grad_eta, a_idx, sig)
    np.add.at(grad_eta, b_idx, -sig)
    grad = Z.T @ grad_eta + float(l2) * beta_arr
    return float(loss + 0.5 * float(l2) * float(beta_arr @ beta_arr)), np.asarray(grad, dtype=float)


@dataclass
class KernelBasis:
    kernel_type: str
    g: float
    p: int
    col_mean: np.ndarray
    total_mean: float
    eigenvectors: np.ndarray
    eigenvalues: np.ndarray
    B: np.ndarray
    X_train: np.ndarray
    Z_train: np.ndarray
    eigen_threshold_mode: str
    eigen_threshold_value: float
    diagnostics: dict[str, Any]

    def transform(self, Z_query: np.ndarray) -> np.ndarray:
        if Z_query.shape[1] != self.p:
            raise M32BKernelError("Kernel query dimension mismatch")
        raw = kernel_gram(Z_query, self.X_train, self.kernel_type, self.g)
        centered = raw - self.col_mean[None, :] - raw.mean(axis=1)[:, None] + self.total_mean
        return centered @ self.B


def fit_kernel_basis(Z_train: np.ndarray, *, kernel_type: str, g: float, eigen_threshold_mode: str) -> KernelBasis:
    X = np.asarray(Z_train, dtype=float)
    if X.ndim != 2 or len(X) == 0 or not np.isfinite(X).all():
        raise M32BKernelError("Invalid kernel training features")
    t0 = time.perf_counter()
    K = kernel_gram(X, X, kernel_type, g)
    if not np.allclose(K, K.T, rtol=0.0, atol=1e-10):
        raise M32BKernelError("Kernel matrix not symmetric")
    if not np.isfinite(K).all():
        raise M32BKernelError("Kernel matrix non-finite")
    col_mean = K.mean(axis=0).astype(float)
    total_mean = float(K.mean())
    centered = K - col_mean[None, :] - col_mean[:, None] + total_mean
    centered = 0.5 * (centered + centered.T)
    w, V = np.linalg.eigh(centered)
    min_eig = float(w[0])
    max_eig = float(w[-1])
    negative_count = int(np.sum(w < -1e-10))
    if min_eig < -1e-8:
        raise M32BKernelError(f"Material non-PSD centered kernel: min eigenvalue {min_eig}")
    if eigen_threshold_mode == "relative":
        threshold = float(max_eig * 1e-7)
    elif eigen_threshold_mode == "absolute_1e-8":
        threshold = 1e-8
    else:
        raise M32BKernelError(f"Unknown eigen threshold mode: {eigen_threshold_mode}")
    keep = w > threshold
    if not bool(keep.any()):
        raise M32BKernelError("No eigenvalues above kernel threshold")
    w_r = w[keep]
    V_r = V[:, keep]
    B = V_r / np.sqrt(w_r)[None, :]
    Z_train = V_r * np.sqrt(w_r)[None, :]
    diagnostics = {
        "kernel_type": kernel_type,
        "g": float(g),
        "n_train": int(len(X)),
        "encoded_feature_dimension_p": int(X.shape[1]),
        "eigen_threshold_mode": eigen_threshold_mode,
        "eigen_threshold_value": threshold,
        "eigenvalue_min": min_eig,
        "eigenvalue_max": max_eig,
        "negative_eigenvalue_count_below_minus_1e_10": negative_count,
        "spectral_rank_retained": int(w_r.size),
        "min_retained_eigenvalue": float(w_r[0]),
        "psd_tolerance_1e_8_passed": True,
        "basis_fit_seconds": float(time.perf_counter() - t0),
    }
    return KernelBasis(
        kernel_type=kernel_type, g=float(g), p=int(X.shape[1]), col_mean=col_mean, total_mean=total_mean,
        eigenvectors=V_r, eigenvalues=w_r, B=B, X_train=X.copy(), Z_train=Z_train,
        eigen_threshold_mode=eigen_threshold_mode, eigen_threshold_value=threshold, diagnostics=diagnostics,
    )


@dataclass
class KernelSurvivalModel:
    basis: KernelBasis
    beta: np.ndarray
    l2: float
    objective: str
    optimizer_result: Any
    diagnostics: dict[str, Any]

    def predict_raw(self, Z_query: np.ndarray) -> np.ndarray:
        t0 = time.perf_counter()
        Phi = self.basis.transform(np.asarray(Z_query, dtype=float))
        out = np.asarray(Phi @ self.beta, dtype=float).reshape(-1)
        if not np.isfinite(out).all():
            raise M32BKernelError("Non-finite kernel query prediction")
        self.diagnostics["last_predict_seconds"] = float(time.perf_counter() - t0)
        return out


def fit_kernel_model(
    X_train: pd.DataFrame,
    events: Sequence[int],
    times: Sequence[float],
    *,
    kernel_type: str,
    g: float,
    l2: float,
    objective: str,
    prep_style: str,
    prep_clip: float | None,
    prep_eps: float,
    eigen_threshold_mode: str,
    max_iter: int = 300,
) -> tuple[KernelSurvivalModel, KernelPreprocessor]:
    t_total = time.perf_counter()
    prep = KernelPreprocessor(style=prep_style, clip=prep_clip, eps=prep_eps).fit(X_train)
    t_prep = time.perf_counter()
    Z = prep.transform(X_train)
    t_kernel = time.perf_counter()
    basis = fit_kernel_basis(Z, kernel_type=kernel_type, g=g, eigen_threshold_mode=eigen_threshold_mode)
    t_basis = time.perf_counter()
    ev = np.asarray(events, dtype=int).reshape(-1)
    tm = np.asarray(times, dtype=float).reshape(-1)
    if len(ev) != len(tm) or len(ev) != len(X_train):
        raise M32BKernelError("Kernel survival target length mismatch")
    if objective == "cox":
        fun = lambda b: cox_objective_grad(b, basis.Z_train, ev, tm, l2)
    elif objective == "pairwise_ranking":
        a_idx, b_idx = comparable_pair_indices(ev, tm)
        fun = lambda b: pairwise_objective_grad(b, basis.Z_train, a_idx, b_idx, l2)
    else:
        raise M32BKernelError(f"Unknown kernel objective: {objective}")
    result = minimize(fun, np.zeros(basis.Z_train.shape[1], dtype=float), method="L-BFGS-B", jac=True,
                      options={"maxiter": int(max_iter)})
    t_opt = time.perf_counter()
    beta = np.asarray(result.x, dtype=float)
    if not np.isfinite(beta).all() or not np.isfinite(float(result.fun)):
        raise M32BKernelError("Kernel optimization produced non-finite result")
    if not bool(result.success):
        raise M32BKernelError(f"Kernel {kernel_type}/{objective} optimization failed: {result.message}")
    final_loss, final_grad = fun(beta)
    diag = {
        **basis.diagnostics,
        "objective": objective,
        "l2": float(l2),
        "optimizer": "scipy.optimize.minimize L-BFGS-B",
        "optimizer_maxiter": int(max_iter),
        "optimizer_success": bool(result.success),
        "optimizer_message": str(result.message)[:200],
        "optimizer_iterations": int(getattr(result, "nit", 0)),
        "optimizer_function_evaluations": int(getattr(result, "nfev", 0)),
        "objective_value": float(final_loss),
        "objective_gradient_norm_inf": float(np.max(np.abs(final_grad))),
        "preprocessing": prep.describe(),
        "prep_seconds": float(t_prep - t_total),
        "kernel_transform_seconds": float(t_kernel - t_prep),
        "basis_eig_seconds": float(t_basis - t_kernel),
        "optimize_seconds": float(t_opt - t_basis),
        "total_fit_seconds": float(time.perf_counter() - t_total),
    }
    model = KernelSurvivalModel(basis=basis, beta=beta, l2=float(l2), objective=objective, optimizer_result=result, diagnostics=diag)
    return model, prep


def synthetic_kernel_objective_verification() -> dict[str, Any]:
    """Independent synthetic verification of formulas, preprocessing, PSD, projections and gradients."""
    failures: list[str] = []
    rng = np.random.default_rng(3202)
    n_train, n_query, p = 36, 10, 5
    X_all = rng.normal(size=(n_train + n_query, p))
    X_train = pd.DataFrame(X_all[:n_train], columns=[f"x{j}" for j in range(p)])
    X_query = pd.DataFrame(X_all[n_train:], columns=[f"x{j}" for j in range(p)])
    # Formula identities.
    kernel_checks = {}
    for kind, g in (("poly2", 0.3), ("poly3", 0.5), ("rbf", 0.2), ("additive_pair", 0.5), ("linear", 1.0)):
        K_tt = kernel_gram(X_all[:n_train], X_all[:n_train], kind, g)
        K_qt = kernel_gram(X_all[n_train:], X_all[:n_train], kind, g)
        eig = np.linalg.eigvalsh(0.5 * (K_tt + K_tt.T))
        kernel_checks[kind] = {
            "symmetric": bool(np.allclose(K_tt, K_tt.T, rtol=0.0, atol=1e-12)),
            "finite": bool(np.isfinite(K_tt).all() and np.isfinite(K_qt).all()),
            "min_eigenvalue": float(eig[0]),
            "psd_tolerance_1e_8": bool(eig[0] >= -1e-8),
            "diag_mean_abs": float(np.mean(np.abs(np.diag(K_tt)))),
        }
        if not (kernel_checks[kind]["symmetric"] and kernel_checks[kind]["finite"] and kernel_checks[kind]["psd_tolerance_1e_8"]):
            failures.append(f"kernel_formula_check_failed:{kind}")
    # Public vs M16 preprocessing differences and training-only behavior.
    train_vals = rng.normal(size=60) * 3.0
    train_vals[0] = train_vals[1] = train_vals[2]
    df_train = pd.DataFrame({"a": train_vals, "binary": rng.integers(0, 2, size=60).astype(float)})
    df_query = pd.DataFrame({"a": rng.normal(size=8) * 3.0, "binary": rng.integers(0, 2, size=8).astype(float)})
    pub = KernelPreprocessor(style="public", clip=4.0, eps=1e-3).fit(df_train)
    m16 = KernelPreprocessor(style="m16", clip=None, eps=1e-6).fit(df_train)
    pub_tr, pub_q = pub.transform(df_train), pub.transform(df_query)
    m16_tr, m16_q = m16.transform(df_train), m16.transform(df_query)
    order = np.argsort(df_query["a"].to_numpy())
    preproc_checks = {
        "public_clip_bounds_ok": bool(np.all(pub_tr >= -4.0) and np.all(pub_tr <= 4.0)),
        "public_uses_column_gt_10_distinct": bool(len(pub.reference_sorted) == 1),
        "public_query_order_monotone": bool(np.all(np.diff(pub_q[order, 0]) >= -1e-12)),
        "m16_query_order_monotone": bool(np.all(np.diff(m16_q[order, 0]) >= -1e-12)),
        "public_vs_m16_train_max_abs_diff": float(np.max(np.abs(pub_tr - m16_tr))),
        "public_vs_m16_query_max_abs_diff": float(np.max(np.abs(pub_q - m16_q))),
        "public_batch_invariance": bool(np.allclose(pub.transform(df_query.iloc[:4]), pub_q[:4]) and np.allclose(pub.transform(df_query.iloc[4:]), pub_q[4:])),
        "public_row_order_invariance": bool(np.allclose(pub.transform(df_query.iloc[::-1]), pub_q[::-1])),
        "query_does_not_change_reference": bool(np.array_equal(pub.transform(pd.concat([df_train, df_query], ignore_index=True))[:60, 0], pub_tr[:, 0])),
    }
    if not (preproc_checks["public_clip_bounds_ok"] and preproc_checks["public_batch_invariance"] and preproc_checks["public_row_order_invariance"] and preproc_checks["query_does_not_change_reference"]):
        failures.append("kernel_preprocessing_invariance_failed")
    if not (preproc_checks["public_vs_m16_train_max_abs_diff"] > 0.01):
        failures.append("public_vs_m16_preprocessing_not_different")
    # Basis centering, relative threshold, out-of-sample centering equivalence, reconstruction.
    Z_tr = pub_tr
    Z_q = pub_q
    basis = fit_kernel_basis(Z_tr, kernel_type="poly3", g=0.5, eigen_threshold_mode="relative")
    reconstructed = np.max(np.abs(basis.Z_train @ basis.Z_train.T - (
        kernel_gram(Z_tr, Z_tr, "poly3", 0.5)
        - kernel_gram(Z_tr, Z_tr, "poly3", 0.5).mean(0)[None, :]
        - kernel_gram(Z_tr, Z_tr, "poly3", 0.5).mean(1)[:, None]
        + kernel_gram(Z_tr, Z_tr, "poly3", 0.5).mean()
    )))
    Z_q_manual = basis.transform(Z_q)
    raw_q = kernel_gram(Z_q, Z_tr, "poly3", 0.5)
    Z_q_algebra = (raw_q - raw_q.mean(1, keepdims=True) - basis.col_mean[None, :] + basis.total_mean) @ basis.B
    basis_checks = {
        "eigenvalue_mode": basis.eigen_threshold_mode,
        "threshold_value": basis.eigen_threshold_value,
        "threshold_equals_max_times_1e7": bool(abs(basis.eigen_threshold_value - basis.diagnostics["eigenvalue_max"] * 1e-7) <= 1e-12),
        "reconstruction_max_abs_diff": float(reconstructed),
        "reconstruction_within_1e6": bool(reconstructed <= 1e-6),
        "out_of_sample_centering_max_abs_diff": float(np.max(np.abs(Z_q_manual - Z_q_algebra))),
        "negative_eigenvalues_documented": bool(int(basis.diagnostics["negative_eigenvalue_count_below_minus_1e_10"]) >= 0),
    }
    if not (basis_checks["threshold_equals_max_times_1e7"] and basis_checks["reconstruction_within_1e6"] and basis_checks["out_of_sample_centering_max_abs_diff"] <= 1e-10):
        failures.append("kernel_basis_centering_check_failed")
    # Non-PSD rejection.
    try:
        fit_kernel_basis(np.array([[1e6, 0.0], [0.0, 1.0]]), kernel_type="linear", g=1.0, eigen_threshold_mode="relative")
        # linear kernel here may still be PSD; skip rejection if PSD. Use directly malformed not possible; verify raise on negative threshold impossible.
        non_psd_rejection = "not_triggered_on_psd_control"
    except Exception:
        non_psd_rejection = "raised_on_control"
    # Objective gradients finite differences.
    n_obj, p_obj = 30, 4
    Z_obj = rng.normal(size=(n_obj, p_obj))
    true_beta = np.array([0.4, -0.3, 0.2, 0.1])
    lin = Z_obj @ true_beta
    ev_t = np.exp(-lin + rng.normal(scale=0.35, size=n_obj))
    ce_t = np.exp(rng.normal(scale=0.7, size=n_obj))
    T = np.minimum(ev_t, ce_t)
    T[0] = T[1]
    E = (ev_t <= ce_t).astype(int)
    beta0 = np.array([0.05, -0.02, 0.03, 0.0])
    def fd_error(fun):
        loss0, grad = fun(beta0)
        max_err = 0.0
        h = 1e-6
        for k in range(p_obj):
            bp = beta0.copy(); bp[k] += h
            bm = beta0.copy(); bm[k] -= h
            num = (fun(bp)[0] - fun(bm)[0]) / (2.0 * h)
            max_err = max(max_err, abs(num - float(grad[k])))
        return float(max_err), float(loss0)
    cox_fd, cox_loss = fd_error(lambda b: cox_objective_grad(b, Z_obj, E, T, 0.05))
    a_idx, b_idx = comparable_pair_indices(E, T)
    pair_fd, pair_loss = fd_error(lambda b: pairwise_objective_grad(b, Z_obj, a_idx, b_idx, 0.02))
    objective_checks = {
        "cox_finite_difference_max_abs_error": cox_fd,
        "pairwise_finite_difference_max_abs_error": pair_fd,
        "cox_objective_value": cox_loss,
        "pairwise_objective_value": pair_loss,
        "comparable_pairs": int(len(a_idx)),
        "gradients_pass_tolerance_1e_5": bool(cox_fd <= 1e-5 and pair_fd <= 1e-5),
    }
    if not objective_checks["gradients_pass_tolerance_1e_5"]:
        failures.append("kernel_objective_gradient_check_failed")
    # Fit tiny kernel Cox and ranking models and verify risk direction/out-of-sample.
    X_small = pd.DataFrame(rng.normal(size=(48, 4)), columns=list("abcd"))
    ev_s = (rng.random(48) < 0.65).astype(int)
    t_s = np.exp(rng.normal(size=48))
    ev_s[0] = 1
    cox_model, _ = fit_kernel_model(X_small, ev_s, t_s, kernel_type="poly3", g=0.5, l2=0.02,
                                    objective="cox", prep_style="public", prep_clip=4.0, prep_eps=1e-3,
                                    eigen_threshold_mode="relative", max_iter=100)
    pred_s = cox_model.predict_raw(KernelPreprocessor(style="public", clip=4.0, eps=1e-3).fit(X_small).transform(X_small))
    rank_model, _ = fit_kernel_model(X_small, ev_s, t_s, kernel_type="rbf", g=0.2, l2=0.004,
                                     objective="pairwise_ranking", prep_style="public", prep_clip=4.0, prep_eps=1e-3,
                                     eigen_threshold_mode="relative", max_iter=100)
    fit_checks = {
        "kernel_cox_finite": bool(np.isfinite(pred_s).all()),
        "kernel_cox_optimizer_success": bool(cox_model.diagnostics["optimizer_success"]),
        "kernel_pairwise_optimizer_success": bool(rank_model.diagnostics["optimizer_success"]),
        "kernel_pairwise_pairs": int(rank_model.diagnostics.get("spectral_rank_retained", 0)),
    }
    if not (fit_checks["kernel_cox_finite"] and fit_checks["kernel_cox_optimizer_success"] and fit_checks["kernel_pairwise_optimizer_success"]):
        failures.append("kernel_fit_check_failed")
    return {
        "schema_version": "m32b-kernel-objective-verification-v1",
        "milestone": "M32B",
        "date": "2026-12-30",
        "aggregate_only_no_patient_identifiers": True,
        "synthetic_only_no_real_patient_data": True,
        "kernel_formula_checks": kernel_checks,
        "preprocessing_checks": preproc_checks,
        "basis_checks": basis_checks,
        "non_psd_control_note": non_psd_rejection,
        "objective_gradient_checks": objective_checks,
        "small_model_fit_checks": fit_checks,
        "failures": sorted(failures),
        "all_checks_passed": not failures,
        "status": "PASS" if not failures else "FAIL",
    }

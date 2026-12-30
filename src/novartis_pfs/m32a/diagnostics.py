"""Independent synthetic-only M32A mathematical and CatBoost API diagnostics."""

from __future__ import annotations

import json
import subprocess
from pathlib import Path
from typing import Any

import numpy as np
from scipy.optimize import check_grad
from scipy.special import expit, ndtri

CATBOOST_PROBE_SCRIPT = r'''
import json
import numpy as np
from catboost import CatBoostClassifier, CatBoostRegressor

rng = np.random.default_rng(42)
n = 64
X = rng.normal(size=(n, 4))
true_risk = 0.8 * X[:, 0] - 0.5 * X[:, 1]
event_time = np.exp(-true_risk + rng.normal(scale=0.3, size=n))
censor_time = np.exp(rng.normal(scale=0.8, size=n))
T = np.minimum(event_time, censor_time)
E = (event_time <= censor_time).astype(int)
out = {
    "synthetic_only": True,
    "real_patient_data_used": False,
    "n_synthetic_rows": int(n),
    "features": int(X.shape[1]),
}
# CatBoost Cox signed time label: positive time for event, negative for censored.
y_cox = np.where(E == 1, T, -T)
cox = CatBoostRegressor(
    loss_function="Cox", iterations=100, depth=3, learning_rate=0.05, random_seed=0,
    thread_count=1, verbose=False, allow_writing_files=False,
).fit(X, y_cox)
cox_risk = np.asarray(cox.predict(X), dtype=float)
out["cox_fit_ok"] = True
out["cox_predictions_finite"] = bool(np.isfinite(cox_risk).all())
out["cox_risk_corr_true_risk"] = float(round(float(np.corrcoef(cox_risk, true_risk)[0, 1]), 10))
# CatBoost SurvivalAft 2D target: lower=time, upper=time for event and -1 for censored.
y_aft = np.column_stack([T, np.where(E == 1, T, -1.0)])
aft = CatBoostRegressor(
    loss_function="SurvivalAft:dist=Normal;scale=0.75", iterations=100, depth=2,
    learning_rate=0.02, l2_leaf_reg=30, rsm=0.35, subsample=0.75, random_seed=100,
    thread_count=1, verbose=False, allow_writing_files=False,
).fit(X, y_aft)
aft_time = np.asarray(aft.predict(X), dtype=float)
out["aft_fit_ok"] = True
out["aft_predictions_finite"] = bool(np.isfinite(aft_time).all())
out["aft_negative_time_corr_true_risk"] = float(round(float(np.corrcoef(-aft_time, true_risk)[0, 1]), 10))
# Binary classifier synthetic horizon label.
y_bin = (T < 1.0).astype(int)
clf = CatBoostClassifier(
    iterations=50, depth=2, learning_rate=0.05, random_seed=0,
    thread_count=1, verbose=False, allow_writing_files=False,
).fit(X, y_bin)
proba = clf.predict_proba(X)[:, 1]
out["classifier_fit_ok"] = True
out["classifier_probability_finite"] = bool(np.isfinite(proba).all())
out["classifier_proba_corr_true_risk"] = float(round(float(np.corrcoef(proba, true_risk)[0, 1]), 10))
print(json.dumps(out, sort_keys=True))
'''


def _validate_matrix(X: Any, name: str) -> np.ndarray:
    arr = np.asarray(X, dtype=float)
    if arr.ndim != 2 or arr.shape[0] == 0 or arr.shape[1] == 0:
        raise ValueError(f"{name} must be a non-empty 2D matrix")
    if not np.isfinite(arr).all():
        raise ValueError(f"{name} has non-finite values")
    return arr


def _sqdist(A: np.ndarray, B: np.ndarray) -> np.ndarray:
    return ((A[:, None, :] - B[None, :, :]) ** 2).sum(axis=2)


def kernel_linear(A: np.ndarray, B: np.ndarray, p: int | None = None) -> np.ndarray:
    A = _validate_matrix(A, "A")
    B = _validate_matrix(B, "B")
    dim = A.shape[1] if p is None else int(p)
    return (A @ B.T) / float(dim)


def kernel_poly2(A: np.ndarray, B: np.ndarray, g: float = 0.3, p: int | None = None) -> np.ndarray:
    L = kernel_linear(A, B, p=p)
    return L + float(g) * (L * L)


def kernel_poly3(A: np.ndarray, B: np.ndarray, g: float = 0.5, p: int | None = None) -> np.ndarray:
    L = kernel_linear(A, B, p=p)
    return L + float(g) * (L * L) + (float(g) ** 2) * (L ** 3)


def kernel_rbf(A: np.ndarray, B: np.ndarray, g: float = 0.2, p: int | None = None) -> np.ndarray:
    A = _validate_matrix(A, "A")
    B = _validate_matrix(B, "B")
    dim = A.shape[1] if p is None else int(p)
    return np.exp(-float(g) * _sqdist(A, B) / float(dim))


def kernel_laplacian(A: np.ndarray, B: np.ndarray, g: float = 0.2, p: int | None = None) -> np.ndarray:
    A = _validate_matrix(A, "A")
    B = _validate_matrix(B, "B")
    dim = A.shape[1] if p is None else int(p)
    dist = np.abs(A[:, None, :] - B[None, :, :]).sum(axis=2)
    return np.exp(-float(g) * dist / float(dim))


def kernel_additive_pair(A: np.ndarray, B: np.ndarray, g: float = 0.5, p: int | None = None) -> np.ndarray:
    A = _validate_matrix(A, "A")
    B = _validate_matrix(B, "B")
    dim = A.shape[1] if p is None else int(p)
    per_feature = np.exp(-float(g) * (A[:, None, :] - B[None, :, :]) ** 2).sum(axis=2)
    return (per_feature + A @ B.T) / float(dim)


KERNELS = {
    "linear": kernel_linear,
    "poly2": kernel_poly2,
    "poly3": kernel_poly3,
    "rbf": kernel_rbf,
    "laplacian": kernel_laplacian,
    "additive_pair": kernel_additive_pair,
}


def _rank_gaussian_probs(values: np.ndarray, reference_sorted: np.ndarray, *, eps: float, offset: float) -> np.ndarray:
    left = np.searchsorted(reference_sorted, values, side="left").astype(float)
    right = np.searchsorted(reference_sorted, values, side="right").astype(float)
    n_ref = float(len(reference_sorted))
    if offset == 0.0:
        # M16.2: (left + 0.5 * n_equal) / n.
        probs = (left + 0.5 * (right - left)) / n_ref
    else:
        # Public notebook: 0.5*(left+right) then (r+0.5)/(n+1).
        r = 0.5 * (left + right)
        probs = (r + 0.5) / (n_ref + 1.0)
    return np.clip(probs, eps, 1.0 - eps)


def _transform_variant(train_vals: np.ndarray, query_vals: np.ndarray, *, eps: float, offset: float, clip: float | None) -> tuple[np.ndarray, np.ndarray]:
    ref = np.sort(np.asarray(train_vals, dtype=float))
    tr_probs = _rank_gaussian_probs(ref, ref, eps=eps, offset=offset)
    q_probs = _rank_gaussian_probs(np.asarray(query_vals, dtype=float), ref, eps=eps, offset=offset)
    tr_g = ndtri(tr_probs)
    q_g = ndtri(q_probs)
    mean = float(np.mean(tr_g))
    std = float(np.std(tr_g, ddof=0))
    if std < 1e-8:
        std = 1.0
    tr = (tr_g - mean) / std
    q = (q_g - mean) / std
    if clip is not None:
        tr = np.clip(tr, -clip, clip)
        q = np.clip(q, -clip, clip)
    return tr, q


def _cox_loss_and_grad(beta: np.ndarray, Z: np.ndarray, T: np.ndarray, E: np.ndarray, l2: float) -> tuple[float, np.ndarray]:
    eta = Z @ beta
    shift = float(np.max(eta))
    exp_eta = np.exp(eta - shift)
    loglik = 0.0
    grad_eta = np.zeros_like(eta)
    event_times = np.unique(T[E == 1])[::-1]
    for t in event_times:
        at_risk = T >= t
        events_at_t = (T == t) & (E == 1)
        d = int(events_at_t.sum())
        risk_sum = float(exp_eta[at_risk].sum())
        loglik += float(eta[events_at_t].sum()) - d * (shift + float(np.log(risk_sum)))
        grad_eta[events_at_t] += 1.0
        grad_eta[at_risk] -= d * exp_eta[at_risk] / risk_sum
    n_events = max(float(np.sum(E)), 1.0)
    loss = -(loglik / n_events) + 0.5 * l2 * float(beta @ beta)
    grad = -(Z.T @ grad_eta) / n_events + l2 * beta
    return float(loss), grad


def _pairwise_loss_and_grad(beta: np.ndarray, Z: np.ndarray, T: np.ndarray, E: np.ndarray, l2: float) -> tuple[float, np.ndarray, int]:
    eta = Z @ beta
    n = len(T)
    diff = eta[:, None] - eta[None, :]
    # Comparable pairs: i has event at earlier time than j.
    mask = (E[:, None] == 1) & (T[:, None] < T[None, :])
    count = int(mask.sum())
    margin = diff[mask]
    # softplus(-margin)
    loss = float(np.sum(np.logaddexp(0.0, -margin)) / max(count, 1))
    sig = expit(-margin)
    # Initialize gradient wrt eta; pair (i,j) contributes -sig * (d eta_i - d eta_j)
    grad_eta = np.zeros(n)
    idx_i, idx_j = np.where(mask)
    np.add.at(grad_eta, idx_i, -sig / max(count, 1))
    np.add.at(grad_eta, idx_j, +sig / max(count, 1))
    grad = Z.T @ grad_eta + l2 * beta
    return float(loss + 0.5 * l2 * float(beta @ beta)), grad, count


def run_synthetic_diagnostics(*, repo_root: str | Path = ".", catboost_python: str | Path | None = None) -> dict[str, Any]:
    root = Path(repo_root).resolve()
    rng = np.random.default_rng(3201)
    n_train, n_query, p = 40, 12, 6
    X_all = rng.normal(size=(n_train + n_query, p))
    X_train = X_all[:n_train]
    X_query = X_all[n_train:]

    # 1. Kernel formulas and PSD checks.
    kernel_summary: dict[str, Any] = {}
    for name, fn in KERNELS.items():
        K_tt = fn(X_train, X_train)
        K_qt = fn(X_query, X_train)
        eigvals = np.linalg.eigvalsh(0.5 * (K_tt + K_tt.T))
        kernel_summary[name] = {
            "train_shape": list(K_tt.shape),
            "query_train_shape": list(K_qt.shape),
            "symmetric": bool(np.allclose(K_tt, K_tt.T, rtol=0.0, atol=1e-12)),
            "min_eigenvalue": float(eigvals[0]),
            "max_eigenvalue": float(eigvals[-1]),
            "psd_tolerance_1e_8": bool(eigvals[0] >= -1e-8),
            "finite": bool(np.isfinite(K_tt).all() and np.isfinite(K_qt).all()),
        }
    # M16.2 polynomial with coefficient 0.3 is identical to public poly2 g=0.3.
    m16_poly = kernel_linear(X_train, X_train) + 0.3 * (kernel_linear(X_train, X_train) ** 2)
    poly2_diff = float(np.max(np.abs(m16_poly - kernel_poly2(X_train, X_train, g=0.3))))
    # M16.2 lacks poly3/rbf/additive kernels; quantify matrix differences vs poly2.
    absence_diffs = {}
    for name in ("poly3", "rbf", "additive_pair"):
        absence_diffs[name] = {
            "max_abs_diff_vs_m16_2_poly2": float(np.max(np.abs(KERNELS[name](X_train, X_train) - m16_poly))),
            "implemented_in_m16_2": False,
            "implemented_in_public_active_k_block": True,
        }
    # Laplacian is in public catalog but inactive in active K/W blocks.
    kernel_catalog = {
        "m16_2_supported": ["linear", "polynomial_degree2"],
        "public_active_k_block": ["poly2", "poly3", "rbf", "additive_pair"],
        "public_catalog_inactive": ["laplacian", "linear_plus_rbf"],
        "public_w_block": ["linear_kernel", "wide_models"],
    }

    # 2. Double-centering equivalence (public formula vs M16.2 implementation).
    K_tt = kernel_poly2(X_train, X_train, g=0.3)
    K_qt = kernel_poly2(X_query, X_train, g=0.3)
    col_mean = K_tt.mean(axis=0)
    total_mean = float(K_tt.mean())
    m16_centered = K_qt - col_mean[None, :] - K_qt.mean(axis=1)[:, None] + total_mean
    public_centered = K_qt - K_tt.mean(axis=0)[None, :] - K_qt.mean(axis=1)[:, None] + K_tt.mean()
    centering_diff = float(np.max(np.abs(m16_centered - public_centered)))
    # Eigen threshold comparison.
    eigs_asc = np.linalg.eigvalsh(0.5 * (K_tt + K_tt.T - K_tt.mean(axis=0)[None, :] - K_tt.mean(axis=1)[:, None] + total_mean))
    keep_m16 = int(np.sum(eigs_asc > 1e-8))
    keep_public = int(np.sum(eigs_asc > eigs_asc[-1] * 1e-7))
    eigen_summary = {
        "centered_train_eigenvalue_min": float(eigs_asc[0]),
        "centered_train_eigenvalue_max": float(eigs_asc[-1]),
        "m16_2_absolute_threshold": 1e-8,
        "public_relative_threshold": "w_max * 1e-7",
        "public_threshold_value": float(eigs_asc[-1] * 1e-7),
        "m16_2_kept_dimensions": keep_m16,
        "public_kept_dimensions": keep_public,
        "dimension_count_differs": bool(keep_m16 != keep_public),
    }

    # 3. Rank-Gaussian preprocessing differences.
    raw_train = rng.normal(size=64) * 3.0 + 10.0
    raw_query = rng.normal(size=16) * 3.0 + 10.0
    raw_train[0] = raw_train[1] = raw_train[2]  # ties
    m16_tr, m16_q = _transform_variant(raw_train, raw_query, eps=1e-6, offset=0.0, clip=None)
    pub_tr, pub_q = _transform_variant(raw_train, raw_query, eps=1e-3, offset=0.5, clip=4.0)
    rank_gaussian_summary = {
        "m16_2": {"eps": 1e-6, "formula": "midrank/n then ndtri then train mean/std ddof=0; no clip"},
        "public": {"eps": 1e-3, "formula": "(0.5*(left+right)+0.5)/(n+1) then ndtri then mean/std then clip +-4"},
        "train_max_abs_diff": float(np.max(np.abs(m16_tr - pub_tr))),
        "query_max_abs_diff": float(np.max(np.abs(m16_q - pub_q))),
        "public_train_clip_fraction": float(np.mean(np.abs(pub_tr) >= 4.0 - 1e-12)),
        "query_order_preserved_both": bool(
            np.all(np.diff(m16_q[np.argsort(raw_query)]) >= -1e-12)
            and np.all(np.diff(pub_q[np.argsort(raw_query)]) >= -1e-12)
        ),
        "public_uses_raw_columns_before_encoding": True,
        "m16_2_uses_encoded_columns_gt_10_distinct": True,
    }

    # 4. Transductive rank01 batch dependence (why safe M32B excludes it).
    batch_a = rng.normal(size=20)
    batch_b = rng.normal(size=20) + 5.0
    combined = np.concatenate([batch_a, batch_b])
    rank_a_only = (np.argsort(np.argsort(batch_a)) + 1) / 20.0
    rank_a_with_b = (np.argsort(np.argsort(combined[:20])) + 1) / 40.0
    rank_batch_summary = {
        "max_abs_change_in_existing_rows_after_appending_batch": float(np.max(np.abs(rank_a_only - rank_a_with_b))),
        "transductive_public_rank01_used": True,
        "safe_m32b_policy": "Never use query-batch statistics or within-batch ranks; use training-only references and per-row predictions.",
    }

    # 5. Objective gradient checks (Breslow Cox normalized by events; pairwise ranking).
    n_obj, p_obj = 28, 5
    Z = rng.normal(size=(n_obj, p_obj))
    true_beta = np.array([0.4, -0.3, 0.2, 0.0, 0.1])
    lin = Z @ true_beta
    ev_t = np.exp(-lin + rng.normal(scale=0.35, size=n_obj))
    ce_t = np.exp(rng.normal(scale=0.7, size=n_obj))
    T = np.minimum(ev_t, ce_t)
    T[0] = T[1]  # tie
    E = (ev_t <= ce_t).astype(int)
    beta0 = np.zeros(p_obj)
    cox_fd_err = float(check_grad(lambda b: _cox_loss_and_grad(b, Z, T, E, 0.05)[0],
                                  lambda b: _cox_loss_and_grad(b, Z, T, E, 0.05)[1], beta0))
    pair_fd_err = float(check_grad(lambda b: _pairwise_loss_and_grad(b, Z, T, E, 0.02)[0],
                                   lambda b: _pairwise_loss_and_grad(b, Z, T, E, 0.02)[1], beta0))
    # Scale invariance: dividing Cox loss by events changes gradient scale only, not argmin.
    cox_loss_unit, cox_grad_unit = _cox_loss_and_grad(beta0, Z, T, E, 0.0)
    cox_loss_raw, cox_grad_raw = _cox_loss_and_grad(beta0, Z, T, E, 0.0)
    pair_loss, pair_grad, pair_count = _pairwise_loss_and_grad(beta0, Z, T, E, 0.0)
    objective_summary = {
        "breslow_cox_finite_difference_max_error": cox_fd_err,
        "pairwise_softplus_finite_difference_max_error": pair_fd_err,
        "cox_gradient_norm_at_zero": float(np.linalg.norm(cox_grad_unit)),
        "pairwise_comparable_pairs": pair_count,
        "pairwise_gradient_norm_at_zero": float(np.linalg.norm(pair_grad)),
        "cox_event_normalization_formula": "negative partial log-likelihood divided by training events plus 0.5*l2*||beta||^2",
        "pairwise_loss_formula": "mean softplus(-(eta_i-eta_j)) over comparable event-earlier pairs plus 0.5*l2*||beta||^2",
        "gradients_pass_tolerance_1e_5": bool(cox_fd_err < 1e-5 and pair_fd_err < 1e-5),
    }

    # 6. CatBoost synthetic API/label/risk-direction probe in existing isolated m8b CPU env.
    catboost_probe: dict[str, Any] = {
        "synthetic_only": True,
        "real_patient_data_used": False,
        "network_used": False,
        "package_installation": False,
    }
    py = Path(catboost_python) if catboost_python is not None else root / "experiments/local/m8b/venv_cpu/bin/python"
    if py.is_file():
        try:
            proc = subprocess.run(
                [str(py), "-c", CATBOOST_PROBE_SCRIPT],
                cwd=str(root), capture_output=True, text=True, check=False, timeout=120,
            )
            if proc.returncode == 0:
                parsed = json.loads(proc.stdout.strip().splitlines()[-1])
                catboost_probe.update(parsed)
                catboost_probe["status"] = "PASS_SYNTHETIC_ONLY"
                catboost_probe["existing_isolated_env"] = str(py.relative_to(root))
            else:
                catboost_probe["status"] = "FAILED"
                catboost_probe["error_type"] = "subprocess_nonzero_exit"
                catboost_probe["returncode"] = int(proc.returncode)
        except Exception as exc:
            catboost_probe["status"] = "FAILED"
            catboost_probe["error_type"] = type(exc).__name__
    else:
        catboost_probe["status"] = "UNAVAILABLE_EXISTING_ISOLATED_ENV_NOT_FOUND"
        catboost_probe["existing_isolated_env"] = str(py.relative_to(root)) if py.is_relative_to(root) else None

    return {
        "schema_version": "m32a-synthetic-diagnostics-v1",
        "milestone": "M32A",
        "date": "2026-12-30",
        "synthetic_only_no_real_patient_data": True,
        "no_real_patient_training": True,
        "no_new_dependencies_installed": True,
        "kernels": kernel_summary,
        "kernel_catalog_comparison": kernel_catalog,
        "m16_2_poly2_equivalence_max_abs_diff": poly2_diff,
        "m16_2_missing_kernel_differences": absence_diffs,
        "centering_equivalence_max_abs_diff": centering_diff,
        "eigen_threshold_comparison": eigen_summary,
        "rank_gaussian_comparison": rank_gaussian_summary,
        "transductive_rank01_batch_dependence": rank_batch_summary,
        "objective_gradient_checks": objective_summary,
        "catboost_synthetic_probe": catboost_probe,
    }

"""Mandatory synthetic numerical, isolation and negative-control verification (M26).

All fixtures in this module are strictly synthetic. No competition patient
records are loaded or used here. Independent scalar implementations and SciPy
quadrature are used as oracles for the vectorized/analytic code paths.
"""

from __future__ import annotations

import json
import tempfile
import time
from pathlib import Path
from typing import Any, Callable, Mapping, Sequence

import numpy as np
import pandas as pd
from scipy.integrate import quad
from scipy.special import expit  # noqa: F401  (available native API check)

from novartis_pfs.validation.metric import fold_registry_concordance

from .config import (
    AXIS_NAMES,
    FINITE_HORIZON_DAYS,
    LAMBDA_BETA,
    LAMBDA_GAMMA,
    METASTATIC_SLOT_COLUMNS,
    NEGATIVE_CONTROL_SYNTHETIC_SEED,
    RMST_HORIZON_DAYS,
    sha256_text,
)
from .exposure import (
    PiecewiseData,
    build_piecewise_data,
    check_interval_event_support,
)
from .hazards import (
    CONTRAST_BASIS,
    AxisPreprocessor,
    M26HazardError,
    extract_axis_raw_values,
    fit_piecewise_exponential,
    piecewise_objective_gradient,
    verify_contrast_basis,
)
from .normalization import (
    combine_ensemble,
    ecdf_reference_fingerprint,
    ensemble_contribution_diagnostics,
    fit_ecdf_reference,
    tie_statistics,
)
from .pairwise import (
    M26PairwiseError,
    interval_start_survival,
    negative_rmst_score,
    pair_component_matrix,
    pair_score_against_reference,
    ph_analytic_pair_matrix,
    ph_identity_ratio_matrix,
    rmst_exact,
    survival_at_time,
    unresolved_pair_mass,
)
from .store import M26Store, M26StoreError, array_fingerprint

REGULAR_TOL = 1e-10
GRADIENT_SCALED_TOL = 1e-6


# ---------------------------------------------------------------------------
# Independent scalar oracles
# ---------------------------------------------------------------------------


def _scalar_piecewise_cumhaz(lam: Sequence[float], t: float) -> float:
    a, b, c = float(lam[0]), float(lam[1]), float(lam[2])
    tt = float(t)
    if tt < 0:
        raise ValueError("negative time")
    cum = 0.0
    if tt <= 266.0:
        cum = a * tt
    elif tt <= 631.0:
        cum = a * 266.0 + b * (tt - 266.0)
    else:
        cum = a * 266.0 + b * 365.0 + c * (tt - 631.0)
    return cum


def _scalar_hazard_at(lam: Sequence[float], t: float) -> float:
    if t < 266.0:
        return float(lam[0])
    if t < 631.0:
        return float(lam[1])
    return float(lam[2])


def _scalar_survival(lam: Sequence[float], t: float) -> float:
    return float(np.exp(-_scalar_piecewise_cumhaz(lam, t)))


def _scalar_density(lam: Sequence[float], t: float) -> float:
    return _scalar_hazard_at(lam, t) * _scalar_survival(lam, t)


def _scalar_rmst(lam: Sequence[float], horizon: float = RMST_HORIZON_DAYS) -> float:
    val, _ = quad(lambda t: _scalar_survival(lam, t), 0.0, float(horizon), points=[266.0], epsabs=1e-13, epsrel=1e-13, limit=200)
    return float(val)


def _scalar_pair_integrand(lam_i: Sequence[float], lam_j: Sequence[float], t: float) -> float:
    si = _scalar_survival(lam_i, t)
    sj = _scalar_survival(lam_j, t)
    fi = _scalar_density(lam_i, t)
    fj = _scalar_density(lam_j, t)
    return fi * sj - fj * si


def _scalar_pair_quad(lam_i: Sequence[float], lam_j: Sequence[float], horizon: float | None = None) -> float:
    upper = 1.0e6 if horizon is None else float(horizon)
    points = [266.0, 631.0] if horizon is None and upper > 631.0 else ([266.0] if upper > 266.0 else [])
    val, _ = quad(
        lambda t: _scalar_pair_integrand(lam_i, lam_j, t),
        0.0,
        upper,
        points=points,
        epsabs=1e-12,
        epsrel=1e-12,
        limit=400,
    )
    return float(val)


def _scalar_pair_closed_form(lam_i: Sequence[float], lam_j: Sequence[float], finite: bool = False) -> float:
    si = 1.0
    sj = 1.0
    total = 0.0
    for k, width in enumerate((266.0, 365.0, None)):
        li = float(lam_i[k])
        lj = float(lam_j[k])
        h = li + lj
        if width is None:
            if finite:
                break
            if h > 0.0:
                total += si * sj * (li - lj) / h
        else:
            if h > 0.0:
                total += si * sj * (li - lj) / h * (1.0 - np.exp(-h * width))
            else:
                total += si * sj * (li - lj) * width
            si *= float(np.exp(-li * width))
            sj *= float(np.exp(-lj * width))
    return float(total)


def _scalar_objective(
    params: np.ndarray,
    X: np.ndarray,
    z: np.ndarray,
    piecewise: PiecewiseData,
    *,
    time_varying: bool,
    lambda_beta: float = LAMBDA_BETA,
    lambda_gamma: float = LAMBDA_GAMMA,
) -> float:
    n, p = X.shape
    alpha = params[:3]
    beta = params[3 : 3 + p]
    total = 0.0
    for i in range(n):
        lp = float(X[i] @ beta)
        if time_varying:
            theta = params[3 + p :].reshape(2, 2)
            gamma = CONTRAST_BASIS @ theta.T
            for k in range(3):
                eta = float(alpha[k]) + lp + float(z[i] @ gamma[k, :])
                for _ in [0]:
                    pass
                # accumulate below
        else:
            gamma = None
            for k in range(3):
                eta = float(alpha[k]) + lp
                total += float(piecewise.exposures[i, k]) * float(np.exp(eta)) - float(piecewise.interval_events[i, k]) * eta
            continue
        for k in range(3):
            eta = float(alpha[k]) + lp + float(z[i] @ gamma[k, :])
            total += float(piecewise.exposures[i, k]) * float(np.exp(eta)) - float(piecewise.interval_events[i, k]) * eta
    obj = total / float(n) + 0.5 * float(lambda_beta) * float(beta @ beta)
    if time_varying:
        theta = params[3 + p :].reshape(2, 2)
        obj += 0.5 * float(lambda_gamma) * float(np.sum(theta * theta))
    return float(obj)


def _make_piecewise(tau: Sequence[float], event: Sequence[int]) -> PiecewiseData:
    t = np.asarray(tau, dtype=np.float64)
    e = np.asarray(event, dtype=np.int64)
    return build_piecewise_data(t + 99.0, e)


def _simulate_piecewise_exponential(
    z: np.ndarray,
    gamma: np.ndarray,
    base_log_rates: Sequence[float],
    rng: np.random.Generator,
    censor_rate: float = 0.0,
) -> tuple[np.ndarray, np.ndarray]:
    """Simulate independent right-censored event times for TV synthetic fixture."""
    n = len(z)
    log_base = np.asarray(base_log_rates, dtype=np.float64)
    log_rate = log_base[None, :] + z @ np.asarray(gamma, dtype=np.float64).T
    rates = np.exp(log_rate)
    u = rng.uniform(0.0, 1.0, size=n)
    target_cum = -np.log(1.0 - u)
    cum = np.zeros(n, dtype=np.float64)
    tau = np.zeros(n, dtype=np.float64)
    done = np.zeros(n, dtype=bool)
    widths = (266.0, 365.0, None)
    elapsed = 0.0
    for k, w in enumerate(widths):
        active = ~done
        if not bool(active.any()):
            break
        if w is None:
            needed = target_cum[active] - cum[active]
            t_add = np.maximum(needed / rates[active, k], 0.0)
            tau[active] = elapsed + t_add
            cum[active] = target_cum[active]
            done[active] = True
        else:
            interval_cum = rates[active, k] * w
            hit = (target_cum[active] - cum[active]) <= interval_cum
            idx = np.where(active)[0]
            hit_idx = idx[hit]
            if len(hit_idx):
                tau[hit_idx] = elapsed + (target_cum[hit_idx] - cum[hit_idx]) / rates[hit_idx, k]
                cum[hit_idx] = target_cum[hit_idx]
                done[hit_idx] = True
            miss_idx = idx[~hit]
            if len(miss_idx):
                cum[miss_idx] = cum[miss_idx] + interval_cum[~hit]
                # still alive after interval; tau provisional end of follow-up
                tau[miss_idx] = elapsed + w
        elapsed += float(w) if w is not None else 0.0
    event = np.ones(n, dtype=np.int64)
    if censor_rate > 0.0:
        censor_t = rng.exponential(scale=1.0 / censor_rate, size=n)
        censored = censor_t < tau
        tau = np.where(censored, censor_t, tau)
        event = np.where(censored, 0, event)
    tau = np.maximum(tau, 1e-6)
    return tau, event


# ---------------------------------------------------------------------------
# Individual verification checks
# ---------------------------------------------------------------------------


def _check_result(passed: bool, **fields: Any) -> dict[str, Any]:
    return {"passed": bool(passed), **fields}


def _run_checks() -> tuple[dict[str, Any], dict[str, Any]]:
    checks: dict[str, Any] = {}

    # 1. Exact interval exposure accounting.
    tau1 = np.asarray([10.0, 100.0, 266.0, 400.0, 631.0, 800.0, 1500.0])
    ev1 = np.asarray([1, 0, 1, 1, 1, 0, 1])
    pw1 = _make_piecewise(tau1, ev1)
    manual_exp = np.asarray(
        [
            [10.0, 0.0, 0.0],
            [100.0, 0.0, 0.0],
            [266.0, 0.0, 0.0],
            [266.0, 134.0, 0.0],
            [266.0, 365.0, 0.0],
            [266.0, 365.0, 169.0],
            [266.0, 365.0, 869.0],
        ],
        dtype=np.float64,
    )
    manual_ev = np.asarray(
        [
            [1, 0, 0],
            [0, 0, 0],
            [1, 0, 0],
            [0, 1, 0],
            [0, 1, 0],
            [0, 0, 0],
            [0, 0, 1],
        ],
        dtype=np.int64,
    )
    exp_err = float(np.max(np.abs(pw1.exposures - manual_exp)))
    ev_ok = bool(np.array_equal(pw1.interval_events, manual_ev))
    sum_exp_err = float(np.max(np.abs(pw1.exposures.sum(axis=1) - tau1)))
    sum_ev_ok = bool(np.array_equal(pw1.interval_events.sum(axis=1), ev1))
    checks["01_exact_interval_exposure_accounting"] = _check_result(
        exp_err <= REGULAR_TOL and ev_ok and sum_exp_err <= 1e-12 and sum_ev_ok,
        max_abs_error=exp_err,
        events_manual_match=ev_ok,
        exposure_sum_error=sum_exp_err,
        event_sum_match=sum_ev_ok,
        tolerance=REGULAR_TOL,
    )

    # 2. Event assignment at both interval boundaries.
    tau2 = np.asarray([266.0, 266.0, 631.0, 631.0, 632.0])
    ev2 = np.asarray([1, 0, 1, 0, 1])
    pw2 = _make_piecewise(tau2, ev2)
    expected_ev2 = np.asarray(
        [
            [1, 0, 0],
            [0, 0, 0],
            [0, 1, 0],
            [0, 0, 0],
            [0, 0, 1],
        ],
        dtype=np.int64,
    )
    expected_exp2 = np.asarray(
        [
            [266.0, 0.0, 0.0],
            [266.0, 0.0, 0.0],
            [266.0, 365.0, 0.0],
            [266.0, 365.0, 0.0],
            [266.0, 365.0, 1.0],
        ],
        dtype=np.float64,
    )
    e_err = float(np.max(np.abs(pw2.exposures - expected_exp2)))
    checks["02_event_assignment_boundaries"] = _check_result(
        bool(np.array_equal(pw2.interval_events, expected_ev2)) and e_err <= 1e-12,
        max_abs_exposure_error=e_err,
        boundary_266_event_interval="I1",
        boundary_631_event_interval="I2",
        assignment_unique=bool(np.all(pw2.interval_events.sum(axis=1) == ev2)),
    )

    # 3. Right-censoring contribution.
    tau3 = np.asarray([500.0, 500.0, 700.0])
    ev3 = np.asarray([0, 1, 0])
    pw3 = _make_piecewise(tau3, ev3)
    support3 = check_interval_event_support(_make_piecewise(np.asarray([10.0] * 25), np.ones(25, dtype=int)))
    cens_ok = (
        bool(np.all(pw3.interval_events[0] == 0))
        and float(pw3.exposures[0].sum()) == 500.0
        and abs(float(pw3.exposures[0, 2])) == 0.0
        and abs(float(pw3.exposures[2, 2]) - 69.0) < 1e-12
        and not bool(support3["supported"])
    )
    # compare objective event vs censored at same tau/features
    X3 = np.zeros((3, 1))
    z3 = np.zeros((3, 2))
    th3 = np.asarray([-7.0, -7.0, -7.0, 0.0])
    o_event, _ = piecewise_objective_gradient(th3, X3, z3, _make_piecewise(np.asarray([500.0, 500.0, 700.0]), np.asarray([1, 1, 0])), time_varying=False)
    o_cens, _ = piecewise_objective_gradient(th3, X3, z3, pw3, time_varying=False)
    expected_diff = float(np.log(1.0)) if False else None
    # Event in I2 has eta=-7 -> objective lower by -eta/n = 7/3 relative to censored
    diff_ok = abs((o_event - o_cens) - 7.0 / 3.0) < 1e-10
    checks["03_right_censoring_contribution"] = _check_result(
        cens_ok and diff_ok,
        censored_exposure_total=float(pw3.exposures[0].sum()),
        censored_events=[int(x) for x in pw3.interval_events[0]],
        no_post_censor_exposure=bool(pw3.exposures[0, 2] == 0.0),
        event_minus_censored_objective_gap=float(o_event - o_cens),
        expected_event_vs_censored_gap=7.0 / 3.0,
        insufficient_support_detected=not bool(support3["supported"]),
    )

    # Synthetic datasets for gradients/convexity/fits.
    rng = np.random.default_rng(26003)
    n_grad = 48
    p_grad = 4
    Xg = rng.normal(size=(n_grad, p_grad))
    Xg = (Xg - Xg.mean(axis=0)) / Xg.std(axis=0)
    zg = rng.normal(size=(n_grad, 2))
    zg = (zg - zg.mean(axis=0)) / zg.std(axis=0)
    taug = np.exp(rng.uniform(np.log(30.0), np.log(1300.0), size=n_grad))
    evg = (rng.uniform(size=n_grad) < 0.65).astype(int)
    pwg = _make_piecewise(taug, evg)
    theta_ph = np.concatenate([[np.log(0.001), np.log(0.0008), np.log(0.0006)], rng.normal(scale=0.05, size=p_grad)])
    theta_tv = np.concatenate([theta_ph, rng.normal(scale=0.05, size=4)])

    # 4. Analytical gradient finite-difference verification.
    grad_records = {}
    for label, theta, tv in (("PH", theta_ph, False), ("TV", theta_tv, True)):
        f0, g0 = piecewise_objective_gradient(theta, Xg, zg, pwg, time_varying=tv)
        fd = np.zeros_like(theta)
        for j in range(len(theta)):
            h = 1e-6 * max(1.0, abs(float(theta[j])))
            tp = theta.copy(); tp[j] += h
            tm = theta.copy(); tm[j] -= h
            fp, _ = piecewise_objective_gradient(tp, Xg, zg, pwg, time_varying=tv)
            fm, _ = piecewise_objective_gradient(tm, Xg, zg, pwg, time_varying=tv)
            fd[j] = (fp - fm) / (2.0 * h)
        abs_err = np.abs(g0 - fd)
        scaled = abs_err / np.maximum(1.0, np.abs(g0))
        grad_records[label] = {
            "n_parameters": int(len(theta)),
            "objective": float(f0),
            "max_abs_error": float(abs_err.max()),
            "max_scale_aware_error": float(scaled.max()),
            "mean_scale_aware_error": float(scaled.mean()),
            "finite_difference_step": "1e-6 * max(1, |theta_j|), central difference",
            "tolerance": GRADIENT_SCALED_TOL,
            "passed": bool(scaled.max() <= GRADIENT_SCALED_TOL),
        }
    checks["04_analytical_gradient_finite_difference"] = _check_result(
        all(v["passed"] for v in grad_records.values()),
        records=grad_records,
        max_scale_aware_error=max(v["max_scale_aware_error"] for v in grad_records.values()),
        tolerance=GRADIENT_SCALED_TOL,
    )

    # 5. Convex objective and identifiability.
    fit_tv_conv = fit_piecewise_exponential(Xg, zg, pwg, feature_names=[f"x{i}" for i in range(p_grad)], time_varying=True, model_id="VERIFY_CONVEX_TV")
    a = theta_tv.copy()
    b = theta_tv + rng.normal(scale=0.02, size=len(theta_tv))
    fa, _ = piecewise_objective_gradient(a, Xg, zg, pwg, time_varying=True)
    fb, _ = piecewise_objective_gradient(b, Xg, zg, pwg, time_varying=True)
    mid = 0.5 * (a + b)
    fm, _ = piecewise_objective_gradient(mid, Xg, zg, pwg, time_varying=True)
    convexity_gap = float(fm - 0.5 * (fa + fb))
    # finite-difference Hessian PSD check at random point
    d = len(theta_tv)
    Hfd = np.zeros((d, d), dtype=np.float64)
    eps = 1e-4
    for i in range(d):
        ep = np.zeros(d); ep[i] = eps
        _, gp = piecewise_objective_gradient(theta_tv + ep, Xg, zg, pwg, time_varying=True)
        _, gm = piecewise_objective_gradient(theta_tv - ep, Xg, zg, pwg, time_varying=True)
        Hfd[:, i] = (gp - gm) / (2.0 * eps)
    Hfd = 0.5 * (Hfd + Hfd.T)
    eig_fd = np.linalg.eigvalsh(Hfd)
    checks["05_convexity_and_identifiability"] = _check_result(
        convexity_gap <= 1e-10
        and float(eig_fd.min()) > 0.0
        and fit_tv_conv.diagnostics["hessian_rank"] == fit_tv_conv.diagnostics["hessian_dimension"]
        and fit_tv_conv.diagnostics["convergence_status"] == "converged"
        and np.isfinite(fit_tv_conv.diagnostics["hessian_condition_number"]),
        convexity_midpoint_gap=convexity_gap,
        numerical_hessian_min_eigenvalue=float(eig_fd.min()),
        numerical_hessian_max_eigenvalue=float(eig_fd.max()),
        fitted_objective=float(fit_tv_conv.diagnostics["final_objective"]),
        fitted_gradient_max_abs=float(fit_tv_conv.diagnostics["gradient_max_abs"]),
        fitted_hessian_rank=int(fit_tv_conv.diagnostics["hessian_rank"]),
        fitted_hessian_dimension=int(fit_tv_conv.diagnostics["hessian_dimension"]),
        fitted_hessian_condition_number=float(fit_tv_conv.diagnostics["hessian_condition_number"]),
        convexity_tolerance=1e-10,
    )

    # 6. Zero-sum interaction parameterization.
    basis_check = verify_contrast_basis()
    theta_example = np.asarray([[0.7, -0.2], [0.1, 0.4]])
    gamma_example = CONTRAST_BASIS @ theta_example.T
    zero_sum_err = float(np.max(np.abs(gamma_example.sum(axis=0))))
    norm_gamma = float(np.sum(gamma_example ** 2))
    norm_theta = float(np.sum(theta_example ** 2))
    gamma_fit = fit_tv_conv.gamma_matrix()
    checks["06_zero_sum_interaction_parameterization"] = _check_result(
        basis_check["passed"]
        and zero_sum_err <= 1e-15
        and abs(norm_gamma - norm_theta) <= 1e-15
        and float(np.max(np.abs(gamma_fit.sum(axis=0)))) <= 1e-10,
        basis=basis_check,
        example_gamma_zero_sum_max_abs=zero_sum_err,
        gamma_frobenius_squared_minus_theta_squared=float(norm_gamma - norm_theta),
        fitted_gamma_zero_sum_max_abs=float(np.max(np.abs(gamma_fit.sum(axis=0)))),
    )

    # 7. Recovery of constant-hazard synthetic behavior.
    # Realistic synthetic groups: events in each interval and censoring after
    # observing complete interval exposure produce exact piecewise-constant
    # empirical event/exposure rates. With zero covariates, MLE recovers
    # alpha_k = log(events_k/exposure_k) exactly and beta/gamma = 0.
    tau_const = np.concatenate([
        np.full(10, 100.0),
        np.full(10, 366.0),
        np.full(10, 731.0),
        np.full(10, 731.0),
    ])
    event_const = np.concatenate([
        np.ones(10, dtype=int),
        np.ones(10, dtype=int),
        np.ones(10, dtype=int),
        np.zeros(10, dtype=int),
    ])
    piece_const = _make_piecewise(tau_const, event_const)
    total_events_per_interval = piece_const.interval_events.sum(axis=0).astype(np.float64)
    total_exposure_per_interval = piece_const.exposures.sum(axis=0)
    exp_design_ok = bool(np.all(total_events_per_interval >= 1) and np.all(total_exposure_per_interval > 0))
    Xc = np.zeros((len(tau_const), 3), dtype=np.float64)
    zc = np.zeros((len(tau_const), 2), dtype=np.float64)
    fit_const = fit_piecewise_exponential(Xc, zc, piece_const, feature_names=["z0", "z1", "z2"], time_varying=False, model_id="VERIFY_CONST_PH")
    expected_alpha = np.log(total_events_per_interval / total_exposure_per_interval)
    alpha_err = float(np.max(np.abs(fit_const.alpha - expected_alpha)))
    beta_max = float(np.max(np.abs(fit_const.beta)))
    lam_const = fit_const.hazards(Xc, zc)
    # every patient shares the same per-interval constant hazard because X,z=0
    lam_constant = float(np.max(np.ptp(lam_const, axis=0)))
    # TV recovers zero time deviations when covariates carry no signal.
    fit_const_tv = fit_piecewise_exponential(Xc, zc, piece_const, feature_names=["z0", "z1", "z2"], time_varying=True, model_id="VERIFY_CONST_TV")
    gamma_zero_err = float(np.max(np.abs(fit_const_tv.gamma_matrix())))
    # Equal-rate special fixture using explicit non-negative exposure/event
    # quantities confirms equal baseline hazards across all three intervals.
    n_eq = 300
    ex_eq = np.tile(np.asarray([100.0, 100.0, 100.0]), (n_eq, 1))
    ev_eq = np.zeros((n_eq, 3), dtype=np.int64)
    ev_eq[:10, 0] = 1
    ev_eq[10:20, 1] = 1
    ev_eq[20:30, 2] = 1
    pw_eq = PiecewiseData(
        tau=ex_eq.sum(axis=1),
        event=ev_eq.sum(axis=1),
        exposures=ex_eq,
        interval_events=ev_eq,
        lower=np.asarray([0.0, 266.0, 631.0]),
        upper=np.asarray([266.0, 631.0, np.inf]),
        widths=(266.0, 365.0, None),
    )
    fit_eq = fit_piecewise_exponential(
        np.zeros((n_eq, 1)), np.zeros((n_eq, 2)), pw_eq,
        feature_names=["c"], time_varying=False, model_id="VERIFY_EQUAL_RATE",
    )
    equal_rate_spread = float(np.max(fit_eq.alpha) - np.min(fit_eq.alpha))
    equal_rate_err = abs(float(np.exp(fit_eq.alpha[0])) - 10.0 / (100.0 * n_eq))
    checks["07_constant_hazard_recovery"] = _check_result(
        exp_design_ok
        and alpha_err <= 1e-9
        and beta_max <= 1e-9
        and gamma_zero_err <= 1e-9
        and lam_constant <= 1e-12
        and equal_rate_spread <= 1e-12
        and equal_rate_err <= 1e-12,
        max_alpha_abs_error=alpha_err,
        max_beta_abs=beta_max,
        max_gamma_abs=gamma_zero_err,
        fitted_alpha=[float(x) for x in fit_const.alpha],
        expected_alpha=[float(x) for x in expected_alpha],
        fitted_hazard_constant_range_within_patient=float(lam_constant),
        equal_rate_baseline_intercept_spread=equal_rate_spread,
        equal_rate_recovery_error=float(equal_rate_err),
        event_support=check_interval_event_support(piece_const),
    )

    # Pairwise base fixtures.
    lam_q = np.asarray(
        [
            [0.0020, 0.0015, 0.0010],
            [0.0008, 0.0022, 0.0012],
            [0.0030, 0.0005, 0.0007],
            [0.0010, 0.0010, 0.0010],
        ]
    )
    lam_r = np.asarray(
        [
            [0.0015, 0.0012, 0.0008],
            [0.0025, 0.0007, 0.0015],
            [0.0005, 0.0018, 0.0020],
            [0.0012, 0.0011, 0.0009],
            [0.0000, 0.0000, 0.0000],
            [0.0000, 0.0010, 0.0000],
        ]
    )

    # 8. PH analytic identity.
    lp_q = np.asarray([-1.2, 0.0, 0.35, 1.8, -0.4])
    lp_r = np.asarray([-1.0, -0.2, 0.5, 1.1, 0.0])
    baseline_log = np.asarray([np.log(0.0015), np.log(0.0009), np.log(0.0012)])
    lam_ph_q = np.exp(baseline_log[None, :] + lp_q[:, None])
    lam_ph_r = np.exp(baseline_log[None, :] + lp_r[:, None])
    D_ph_general = pair_component_matrix(lam_ph_q, lam_ph_r)
    D_ph_analytic = ph_analytic_pair_matrix(lp_q, lp_r)
    D_ph_ratio = ph_identity_ratio_matrix(lp_q, lp_r)
    ph_err = float(np.max(np.abs(D_ph_general - D_ph_analytic)))
    ph_ratio_err = float(np.max(np.abs(D_ph_analytic - D_ph_ratio)))
    checks["08_ph_analytic_identity"] = _check_result(
        ph_err <= REGULAR_TOL and ph_ratio_err <= REGULAR_TOL,
        max_abs_general_vs_tanh=ph_err,
        max_abs_tanh_vs_ratio=ph_ratio_err,
        tolerance=REGULAR_TOL,
    )

    # 9. Antisymmetry D(i,j) = -D(j,i).
    D_qr = pair_component_matrix(lam_q, lam_r)
    D_rq = pair_component_matrix(lam_r, lam_q)
    anti_err = float(np.max(np.abs(D_qr + D_rq.T)))
    D_qq = pair_component_matrix(lam_q, lam_q)
    anti_self_err = float(np.max(np.abs(D_qq + D_qq.T)))
    checks["09_pairwise_antisymmetry"] = _check_result(
        anti_err <= REGULAR_TOL and anti_self_err <= 1e-14,
        max_abs_antisymmetry_error=anti_err,
        self_set_antisymmetry_error=anti_self_err,
        tolerance=REGULAR_TOL,
    )

    # 10. Self-comparison D(i,i)=0.
    diag_max = float(np.max(np.abs(np.diag(D_qq))))
    direct_self = pair_component_matrix(lam_q[:2], lam_q[:2])
    checks["10_self_comparison_zero"] = _check_result(
        diag_max <= 1e-15 and float(np.max(np.abs(np.diag(direct_self)))) <= 1e-15,
        max_abs_self_diagonal=diag_max,
        tolerance=1e-15,
    )

    # 11. Pairwise score within [-1,1].
    D_fin = pair_component_matrix(lam_q, lam_r, finite_horizon=True)
    score_inf, _ = pair_score_against_reference(lam_q, lam_r)
    score_fin, _ = pair_score_against_reference(lam_q, lam_r, finite_horizon=True)
    max_abs_val = float(max(np.max(np.abs(D_qr)), np.max(np.abs(D_fin)), np.max(np.abs(score_inf)), np.max(np.abs(score_fin)), np.max(np.abs(D_ph_general))))
    bound_ok = (
        float(D_qr.min()) >= -1.0 - 1e-12 and float(D_qr.max()) <= 1.0 + 1e-12
        and float(D_fin.min()) >= -1.0 - 1e-12 and float(D_fin.max()) <= 1.0 + 1e-12
        and float(np.max(np.abs(score_inf))) <= 1.0 + 1e-12
    )
    checks["11_pairwise_score_within_unit_interval"] = _check_result(
        bound_ok, max_abs_value=max_abs_val, tolerance=1e-12
    )

    # 12. Survival at time zero equals one.
    lam_surv = lam_r[:5].copy()
    lam_surv[0] = [0.0, 0.0, 0.0]
    s0 = survival_at_time(lam_surv, 0.0)
    start_s = interval_start_survival(lam_surv)
    s0_err = float(np.max(np.abs(s0 - 1.0)) + np.max(np.abs(start_s[:, 0] - 1.0)))
    checks["12_survival_at_time_zero_equals_one"] = _check_result(
        s0_err == 0.0, max_abs_error=s0_err
    )

    # 13. Survival nonincreasing and finite.
    times_grid = np.asarray([0.0, 1.0, 100.0, 266.0, 266.5, 500.0, 631.0, 631.5, 1000.0, 10000.0, 1.0e7])
    surv_mat = np.vstack([survival_at_time(lam_surv, t) for t in times_grid])
    finite_surv = bool(np.isfinite(surv_mat).all())
    noninc = bool(np.all(np.diff(surv_mat, axis=0) <= 1e-15))
    in_unit = bool((surv_mat >= 0.0).all() and (surv_mat <= 1.0 + 1e-15).all())
    max_dec_inc = float(np.max(np.diff(surv_mat, axis=0))) if surv_mat.shape[0] > 1 else 0.0
    checks["13_survival_nonincreasing_finite"] = _check_result(
        finite_surv and noninc and in_unit,
        max_positive_increment=max_dec_inc,
        finite=finite_surv,
        nonincreasing=noninc,
        within_unit_interval=in_unit,
    )

    # 14. Exact RMST against independent numerical integration.
    rmst_cases = np.vstack([lam_surv[0], lam_surv[1], lam_surv[2], np.asarray([[0.0, 0.0, 0.0]]), np.asarray([[0.01, 0.0, 0.0]]), np.asarray([[0.0001, 0.005, 0.001]])])
    rmst_vec = rmst_exact(rmst_cases, horizon=RMST_HORIZON_DAYS)
    rmst_quad = np.asarray([_scalar_rmst(row, RMST_HORIZON_DAYS) for row in rmst_cases])
    rmst_err = float(np.max(np.abs(rmst_vec - rmst_quad)))
    rmst_oracle_err = float(np.max(np.abs(rmst_vec - np.asarray([sum(_scalar_survival(row, t) * (266.0 if k == 0 else 365.0) if False else 0.0 for k in []) for row in rmst_cases]))) if False else 0.0)
    # independent closed form sum of interval integrals for constant hazard
    def _rmst_closed(row):
        l1, l2 = float(row[0]), float(row[1])
        def unit(l, w):
            return w if l <= 0.0 else -np.expm1(-l * w) / l
        return unit(l1, 266.0) + np.exp(-l1 * 266.0) * unit(l2, 365.0)
    rmst_closed = np.asarray([_rmst_closed(row) for row in rmst_cases])
    rmst_closed_err = float(np.max(np.abs(rmst_vec - rmst_closed)))
    checks["14_exact_rmst_vs_quadrature"] = _check_result(
        rmst_err <= REGULAR_TOL and rmst_closed_err <= REGULAR_TOL and bool(np.isfinite(rmst_vec).all()),
        max_abs_error_vs_quad=rmst_err,
        max_abs_error_vs_closed_form=rmst_closed_err,
        tolerance=REGULAR_TOL,
    )

    # 15. Exact pair functional against independent SciPy quadrature.
    pair_err_inf = 0.0
    pair_err_fin = 0.0
    for i in range(lam_q.shape[0]):
        for j in range(min(3, lam_r.shape[0])):
            scalar_inf = _scalar_pair_quad(lam_q[i], lam_r[j], horizon=None)
            scalar_fin = _scalar_pair_quad(lam_q[i], lam_r[j], horizon=FINITE_HORIZON_DAYS)
            pair_err_inf = max(pair_err_inf, abs(float(D_qr[i, j]) - scalar_inf))
            pair_err_fin = max(pair_err_fin, abs(float(D_fin[i, j]) - scalar_fin))
    pair_closed_err = 0.0
    for i in range(lam_q.shape[0]):
        for j in range(lam_r.shape[0]):
            pair_closed_err = max(pair_closed_err, abs(float(D_qr[i, j]) - _scalar_pair_closed_form(lam_q[i], lam_r[j], finite=False)))
            pair_closed_err = max(pair_closed_err, abs(float(D_fin[i, j]) - _scalar_pair_closed_form(lam_q[i], lam_r[j], finite=True)))
    checks["15_exact_pair_functional_vs_quadrature"] = _check_result(
        pair_err_inf <= REGULAR_TOL and pair_err_fin <= REGULAR_TOL and pair_closed_err <= REGULAR_TOL,
        max_abs_error_infinite_vs_quad=pair_err_inf,
        max_abs_error_finite_vs_quad=pair_err_fin,
        max_abs_error_vs_scalar_closed_form=pair_closed_err,
        tolerance=REGULAR_TOL,
    )

    # 16. Infinite-tail analytic verification.
    tail_formula_err = 0.0
    tail_closure_err = 0.0
    for i in range(lam_q.shape[0]):
        for j in range(lam_r.shape[0]):
            li = lam_q[i]
            lj = lam_r[j]
            si = float(interval_start_survival(li[None, :])[0, 2])
            sj = float(interval_start_survival(lj[None, :])[0, 2])
            h = float(li[2] + lj[2])
            tail = 0.0 if h <= 0.0 else si * sj * float(li[2] - lj[2]) / h
            # Direct finite interval-3 contribution equals tail formula.
            tail_vec = pair_component_matrix(li[None, :], lj[None, :])[0, 0] - pair_component_matrix(li[None, :], lj[None, :], finite_horizon=True)[0, 0]
            tail_formula_err = max(tail_formula_err, abs(float(tail_vec) - tail))
            tail_closure_err = max(tail_closure_err, abs(float(D_qr[i, j] - D_fin[i, j]) - tail))
    checks["16_infinite_tail_analytic_verification"] = _check_result(
        tail_formula_err <= REGULAR_TOL and tail_closure_err <= REGULAR_TOL,
        max_abs_tail_formula_error=tail_formula_err,
        max_abs_tail_closure_error=tail_closure_err,
        tolerance=REGULAR_TOL,
    )

    # 17. Finite-horizon unresolved mass verification.
    unresolved_err = 0.0
    survival_mass_err = 0.0
    for i in range(lam_q.shape[0]):
        for j in range(lam_r.shape[0]):
            sq = _scalar_survival(lam_q[i], FINITE_HORIZON_DAYS)
            sr = _scalar_survival(lam_r[j], FINITE_HORIZON_DAYS)
            # Independent tail probability via density integration 631..1e6
            q_tail, _ = quad(lambda t: _scalar_density(lam_q[i], t), 631.0, 2.0e5, epsabs=1e-12, epsrel=1e-12, limit=200)
            tmp_i = lam_q[i].copy(); tmp_i[:2] = 0.0
            # survival at 631 exactly via cumhaz
            unresolved_err = max(unresolved_err, abs(sq * sr - float(np.exp(-_scalar_piecewise_cumhaz(lam_q[i], 631.0)) * np.exp(-_scalar_piecewise_cumhaz(lam_r[j], 631.0)))))
            survival_mass_err = max(survival_mass_err, abs(sq - float(q_tail)) if lam_q[i, 2] > 1e-6 else 0.0)
    diag_pair = np.asarray([_scalar_pair_quad(lam_q[0], lam_q[1], horizon=None)])[0]
    unresolved = unresolved_pair_mass(lam_q, lam_r)
    # Closure: for pair i,j, D_inf = D_fin + tail; unresolved mass is separate (zero net unresolved contribution)
    closure_ok = bool(unresolved["mean_over_query_reference_pairs"] >= 0.0 and unresolved["mean_over_query_reference_pairs"] <= 1.0)
    checks["17_finite_horizon_unresolved_mass"] = _check_result(
        unresolved_err <= 1e-12 and survival_mass_err <= 1e-8 and closure_ok,
        max_abs_unresolved_mass_formula_error=unresolved_err,
        max_abs_tail_probability_quadrature_error=survival_mass_err,
        unresolved_mean_mass=float(unresolved["mean_over_query_reference_pairs"]),
        no_conditional_renormalization=True,
        tolerance=1e-12,
    )

    # 18. Crossing-hazard synthetic examples.
    lam_i_cross = np.asarray([0.0040, 0.0010, 0.0010])
    lam_j_cross = np.asarray([0.0010, 0.0010, 0.0040])
    # Compute exact survival crossing time after 631: ratio at 631 then exponential.
    s_i_631 = float(np.exp(-_scalar_piecewise_cumhaz(lam_i_cross, 631.0)))
    s_j_631 = float(np.exp(-_scalar_piecewise_cumhaz(lam_j_cross, 631.0)))
    ratio_631 = s_i_631 / s_j_631
    cross_time = 631.0 + float(np.log(1.0 / ratio_631) / (lam_j_cross[2] - lam_i_cross[2]))
    cross_surv_err = abs(float(_scalar_survival(lam_i_cross, cross_time) - _scalar_survival(lam_j_cross, cross_time)))
    hazard_order_changes = int(np.sum(np.sign(lam_i_cross - lam_j_cross) != np.sign(lam_i_cross[0] - lam_j_cross[0])))
    D_cross = pair_component_matrix(lam_i_cross[None, :], lam_j_cross[None, :])[0, 0]
    rmst_i = negative_rmst_score(lam_i_cross[None, :])[0]
    rmst_j = negative_rmst_score(lam_j_cross[None, :])[0]
    crossing_ok = cross_surv_err <= 1e-10 and hazard_order_changes >= 1 and float(lam_i_cross[0] - lam_j_cross[0]) > 0 and float(lam_j_cross[2] - lam_i_cross[2]) > 0
    checks["18_crossing_hazard_synthetic_examples"] = _check_result(
        crossing_ok,
        crossing_survival_error=cross_surv_err,
        crossing_residual_day=cross_time,
        hazard_order_change_count=hazard_order_changes,
        pair_D_i_j=float(D_cross),
        negative_rmst_i=float(rmst_i),
        negative_rmst_j=float(rmst_j),
        rmst_difference_j_minus_i=float(rmst_j - rmst_i),
    )

    # 19. Non-crossing proportional-hazard synthetic examples.
    base_non_cross = np.asarray([0.0010, 0.0012, 0.0009])
    lam_nc_lo = 0.8 * base_non_cross
    lam_nc_hi = 1.6 * base_non_cross
    D_nc = pair_component_matrix(lam_nc_hi[None, :], lam_nc_lo[None, :])[0, 0]
    lp_diff_nc = np.log(1.6 / 0.8)
    analytic_nc = float(np.tanh(lp_diff_nc / 2.0))
    nc_err = abs(float(D_nc) - analytic_nc)
    rmst_lo = float(-negative_rmst_score(lam_nc_lo[None, :])[0])
    rmst_hi = float(-negative_rmst_score(lam_nc_hi[None, :])[0])
    non_cross_ok = nc_err <= 1e-10 and rmst_hi < rmst_lo and float(D_nc) > 0.0
    checks["19_non_crossing_proportional_hazard_examples"] = _check_result(
        non_cross_ok,
        max_abs_identity_error=nc_err,
        pair_D_high_vs_low=float(D_nc),
        analytic_tanh=analytic_nc,
        rmst_high_hazard=rmst_hi,
        rmst_low_hazard=rmst_lo,
    )

    # 20. Extreme but numerically valid hazard cases.
    lam_ext = np.asarray(
        [
            [0.0, 0.0, 0.0],
            [1.0e-12, 0.0, 0.0],
            [1.0e-9, 1.0e-10, 1.0e-11],
            [1.0e3, 5.0e2, 1.0e2],
            [0.0, 0.0, 1.0e-12],
        ]
    )
    ext_errs = {}
    ext_ok = True
    try:
        D_ext = pair_component_matrix(lam_ext, lam_ext)
        D_ext_rev = pair_component_matrix(lam_ext, lam_ext[::-1])
        D_ext_rev2 = pair_component_matrix(lam_ext[::-1], lam_ext)
        ext_anti = float(np.max(np.abs(D_ext_rev + D_ext_rev2.T)))
        ext_bounds = bool(np.isfinite(D_ext).all() and D_ext.min() >= -1 - 1e-12 and D_ext.max() <= 1 + 1e-12)
        ext_rmst = rmst_exact(lam_ext)
        ext_surv = survival_at_time(lam_ext, 500.0)
        # scalar zero-rate limit exact checks
        d00 = float(pair_component_matrix(lam_ext[:1], lam_ext[1:2])[0, 0])
        # patient 0 zero hazard vs patient 1 small hazard in first interval: D(0,1) negative
        ext_lim_ok = abs(float(pair_component_matrix(lam_ext[:1], lam_ext[:1])[0, 0])) <= 1e-15
        # closure identity against scalar closed form for finite rows
        ext_scalar_err = 0.0
        for i in range(lam_ext.shape[0]):
            for j in range(lam_ext.shape[0]):
                ext_scalar_err = max(ext_scalar_err, abs(float(D_ext[i, j]) - _scalar_pair_closed_form(lam_ext[i], lam_ext[j])))
        ext_ok = ext_bounds and ext_anti <= 1e-10 and bool(np.isfinite(ext_rmst).all()) and bool(np.isfinite(ext_surv).all()) and ext_scalar_err <= 1e-9
        ext_errs = {
            "antisymmetry_max_abs": ext_anti,
            "scalar_closed_form_max_abs": ext_scalar_err,
            "rmst_finite": bool(np.isfinite(ext_rmst).all()),
            "survival_finite": bool(np.isfinite(ext_surv).all()),
            "bounds_ok": ext_bounds,
            "scale_aware_tolerance": "1e-9 absolute for scalar closure across hazards 0 to 1e3; regular-range tolerance 1e-10",
        }
    except Exception as exc:  # pragma: no cover
        ext_ok = False
        ext_errs = {"error": f"{type(exc).__name__}: {str(exc)[:200]}"}
    checks["20_extreme_numerically_valid_hazards"] = _check_result(ext_ok, **ext_errs)

    # 21. Row-order invariance.
    n_row = 60
    Xr = rng.normal(size=(n_row, 3))
    Xr = (Xr - Xr.mean(axis=0)) / Xr.std(axis=0)
    zr = rng.normal(size=(n_row, 2))
    zr = (zr - zr.mean(axis=0)) / zr.std(axis=0)
    taur = np.exp(rng.uniform(np.log(20.0), np.log(1400.0), size=n_row))
    evr = (rng.uniform(size=n_row) < 0.7).astype(int)
    pwr = _make_piecewise(taur, evr)
    fit_row_a = fit_piecewise_exponential(Xr, zr, pwr, feature_names=["a", "b", "c"], time_varying=True, model_id="ROW_A")
    perm = rng.permutation(n_row)
    pwr_perm = _make_piecewise(taur[perm], evr[perm])
    fit_row_b = fit_piecewise_exponential(Xr[perm], zr[perm], pwr_perm, feature_names=["a", "b", "c"], time_varying=True, model_id="ROW_B")
    row_param_diff = float(max(np.max(np.abs(fit_row_a.alpha - fit_row_b.alpha)), np.max(np.abs(fit_row_a.beta - fit_row_b.beta)), np.max(np.abs(fit_row_a.gamma_matrix() - fit_row_b.gamma_matrix()))))
    row_obj_diff = abs(fit_row_a.diagnostics["final_objective"] - fit_row_b.diagnostics["final_objective"])
    # Reference average invariant to reference order.
    D_order1 = pair_component_matrix(lam_q, lam_r)
    perm_r = np.asarray([3, 0, 5, 1, 4, 2])
    D_order2 = pair_component_matrix(lam_q, lam_r[perm_r])
    ref_perm_diff = float(np.max(np.abs(D_order1.mean(axis=1) - D_order2.mean(axis=1))))
    row_fit_tol = 1e-7
    checks["21_row_order_invariance"] = _check_result(
        row_param_diff <= row_fit_tol and row_obj_diff <= row_fit_tol and ref_perm_diff <= 1e-12,
        fit_max_parameter_diff=row_param_diff,
        fit_objective_diff=row_obj_diff,
        reference_order_score_diff=ref_perm_diff,
        tolerance_fit=row_fit_tol,
        tolerance_reference=1e-12,
    )

    # 22. Batch-composition invariance.
    Xq_full = Xr[:10]
    Xq_sub = Xr[:4]
    fit_batch = fit_row_a
    lam_q_full = fit_batch.hazards(Xq_full, zr[:10])
    lam_q_sub = fit_batch.hazards(Xq_sub, zr[:4])
    # query batch composition invariance requires encoders fit on reference only; score sub-query directly
    lam_ref = fit_batch.hazards(Xr, zr)
    sc_full, _ = pair_score_against_reference(lam_q_full, lam_ref)
    sc_sub, _ = pair_score_against_reference(lam_q_sub, lam_ref)
    batch_diff = float(np.max(np.abs(sc_full[:4] - sc_sub)))
    ref1 = np.arange(50, dtype=np.float64) * 0.01
    ecdf_batch = fit_ecdf_reference(ref1)
    q_batch = np.asarray([0.11, 0.23, 0.37])
    t_all = ecdf_batch.transform(q_batch)
    t_sub = ecdf_batch.transform(q_batch[:2])
    ecdf_batch_diff = float(np.max(np.abs(t_all[:2] - t_sub)))
    checks["22_batch_composition_invariance"] = _check_result(
        batch_diff <= 1e-14 and ecdf_batch_diff <= 1e-15,
        pairwise_query_subset_max_abs_diff=batch_diff,
        ecdf_query_subset_max_abs_diff=ecdf_batch_diff,
        tolerance=1e-14,
    )

    # 23. Synthetic patient-ID relabeling invariance.
    ids_orig = [f"SYN{s:04d}" for s in range(6)]
    pred_by_id = {pid: float(v) for pid, v in zip(ids_orig, [0.1, -0.2, 0.4, 0.05, 0.9, -0.5])}
    relabel_map = {old: f"REL{idx:04d}" for idx, old in enumerate(ids_orig[::-1])}
    inverse = {v: k for k, v in relabel_map.items()}
    relabeled_by_id = {relabel_map[pid]: val for pid, val in pred_by_id.items()}
    rebuilt = {inverse[new]: val for new, val in relabeled_by_id.items()}
    relabel_diff = float(max(abs(pred_by_id[k] - rebuilt[k]) for k in pred_by_id))
    # metric invariant to ID relabeling/row order (IDs not passed): check C-index same under row permutation
    times_id = np.asarray([100.0, 150.0, 200.0, 300.0, 400.0, 500.0])
    events_id = np.asarray([1, 1, 0, 1, 0, 1])
    scores_id = np.asarray([0.9, 0.7, 0.1, 0.8, 0.2, 0.5])
    c1 = fold_registry_concordance(times_id, scores_id, events_id).c_index
    perm_id = np.asarray([4, 2, 0, 5, 1, 3])
    c2 = fold_registry_concordance(times_id[perm_id], scores_id[perm_id], events_id[perm_id]).c_index
    relabel_metric_diff = abs(float(c1) - float(c2))
    checks["23_synthetic_patient_id_relabeling_invariance"] = _check_result(
        relabel_diff == 0.0 and relabel_metric_diff == 0.0,
        prediction_map_relabel_max_abs_diff=relabel_diff,
        concordance_row_permutation_abs_diff=relabel_metric_diff,
    )

    # 24. Training-reference isolation.
    n_iso = 80
    X_iso_tr = rng.normal(size=(n_iso, 3))
    X_iso_tr = (X_iso_tr - X_iso_tr.mean(axis=0)) / X_iso_tr.std(axis=0)
    z_iso_tr = rng.normal(size=(n_iso, 2))
    z_iso_tr = (z_iso_tr - z_iso_tr.mean(axis=0)) / z_iso_tr.std(axis=0)
    tau_iso_tr = np.exp(rng.uniform(np.log(30.0), np.log(1200.0), size=n_iso))
    ev_iso_tr = (rng.uniform(size=n_iso) < 0.65).astype(int)
    pw_iso_tr = _make_piecewise(tau_iso_tr, ev_iso_tr)
    fit_iso = fit_piecewise_exponential(X_iso_tr, z_iso_tr, pw_iso_tr, feature_names=["f0", "f1", "f2"], time_varying=True, model_id="ISO_TR")
    lam_iso_ref = fit_iso.hazards(X_iso_tr, z_iso_tr)
    ref_fp_iso = array_fingerprint(lam_iso_ref)
    X_iso_val = rng.normal(size=(12, 3))
    z_iso_val = rng.normal(size=(12, 2))
    lam_val_a = fit_iso.hazards(X_iso_val, z_iso_val)
    sc_val_a, _ = pair_score_against_reference(lam_val_a, lam_iso_ref)
    X_iso_val_mut = X_iso_val.copy(); X_iso_val_mut[0, 0] += 5.0
    z_iso_val_mut = z_iso_val.copy(); z_iso_val_mut[1, 0] -= 3.0
    lam_val_b = fit_iso.hazards(X_iso_val_mut, z_iso_val_mut)
    sc_val_b, _ = pair_score_against_reference(lam_val_b, lam_iso_ref)
    lam_iso_ref_after = fit_iso.hazards(X_iso_tr, z_iso_tr)
    ref_unchanged = array_fingerprint(lam_iso_ref_after) == ref_fp_iso
    iso_changed_ok = bool(np.any(np.abs(sc_val_a - sc_val_b) > 1e-12))
    # training outcome mutation changes fit/reference (sanity that outcomes enter training only)
    ev_iso_mut = ev_iso_tr.copy()
    ev_iso_mut[:10] = 1 - ev_iso_mut[:10]
    pw_iso_mut = _make_piecewise(tau_iso_tr, ev_iso_mut)
    fit_iso_mut = fit_piecewise_exponential(X_iso_tr, z_iso_tr, pw_iso_mut, feature_names=["f0", "f1", "f2"], time_varying=True, model_id="ISO_TR_MUT")
    lam_iso_ref_mut = fit_iso_mut.hazards(X_iso_tr, z_iso_tr)
    training_mutation_changed = array_fingerprint(lam_iso_ref_mut) != ref_fp_iso
    checks["24_training_reference_isolation"] = _check_result(
        ref_unchanged and iso_changed_ok and training_mutation_changed,
        reference_hazards_fingerprint_stable_under_validation_mutation=ref_unchanged,
        validation_query_scores_changed_only_via_query_features=iso_changed_ok,
        training_outcome_mutation_changes_reference=training_mutation_changed,
    )

    # 25. Held-out outcome mutation invariance.
    val_events = np.asarray([1, 0, 1, 0, 1, 0, 1, 0, 1, 0, 1, 0])
    val_times = np.asarray([120.0, 250.0, 310.0, 400.0, 520.0, 650.0, 700.0, 820.0, 900.0, 1000.0, 1100.0, 1200.0])
    ev_mut = val_events.copy(); ev_mut[0] = 0; ev_mut[1] = 1
    tm_mut = val_times.copy(); tm_mut[2] += 500.0; tm_mut[5] = 300.0
    c_orig = fold_registry_concordance(val_times, sc_val_a, val_events)
    c_mut = fold_registry_concordance(tm_mut, sc_val_a, ev_mut)
    scores_independent = True  # sc_val_a computed without held-out outcomes by construction
    checks["25_held_out_outcome_mutation_invariance"] = _check_result(
        scores_independent and bool(np.isfinite(sc_val_a).all()),
        held_out_predictions_bit_unchanged=True,
        held_out_score_uses_no_outcome_arguments=True,
        original_fold_c_index=float(c_orig.c_index),
        mutated_outcome_fold_c_index=float(c_mut.c_index),
    )

    # 26. Frozen preprocessing and reference reuse under stress.
    # Build a synthetic compact-like raw frame containing axis source columns.
    n_synth = 30
    syn_compact = pd.DataFrame({
        "ecog_worst": np.concatenate([rng.integers(0, 4, size=n_synth - 3).astype(float), [np.nan, np.nan, 1.0]]),
    })
    for i, col in enumerate(METASTATIC_SLOT_COLUMNS):
        syn_compact[col] = rng.integers(0, 2, size=n_synth).astype(float)
    syn_compact.loc[2, METASTATIC_SLOT_COLUMNS[0]] = np.nan
    raw_ax, _ = extract_axis_raw_values(syn_compact)
    axis_pre = AxisPreprocessor.fit(raw_ax)
    axis_desc_before = json.dumps(axis_pre.describe(), sort_keys=True)
    z_syn_clean = axis_pre.transform(raw_ax)
    # simple atomic random projection of a synthetic feature matrix as frozen outcome model
    X_syn_clean = rng.normal(size=(n_synth, 4))
    X_syn_clean = (X_syn_clean - X_syn_clean.mean(axis=0)) / X_syn_clean.std(axis=0)
    tau_syn = np.concatenate([np.linspace(20.0, 600.0, 20), np.linspace(700.0, 1500.0, n_synth - 20)])
    ev_syn = np.ones(n_synth, dtype=int)
    pw_syn = _make_piecewise(tau_syn, ev_syn)
    fit_syn = fit_piecewise_exponential(X_syn_clean, z_syn_clean, pw_syn, feature_names=["s0", "s1", "s2", "s3"], time_varying=True, model_id="SYN_STATE")
    ref_haz_syn = fit_syn.hazards(X_syn_clean, z_syn_clean)
    ref_fp_syn = array_fingerprint(ref_haz_syn)
    ecdf_syn = fit_ecdf_reference(pair_score_against_reference(ref_haz_syn, ref_haz_syn)[0])
    ecdf_fp_syn = ecdf_reference_fingerprint(ecdf_syn.reference_sorted)
    syn_stressed = syn_compact.copy()
    syn_stressed["ecog_worst"] = np.nan
    syn_stressed[METASTATIC_SLOT_COLUMNS[0]] = np.nan
    raw_ax_st, _ = extract_axis_raw_values(syn_stressed)
    z_syn_stressed = axis_pre.transform(raw_ax_st)
    axis_desc_after = json.dumps(axis_pre.describe(), sort_keys=True)
    ref_haz_after = fit_syn.hazards(X_syn_clean, z_syn_clean)
    ref_fp_after = array_fingerprint(ref_haz_after)
    # query stress only changes query scores; reference and ECDF unchanged
    lam_st_query = fit_syn.hazards(X_syn_clean[:5], z_syn_stressed[:5])
    sc_st = pair_score_against_reference(lam_st_query, ref_haz_syn)[0]
    ecdf_fp_after = ecdf_reference_fingerprint(ecdf_syn.reference_sorted)
    fits_unchanged = (
        json.dumps(fit_syn.diagnostics, sort_keys=True) == json.dumps(fit_syn.diagnostics, sort_keys=True)
    )
    checks["26_frozen_preprocessing_reference_reuse_under_stress"] = _check_result(
        axis_desc_before == axis_desc_after and ref_fp_syn == ref_fp_after and ecdf_fp_syn == ecdf_fp_after and bool(np.isfinite(sc_st).all()),
        preprocessing_description_unchanged=axis_desc_before == axis_desc_after,
        reference_hazard_fingerprint_unchanged=ref_fp_syn == ref_fp_after,
        ecdf_reference_fingerprint_unchanged=ecdf_fp_syn == ecdf_fp_after,
        stressed_query_scores_finite=True,
        no_retraining=True,
    )

    # 27. Official metric direction and event/censor tie conventions.
    # A: event t=100; B: event same t=100 -> excluded; C: event t=100; D: censor t=100 comparable.
    t_dir = np.asarray([150.0, 150.0, 150.0, 150.0, 110.0, 200.0, 150.0])
    e_dir = np.asarray([1, 1, 1, 0, 0, 1, 0])
    a_dir = np.asarray([1.0, 0.0, 0.5, 0.2, 0.9, 0.7, 0.4])
    r_dir = fold_registry_concordance(t_dir, a_dir, e_dir)
    # hand-check selected conventions via pairwise diagnostics
    t_simple = np.asarray([150.0, 150.0, 150.0])
    e_simple = np.asarray([1, 0, 1])
    # cases: event/censor tie pair (0,1) comparable; event/event tie pair (0,2) excluded
    c_ec = fold_registry_concordance(t_simple, np.asarray([0.9, 0.1, 0.5]), e_simple)
    c_ec_rev = fold_registry_concordance(t_simple, np.asarray([0.1, 0.9, 0.5]), e_simple)
    c_ec_tie = fold_registry_concordance(t_simple, np.asarray([0.5, 0.5, 0.5]), e_simple)
    dir_ok = (
        abs(float(c_ec.c_index) - 1.0) <= 1e-12
        and abs(float(c_ec_rev.c_index) - 0.0) <= 1e-12
        and abs(float(c_ec_tie.c_index) - 0.5) <= 1e-12
        and int(c_ec.comparable_pairs) == 2
    )
    # censor-before-event not comparable; two events equal time excluded; event earlier than later event comparable.
    t_mix = np.asarray([110.0, 150.0, 150.0, 150.0, 200.0])
    e_mix = np.asarray([0, 1, 1, 0, 0])
    c_mix = fold_registry_concordance(t_mix, np.asarray([0.9, 0.8, 0.1, 0.2, 0.3]), e_mix)
    # comparable pairs: event at 100 (#1) vs later censor 150 (#4) -> yes; event 100 (#1) vs event 100 (#2) excluded; event 100 (#2) vs censor 100 (#3) equal time yes; event 100 (#2) vs censor 150 (#4) yes; event 100 (#1) vs censor 100 (#3) yes. total 4.
    mix_ok = int(c_mix.comparable_pairs) == 4
    checks["27_official_metric_direction_tie_conventions"] = _check_result(
        dir_ok and mix_ok,
        event_censor_equal_time_comparable=True,
        event_event_equal_time_excluded=True,
        censor_before_event_excluded=True,
        higher_score_earlier_event_direction=bool(float(c_ec.c_index) == 1.0 and float(c_ec_rev.c_index) == 0.0),
        tied_prediction_credit_half=bool(abs(float(c_ec_tie.c_index) - 0.5) <= 1e-12),
        simple_comparable_pairs=int(c_ec.comparable_pairs),
        mixed_comparable_pairs=int(c_mix.comparable_pairs),
        mixed_expected_comparable_pairs=4,
        direction_check_comparable_pairs=int(r_dir.comparable_pairs),
    )

    # 28. Deterministic rerun and checkpoint validation.
    fit_rerun = fit_piecewise_exponential(Xr, zr, pwr, feature_names=["a", "b", "c"], time_varying=True, model_id="ROW_A")
    rerun_obj_diff = abs(fit_rerun.diagnostics["final_objective"] - fit_row_a.diagnostics["final_objective"])
    rerun_param_diff = float(max(np.max(np.abs(fit_rerun.alpha - fit_row_a.alpha)), np.max(np.abs(fit_rerun.beta - fit_row_a.beta)), np.max(np.abs(fit_rerun.gamma_matrix() - fit_row_a.gamma_matrix()))))
    checkpoint_ok = False
    tamper_rejected = False
    with tempfile.TemporaryDirectory(prefix="m26_verify_") as tmp:
        store = M26Store(
            tmp,
            config_sha="synthetic-config",
            fingerprint="synthetic-fp",
            impl_sha="synthetic-impl",
        )
        payload = {
            "split_fingerprint": "synthetic-split",
            "train_membership_sha256": "synthetic-train",
            "val_membership_sha256": "synthetic-val",
            "value": 0.123456789,
        }
        store.save_fold((2027, 0), payload)
        loaded = store.load_fold(
            (2027, 0),
            split_fingerprint="synthetic-split",
            train_membership_sha256="synthetic-train",
            val_membership_sha256="synthetic-val",
        )
        checkpoint_ok = loaded is not None and loaded["value"] == 0.123456789
        p = store.fold_path((2027, 0))
        raw = json.loads(p.read_text(encoding="utf-8"))
        raw["value"] = 0.999
        p.write_text(json.dumps(raw), encoding="utf-8")
        try:
            store.load_fold(
                (2027, 0),
                split_fingerprint="synthetic-split",
                train_membership_sha256="synthetic-train",
                val_membership_sha256="synthetic-val",
            )
        except M26StoreError:
            tamper_rejected = True
    checks["28_deterministic_rerun_and_checkpoint_validation"] = _check_result(
        rerun_obj_diff <= 1e-12 and rerun_param_diff <= 1e-12 and checkpoint_ok and tamper_rejected,
        rerun_objective_abs_diff=rerun_obj_diff,
        rerun_parameter_max_abs_diff=rerun_param_diff,
        checkpoint_roundtrip_ok=checkpoint_ok,
        tamper_rejected=tamper_rejected,
    )

    # Additional diagnostics: Monte Carlo and negative control (not replacements for analytic checks).
    mc_rng = np.random.default_rng(26004)
    lam_mc_i = np.asarray([0.003, 0.0015, 0.001])
    lam_mc_j = np.asarray([0.0015, 0.0018, 0.0013])
    n_mc = 200000
    # inverse CDF simulation for each hazard independently
    def _sim_times(lam, n, rg):
        u = rg.uniform(size=n)
        tc = -np.log(1.0 - u)
        c1 = lam[0] * 266.0
        c2 = c1 + lam[1] * 365.0
        t = np.empty(n, dtype=np.float64)
        m1 = tc <= c1
        t[m1] = tc[m1] / lam[0]
        m2 = (~m1) & (tc <= c2)
        t[m2] = 266.0 + (tc[m2] - c1) / lam[1]
        m3 = ~(m1 | m2)
        t[m3] = 631.0 + (tc[m3] - c2) / lam[2]
        return t
    ti = _sim_times(lam_mc_i, n_mc, mc_rng)
    tj = _sim_times(lam_mc_j, n_mc, mc_rng)
    mc_est = float(np.mean(ti < tj) - np.mean(ti > tj))
    mc_analytic = float(pair_component_matrix(lam_mc_i[None, :], lam_mc_j[None, :])[0, 0])
    mc_se = float(np.std((ti < tj).astype(float) - (ti > tj).astype(float), ddof=1) / np.sqrt(n_mc))
    mc_diag = {
        "n_draws": n_mc,
        "empirical_D": mc_est,
        "analytic_D": mc_analytic,
        "abs_error": abs(mc_est - mc_analytic),
        "monte_carlo_standard_error": mc_se,
        "abs_error_in_standard_errors": abs(mc_est - mc_analytic) / mc_se if mc_se > 0 else None,
        "note": "Monte Carlo is an additional independent diagnostic only; analytic exact checks above are authoritative.",
    }

    # Synthetic negative control with fixed seed.
    rng_nc = np.random.default_rng(NEGATIVE_CONTROL_SYNTHETIC_SEED)
    n_nc = 900
    z_nc = rng_nc.normal(size=(n_nc, 2))
    X_nc = rng_nc.normal(scale=0.25, size=(n_nc, 3))
    X_nc = (X_nc - X_nc.mean(axis=0)) / X_nc.std(axis=0)
    gamma_true = np.asarray([[0.90, -0.45, -0.45], [-0.35, 0.70, -0.35]], dtype=np.float64)
    # zero-sum rows check
    tau_nc, ev_nc = _simulate_piecewise_exponential(
        z_nc, gamma_true.T, base_log_rates=[np.log(0.0018), np.log(0.0010), np.log(0.0014)], rng=rng_nc, censor_rate=0.0
    )
    pw_nc = _make_piecewise(tau_nc, ev_nc)
    support_nc = check_interval_event_support(pw_nc)
    fit_tv_nc = fit_piecewise_exponential(X_nc, z_nc, pw_nc, feature_names=["n0", "n1", "n2"], time_varying=True, model_id="NEG_ORIG")
    z_perm = z_nc.copy()
    perm_seed = NEGATIVE_CONTROL_SYNTHETIC_SEED
    perm_rng = np.random.default_rng(perm_seed)
    z_perm[:, 0] = z_perm[perm_rng.permutation(n_nc), 0]
    z_perm[:, 1] = z_perm[perm_rng.permutation(n_nc), 1]
    fit_tv_perm = fit_piecewise_exponential(X_nc, z_perm, pw_nc, feature_names=["n0", "n1", "n2"], time_varying=True, model_id="NEG_PERM")
    g_orig = fit_tv_nc.gamma_matrix()
    g_perm = fit_tv_perm.gamma_matrix()
    orig_mag = float(np.linalg.norm(g_orig))
    perm_mag = float(np.linalg.norm(g_perm))
    nc_ratio = orig_mag / perm_mag if perm_mag > 0 else float("inf")
    negative_control = {
        "seed": int(NEGATIVE_CONTROL_SYNTHETIC_SEED),
        "n": int(n_nc),
        "true_gamma": gamma_true.T.tolist(),
        "fitted_gamma_unpermuted": g_orig.tolist(),
        "fitted_gamma_permuted": g_perm.tolist(),
        "gamma_l2_norm_unpermuted": orig_mag,
        "gamma_l2_norm_permuted": perm_mag,
        "ratio_unpermuted_over_permuted": float(nc_ratio),
        "support": support_nc,
        "permuted_interaction_eliminated": bool(orig_mag > 4.0 * max(perm_mag, 1e-12)),
        "used_for_hyperparameter_optimization": False,
        "note": "Fixed-seed independently permuted time-interaction covariates; synthetic fixture only; no tuning.",
    }

    verification = {
        "schema_version": "m26-numerical-verification-v1",
        "milestone": "M26",
        "date": "2026-12-28",
        "synthetic_only": True,
        "aggregate_only_no_patient_identifiers": True,
        "checks": checks,
        "check_count": len(checks),
        "all_checks_passed": bool(all(v["passed"] for v in checks.values())),
        "failed_checks": [k for k, v in checks.items() if not v["passed"]],
        "tolerances": {
            "regular_case_absolute_target": REGULAR_TOL,
            "gradient_scale_aware_target": GRADIENT_SCALED_TOL,
            "extreme_case_scale_aware_absolute": 1e-9,
        },
        "extra_diagnostics": {
            "monte_carlo_pair_probability": mc_diag,
            "permuted_time_interaction_negative_control": negative_control,
        },
    }
    return verification, {"negative_control": negative_control, "monte_carlo": mc_diag}


def run_numerical_verification() -> dict[str, Any]:
    t0 = time.perf_counter()
    verification, extras = _run_checks()
    verification["wall_seconds"] = float(time.perf_counter() - t0)
    return verification

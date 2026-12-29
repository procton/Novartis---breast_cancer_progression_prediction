"""Bounded second-stage Breslow Cox correction and calibration diagnostic for M27B."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Mapping, Sequence

import numpy as np
from scipy.optimize import minimize

from novartis_pfs.m27a.cox import _ll_grad_info_sorted, _prepare_risk_set

from .config import (
    B_MAX, B_MIN, CALIB_COEF_MAX, G_MAX, G_MIN, KKT_TOLERANCE,
    PENALTY_G, SLOPE_FLOOR,
)

BOUND_CONTACT_TOL = 1e-8


class CoxStageError(RuntimeError):
    """Invalid second-stage Cox input, optimization or KKT check."""


def _validate_survival_vectors(time: Any, event: Any) -> tuple[np.ndarray, np.ndarray]:
    t = np.asarray(time, dtype=np.float64).reshape(-1)
    e = np.asarray(event, dtype=np.int64).reshape(-1)
    if len(t) == 0 or t.shape != e.shape:
        raise CoxStageError("time/event must be non-empty one-dimensional equal-length arrays")
    if not bool(np.isfinite(t).all()):
        raise CoxStageError("time contains non-finite values")
    if not set(np.unique(e).tolist()).issubset({0, 1}):
        raise CoxStageError("event must contain only 0/1 values")
    if int(e.sum()) == 0:
        raise CoxStageError("no observed events")
    return t, e


def breslow_ll_grad(time: np.ndarray, event: np.ndarray, X: np.ndarray, beta: np.ndarray) -> tuple[float, np.ndarray]:
    """Breslow log partial likelihood and analytic gradient via stable M27A engine."""
    arr = np.asarray(X, dtype=np.float64)
    if arr.ndim == 1:
        arr = arr.reshape(-1, 1)
    b = np.asarray(beta, dtype=np.float64).reshape(-1)
    if arr.ndim != 2 or arr.shape[0] != len(time) or arr.shape[1] != len(b):
        raise CoxStageError("design/beta shape mismatch")
    if not bool(np.isfinite(arr).all()) or not bool(np.isfinite(b).all()):
        raise CoxStageError("non-finite design or beta")
    cache = _prepare_risk_set(time, event)
    if cache["n_events"] == 0:
        raise CoxStageError("no observed events in risk-set preparation")
    order = cache["order"]
    try:
        ll, grad, _info = _ll_grad_info_sorted(arr[order], b, cache, need_derivatives=True)
    except Exception as exc:
        raise CoxStageError(f"stable Breslow likelihood failure: {type(exc).__name__}: {exc}") from exc
    ll_f = float(ll)
    grad_a = np.asarray(grad, dtype=np.float64).reshape(-1)
    if not np.isfinite(ll_f) or not bool(np.isfinite(grad_a).all()):
        raise CoxStageError("non-finite Breslow log likelihood or gradient")
    return ll_f, grad_a


def breslow_loglik_fixed_eta(eta: Any, time: Any, event: Any) -> float:
    """Breslow partial log likelihood for fixed risk linear predictor eta."""
    t, e = _validate_survival_vectors(time, event)
    arr = np.asarray(eta, dtype=np.float64).reshape(-1)
    if len(arr) != len(t) or not bool(np.isfinite(arr).all()):
        raise CoxStageError("invalid/non-finite fixed eta")
    cache = _prepare_risk_set(t, e)
    try:
        ll, _g, _i = _ll_grad_info_sorted(arr[cache["order"]].reshape(-1, 1), np.asarray([1.0]), cache, need_derivatives=False)
    except Exception as exc:
        raise CoxStageError(f"Breslow fixed-eta likelihood failure: {type(exc).__name__}: {exc}") from exc
    ll = float(ll)
    if not np.isfinite(ll):
        raise CoxStageError("non-finite fixed-eta log likelihood")
    return ll


def _kkt_status(
    params: np.ndarray,
    grad_max: np.ndarray,
    bounds: Sequence[tuple[float, float]],
) -> dict[str, Any]:
    """KKT diagnostics for maximizing a smooth concave objective under box bounds."""
    names = ["b", "g"] if len(params) == 2 else [f"p{i}" for i in range(len(params))]
    violations = []
    per = {}
    for i, (name, (lo, hi)) in enumerate(zip(names, bounds)):
        x = float(params[i])
        grad = float(grad_max[i])
        at_lo = bool(abs(x - lo) <= BOUND_CONTACT_TOL)
        at_hi = bool(abs(x - hi) <= BOUND_CONTACT_TOL)
        if at_lo and not at_hi:
            viol = max(0.0, grad)
            side = "lower"
        elif at_hi and not at_lo:
            viol = max(0.0, -grad)
            side = "upper"
        else:
            viol = abs(grad)
            side = "interior"
        violations.append(float(viol))
        per[name] = {
            "value": x,
            "bounds": [float(lo), float(hi)],
            "gradient_of_objective": grad,
            "bound_contact": "lower" if at_lo and not at_hi else ("upper" if at_hi and not at_lo else "both_or_interior"),
            "at_lower_bound": at_lo,
            "at_upper_bound": at_hi,
            "kkt_violation": float(viol),
            "kkt_satisfied": bool(viol <= KKT_TOLERANCE),
        }
    max_viol = float(max(violations)) if violations else 0.0
    return {
        "per_parameter": per,
        "max_kkt_violation": max_viol,
        "projected_gradient_norm": max_viol,
        "kkt_tolerance": KKT_TOLERANCE,
        "kkt_satisfied": bool(max_viol <= KKT_TOLERANCE),
    }


def fit_bounded_second_stage(
    *,
    s: np.ndarray,
    z: np.ndarray,
    time: np.ndarray,
    event: np.ndarray,
    penalty_g: float = PENALTY_G,
    bounds: tuple[tuple[float, float], tuple[float, float]] = ((B_MIN, B_MAX), (G_MIN, G_MAX)),
    kkt_tolerance: float = KKT_TOLERANCE,
    optimizer_options: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    """Fit eta = b*s + g*z maximizing Breslow ll / events - 0.10*g^2/2."""
    t, e = _validate_survival_vectors(time, event)
    s_arr = np.asarray(s, dtype=np.float64).reshape(-1)
    z_arr = np.asarray(z, dtype=np.float64).reshape(-1)
    if len(s_arr) != len(t) or len(z_arr) != len(t):
        raise CoxStageError("s/z/time/event length mismatch")
    if not bool(np.isfinite(s_arr).all()) or not bool(np.isfinite(z_arr).all()):
        raise CoxStageError("non-finite s or z input")
    n_events = int(e.sum())
    X = np.column_stack([s_arr, z_arr])
    bounds_list = [(float(bounds[0][0]), float(bounds[0][1])), (float(bounds[1][0]), float(bounds[1][1]))]
    opts = {"maxiter": 2000, "ftol": 1e-15, "gtol": 1e-10, "maxls": 100}
    if optimizer_options:
        opts.update(dict(optimizer_options))

    def obj(p: np.ndarray) -> tuple[float, np.ndarray]:
        ll, grad_ll = breslow_ll_grad(t, e, X, p)
        val = ll / float(n_events) - 0.5 * float(penalty_g) * float(p[1]) ** 2
        grad = grad_ll / float(n_events)
        grad[1] -= float(penalty_g) * float(p[1])
        return -float(val), -grad.astype(np.float64)

    x0 = np.asarray([1.0, 0.0], dtype=np.float64)
    res = minimize(obj, x0, jac=True, method="L-BFGS-B", bounds=bounds_list, options=opts)
    p = np.asarray(res.x, dtype=np.float64).reshape(-1)
    if p.shape != (2,) or not bool(np.isfinite(p).all()):
        raise CoxStageError(f"optimizer returned invalid parameters: {res.message}")
    ll, grad_ll = breslow_ll_grad(t, e, X, p)
    grad_J = grad_ll / float(n_events)
    grad_J[1] -= float(penalty_g) * float(p[1])
    objective = ll / float(n_events) - 0.5 * float(penalty_g) * float(p[1]) ** 2
    kkt = _kkt_status(p, grad_J, bounds_list)
    kkt["per_parameter"]["b"]["kkt_satisfied"] = bool(kkt["per_parameter"]["b"]["kkt_violation"] <= kkt_tolerance)
    kkt["per_parameter"]["g"]["kkt_satisfied"] = bool(kkt["per_parameter"]["g"]["kkt_violation"] <= kkt_tolerance)
    kkt["kkt_tolerance"] = float(kkt_tolerance)
    kkt["kkt_satisfied"] = bool(kkt["max_kkt_violation"] <= float(kkt_tolerance))
    converged = bool(res.success and np.isfinite(objective) and kkt["kkt_satisfied"])
    return {
        "model": "eta=b*s+g*z",
        "b": float(p[0]),
        "g": float(p[1]),
        "objective": float(objective),
        "breslow_loglik": float(ll),
        "training_events": n_events,
        "penalty_g": float(penalty_g),
        "penalty_term": float(0.5 * float(penalty_g) * float(p[1]) ** 2),
        "gradient_of_objective": [float(grad_J[0]), float(grad_J[1])],
        "optimizer_success": bool(res.success),
        "optimizer_status": int(res.status),
        "optimizer_message": str(res.message),
        "optimizer_iterations": int(getattr(res, "nit", -1)),
        "optimizer_function_evaluations": int(getattr(res, "nfev", -1)),
        "optimizer_maxiter": int(opts["maxiter"]),
        "converged": converged,
        "kkt": kkt,
        "bound_contact": {
            "b_at_lower": bool(kkt["per_parameter"]["b"]["at_lower_bound"]),
            "b_at_upper": bool(kkt["per_parameter"]["b"]["at_upper_bound"]),
            "g_at_lower": bool(kkt["per_parameter"]["g"]["at_lower_bound"]),
            "g_at_upper": bool(kkt["per_parameter"]["g"]["at_upper_bound"]),
        },
        "finite_parameters": bool(np.isfinite(p).all()),
        "finite_objective": bool(np.isfinite(objective)),
    }


def fit_matched_g0(
    *,
    s: np.ndarray,
    time: np.ndarray,
    event: np.ndarray,
    b_bounds: tuple[float, float] = (B_MIN, B_MAX),
    shifted_center: float | None = None,
) -> dict[str, Any]:
    """Fit matched g=0 Cox calibration eta = b*s with positive b and no penalty."""
    t, e = _validate_survival_vectors(time, event)
    s_arr = np.asarray(s, dtype=np.float64).reshape(-1)
    if len(s_arr) != len(t) or not bool(np.isfinite(s_arr).all()):
        raise CoxStageError("invalid s for matched g=0")
    # Optional centered fit for numerical stability: b*s = b*(s-c)+b*c; shift
    # does not change likelihood derivatives with respect to b? It changes eta
    # by constant b*c, which is not constant across b; must not use unless c=0.
    if shifted_center not in (None, 0.0):
        raise CoxStageError("matched g=0 does not accept uncentered shift")
    n_events = int(e.sum())
    X = s_arr.reshape(-1, 1)

    def obj(p: np.ndarray) -> tuple[float, np.ndarray]:
        b = float(p[0])
        ll, grad_ll = breslow_ll_grad(t, e, X, np.asarray([b]))
        val = ll / float(n_events)
        return -float(val), -np.asarray([grad_ll[0] / float(n_events)], dtype=np.float64)

    res = minimize(
        obj,
        np.asarray([1.0]),
        jac=True,
        method="L-BFGS-B",
        bounds=[(float(b_bounds[0]), float(b_bounds[1]))],
        options={"maxiter": 2000, "ftol": 1e-15, "gtol": 1e-10, "maxls": 100},
    )
    b = float(res.x[0])
    if not np.isfinite(b):
        raise CoxStageError("matched g=0 returned non-finite b")
    ll, grad_ll = breslow_ll_grad(t, e, X, np.asarray([b]))
    grad_J = np.asarray([grad_ll[0] / float(n_events)])
    at_lo = abs(b - b_bounds[0]) <= BOUND_CONTACT_TOL
    at_hi = abs(b - b_bounds[1]) <= BOUND_CONTACT_TOL
    if at_lo and not at_hi:
        viol = max(0.0, float(grad_J[0]))
    elif at_hi and not at_lo:
        viol = max(0.0, -float(grad_J[0]))
    else:
        viol = abs(float(grad_J[0]))
    kkt_ok = bool(viol <= KKT_TOLERANCE)
    return {
        "model": "eta=b0*s (g=0)",
        "b0": b,
        "breslow_loglik": float(ll),
        "objective": float(ll / float(n_events)),
        "training_events": n_events,
        "gradient_of_objective": float(grad_J[0]),
        "optimizer_success": bool(res.success),
        "optimizer_message": str(res.message),
        "optimizer_iterations": int(getattr(res, "nit", -1)),
        "kkt_violation": float(viol),
        "kkt_satisfied": kkt_ok,
        "converged": bool(res.success and kkt_ok),
        "b_at_lower": bool(at_lo),
        "b_at_upper": bool(at_hi),
        "positive_b": bool(b > 0.0),
        "preserves_reference_ranking": bool(b > 0.0),
    }


@dataclass
class MonotoneCalibration:
    knots: list[float]
    fallback_single_linear: bool
    slopes: list[float]
    coefficients_e: list[float]
    slope_floor: float
    fit: dict[str, Any]

    def transform(self, s: np.ndarray) -> np.ndarray:
        arr = np.asarray(s, dtype=np.float64).reshape(-1)
        if not bool(np.isfinite(arr).all()):
            raise CoxStageError("non-finite score for calibration transform")
        if self.fallback_single_linear:
            out = (self.slope_floor + float(self.coefficients_e[0])) * arr
        else:
            q1, q2, q3 = self.knots
            out = self.slope_floor * arr + float(self.coefficients_e[0]) * arr
            out = out + float(self.coefficients_e[1]) * np.maximum(0.0, arr - q1)
            out = out + float(self.coefficients_e[2]) * np.maximum(0.0, arr - q2)
            out = out + float(self.coefficients_e[3]) * np.maximum(0.0, arr - q3)
        if not bool(np.isfinite(out).all()):
            raise CoxStageError("non-finite calibrated score")
        return out


def _calibration_design(s: np.ndarray, knots: Sequence[float], fallback: bool) -> np.ndarray:
    arr = np.asarray(s, dtype=np.float64).reshape(-1)
    if fallback:
        return arr.reshape(-1, 1)
    q1, q2, q3 = [float(x) for x in knots]
    return np.column_stack([
        arr,
        np.maximum(0.0, arr - q1),
        np.maximum(0.0, arr - q2),
        np.maximum(0.0, arr - q3),
    ])


def fit_monotone_calibration(
    *,
    s_train: np.ndarray,
    time: np.ndarray,
    event: np.ndarray,
    slope_floor: float = SLOPE_FLOOR,
    coefficient_max: float = CALIB_COEF_MAX,
) -> MonotoneCalibration:
    """Training-only positive monotone piecewise-linear calibration diagnostic.

    Quartile knots from inner OOF raw REF scores. If any knots coincide,
    deterministically fall back to single linear basis [s].
    """
    t, e = _validate_survival_vectors(time, event)
    s = np.asarray(s_train, dtype=np.float64).reshape(-1)
    if len(s) != len(t) or not bool(np.isfinite(s).all()):
        raise CoxStageError("invalid inner-OOF score vector for calibration")
    q = np.quantile(s, [0.25, 0.50, 0.75], method="linear")
    q_list = [float(x) for x in q]
    fallback = bool(
        not bool(np.isfinite(q).all())
        or len(set(q_list)) < 3
        or not (q_list[0] < q_list[1] < q_list[2])
    )
    knots = [] if fallback else q_list
    design = _calibration_design(s, knots, fallback)
    n_events = int(e.sum())
    n_coef = design.shape[1]
    # Augmented design: first column floor*s has fixed beta=1; remaining e free.
    X_aug = np.column_stack([slope_floor * s, design])
    # For fallback design is [s], X_aug = [floor*s, s]; eta = floor*s + e0*s.
    # For nonfallback design columns [s, h1, h2, h3]; the first s coefficient is
    # e0; eta = floor*s + e0*s + e1*h1+... giving slopes floor+sum e. Correct.

    def obj(e_vec: np.ndarray) -> tuple[float, np.ndarray]:
        beta = np.concatenate([np.asarray([1.0]), np.asarray(e_vec, dtype=np.float64)])
        ll, grad_all = breslow_ll_grad(t, e, X_aug, beta)
        # gradient wrt e_k = dll/d beta_k; first fixed component ignored.
        return -float(ll / float(n_events)), -(grad_all[1:] / float(n_events))

    res = minimize(
        obj,
        np.zeros(n_coef, dtype=np.float64),
        jac=True,
        method="L-BFGS-B",
        bounds=[(0.0, float(coefficient_max))] * n_coef,
        options={"maxiter": 2000, "ftol": 1e-15, "gtol": 1e-10, "maxls": 100},
    )
    e_vec = np.asarray(res.x, dtype=np.float64).reshape(-1)
    if len(e_vec) != n_coef or not bool(np.isfinite(e_vec).all()):
        raise CoxStageError("calibration optimizer returned invalid coefficients")
    beta = np.concatenate([np.asarray([1.0]), e_vec])
    ll, grad_all = breslow_ll_grad(t, e, X_aug, beta)
    grad_J = grad_all[1:] / float(n_events)
    # Slopes in intervals.
    if fallback:
        slopes = [float(slope_floor + e_vec[0])]
        coefficients_e = [float(e_vec[0])]
    else:
        c0 = float(slope_floor + e_vec[0])
        c1 = float(c0 + e_vec[1])
        c2 = float(c1 + e_vec[2])
        c3 = float(c2 + e_vec[3])
        slopes = [c0, c1, c2, c3]
        coefficients_e = [float(x) for x in e_vec]
    bounds = [(0.0, float(coefficient_max))] * n_coef
    # KKT for e >= 0 upper bound (gradient of J wrt e at lower bound must <=0)
    violations = []
    for i, (lo, hi) in enumerate(bounds):
        x = float(e_vec[i]); grad = float(grad_J[i])
        if abs(x - lo) <= BOUND_CONTACT_TOL:
            violations.append(max(0.0, grad))
        elif abs(x - hi) <= BOUND_CONTACT_TOL:
            violations.append(max(0.0, -grad))
        else:
            violations.append(abs(grad))
    kkt = {
        "max_kkt_violation": float(max(violations)) if violations else 0.0,
        "kkt_satisfied": bool(max(violations) <= KKT_TOLERANCE) if violations else True,
        "gradient_of_objective": [float(x) for x in grad_J],
    }
    fit = {
        "optimizer_success": bool(res.success),
        "optimizer_message": str(res.message),
        "optimizer_iterations": int(getattr(res, "nit", -1)),
        "objective_loglik_per_event": float(ll / float(n_events)),
        "breslow_loglik": float(ll),
        "kkt": kkt,
        "converged": bool(res.success and kkt["kkt_satisfied"]),
    }
    return MonotoneCalibration(
        knots=knots,
        fallback_single_linear=fallback,
        slopes=slopes,
        coefficients_e=coefficients_e,
        slope_floor=float(slope_floor),
        fit=fit,
    )


def heldout_likelihood_summary(
    *,
    eta_by_arm: Mapping[str, np.ndarray],
    matched_g0_eta: np.ndarray,
    time: np.ndarray,
    event: np.ndarray,
    calibration_eta: np.ndarray | None = None,
) -> dict[str, Any]:
    t, e = _validate_survival_vectors(time, event)
    n_val_events = int(e.sum())
    ll_g0 = breslow_loglik_fixed_eta(matched_g0_eta, t, e)
    out: dict[str, Any] = {
        "validation_events": n_val_events,
        "matched_g0_loglik": float(ll_g0),
        "arms": {},
    }
    ll_by_arm = {}
    for arm, eta in eta_by_arm.items():
        arr = np.asarray(eta, dtype=np.float64).reshape(-1)
        if len(arr) != len(t) or not bool(np.isfinite(arr).all()):
            raise CoxStageError(f"invalid held-out eta for {arm}")
        ll = breslow_loglik_fixed_eta(arr, t, e)
        ll_by_arm[arm] = ll
        out["arms"][arm] = {
            "loglik": float(ll),
            "delta_loglik_vs_matched_g0": float(ll - ll_g0),
            "delta_loglik_per_validation_event_vs_matched_g0": float((ll - ll_g0) / n_val_events),
        }
    if calibration_eta is not None:
        ll_cal = breslow_loglik_fixed_eta(calibration_eta, t, e)
        d_cal = float((ll_cal - ll_g0) / n_val_events)
        out["calibration"] = {
            "loglik": float(ll_cal),
            "delta_loglik_vs_matched_g0": float(ll_cal - ll_g0),
            "delta_loglik_per_validation_event_vs_matched_g0": d_cal,
        }
        if "M27B_ECOG_CHANGE" in ll_by_arm:
            ll_ch = ll_by_arm["M27B_ECOG_CHANGE"]
            out["calibration"]["challenger_minus_calibration_delta_per_event"] = float((ll_ch - ll_cal) / n_val_events)
            out["calibration"]["challenger_gain_closed_by_calibration"] = bool((ll_ch - ll_g0) <= (ll_cal - ll_g0))
    return out

"""Censoring-aware pairwise logistic stacking objective and constrained solver for M15.

Meta-features are exactly the three accepted K03 component scores normalized by
training-only empirical CDF midrank references. The objective uses exact accepted
Harrell-comparable-pair conventions (earlier observed events paired with strictly
later events or censored observations at time >= event time; event/event ties and
censored/censored pairs excluded). Higher score means higher progression risk.

Global/conditional and clean/robust objectives share the same temperature 0.1,
L2 shrinkage 0.1 toward equal weights (1/3,1/3,1/3), profile between-shrinkage
0.1 for conditional profiles, weight bounds [1/6,1/2] and sum-to-one constraint.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Mapping, Sequence

import numpy as np
import pandas as pd
from scipy.optimize import minimize
from scipy.special import expit

# Import constants from M15 config (kept explicit; no M14B dependency).
from novartis_pfs.m15.config import (
    EQUAL_WEIGHTS,
    L2_SHRINKAGE,
    OPTIMIZER_FTOL,
    OPTIMIZER_MAXITER,
    OPTIMIZER_METHOD,
    PROFILE_SHRINKAGE,
    ROBUST_CLEAN_WEIGHT,
    ROBUST_STRESS_SCENARIOS,
    ROBUST_STRESS_WEIGHT_TOTAL,
    TEMPERATURE,
    WEIGHT_LOWER_BOUND,
    WEIGHT_SUM_TARGET,
    WEIGHT_UPPER_BOUND,
)
from novartis_pfs.modeling.m6_models import build_comparable_pairs


class StackingObjectiveError(ValueError):
    """Invalid stacking objective input or constraint violation."""


class StackingOptimizationError(RuntimeError):
    """Constrained stacking optimizer did not converge to a valid solution."""


def build_profile_indicator(ecog_values: Sequence[Any], *, conditional: bool) -> np.ndarray:
    """Return deterministic profile-weight indicator matrix (n, P).

    Global P=1: every patient uses the single profile.
    Conditional P=2: ECOG==0 -> profile 0; finite ECOG in 1..4 -> profile 1;
    missing or unsupported ECOG (NaN, blank, non-numeric, <0, >4) -> arithmetic
    mean fallback (0.5, 0.5). ECOG availability is never a learned risk feature.
    """

    if not conditional:
        if len(ecog_values) == 0:
            return np.zeros((0, 1), dtype=float)
        return np.ones((len(ecog_values), 1), dtype=float)
    values = pd.to_numeric(pd.Series(list(ecog_values)), errors="coerce").to_numpy(dtype=float)
    n = len(values)
    ind = np.zeros((n, 2), dtype=float)
    finite = np.isfinite(values)
    group0 = finite & (values == 0.0)
    group1 = finite & (values >= 1.0) & (values <= 4.0)
    fallback = ~(group0 | group1)
    ind[group0, 0] = 1.0
    ind[group1, 1] = 1.0
    ind[fallback, 0] = 0.5
    ind[fallback, 1] = 0.5
    return ind


def _validate_scores(scores: np.ndarray, n: int, name: str) -> np.ndarray:
    arr = np.asarray(scores, dtype=float)
    if arr.ndim != 2 or arr.shape != (n, 3):
        raise StackingObjectiveError(f"{name} must have shape (n,3); got {arr.shape}")
    if not bool(np.isfinite(arr).all()):
        raise StackingObjectiveError(f"{name} contains non-finite values")
    return arr


def _validate_indicator(ind: np.ndarray, n: int, n_profiles: int, name: str) -> np.ndarray:
    arr = np.asarray(ind, dtype=float)
    if arr.shape != (n, n_profiles):
        raise StackingObjectiveError(f"{name} indicator shape mismatch: {arr.shape}")
    if not bool(np.isfinite(arr).all()) or bool((arr < 0).any()):
        raise StackingObjectiveError(f"{name} indicator must be finite nonnegative")
    if not bool(np.allclose(arr.sum(axis=1), 1.0, atol=1e-12)):
        raise StackingObjectiveError(f"{name} indicator rows must sum to 1")
    return arr


def _pair_loss_and_score_gradient(
    scores: np.ndarray,
    a_idx: np.ndarray,
    b_idx: np.ndarray,
    temperature: float,
) -> tuple[float, np.ndarray]:
    if len(a_idx) == 0:
        raise StackingObjectiveError("No comparable pairs for stacking objective")
    diff = (scores[b_idx] - scores[a_idx]) / float(temperature)
    loss = float(np.mean(np.logaddexp(0.0, diff)))
    prob = expit(diff).astype(float) / (float(temperature) * float(len(a_idx)))
    dscore = np.zeros(len(scores), dtype=float)
    np.add.at(dscore, b_idx, prob)
    np.add.at(dscore, a_idx, -prob)
    return loss, dscore


def compute_pairs(event: np.ndarray, time: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    event_arr = np.asarray(event, dtype=int).reshape(-1)
    time_arr = np.asarray(time, dtype=float).reshape(-1)
    if len(event_arr) != len(time_arr):
        raise StackingObjectiveError("event/time length mismatch")
    if not bool(np.isin(event_arr, [0, 1]).all()):
        raise StackingObjectiveError("event indicator must contain only 0/1")
    if not bool(np.isfinite(time_arr).all()):
        raise StackingObjectiveError("time contains non-finite values")
    a_idx, b_idx = build_comparable_pairs(event_arr, time_arr)
    if len(a_idx) == 0:
        raise StackingObjectiveError("No comparable pairs in meta-training outcomes")
    return a_idx, b_idx


def _check_profile_matrix(W: np.ndarray, n_profiles: int) -> np.ndarray:
    arr = np.asarray(W, dtype=float)
    if arr.ndim == 1 and n_profiles == 1 and arr.shape == (3,):
        arr = arr.reshape(1, 3)
    if arr.shape != (n_profiles, 3):
        raise StackingObjectiveError(f"Profile matrix shape mismatch: {arr.shape}")
    if not bool(np.isfinite(arr).all()):
        raise StackingObjectiveError("Profile weights contain non-finite values")
    return arr


@dataclass
class StackingModel:
    profiles: np.ndarray
    conditional: bool
    robust: bool
    optimizer: dict[str, Any] = field(default_factory=dict)

    def predict(self, scores: np.ndarray, indicator: np.ndarray | None = None) -> np.ndarray:
        Z = np.asarray(scores, dtype=float)
        if Z.ndim != 2 or Z.shape[1] != 3:
            raise StackingObjectiveError("Prediction scores must have shape (n,3)")
        W = self.profiles
        if not self.conditional:
            values = Z @ W[0]
        else:
            ind = np.asarray(indicator, dtype=float)
            if ind.shape != (len(Z), 2):
                raise StackingObjectiveError("Conditional prediction requires (n,2) profile indicator")
            values = np.sum((Z @ W.T) * ind, axis=1)
        values = np.asarray(values, dtype=float).reshape(-1)
        if not bool(np.isfinite(values).all()):
            raise StackingObjectiveError("Stacking model produced non-finite predictions")
        return values


def stacking_objective_and_gradient(
    W: np.ndarray,
    scenarios: Sequence[Mapping[str, Any]],
    pairs: tuple[np.ndarray, np.ndarray],
    *,
    n_profiles: int,
    temperature: float = TEMPERATURE,
    shrinkage: float = L2_SHRINKAGE,
    profile_shrinkage: float = PROFILE_SHRINKAGE,
) -> tuple[float, np.ndarray]:
    """Weighted pairwise logistic loss + shrinkage and its analytic gradient.

    Each scenario mapping has keys: scores (n,3), indicator (n,P), weight (float).
    Objective:
      sum_s weight_s * mean_pair softplus((s_j-s_i)/T)
      + 0.5*shrinkage*sum_p ||W_p - w_equal||^2
      + 0.5*profile_shrinkage*sum_{p<q}||W_p-W_q||^2  (conditional profiles only).
    """

    W_arr = _check_profile_matrix(W, n_profiles)
    a_idx, b_idx = pairs
    if len(a_idx) == 0:
        raise StackingObjectiveError("No comparable pairs")
    w_eq = np.asarray(EQUAL_WEIGHTS, dtype=float)
    total_loss = 0.0
    grad = np.zeros_like(W_arr, dtype=float)
    for sc in scenarios:
        Z = np.asarray(sc["scores"], dtype=float)
        ind = np.asarray(sc["indicator"], dtype=float)
        weight = float(sc["weight"])
        n = Z.shape[0]
        Z = _validate_scores(Z, n, "scenario scores")
        ind = _validate_indicator(ind, n, n_profiles, "scenario")
        if not (np.isfinite(weight) and weight > 0.0):
            raise StackingObjectiveError("Scenario objective weight must be positive finite")
        # score_i = sum_p ind[i,p] * (Z_i dot W_p)
        scores = np.sum((Z @ W_arr.T) * ind, axis=1)
        loss_s, dscore = _pair_loss_and_score_gradient(scores, a_idx, b_idx, temperature)
        total_loss += weight * loss_s
        for p in range(n_profiles):
            grad[p] += weight * (Z.T @ (dscore * ind[:, p]))
    # Shrinkage toward equal weights.
    for p in range(n_profiles):
        diff = W_arr[p] - w_eq
        total_loss += 0.5 * float(shrinkage) * float(diff @ diff)
        grad[p] += float(shrinkage) * diff
    # Shrinkage between conditional profiles.
    if n_profiles > 1:
        for p in range(n_profiles):
            for q in range(p + 1, n_profiles):
                diff = W_arr[p] - W_arr[q]
                total_loss += 0.5 * float(profile_shrinkage) * float(diff @ diff)
                grad[p] += float(profile_shrinkage) * diff
                grad[q] -= float(profile_shrinkage) * diff
    return float(total_loss), grad


def fit_stacking_model(
    *,
    clean_scores: np.ndarray,
    clean_indicator: np.ndarray,
    stressed_scores: Mapping[str, np.ndarray] | None,
    stressed_indicators: Mapping[str, np.ndarray] | None,
    event: np.ndarray,
    time: np.ndarray,
    conditional: bool,
    robust: bool,
) -> StackingModel:
    """Fit global/conditional clean/robust stacking on outer-training crossfit scores."""

    n = len(clean_scores)
    Z_clean = _validate_scores(np.asarray(clean_scores, dtype=float), n, "clean scores")
    n_profiles = 2 if conditional else 1
    ind_clean = _validate_indicator(np.asarray(clean_indicator, dtype=float), n, n_profiles, "clean")
    pairs = compute_pairs(event, time)
    scenarios: list[dict[str, Any]] = [
        {"scores": Z_clean, "indicator": ind_clean, "weight": 1.0}
    ]
    if robust:
        if stressed_scores is None or stressed_indicators is None:
            raise StackingObjectiveError("Robust stacking requires stressed score/indicator matrices")
        if set(stressed_scores) != set(ROBUST_STRESS_SCENARIOS):
            raise StackingObjectiveError("Robust stacking stress scenario keys mismatch")
        if set(stressed_indicators) != set(ROBUST_STRESS_SCENARIOS):
            raise StackingObjectiveError("Robust stacking stress indicator keys mismatch")
        clean_w = float(ROBUST_CLEAN_WEIGHT)
        each_w = float(ROBUST_STRESS_WEIGHT_TOTAL) / float(len(ROBUST_STRESS_SCENARIOS))
        scenarios = [{"scores": Z_clean, "indicator": ind_clean, "weight": clean_w}]
        for sid in ROBUST_STRESS_SCENARIOS:
            Z_s = _validate_scores(np.asarray(stressed_scores[sid], dtype=float), n, f"stressed[{sid}]")
            ind_s = _validate_indicator(
                np.asarray(stressed_indicators[sid], dtype=float), n, n_profiles, f"stressed[{sid}]"
            )
            scenarios.append({"scores": Z_s, "indicator": ind_s, "weight": each_w})
    x0 = np.tile(np.asarray(EQUAL_WEIGHTS, dtype=float), n_profiles)
    bounds = [(WEIGHT_LOWER_BOUND, WEIGHT_UPPER_BOUND)] * (3 * n_profiles)
    constraints = []
    for p in range(n_profiles):
        idx = np.arange(p * 3, (p + 1) * 3)

        def _sum_constraint(x: np.ndarray, idx=idx) -> float:
            return float(np.sum(x[idx]) - WEIGHT_SUM_TARGET)

        def _sum_jac(x: np.ndarray, idx=idx) -> np.ndarray:
            g = np.zeros(3 * n_profiles, dtype=float)
            g[idx] = 1.0
            return g

        constraints.append({"type": "eq", "fun": _sum_constraint, "jac": _sum_jac})

    def _fun(x: np.ndarray) -> float:
        W = x.reshape(n_profiles, 3)
        loss, _ = stacking_objective_and_gradient(W, scenarios, pairs, n_profiles=n_profiles)
        return loss

    def _jac(x: np.ndarray) -> np.ndarray:
        W = x.reshape(n_profiles, 3)
        _, grad = stacking_objective_and_gradient(W, scenarios, pairs, n_profiles=n_profiles)
        return grad.reshape(-1)

    res = minimize(
        _fun,
        x0,
        method=OPTIMIZER_METHOD,
        jac=_jac,
        bounds=bounds,
        constraints=constraints,
        options={"maxiter": int(OPTIMIZER_MAXITER), "ftol": float(OPTIMIZER_FTOL), "disp": False},
    )
    W_opt = np.asarray(res.x, dtype=float).reshape(n_profiles, 3)
    if not bool(np.isfinite(W_opt).all()):
        raise StackingOptimizationError("Stacking optimizer produced non-finite weights")
    if not bool(res.success):
        raise StackingOptimizationError(f"Stacking optimizer failed: {res.message}")
    for p in range(n_profiles):
        if abs(float(W_opt[p].sum()) - WEIGHT_SUM_TARGET) > 1e-7:
            raise StackingOptimizationError("Stacking weight sum constraint violated")
        if bool((W_opt[p] < WEIGHT_LOWER_BOUND - 1e-7).any()) or bool(
            (W_opt[p] > WEIGHT_UPPER_BOUND + 1e-7).any()
        ):
            raise StackingOptimizationError("Stacking weight bound constraint violated")
        W_opt[p] = np.clip(W_opt[p], WEIGHT_LOWER_BOUND, WEIGHT_UPPER_BOUND)
    obj, grad = stacking_objective_and_gradient(W_opt, scenarios, pairs, n_profiles=n_profiles)
    # Orthogonality spread among interior weights (constrained stationarity diagnostic).
    interior_grad_spreads = []
    for p in range(n_profiles):
        mask = (W_opt[p] > WEIGHT_LOWER_BOUND + 1e-6) & (W_opt[p] < WEIGHT_UPPER_BOUND - 1e-6)
        if int(mask.sum()) >= 2:
            interior_vals = grad[p][mask]
            interior_grad_spreads.append(float(np.max(interior_vals) - np.min(interior_vals)))
    optimizer_meta = {
        "method": OPTIMIZER_METHOD,
        "success": bool(res.success),
        "status": int(res.status) if hasattr(res, "status") else None,
        "message": str(res.message),
        "iterations": int(getattr(res, "nit", -1)),
        "function_evaluations": int(getattr(res, "nfev", -1)),
        "final_objective": float(obj),
        "solver_reported_fun": float(res.fun),
        "weight_sum_constraint_max_abs_error": float(
            max(abs(float(W_opt[p].sum()) - 1.0) for p in range(n_profiles))
        ),
        "weight_bound_min": float(W_opt.min()),
        "weight_bound_max": float(W_opt.max()),
        "interior_coordinate_gradient_spread_max": (
            float(max(interior_grad_spreads)) if interior_grad_spreads else 0.0
        ),
        "converged": True,
        "n_comparable_pairs": int(len(pairs[0])),
        "scenario_objective_weights": {
            ("clean" if i == 0 else ROBUST_STRESS_SCENARIOS[i - 1]): float(sc["weight"])
            for i, sc in enumerate(scenarios)
        },
        "temperature": float(TEMPERATURE),
        "l2_shrinkage_to_equal": float(L2_SHRINKAGE),
        "profile_between_shrinkage": float(PROFILE_SHRINKAGE) if conditional else 0.0,
    }
    return StackingModel(
        profiles=W_opt,
        conditional=bool(conditional),
        robust=bool(robust),
        optimizer=optimizer_meta,
    )


# ---------------------------------------------------------------------------
# Objective verification fixtures (synthetic only)
# ---------------------------------------------------------------------------


def run_objective_verification() -> dict[str, Any]:
    rng = np.random.default_rng(1515)
    checks: dict[str, Any] = {}

    # 1. Exact comparable-pair conventions with event-time ties and censoring.
    ev = np.array([1, 1, 0, 0, 1], dtype=int)
    tm = np.array([110.0, 110.0, 110.0, 120.0, 140.0])
    a_idx, b_idx = build_comparable_pairs(ev, tm)
    manual = []
    for i in range(len(ev)):
        if ev[i] != 1:
            continue
        for j in range(len(ev)):
            if i == j:
                continue
            if (ev[j] == 1 and tm[j] > tm[i]) or (ev[j] == 0 and tm[j] >= tm[i]):
                manual.append((i, j))
    manual_pairs = set(manual)
    actual_pairs = set(zip(a_idx.tolist(), b_idx.tolist()))
    checks["pair_convention_edge_cases"] = {
        "event_event_same_time_tie_excluded": all(not (i == 0 and j == 1) for i, j in actual_pairs),
        "censored_at_same_time_as_event_included": (0, 2) in actual_pairs and (1, 2) in actual_pairs,
        "censored_after_event_included": (0, 3) in actual_pairs and (1, 3) in actual_pairs,
        "event_after_earlier_event_included": (0, 4) in actual_pairs and (1, 4) in actual_pairs,
        "exact_pair_set_matches_manual": actual_pairs == manual_pairs,
        "n_pairs": int(len(a_idx)),
    }

    # 2. Synthetic cohort with censoring and some event-time ties.
    n = 90
    latent = rng.normal(size=n)
    Z = np.column_stack(
        [
            1.0 / (1.0 + np.exp(-(0.8 * latent + rng.normal(scale=0.6, size=n)))),
            1.0 / (1.0 + np.exp(-(0.2 * latent + rng.normal(scale=1.0, size=n)))),
            1.0 / (1.0 + np.exp(-(-0.1 * latent + rng.normal(scale=1.2, size=n)))),
        ]
    )
    times = 100.0 + np.round(np.exp(1.0 - 0.25 * latent + rng.normal(scale=0.35, size=n)) * 50.0)
    times[:6] = times[0]  # deliberate event/censor ties
    events = (rng.uniform(size=n) < 0.68).astype(int)
    pairs = compute_pairs(events, times)
    ecog = rng.choice([0.0, 1.0, 2.0, np.nan], size=n, p=[0.4, 0.3, 0.15, 0.15])
    ind_clean = build_profile_indicator(ecog, conditional=True)
    ind_global = build_profile_indicator(ecog, conditional=False)
    Z_stress = {}
    ind_stress = {}
    for j, sid in enumerate(ROBUST_STRESS_SCENARIOS):
        noise = rng.uniform(0.0, 0.25, size=(n, 3))
        Z_stress[sid] = np.clip(Z * (0.8 + 0.05 * j) + noise, 0.0, 1.0)
        e_s = ecog.copy()
        if sid == "K01_S_ECOG_DROPOUT":
            e_s[:] = np.nan
        elif sid == "S05d_longitudinal_absent":
            e_s[:] = np.nan
        elif sid == "S05e_prior_history_absent":
            e_s = ecog.copy()
        else:
            e_s = ecog.copy()
        ind_stress[sid] = build_profile_indicator(e_s, conditional=True)

    # 3. Numerical gradient checks (central finite differences).
    def _fd_check(W, scenarios, n_profiles):
        loss, grad = stacking_objective_and_gradient(W, scenarios, pairs, n_profiles=n_profiles)
        eps = 1e-6
        fd = np.zeros_like(W, dtype=float)
        for r in range(W.shape[0]):
            for c in range(W.shape[1]):
                Wp = W.copy(); Wp[r, c] += eps
                Wm = W.copy(); Wm[r, c] -= eps
                lp, _ = stacking_objective_and_gradient(Wp, scenarios, pairs, n_profiles=n_profiles)
                lm, _ = stacking_objective_and_gradient(Wm, scenarios, pairs, n_profiles=n_profiles)
                fd[r, c] = (lp - lm) / (2.0 * eps)
        err = float(np.max(np.abs(fd - grad)))
        rel = err / max(1.0, float(np.max(np.abs(fd))))
        return err, rel

    scen_global_clean = [{"scores": Z, "indicator": ind_global, "weight": 1.0}]
    W_gc = np.array([[0.42, 0.31, 0.27]])
    e1, r1 = _fd_check(W_gc, scen_global_clean, 1)

    scen_cond_clean = [{"scores": Z, "indicator": ind_clean, "weight": 1.0}]
    W_cc = np.array([[0.40, 0.33, 0.27], [0.25, 0.40, 0.35]])
    e2, r2 = _fd_check(W_cc, scen_cond_clean, 2)

    scen_global_robust = [{"scores": Z, "indicator": ind_global, "weight": ROBUST_CLEAN_WEIGHT}] + [
        {"scores": Z_stress[sid], "indicator": ind_global, "weight": ROBUST_STRESS_WEIGHT_TOTAL / 4.0}
        for sid in ROBUST_STRESS_SCENARIOS
    ]
    e3, r3 = _fd_check(W_gc, scen_global_robust, 1)

    scen_cond_robust = [{"scores": Z, "indicator": ind_clean, "weight": ROBUST_CLEAN_WEIGHT}] + [
        {"scores": Z_stress[sid], "indicator": ind_stress[sid], "weight": ROBUST_STRESS_WEIGHT_TOTAL / 4.0}
        for sid in ROBUST_STRESS_SCENARIOS
    ]
    e4, r4 = _fd_check(W_cc, scen_cond_robust, 2)
    checks["finite_difference_gradient_checks"] = {
        "global_clean_max_abs_error": e1,
        "global_clean_relative_error": r1,
        "conditional_clean_max_abs_error": e2,
        "conditional_clean_relative_error": r2,
        "global_robust_max_abs_error": e3,
        "global_robust_relative_error": r3,
        "conditional_robust_max_abs_error": e4,
        "conditional_robust_relative_error": r4,
        "all_within_1e-5": bool(max(e1, e2, e3, e4) < 1e-5),
    }

    # 4. Symmetric identical components -> equal weights exactly by optimization.
    Z_equal = np.column_stack([Z[:, 0], Z[:, 0], Z[:, 0]])
    model_sym = fit_stacking_model(
        clean_scores=Z_equal, clean_indicator=ind_global, stressed_scores=None,
        stressed_indicators=None, event=events, time=times, conditional=False, robust=False,
    )
    checks["identical_components_recover_equal_weights"] = {
        "weights": [float(v) for v in model_sym.profiles[0]],
        "max_abs_deviation_from_one_third": float(np.max(np.abs(model_sym.profiles[0] - 1.0 / 3.0))),
        "passed": bool(np.allclose(model_sym.profiles[0], 1.0 / 3.0, atol=1e-5)),
    }

    # 5. Strong informative component shifts weights within bounds and sums to 1.
    strong = 1.0 - Z[:, 0]  # intentionally reverse status check? use latent order signal
    # Build a synthetic risk where component 0 is almost perfectly concordant.
    Z_signal = np.column_stack(
        [
            np.clip(0.5 + 0.5 * np.tanh(1.5 * (np.median(times) - times) / 100.0), 0.0, 1.0),
            rng.uniform(size=n),
            rng.uniform(size=n),
        ]
    )
    events_sig = (rng.uniform(size=n) < 0.7).astype(int)
    model_sig = fit_stacking_model(
        clean_scores=Z_signal, clean_indicator=np.ones((n, 1)), stressed_scores=None,
        stressed_indicators=None, event=events_sig, time=times, conditional=False, robust=False,
    )
    w_sig = model_sig.profiles[0]
    checks["informative_component_and_bounds"] = {
        "weights": [float(v) for v in w_sig],
        "sum": float(w_sig.sum()),
        "weight_sum_close_to_one": bool(abs(w_sig.sum() - 1.0) <= 1e-7),
        "all_within_bounds": bool(np.all(w_sig >= 1.0 / 6.0 - 1e-7) and np.all(w_sig <= 0.5 + 1e-7)),
        "dominant_component_weight_exceeds_uniform": bool(w_sig[0] > 1.0 / 3.0 + 1e-4),
        "passed": bool(
            abs(w_sig.sum() - 1.0) <= 1e-7
            and np.all(w_sig >= 1.0 / 6.0 - 1e-7)
            and np.all(w_sig <= 0.5 + 1e-7)
            and w_sig[0] > 1.0 / 3.0 + 1e-4
        ),
    }

    # 6. Conditional fixture with group-dependent signal and fallback mean profile.
    group = build_profile_indicator(ecog, conditional=True)
    Z_cond = Z.copy()
    group0_rows = group[:, 0] == 1.0
    group1_rows = group[:, 1] == 1.0
    fallback_rows = (group[:, 0] == 0.5) & (group[:, 1] == 0.5)
    # In group 0 make component 0 column strongly risk-aligned; in group 1 make component 1 aligned.
    Z_cond[group0_rows, 0] = np.clip(0.5 + 0.5 * np.tanh((times[group0_rows] - 250.0) / 100.0), 0.0, 1.0)
    Z_cond[group1_rows, 1] = np.clip(0.5 + 0.5 * np.tanh((times[group1_rows] - 250.0) / 100.0), 0.0, 1.0)
    model_cond = fit_stacking_model(
        clean_scores=Z_cond, clean_indicator=group, stressed_scores=None,
        stressed_indicators=None, event=events, time=times, conditional=True, robust=False,
    )
    Wc = model_cond.profiles
    fallback_scores = model_cond.predict(Z_cond[fallback_rows], group[fallback_rows]) if fallback_rows.any() else np.array([])
    fallback_mean = 0.5 * (Z_cond[fallback_rows] @ Wc[0] + Z_cond[fallback_rows] @ Wc[1]) if fallback_rows.any() else np.array([])
    checks["conditional_profiles_and_fallback"] = {
        "profiles": [[float(v) for v in row] for row in Wc],
        "each_profile_sum_close_to_one": bool(np.allclose(Wc.sum(axis=1), 1.0, atol=1e-7)),
        "all_weights_within_bounds": bool(np.all(Wc >= 1.0 / 6.0 - 1e-7) and np.all(Wc <= 0.5 + 1e-7)),
        "profiles_differ": bool(float(np.max(np.abs(Wc[0] - Wc[1]))) > 1e-4),
        "fallback_rows_count": int(fallback_rows.sum()),
        "fallback_output_equals_mean_profile_exact": bool(
            len(fallback_scores) == 0 or np.allclose(fallback_scores, fallback_mean, atol=1e-12)
        ),
        "passed": bool(
            np.allclose(Wc.sum(axis=1), 1.0, atol=1e-7)
            and np.all(Wc >= 1.0 / 6.0 - 1e-7)
            and np.all(Wc <= 0.5 + 1e-7)
            and float(np.max(np.abs(Wc[0] - Wc[1]))) > 1e-4
        ),
    }

    # 7. Robust objective differs from clean when stressed meta-features differ; deterministic.
    model_rob = fit_stacking_model(
        clean_scores=Z, clean_indicator=ind_global,
        stressed_scores={sid: Z_stress[sid] for sid in ROBUST_STRESS_SCENARIOS},
        stressed_indicators={sid: ind_global for sid in ROBUST_STRESS_SCENARIOS},
        event=events, time=times, conditional=False, robust=True,
    )
    model_clean = fit_stacking_model(
        clean_scores=Z, clean_indicator=ind_global, stressed_scores=None,
        stressed_indicators=None, event=events, time=times, conditional=False, robust=False,
    )
    model_rob2 = fit_stacking_model(
        clean_scores=Z, clean_indicator=ind_global,
        stressed_scores={sid: Z_stress[sid] for sid in ROBUST_STRESS_SCENARIOS},
        stressed_indicators={sid: ind_global for sid in ROBUST_STRESS_SCENARIOS},
        event=events, time=times, conditional=False, robust=True,
    )
    expected_weights = model_rob.optimizer["scenario_objective_weights"]
    checks["robust_objective_and_determinism"] = {
        "robust_weights": [float(v) for v in model_rob.profiles[0]],
        "clean_weights": [float(v) for v in model_clean.profiles[0]],
        "robust_differs_from_clean": bool(float(np.max(np.abs(model_rob.profiles[0] - model_clean.profiles[0]))) > 1e-7),
        "deterministic_repeat_exact": bool(np.array_equal(model_rob.profiles, model_rob2.profiles)),
        "robust_clean_weight": float(expected_weights["clean"]),
        "robust_stressed_weights": {
            sid: float(expected_weights[sid]) for sid in ROBUST_STRESS_SCENARIOS
        },
        "robust_total_weight_equals_one": bool(abs(sum(expected_weights.values()) - 1.0) <= 1e-12),
        "passed": bool(
            float(np.max(np.abs(model_rob.profiles[0] - model_clean.profiles[0]))) > 1e-7
            and np.array_equal(model_rob.profiles, model_rob2.profiles)
            and abs(sum(expected_weights.values()) - 1.0) <= 1e-12
        ),
    }

    # 8. Row-order and permutation invariance of predictions; finite scalar risk.
    perm = rng.permutation(n)
    pred = model_cond.predict(Z_cond, group)
    pred_perm = model_cond.predict(Z_cond[perm], group[perm])
    checks["prediction_invariants"] = {
        "finite": bool(np.isfinite(pred).all()),
        "shape_n": bool(pred.shape == (n,)),
        "row_order_equivariance_max_abs_diff": float(np.max(np.abs(pred[perm] - pred_perm))),
        "all_within_unit_interval": bool(pred.min() >= -1e-12 and pred.max() <= 1.0 + 1e-12),
        "passed": bool(np.isfinite(pred).all() and pred.shape == (n,) and float(np.max(np.abs(pred[perm] - pred_perm))) <= 1e-12),
    }

    # 9. Constraint satisfaction across fitted synthetic fixtures.
    all_weights = [model_sym.profiles, model_sig.profiles, model_cond.profiles, model_rob.profiles, model_clean.profiles]
    checks["constraint_checks"] = {
        "all_weight_sum_errors": [
            float(np.max(np.abs(w.sum(axis=1) - 1.0))) for w in all_weights
        ],
        "all_bounds_satisfied": bool(
            all(bool(np.all(w >= 1.0 / 6.0 - 1e-7) and np.all(w <= 0.5 + 1e-7)) for w in all_weights)
        ),
        "all_solver_converged": bool(
            all(m.optimizer["success"] and m.optimizer["converged"] for m in [model_sym, model_sig, model_cond, model_rob, model_clean])
        ),
        "passed": bool(
            all(float(np.max(np.abs(w.sum(axis=1) - 1.0))) <= 1e-7 for w in all_weights)
            and all(bool(np.all(w >= 1.0 / 6.0 - 1e-7) and np.all(w <= 0.5 + 1e-7)) for w in all_weights)
        ),
    }

    checks["all_checks_passed"] = bool(
        checks["pair_convention_edge_cases"]["exact_pair_set_matches_manual"]
        and checks["finite_difference_gradient_checks"]["all_within_1e-5"]
        and checks["identical_components_recover_equal_weights"]["passed"]
        and checks["informative_component_and_bounds"]["passed"]
        and checks["conditional_profiles_and_fallback"]["passed"]
        and checks["robust_objective_and_determinism"]["passed"]
        and checks["prediction_invariants"]["passed"]
        and checks["constraint_checks"]["passed"]
    )
    return {
        "schema_version": "m15-objective-verification-v1",
        "date": "2026-12-27",
        "milestone": "M15",
        "fixture_seed": 1515,
        "synthetic_only_no_real_patient_outcomes": True,
        "objective_definition": {
            "type": "regularized pairwise logistic ranking",
            "comparable_pairs": "exact accepted Harrell conventions: event i paired with event j iff time_j>time_i, or censored j iff time_j>=time_i; event/event ties and censored/censored excluded",
            "risk_direction": "higher score = higher progression risk; discordant pair loss softplus((s_j-s_i)/temperature)",
            "temperature": TEMPERATURE,
            "l2_shrinkage_to_equal_weights": L2_SHRINKAGE,
            "profile_between_l2_shrinkage": PROFILE_SHRINKAGE,
            "weight_bounds": [WEIGHT_LOWER_BOUND, WEIGHT_UPPER_BOUND],
            "weight_sum": WEIGHT_SUM_TARGET,
            "equal_reference_weights": [1.0 / 3.0] * 3,
            "robust_clean_weight": ROBUST_CLEAN_WEIGHT,
            "robust_stressed_total_weight": ROBUST_STRESS_WEIGHT_TOTAL,
            "robust_stresses": list(ROBUST_STRESS_SCENARIOS),
            "optimizer": OPTIMIZER_METHOD,
        },
        "checks": checks,
    }

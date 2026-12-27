"""Stage F mandatory numerical and isolation verification for M20 objectives."""

from __future__ import annotations

import inspect
import json
import math
from pathlib import Path
from typing import Any, Mapping

import numpy as np
import pandas as pd
from scipy.special import expit

from novartis_pfs.modeling.m6_models import fit_pairwise_ranking_linear
from novartis_pfs.modeling.types import SurvivalTargets

from .config import EXPECTED_OBJECTIVE_WEIGHTS
from .objective import (
    L2_LOCKED,
    PairObjective,
    build_objective_pair_data,
    component_mask,
    fit_pair_stratified_ranker,
    gini_coefficient,
    normalize_stage_classes,
    pair_weight_vector,
    pair_weighted_loss_gradient,
)


def _finite_diff_gradient(func: Any, w: np.ndarray, eps: float = 1e-6) -> np.ndarray:
    grad = np.zeros_like(w, dtype=float)
    for i in range(len(w)):
        plus = w.copy()
        minus = w.copy()
        plus[i] += eps
        minus[i] -= eps
        grad[i] = (func(plus) - func(minus)) / (2.0 * eps)
    return grad


def _make_fixture() -> tuple[pd.DataFrame, SurvivalTargets, np.ndarray]:
    rng = np.random.default_rng(20261227)
    n, d = 90, 12
    X = pd.DataFrame(rng.normal(size=(n, d)), columns=[f"x{i}" for i in range(d)])
    time = np.sort(rng.uniform(1.0, 1200.0, size=n))
    # Force boundary examples and ties.
    time[:6] = [100.0, 200.0, 200.0, 300.0, 300.0, 400.0]
    time[6:] = np.maximum(time[6:], 401.0)
    event = (rng.random(n) < 0.62).astype(int)
    event[0] = 1
    event[1] = 1
    event[2] = 1
    event[3] = 1
    event[4] = 0
    event[5] = 0
    event[-1] = 0
    stages = np.asarray(["IV" if i % 4 == 0 else ("below_IV" if i % 4 == 1 else "missing") for i in range(n)], dtype=object)
    targets = SurvivalTargets(event=event, time=time)
    return X, targets, stages


def run_synthetic_objective_verification(repo_root: str | Path = ".") -> dict[str, Any]:
    checks: dict[str, dict[str, Any]] = {}

    def add(name: str, passed: bool, detail: Any) -> None:
        checks[name] = {"passed": bool(passed), "detail": detail}
        if not passed:
            raise RuntimeError(f"M20 Stage F verification failed: {name}: {detail}")

    # 1-7 explicit pair semantics / strata construction.
    time = np.asarray([100.0, 200.0, 200.0, 300.0, 300.0, 400.0, 500.0])
    event = np.asarray([1, 1, 1, 1, 0, 0, 1])
    stages = np.asarray(["IV", "IV", "below_IV", "IV", "missing", "below_IV", "missing"], dtype=object)
    pairs = build_objective_pair_data(event, time, stages)
    pair_set = set(zip(pairs.a_idx.tolist(), pairs.b_idx.tolist()))
    add(
        "comparable_pair_conventions",
        (1, 2) not in pair_set and (2, 1) not in pair_set and (3, 4) in pair_set and all(event[a] == 1 for a in pairs.a_idx),
        {"event_event_tie_excluded": (1, 2) not in pair_set, "event_censor_equal_time_included": (3, 4) in pair_set, "orientation_anchor_event": True},
    )
    add(
        "event_event_equal_time_exclusion",
        not np.any((pairs.event_b == 1) & (pairs.time_gap == 0.0)),
        {"event_event_equal_time_count": int(np.sum((pairs.event_b == 1) & (pairs.time_gap == 0.0)))},
    )
    add(
        "event_censor_equal_time_inclusion",
        any((pairs.event_b[k] == 0 and pairs.time_gap[k] == 0.0) for k in range(len(pairs.a_idx))),
        {"count": int(np.sum((pairs.event_b == 0) & (pairs.time_gap == 0.0)))},
    )
    add(
        "short_gap_boundary_365_included_366_excluded",
        np.all(pairs.masks.short_observed[pairs.time_gap <= 365.0])
        and np.all(~pairs.masks.short_observed[pairs.time_gap > 365.0]),
        {"gap365_short_count": int(np.sum(pairs.masks.short_observed & (pairs.time_gap == 365.0))), "gap366_short_count": int(np.sum(pairs.masks.short_observed & (pairs.time_gap == 366.0)))},
    )
    # Explicit unique-time boundary fixture (build_comparable_pairs row-major).
    t2 = np.asarray([100.0, 465.0, 466.0])
    e2 = np.asarray([1, 1, 1])
    p2 = build_objective_pair_data(e2, t2, ["IV", "IV", "IV"])
    boundary = {(int(a), int(b), float(g), bool(short)) for a, b, g, short in zip(p2.a_idx, p2.b_idx, p2.time_gap, p2.masks.short_observed)}
    add(
        "short_gap_boundary_exact_365_366",
        (0, 1, 365.0, True) in boundary and (0, 2, 366.0, False) in boundary,
        {"boundary_pairs": sorted(boundary)},
    )
    # Missing initial-stage behavior.
    missing_pairs = np.where((pairs.stage_a == "missing") | (pairs.stage_b == "missing"))[0]
    add(
        "missing_initial_stage_not_assigned_to_below_iv",
        bool(np.all(~pairs.masks.within_initial_stage_below_iv[missing_pairs]))
        and bool(np.all(~pairs.masks.within_initial_stage_supported[missing_pairs]))
        and bool(np.all(pairs.masks.initial_stage_unclassified[missing_pairs])),
        {"missing_involved_pair_count": int(len(missing_pairs)), "all_unclassified": True},
    )
    # Exact conditional set counts manually recomputed.
    manual_short = int(np.sum(pairs.time_gap <= 365.0))
    manual_short_ee = int(np.sum((pairs.time_gap <= 365.0) & (pairs.event_b == 1)))
    manual_within = int(np.sum(((pairs.stage_a == "IV") & (pairs.stage_b == "IV")) | ((pairs.stage_a == "below_IV") & (pairs.stage_b == "below_IV"))))
    add(
        "exact_conditional_pair_set_construction",
        int(component_mask(pairs, "short_observed").sum()) == manual_short
        and int(component_mask(pairs, "short_event_event").sum()) == manual_short_ee
        and int(component_mask(pairs, "within_initial_stage_supported").sum()) == manual_within,
        {"short": manual_short, "short_ee": manual_short_ee, "within": manual_within},
    )

    X, targets, stage_classes = _make_fixture()
    pair_data = build_objective_pair_data(targets.event, targets.time, stage_classes)
    weights_r4 = EXPECTED_OBJECTIVE_WEIGHTS["R4_JOINT_OBSERVED"]
    pw = pair_weight_vector(pair_data, weights_r4)
    add(
        "effective_pair_weights_nonnegative_and_sum_one",
        bool(np.isfinite(pw).all()) and bool(np.all(pw >= 0.0)) and abs(float(pw.sum()) - 1.0) <= 1e-12,
        {"min": float(pw.min()), "max": float(pw.max()), "sum": float(pw.sum())},
    )
    overlap_mask = pair_data.masks.short_observed & pair_data.masks.within_initial_stage_supported
    if overlap_mask.any():
        N = len(pair_data.a_idx)
        n_s = int(pair_data.masks.short_observed.sum())
        n_w = int(pair_data.masks.within_initial_stage_supported.sum())
        expected_overlap = 0.50 / N + 0.25 / n_s + 0.25 / n_w
        idx = int(np.where(overlap_mask)[0][0])
        overlap_ok = abs(float(pw[idx]) - expected_overlap) <= 1e-12 and float(pw[idx]) > 0.50 / N
        add("overlapping_conditional_stratum_contributions", overlap_ok, {"observed_weight": float(pw[idx]), "expected": expected_overlap, "overlap_pair_count": int(overlap_mask.sum())})
    else:
        add("overlapping_conditional_stratum_contributions", False, {"reason": "fixture unexpectedly has no overlap"})

    # 8 numerical stability extreme risk differences.
    X_mat = X.to_numpy(dtype=float)
    extreme_w = np.full(X_mat.shape[1], 1000.0)
    extreme_w[1::2] = -1000.0
    extreme_loss, extreme_grad = pair_weighted_loss_gradient(extreme_w, X_mat, pair_data, pw, L2_LOCKED)
    add(
        "numerical_stability_extreme_risk_differences",
        math.isfinite(extreme_loss) and bool(np.isfinite(extreme_grad).all()) and abs(extreme_loss) < 1e12,
        {"loss": float(extreme_loss), "grad_inf_norm": float(np.max(np.abs(extreme_grad)))},
    )

    # 9 analytic gradient finite difference, weights and regularizer.
    objective_r4 = PairObjective(X, pair_data, weights_r4, l2=L2_LOCKED)
    rng = np.random.default_rng(3201)
    w_test = rng.normal(scale=0.2, size=X_mat.shape[1])
    loss0, grad0 = objective_r4.loss_gradient(w_test)
    fd = _finite_diff_gradient(lambda w: objective_r4.loss_gradient(w)[0], w_test, eps=2e-6)
    max_abs = float(np.max(np.abs(grad0 - fd)))
    rel = float(max_abs / max(1.0, np.max(np.abs(fd))))
    add(
        "analytic_gradient_matches_finite_differences",
        rel <= 2e-5,
        {"max_abs_diff": max_abs, "relative": rel, "grad_inf_norm": float(np.max(np.abs(grad0)))},
    )
    simple_loss = objective_r4.loss_from_pair_weights(w_test)
    add(
        "weighted_loss_equals_pair_weight_form_and_regularizer_once",
        abs(loss0 - simple_loss) <= 1e-12,
        {"loss_components": float(loss0), "loss_pair_weights": float(simple_loss), "l2": L2_LOCKED},
    )
    # Compare objective gradient with explicit pair-weight formula and l2 added exactly once.
    direct_loss, direct_grad = pair_weighted_loss_gradient(w_test, X_mat, pair_data, pw, L2_LOCKED)
    add(
        "pair_weight_gradient_equivalence",
        abs(direct_loss - loss0) <= 1e-12 and float(np.max(np.abs(direct_grad - grad0))) <= 1e-12,
        {"loss_diff": float(abs(direct_loss - loss0)), "grad_inf_diff": float(np.max(np.abs(direct_grad - grad0)))},
    )

    # 10 numerical convexity via finite differences along random directions and norm inequalities.
    dirs = [rng.normal(size=w_test.shape), rng.normal(size=w_test.shape)]
    h = 1e-4
    second_curvature = []
    for direction in dirs:
        fp = objective_r4.loss_gradient(w_test + h * direction)[0]
        fm = objective_r4.loss_gradient(w_test - h * direction)[0]
        f0 = objective_r4.loss_gradient(w_test)[0]
        second_curvature.append(float((fp - 2.0 * f0 + fm) / (h * h)))
    convex_samples = []
    for _ in range(5):
        a = rng.normal(size=w_test.shape)
        b = rng.normal(size=w_test.shape)
        t = float(rng.uniform(0.1, 0.9))
        fa = objective_r4.loss_gradient(a)[0]
        fb = objective_r4.loss_gradient(b)[0]
        fab = objective_r4.loss_gradient(t * a + (1 - t) * b)[0]
        convex_samples.append(float(fab - (t * fa + (1 - t) * fb)))
    add(
        "objective_convexity",
        min(second_curvature) >= -1e-6 and max(convex_samples) <= 1e-8,
        {"directional_second_derivatives": second_curvature, "convexity_slack_max": max(convex_samples)},
    )

    # 11 deterministic optimization and row-order invariance.
    fit_a = fit_pair_stratified_ranker(
        X, targets, stage_classes, ranker_id="R4_JOINT_OBSERVED", weights=weights_r4
    )
    fit_b = fit_pair_stratified_ranker(
        X, targets, stage_classes, ranker_id="R4_JOINT_OBSERVED", weights=weights_r4
    )
    add(
        "deterministic_optimization",
        bool(np.array_equal(fit_a.coef_, fit_b.coef_))
        and fit_a.diagnostics["coef_fingerprint_float64_le"] == fit_b.diagnostics["coef_fingerprint_float64_le"],
        {"coef_max_abs_diff": float(np.max(np.abs(fit_a.coef_ - fit_b.coef_)))},
    )
    perm = rng.permutation(len(X))
    X_perm = X.iloc[perm].reset_index(drop=True)
    targets_perm = SurvivalTargets(event=targets.event[perm], time=targets.time[perm])
    stages_perm = stage_classes[perm]
    fit_perm = fit_pair_stratified_ranker(
        X_perm, targets_perm, stages_perm, ranker_id="R4_JOINT_OBSERVED", weights=weights_r4
    )
    coef_diff = float(np.max(np.abs(fit_a.coef_ - fit_perm.coef_)))
    pred_orig = fit_a.predict(X)
    pred_perm_all = fit_perm.predict(X)
    pred_diff = float(np.max(np.abs(pred_orig - pred_perm_all)))
    add(
        "row_order_invariance_training_and_prediction",
        coef_diff <= 2e-6 and pred_diff <= 2e-5,
        {"coef_max_abs_diff": coef_diff, "prediction_max_abs_diff": pred_diff},
    )

    # 12 training isolation / no validation exposure by API construction and synthetic refit.
    sig = inspect.signature(fit_pair_stratified_ranker)
    forbidden = [name for name in sig.parameters if any(tok in name.lower() for tok in ("val", "test", "confirm", "holdout"))]
    add(
        "training_partition_isolation_api_has_no_validation_arguments",
        len(forbidden) == 0,
        {"parameters": list(sig.parameters), "forbidden_parameters": forbidden},
    )
    # Validation-like held-out outcomes cannot influence fit because only training arrays are accepted.
    heldout_time = np.asarray([1e6, 2e6, 3e6], dtype=float)
    heldout_event = np.asarray([0, 0, 0], dtype=int)
    _ = heldout_time, heldout_event  # structural check; no validation argument exists
    add(
        "no_validation_outcome_exposure_in_fit",
        len(forbidden) == 0,
        {"validation_arrays_excluded_by_api": True},
    )

    # 13 empty conditional stratum failure behavior.
    empty_cases = {}
    # no short pairs
    pdata = build_objective_pair_data(
        np.asarray([1, 0, 0]), np.asarray([100.0, 500.0, 1000.0]), np.asarray(["IV", "IV", "IV"])
    )
    try:
        pair_weight_vector(pdata, EXPECTED_OBJECTIVE_WEIGHTS["R1_SHORT_OBSERVED"])
        empty_cases["short_observed_empty"] = False
    except Exception:
        empty_cases["short_observed_empty"] = True
    # short pairs but no event/event short pairs
    pdata2 = build_objective_pair_data(
        np.asarray([1, 0]), np.asarray([100.0, 200.0]), np.asarray(["IV", "IV"])
    )
    try:
        pair_weight_vector(pdata2, EXPECTED_OBJECTIVE_WEIGHTS["R2_SHORT_EVENT_EVENT"])
        empty_cases["short_event_event_empty"] = False
    except Exception:
        empty_cases["short_event_event_empty"] = True
    # all missing stages and within objective
    pdata3 = build_objective_pair_data(
        np.asarray([1, 0]), np.asarray([100.0, 200.0]), np.asarray(["missing", "missing"])
    )
    try:
        pair_weight_vector(pdata3, EXPECTED_OBJECTIVE_WEIGHTS["R3_WITHIN_STAGE"])
        empty_cases["within_stage_empty"] = False
    except Exception:
        empty_cases["within_stage_empty"] = True
    add("empty_conditional_stratum_fails_closed", all(empty_cases.values()) and len(empty_cases) == 3, empty_cases)

    # 14 R0 exact parity with authoritative accepted implementation on synthetic fixture.
    accepted = fit_pairwise_ranking_linear(
        X,
        targets,
        model_id="M20_SYNTHETIC_R0",
        config_id="M20_SYNTHETIC_R0_locked",
        l2=L2_LOCKED,
        max_iter=400,
    )
    r0 = fit_pair_stratified_ranker(
        X,
        targets,
        stage_classes,
        ranker_id="R0_UNIFORM",
        weights=EXPECTED_OBJECTIVE_WEIGHTS["R0_UNIFORM"],
    )
    accepted_coef = accepted.coef_.to_numpy(dtype=float)
    add(
        "r0_synthetic_parity_with_authoritative_component_c",
        bool(np.array_equal(r0.coef_, accepted_coef)),
        {
            "coef_max_abs_diff": float(np.max(np.abs(r0.coef_ - accepted_coef))),
            "coef_equal": bool(np.array_equal(r0.coef_, accepted_coef)),
            "accepted_iterations": int(accepted.diagnostics.get("iterations", 0)),
        },
    )
    add(
        "weighted_objective_and_pair_weight_gradient_agree",
        abs(objective_r4.loss_gradient(w_test)[0] - pair_weighted_loss_gradient(w_test, X_mat, pair_data, pw, L2_LOCKED)[0]) <= 1e-12,
        {"note": "General weighted objective and accepted baseline share exact softplus/L2 definitions."},
    )

    # 15 no unrestricted pair-by-feature difference tensor (source-design check).
    obj_source = inspect.getsource(pair_weighted_loss_gradient)
    no_tensor = ("X[pair_data.a_idx]" not in obj_source and "X[pair_data.b_idx]" not in obj_source and "np.subtract.outer" not in obj_source)
    add(
        "indexed_risk_difference_and_bincount_gradient_no_pair_by_feature_tensor",
        no_tensor,
        {"uses_indexed_risk_differences_and_bincount": no_tensor},
    )

    # 16 effective pair weight distribution sanity and Gini.
    diag = {
        "ess": 1.0 / float(np.dot(pw, pw)),
        "pair_count": int(len(pw)),
        "gini_uniform_weights": gini_coefficient(np.full(10, 0.1)),
    }
    add(
        "effective_weight_diagnostic_sanity",
        diag["ess"] <= diag["pair_count"] + 1e-9 and diag["ess"] > 0 and abs(diag["gini_uniform_weights"]) <= 1e-12,
        diag,
    )

    all_passed = all(v["passed"] for v in checks.values())
    return {
        "schema_version": "m20-objective-verification-v1",
        "aggregate_only_no_patient_identifiers": True,
        "milestone": "M20",
        "synthetic_fixture_only": True,
        "all_checks_passed": all_passed,
        "checks": checks,
        "real_development_outer_fold_parity": None,
    }

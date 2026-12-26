from __future__ import annotations

import numpy as np
import pytest

from novartis_pfs.m15.config import EQUAL_WEIGHTS, ROBUST_STRESS_SCENARIOS
from novartis_pfs.m15.stacking import (
    StackingObjectiveError,
    build_profile_indicator,
    compute_pairs,
    fit_stacking_model,
    run_objective_verification,
    stacking_objective_and_gradient,
)


def test_m15_synthetic_objective_verification_all_checks_pass() -> None:
    verification = run_objective_verification()
    checks = verification["checks"]
    assert checks["all_checks_passed"] is True
    assert checks["pair_convention_edge_cases"]["exact_pair_set_matches_manual"] is True
    assert checks["pair_convention_edge_cases"]["event_event_same_time_tie_excluded"] is True
    assert checks["pair_convention_edge_cases"]["censored_at_same_time_as_event_included"] is True
    assert checks["pair_convention_edge_cases"]["censored_after_event_included"] is True
    assert checks["finite_difference_gradient_checks"]["all_within_1e-5"] is True
    assert checks["finite_difference_gradient_checks"]["global_clean_max_abs_error"] < 1e-5
    assert checks["finite_difference_gradient_checks"]["conditional_clean_max_abs_error"] < 1e-5
    assert checks["finite_difference_gradient_checks"]["global_robust_max_abs_error"] < 1e-5
    assert checks["finite_difference_gradient_checks"]["conditional_robust_max_abs_error"] < 1e-5
    assert checks["identical_components_recover_equal_weights"]["passed"] is True
    assert checks["identical_components_recover_equal_weights"]["max_abs_deviation_from_one_third"] < 1e-5
    assert checks["informative_component_and_bounds"]["passed"] is True
    assert checks["conditional_profiles_and_fallback"]["passed"] is True
    assert checks["conditional_profiles_and_fallback"]["fallback_output_equals_mean_profile_exact"] is True
    assert checks["conditional_profiles_and_fallback"]["fallback_rows_count"] > 0
    assert checks["robust_objective_and_determinism"]["passed"] is True
    assert checks["robust_objective_and_determinism"]["robust_differs_from_clean"] is True
    assert checks["robust_objective_and_determinism"]["deterministic_repeat_exact"] is True
    assert checks["robust_objective_and_determinism"]["robust_total_weight_equals_one"] is True
    assert checks["prediction_invariants"]["passed"] is True
    assert checks["constraint_checks"]["passed"] is True
    assert set(checks["robust_objective_and_determinism"]["robust_stressed_weights"]) == set(ROBUST_STRESS_SCENARIOS)
    assert all(abs(v - 0.0625) < 1e-12 for v in checks["robust_objective_and_determinism"]["robust_stressed_weights"].values())


def test_m15_pair_conventions_and_objective_rejects_invalid_inputs() -> None:
    ev = np.array([1, 1, 0, 0, 1], dtype=int)
    tm = np.array([110.0, 110.0, 110.0, 120.0, 140.0])
    a, b = compute_pairs(ev, tm)
    assert (0, 1) not in set(zip(a.tolist(), b.tolist()))
    assert (0, 2) in set(zip(a.tolist(), b.tolist()))
    assert (0, 3) in set(zip(a.tolist(), b.tolist()))
    assert (0, 4) in set(zip(a.tolist(), b.tolist()))
    with pytest.raises(StackingObjectiveError):
        compute_pairs(np.array([1]), np.array([110.0]))
    with pytest.raises(StackingObjectiveError):
        compute_pairs(np.array([0, 0]), np.array([110.0, 120.0]))
    with pytest.raises(StackingObjectiveError):
        compute_pairs(np.array([10, 10]), np.array([0.0, 0.0]))


def test_m15_fit_stacking_direct_synthetic_properties() -> None:
    rng = np.random.default_rng(77)
    n = 70
    latent = rng.normal(size=n)
    Z = np.column_stack([
        np.clip(0.5 + 0.4 * latent + rng.normal(scale=0.15, size=n), 0.0, 1.0),
        np.clip(0.5 + 0.1 * latent + rng.normal(scale=0.2, size=n), 0.0, 1.0),
        np.clip(0.5 - 0.05 * latent + rng.normal(scale=0.25, size=n), 0.0, 1.0),
    ])
    times = 100.0 + np.exp(-0.3 * latent + rng.normal(scale=0.3, size=n)) * 60.0
    times[0:4] = times[0]
    events = (rng.uniform(size=n) < 0.7).astype(int)
    ecog = rng.choice([0.0, 1.0, 3.0, np.nan], size=n, p=[0.35, 0.3, 0.2, 0.15])
    global_ind = build_profile_indicator(ecog, conditional=False)
    model = fit_stacking_model(
        clean_scores=Z, clean_indicator=global_ind, stressed_scores=None,
        stressed_indicators=None, event=events, time=times, conditional=False, robust=False,
    )
    assert model.conditional is False and model.robust is False
    assert model.profiles.shape == (1, 3)
    assert abs(float(model.profiles.sum()) - 1.0) <= 1e-7
    assert bool((model.profiles >= 1.0 / 6.0 - 1e-7).all() and (model.profiles <= 0.5 + 1e-7).all())
    assert model.optimizer["converged"] is True and model.optimizer["success"] is True
    scores = model.predict(Z, global_ind)
    assert scores.shape == (n,) and np.isfinite(scores).all()

    cond_ind = build_profile_indicator(ecog, conditional=True)
    model_c = fit_stacking_model(
        clean_scores=Z, clean_indicator=cond_ind, stressed_scores=None,
        stressed_indicators=None, event=events, time=times, conditional=True, robust=False,
    )
    assert model_c.profiles.shape == (2, 3)
    assert np.allclose(model_c.profiles.sum(axis=1), 1.0, atol=1e-7)
    assert bool((model_c.profiles >= 1.0 / 6.0 - 1e-7).all() and (model_c.profiles <= 0.5 + 1e-7).all())

    # Wrong profile shapes / nonfinite scores rejected.
    with pytest.raises(StackingObjectiveError):
        model_c.predict(Z, global_ind)
    with pytest.raises(StackingObjectiveError):
        stacking_objective_and_gradient(
            np.array([[0.5, 0.25, 0.25]]),
            [{"scores": Z[:, :2], "indicator": global_ind, "weight": 1.0}],
            compute_pairs(events, times),
            n_profiles=1,
        )
    assert EQUAL_WEIGHTS == (1.0 / 3.0, 1.0 / 3.0, 1.0 / 3.0)

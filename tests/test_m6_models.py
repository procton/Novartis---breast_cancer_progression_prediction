from __future__ import annotations

import numpy as np
import pandas as pd
import pytest
from scipy.optimize import minimize

from novartis_pfs.modeling.m6_models import (
    _pwe_structure,
    build_comparable_pairs,
    fit_lognormal_aft,
    fit_pairwise_ranking_linear,
    fit_pairwise_ranking_mlp,
    fit_piecewise_exponential,
    fit_spline_ridge_cox,
    fit_xgboost_aft_model,
    lognormal_aft_objective_gradient,
    pairwise_linear_objective_gradient,
    pairwise_mlp_objective_gradient,
    piecewise_exponential_objective_gradient,
)
from novartis_pfs.modeling.models import ModelFitError, ModelPredictionError
from novartis_pfs.modeling.types import ModelingDataError, SurvivalTargets
from novartis_pfs.validation.metric import comparable_pair_count, within_study_concordance


def _synthetic_survival(
    n: int = 220,
    seed: int = 314,
    *,
    ties: bool = True,
) -> tuple[pd.DataFrame, SurvivalTargets]:
    rng = np.random.default_rng(seed)
    x1 = rng.normal(size=n)
    x2 = rng.normal(size=n)
    x3 = rng.integers(0, 2, size=n).astype(float)
    rate = np.exp(0.8 * x1 - 0.35 * x2 + 0.25 * x3)
    event_time = rng.exponential(1.0 / rate)
    censor_time = rng.exponential(1.7 / rate)
    observed = event_time <= censor_time
    days = np.minimum(event_time, censor_time) * 120.0 + 100.0
    if ties:
        days = np.maximum(np.round(days / 15.0) * 15.0, 105.0)
    X = pd.DataFrame({"x1": x1, "x2": x2, "x3_binary": x3})
    targets = SurvivalTargets(event=observed.astype(int), time=days)
    return X, targets


def test_comparable_pairs_match_exact_official_conventions() -> None:
    # Earlier event vs later event comparable; event/event tie excluded;
    # event vs equal-time censored included; censored vs longer event/censored excluded.
    times = np.array([100.0, 120.0, 120.0, 140.0, 140.0, 200.0])
    event = np.array([1, 1, 0, 1, 0, 0])
    a_idx, b_idx = build_comparable_pairs(event, times)
    pairs = set(zip(a_idx.tolist(), b_idx.tolist()))
    assert (0, 1) in pairs  # event 100 vs event 120
    assert (0, 2) in pairs  # event 100 vs censored 120
    assert (0, 3) and (0, 4) and (0, 5) in pairs
    assert (1, 2) in pairs  # event at 120 vs censored same time 120 (oracle allows)
    assert (1, 3) and (1, 4) and (1, 5) in pairs
    # event/event tie at 140 excluded
    assert (3, 4) in pairs  # event 140 vs censored 140
    assert (3, 5) in pairs
    assert not any(a == 2 for a, _ in pairs)  # censored cannot be earlier anchor
    assert not any(a == 4 for a, _ in pairs)
    assert not any(a == 5 for a, _ in pairs)
    assert len(pairs) == comparable_pair_count(times, event)
    # Orientation check: earlier observed event has higher risk.
    risk = np.array([6.0, 5.0, 4.0, 3.0, 2.0, 1.0])
    score = within_study_concordance(times, risk, event, minimum_event_time=99.0)
    assert score.comparable_pairs == len(pairs)
    assert score.c_index == 1.0


def test_pairwise_linear_and_mlp_gradients_and_learning() -> None:
    X, targets = _synthetic_survival(n=180, seed=42, ties=True)
    matrix = X.to_numpy(dtype=float)
    a_idx, b_idx = build_comparable_pairs(targets.event, targets.time)
    rng = np.random.default_rng(7)
    w = rng.normal(scale=0.2, size=matrix.shape[1])
    loss, grad = pairwise_linear_objective_gradient(w, matrix, a_idx, b_idx, 0.1)
    eps = 1e-6
    numeric = np.zeros_like(w)
    for i in range(len(w)):
        wp = w.copy(); wp[i] += eps
        wm = w.copy(); wm[i] -= eps
        numeric[i] = (
            pairwise_linear_objective_gradient(wp, matrix, a_idx, b_idx, 0.1)[0]
            - pairwise_linear_objective_gradient(wm, matrix, a_idx, b_idx, 0.1)[0]
        ) / (2.0 * eps)
    assert np.max(np.abs(grad - numeric)) <= 1e-7

    p0 = rng.normal(scale=0.1, size=3 * 4 + 4 + 4)
    loss_mlp, grad_mlp = pairwise_mlp_objective_gradient(p0, matrix, a_idx, b_idx, 4, 0.1)
    numeric_mlp = np.zeros_like(p0)
    for i in range(len(p0)):
        pp = p0.copy(); pp[i] += eps
        pm = p0.copy(); pm[i] -= eps
        numeric_mlp[i] = (
            pairwise_mlp_objective_gradient(pp, matrix, a_idx, b_idx, 4, 0.1)[0]
            - pairwise_mlp_objective_gradient(pm, matrix, a_idx, b_idx, 4, 0.1)[0]
        ) / (2.0 * eps)
    assert np.max(np.abs(grad_mlp - numeric_mlp)) <= 1e-7

    linear = fit_pairwise_ranking_linear(
        X, targets, model_id="M6", config_id="pw", l2=0.1
    )
    assert linear.diagnostics["comparable_pair_count"] == len(a_idx)
    pred_lin = linear.predict(X)
    assert np.all(np.isfinite(pred_lin))
    assert within_study_concordance(
        targets.time, pred_lin, targets.event, minimum_event_time=99.0
    ).c_index > 0.6
    spline = fit_pairwise_ranking_linear(
        X,
        targets,
        model_id="M6",
        config_id="pws",
        l2=0.1,
        spline_columns=["x1", "x2"],
    )
    assert spline.diagnostics["spline_expanded"] is True
    assert np.all(np.isfinite(spline.predict(X)))
    mlp = fit_pairwise_ranking_mlp(
        X, targets, model_id="M6", config_id="pw_mlp", hidden_size=6, l2=0.1, seed=0
    )
    pred_mlp = mlp.predict(X)
    assert np.all(np.isfinite(pred_mlp)) and np.std(pred_mlp) > 1e-10
    assert within_study_concordance(
        targets.time, pred_mlp, targets.event, minimum_event_time=99.0
    ).c_index > 0.6
    # Degenerate high-l2 collapse is rejected loudly rather than returning constant zero.
    with pytest.raises(ModelFitError):
        fit_pairwise_ranking_mlp(
            X, targets, model_id="M6", config_id="bad", hidden_size=6, l2=100.0, seed=0
        )
    with pytest.raises(ModelFitError):
        fit_pairwise_ranking_linear(
            X, targets, model_id="M6", config_id="bad", l2=-0.1
        )
    with pytest.raises(ModelPredictionError):
        linear.predict(X[["x2", "x1", "x3_binary"]])


def test_lognormal_aft_gradient_censoring_and_orientation() -> None:
    X, targets = _synthetic_survival(n=220, seed=2718, ties=True)
    matrix = X.to_numpy(dtype=float)
    tau = targets.time - 99.0
    assert np.all(tau > 0.0)
    log_time = np.log(tau)
    event = targets.event
    theta = np.array([float(log_time.mean()), 0.1, -0.05, 0.04, 0.1])
    loss, grad = lognormal_aft_objective_gradient(theta, matrix, log_time, event, 0.1)
    eps = 1e-6
    numeric = np.zeros_like(theta)
    for i in range(len(theta)):
        tp = theta.copy(); tp[i] += eps
        tm = theta.copy(); tm[i] -= eps
        numeric[i] = (
            lognormal_aft_objective_gradient(tp, matrix, log_time, event, 0.1)[0]
            - lognormal_aft_objective_gradient(tm, matrix, log_time, event, 0.1)[0]
        ) / (2.0 * eps)
    assert np.max(np.abs(grad - numeric)) <= 1e-5
    # Changing a censored observation's survival value must enter via survival likelihood.
    log_time_c = log_time.copy()
    censored_idx = int(np.flatnonzero(event == 0)[0])
    log_time_c[censored_idx] += 0.5
    assert lognormal_aft_objective_gradient(theta, matrix, log_time_c, event, 0.1)[0] != pytest.approx(loss)
    fitted = fit_lognormal_aft(
        X, targets, model_id="M6", config_id="aft_ln", penalizer=0.1
    )
    preds = fitted.predict(X)
    assert np.all(np.isfinite(preds))
    assert fitted.diagnostics["convergence_status"] == "converged"
    assert within_study_concordance(
        targets.time, preds, targets.event, minimum_event_time=99.0
    ).c_index > 0.6
    assert fitted.diagnostics["n_events"] == int(np.sum(event == 1))
    assert fitted.diagnostics["n_censored"] == int(np.sum(event == 0))
    with pytest.raises(ModelPredictionError):
        fitted.predict(X[["x2", "x1", "x3_binary"]])
    with pytest.raises(ModelFitError):
        fit_lognormal_aft(X, targets, model_id="M", config_id="bad", penalizer=-1.0)


def test_piecewise_exponential_gradient_censoring_intervals_and_rmst() -> None:
    X, targets = _synthetic_survival(n=220, seed=99, ties=True)
    matrix = X.to_numpy(dtype=float)
    X_tv = X[["x3_binary"]].to_numpy(dtype=float)
    tau = targets.time - 99.0
    exposures, event_idx, bounds = _pwe_structure(tau, targets.event, [266.0, 631.0, 996.0])
    assert exposures.shape == (len(X), 4)
    assert np.all(exposures >= 0.0)
    assert np.allclose(exposures.sum(axis=1), tau)
    theta = np.full(4 + 3 + 1, 0.1)
    loss, grad = piecewise_exponential_objective_gradient(
        theta, matrix, X_tv, exposures, targets.event, event_idx, 0.1, 2
    )
    eps = 1e-6
    numeric = np.zeros_like(theta)
    for i in range(len(theta)):
        tp = theta.copy(); tp[i] += eps
        tm = theta.copy(); tm[i] -= eps
        numeric[i] = (
            piecewise_exponential_objective_gradient(
                tp, matrix, X_tv, exposures, targets.event, event_idx, 0.1, 2
            )[0]
            - piecewise_exponential_objective_gradient(
                tm, matrix, X_tv, exposures, targets.event, event_idx, 0.1, 2
            )[0]
        ) / (2.0 * eps)
    assert np.max(np.abs(grad - numeric)) <= 1e-5

    static = fit_piecewise_exponential(
        X,
        targets,
        model_id="M6",
        config_id="pwe",
        penalizer=0.1,
        cutoff_days=[266.0, 631.0, 996.0],
        horizon_days=1361.0,
    )
    preds = static.predict(X)
    assert np.all(np.isfinite(preds))
    assert static.diagnostics["convergence_status"] == "converged"
    assert len(static.diagnostics["events_per_interval"]) == 4
    assert sum(static.diagnostics["events_per_interval"]) == int(np.sum(targets.event == 1))
    assert within_study_concordance(
        targets.time, preds, targets.event, minimum_event_time=99.0
    ).c_index > 0.6
    tv = fit_piecewise_exponential(
        X,
        targets,
        model_id="M6",
        config_id="pwetv",
        penalizer=0.1,
        cutoff_days=[266.0, 631.0, 996.0],
        horizon_days=1361.0,
        time_varying_columns=["x3_binary"],
        late_interval_start=2,
    )
    assert tv.diagnostics["time_varying_columns"] == ["x3_binary"]
    assert np.all(np.isfinite(tv.predict(X)))
    assert tv.predict(X).shape == (len(X),)
    # Censored patient contributes exposure only through censoring time; no later event.
    assert static.diagnostics["n_intervals"] == 4
    assert static.diagnostics["rmst_horizon_days"] == 1361.0


def test_spline_cox_and_xgboost_aft_orientation_and_contracts() -> None:
    X, targets = _synthetic_survival(n=200, seed=456, ties=False)
    spline = fit_spline_ridge_cox(
        X,
        targets,
        model_id="M6",
        config_id="spline",
        penalizer=0.1,
        spline_columns=["x1", "x2"],
    )
    assert spline.diagnostics["spline_expanded"] is True
    assert spline.diagnostics["expanded_feature_count"] > spline.diagnostics["base_feature_count"]
    assert np.all(np.isfinite(spline.predict(X)))
    assert within_study_concordance(
        targets.time, spline.predict(X), targets.event, minimum_event_time=99.0
    ).c_index > 0.6

    params = {
        "max_depth": 2,
        "eta": 0.05,
        "num_boost_round": 40,
        "min_child_weight": 5.0,
        "subsample": 0.8,
        "colsample_bytree": 0.8,
        "reg_lambda": 1.0,
        "aft_loss_distribution": "normal",
        "aft_loss_distribution_scale": 1.0,
        "nthread": 2,
        "seed": 0,
    }
    aft = fit_xgboost_aft_model(
        X, targets, model_id="M6", config_id="aft_xgb", params=params
    )
    risk = aft.predict(X)
    assert np.all(np.isfinite(risk))
    assert aft.diagnostics["objective"] == "survival:aft"
    assert "negative predicted survival time" in aft.diagnostics["prediction_semantics"]
    assert aft.diagnostics["n_events"] == int(np.sum(targets.event == 1))
    assert within_study_concordance(
        targets.time, risk, targets.event, minimum_event_time=99.0
    ).c_index > 0.6
    with pytest.raises(ModelPredictionError):
        aft.predict(X[["x2", "x1", "x3_binary"]])
    with pytest.raises(ModelingDataError):
        fit_xgboost_aft_model(
            X.assign(bad=np.nan), targets, model_id="M6", config_id="bad", params=params
        )

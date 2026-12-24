from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from novartis_pfs.modeling.m6_models import (
    fit_pairwise_ranking_linear,
    pairwise_linear_objective_gradient,
)
from novartis_pfs.modeling.m8c3_ranking import (
    fit_weighted_pairwise_ranking_linear,
    fit_xgboost_pairwise_ranking_model,
    pair_weight_diagnostics,
    pairwise_xgb_gradient_hessian,
    uncertainty_pair_weights,
    weighted_pairwise_linear_objective_gradient,
)
from novartis_pfs.modeling.m8c3_runner import run_stage_a_verification_m8c3
from novartis_pfs.modeling.m8c3_timing import (
    pair_distance_stratified_concordance,
    perturb_recorded_times,
    score_from_predictions_and_times,
)
from novartis_pfs.modeling.models import ModelFitError
from novartis_pfs.modeling.types import SurvivalTargets
from novartis_pfs.validation.metric import fold_registry_concordance


def _synthetic(seed: int = 8401, n: int = 150, d: int = 5):
    rng = np.random.default_rng(seed)
    X = pd.DataFrame(rng.normal(size=(n, d)), columns=[f"x{i}" for i in range(d)])
    lp = 0.6 * X["x0"].to_numpy() - 0.35 * X["x1"].to_numpy()
    t = np.round(100.0 + np.exp(1.1 - lp + 0.3 * rng.normal(size=n)) * rng.uniform(0.6, 1.4, n), 1)
    e = (rng.random(n) < 0.66).astype(int)
    e[:15] = 1
    return X, SurvivalTargets(event=e, time=t)


def test_pair_construction_exact_official_conventions_and_weights() -> None:
    event = np.asarray([1, 0, 1, 1, 0], dtype=int)
    time = np.asarray([100.0, 100.0, 100.0, 120.0, 150.0], dtype=float)
    uniform = uncertainty_pair_weights(event, time, H_days=None)
    pairs = list(zip(uniform["a_idx"].tolist(), uniform["b_idx"].tolist()))
    assert pairs == [(0, 1), (0, 3), (0, 4), (2, 1), (2, 3), (2, 4), (3, 4)]
    assert (0, 1) in pairs  # event/censor equal-time tie included
    assert (0, 2) not in pairs and (2, 0) not in pairs  # event/event tie excluded
    assert all(event[i] == 1 for i, _ in pairs)
    assert all(not (event[i] == 0 and event[j] == 0) for i, j in pairs)
    assert np.all(uniform["weights"] == 1.0)

    w14 = uncertainty_pair_weights(event, time, H_days=14.0)
    gaps = time[w14["b_idx"]] - time[w14["a_idx"]]
    assert np.allclose(w14["weights"], 0.25 + 0.75 * np.minimum(gaps / 14.0, 1.0), rtol=0, atol=1e-15)
    assert np.all(w14["weights"] >= 0.25) and np.all(w14["weights"] <= 1.0)
    # Equal-time censored pair gets smallest positive weight, not zero/dropped.
    pair_to_weight = {
        (int(a), int(b)): float(w)
        for a, b, w in zip(w14["a_idx"], w14["b_idx"], w14["weights"])
    }
    assert pair_to_weight[(0, 1)] == pytest.approx(0.25)
    # Gap 20 > H=14 saturates at 1.0; gap exactly H also 1.0.
    assert pair_to_weight[(0, 3)] == pytest.approx(0.25 + 0.75 * min(20.0 / 14.0, 1.0))
    assert pair_to_weight[(0, 4)] == pytest.approx(1.0)
    with pytest.raises(ModelFitError):
        uncertainty_pair_weights(event, time, H_days=0.0)
    with pytest.raises(ModelFitError):
        uncertainty_pair_weights(event, time, H_days=np.inf)
    with pytest.raises(ModelFitError):
        uncertainty_pair_weights(event, time[:-1], H_days=28.0)


def test_pair_weight_diagnostics_ess_composition_and_concentration() -> None:
    X, targets = _synthetic()
    pw = uncertainty_pair_weights(targets.event, targets.time, H_days=28.0)
    diag = pair_weight_diagnostics(
        event=targets.event,
        time=targets.time,
        a_idx=pw["a_idx"],
        b_idx=pw["b_idx"],
        gaps_days=pw["gaps_days"],
        weights=pw["weights"],
    )
    w = pw["weights"]
    assert diag["n_pairs"] == len(w)
    assert diag["pair_composition"]["earlier_event_later_event_count"] + diag["pair_composition"]["earlier_event_later_censored_count"] == len(w)
    frac_sum = (
        diag["pair_composition"]["earlier_event_later_event_weight_fraction"]
        + diag["pair_composition"]["earlier_event_later_censored_weight_fraction"]
    )
    assert frac_sum == pytest.approx(1.0, abs=1e-12)
    ess = float(np.sum(w) ** 2 / np.sum(w ** 2))
    assert diag["weights"]["effective_sample_size"] == pytest.approx(ess, rel=1e-12)
    assert 1.0 <= diag["weights"]["effective_sample_size"] <= len(w)
    assert diag["weights"]["min"] >= 0.25 and diag["weights"]["max"] <= 1.0
    assert "lower bound" in diag["pair_composition"]["later_censored_gap_lower_bound_note"].lower()
    concentration = diag["patient_weight_concentration"]
    assert 0.0 <= concentration["gini_patient_weight_concentration"] <= 1.0
    assert 0.0 <= concentration["patient_pair_incidence_max_share"] <= 1.0
    assert 0.0 <= concentration["top_10pct_patient_weight_share"] <= 1.0


def test_weighted_linear_gradient_uniform_parity_and_fit_parity() -> None:
    X, targets = _synthetic()
    matrix = X.to_numpy(dtype=float)
    beta = np.array([0.2, -0.1, 0.05, 0.0, -0.03])
    pw = uncertainty_pair_weights(targets.event, targets.time, H_days=28.0)
    loss, grad = weighted_pairwise_linear_objective_gradient(
        beta, matrix, pw["a_idx"], pw["b_idx"], pw["weights"], 0.1
    )
    eps = 1e-6
    fd = np.zeros_like(beta)
    for j in range(len(beta)):
        bp = beta.copy(); bm = beta.copy(); bp[j] += eps; bm[j] -= eps
        lp = weighted_pairwise_linear_objective_gradient(
            bp, matrix, pw["a_idx"], pw["b_idx"], pw["weights"], 0.1
        )[0]
        lm = weighted_pairwise_linear_objective_gradient(
            bm, matrix, pw["a_idx"], pw["b_idx"], pw["weights"], 0.1
        )[0]
        fd[j] = (lp - lm) / (2.0 * eps)
    assert np.isfinite(loss)
    assert np.max(np.abs(grad - fd)) <= 1e-6

    uni = uncertainty_pair_weights(targets.event, targets.time, H_days=None)
    lw, gw = weighted_pairwise_linear_objective_gradient(
        beta, matrix, uni["a_idx"], uni["b_idx"], uni["weights"], 0.1
    )
    lm6, gm6 = pairwise_linear_objective_gradient(beta, matrix, uni["a_idx"], uni["b_idx"], 0.1)
    assert lw == pytest.approx(lm6, abs=1e-15)
    assert np.max(np.abs(gw - gm6)) <= 1e-15

    fit_u = fit_weighted_pairwise_ranking_linear(
        X, targets, model_id="u", config_id="l2_0.1", l2=0.1, max_iter=400, H_days=None
    )
    fit_m6 = fit_pairwise_ranking_linear(
        X, targets, model_id="m6", config_id="l2_0.1", l2=0.1, max_iter=400
    )
    assert np.max(np.abs(fit_u.coef_.to_numpy() - fit_m6.coef_.to_numpy())) <= 1e-12
    assert fit_u.diagnostics["pair_weighting"] == "uniform_exact_official_comparable_pairs"
    assert fit_u.diagnostics["uniform_weight_baseline_exact_path"] is True
    assert fit_u.diagnostics["objective_normalization"] == "total_pair_weight_sum"

    fit_w = fit_weighted_pairwise_ranking_linear(
        X, targets, model_id="w", config_id="l2_0.1", l2=0.1, max_iter=400, H_days=28.0
    )
    assert fit_w.diagnostics["pair_weighting"] == "uncertainty_aware_gap_saturating"
    assert fit_w.diagnostics["H_days"] == 28.0
    assert fit_w.diagnostics["weight_alpha"] == 0.25 and fit_w.diagnostics["weight_beta"] == 0.75
    assert np.all(np.isfinite(fit_w.predict(X)))


def test_xgb_custom_gradient_hessian_and_deterministic_fit() -> None:
    X, targets = _synthetic()
    pw = uncertainty_pair_weights(targets.event, targets.time, H_days=14.0)
    rng = np.random.default_rng(7)
    preds = rng.normal(0.0, 0.2, size=len(targets.time))
    grad, hess = pairwise_xgb_gradient_hessian(
        preds, pw["a_idx"], pw["b_idx"], pw["weights"], n_rows=len(preds), hessian_floor=1e-6
    )
    eps = 1e-6
    fd = np.zeros_like(preds)
    def obj(p):
        margins = p[pw["b_idx"]] - p[pw["a_idx"]]
        return float(np.sum(pw["weights"] * np.logaddexp(0.0, margins)) / np.sum(pw["weights"]))
    for j in range(len(preds)):
        pp = preds.copy(); pm = preds.copy(); pp[j] += eps; pm[j] -= eps
        fd[j] = (obj(pp) - obj(pm)) / (2.0 * eps)
    assert np.max(np.abs(grad - fd)) <= 1e-6
    assert abs(float(np.sum(grad))) <= 1e-12
    assert np.all(hess >= 1e-6 - 1e-12)
    # With all-zero margins each incident pair contribution is finite positive.
    g0, h0 = pairwise_xgb_gradient_hessian(
        np.zeros(len(preds)), pw["a_idx"], pw["b_idx"], pw["weights"], n_rows=len(preds), hessian_floor=1e-6
    )
    assert abs(float(np.sum(g0))) <= 1e-12
    assert np.all(h0 >= 1e-6 - 1e-12)
    params = {
        "max_depth": 2, "eta": 0.05, "num_boost_round": 12, "min_child_weight": 0.01,
        "subsample": 0.8, "colsample_bytree": 0.8, "reg_lambda": 1.0, "reg_alpha": 0.0,
        "tree_method": "hist", "device": "cpu", "seed": 0, "nthread": 2, "base_score": 0.0,
    }
    m1 = fit_xgboost_pairwise_ranking_model(X, targets, model_id="a", config_id="fixed", params=params, H_days=28.0)
    m2 = fit_xgboost_pairwise_ranking_model(X, targets, model_id="b", config_id="fixed", params=params, H_days=28.0)
    p1, p2 = m1.predict(X), m2.predict(X)
    assert np.all(np.isfinite(p1)) and np.all(np.isfinite(p2))
    assert np.max(np.abs(p1 - p2)) <= 1e-12
    assert m1.diagnostics["convergence_status"] == "completed_fixed_rounds"
    assert m1.diagnostics["fixed_train_budget_no_early_stopping"] is True
    assert m1.diagnostics["num_boost_round"] == 12
    assert m1.diagnostics["objective_normalization"] == "total_pair_weight_sum"
    assert m1.diagnostics["H_days"] == 28.0


def test_timing_perturbation_invariants_and_official_metric_compatibility() -> None:
    X, targets = _synthetic(seed=8402, n=110)
    ids = [f"SYNTH_{i:04d}" for i in range(len(targets.time))]
    scen = {
        "scenario_id": "T_test_jitter_7d",
        "kind": "symmetric_uniform",
        "apply_to": "observed_events",
        "magnitude_days": 7.0,
        "seed": 6301,
        "minimum_shifted_time_days": 99.5,
    }
    t1, meta1 = perturb_recorded_times(time=targets.time, event=targets.event, patient_ids=ids, scenario=scen)
    t2, meta2 = perturb_recorded_times(time=targets.time, event=targets.event, patient_ids=ids, scenario=scen)
    assert np.array_equal(t1, t2)
    assert meta1["changed_observation_count"] == meta2["changed_observation_count"] == int(targets.event.sum())
    assert np.all(t1 > 99.0)
    assert np.all(t1[targets.event == 0] == targets.time[targets.event == 0])
    assert meta1["event_indicators_preserved"] is True
    assert meta1["hypothetical_stress_not_empirical_measurement_error"] is True
    assert meta1["minimum_shifted_time_days"] > 99.0

    rng = np.random.default_rng(3)
    perm = rng.permutation(len(ids))
    tp, _ = perturb_recorded_times(
        time=targets.time[perm],
        event=targets.event[perm],
        patient_ids=[ids[i] for i in perm],
        scenario=scen,
    )
    assert np.array_equal(tp, t1[perm])
    # Deterministic patient-keyed perturbation is not reordered/random per row order.
    scen_delay = {**scen, "scenario_id": "T_delay", "kind": "nonnegative_delay", "seed": 6304}
    td, metad = perturb_recorded_times(time=targets.time, event=targets.event, patient_ids=ids, scenario=scen_delay)
    assert np.all(td >= targets.time)
    assert metad["delta_min_days"] >= 0.0
    scen_all = {**scen, "scenario_id": "T_all", "apply_to": "all_recorded_times", "seed": 6305}
    ta, meta_all = perturb_recorded_times(time=targets.time, event=targets.event, patient_ids=ids, scenario=scen_all)
    assert meta_all["changed_observation_count"] == len(ids)
    assert np.all(ta > 99.0)
    with pytest.raises(ModelFitError):
        perturb_recorded_times(time=targets.time, event=targets.event, patient_ids=ids, scenario={**scen, "kind": "bad"})
    with pytest.raises(ModelFitError):
        perturb_recorded_times(time=targets.time, event=targets.event, patient_ids=ids, scenario={**scen, "apply_to": "bad"})

    # Prediction value direction and overlap with official lifelines/fold scorer.
    pred = 0.7 * X["x0"].to_numpy() - 0.4 * X["x1"].to_numpy()
    score = score_from_predictions_and_times(predictions=pred, times=targets.time, events=targets.event)
    official = fold_registry_concordance(targets.time, pred, targets.event)
    assert score["c_index"] == pytest.approx(float(official.c_index), abs=1e-12)
    assert score["comparable_pairs"] == int(official.comparable_pairs)
    rev = score_from_predictions_and_times(predictions=-pred, times=targets.time, events=targets.event)
    assert score["c_index"] + rev["c_index"] == pytest.approx(1.0, abs=1e-12)
    # Ties in predicted risk yield 0.5 and are counted.
    tied = score_from_predictions_and_times(predictions=np.zeros(len(pred)), times=targets.time, events=targets.event)
    assert tied["c_index"] == pytest.approx(0.5)
    assert tied["tied_pairs"] == tied["comparable_pairs"]
    assert tied["concordant_pairs"] == tied["discordant_pairs"] == 0

    bins = pair_distance_stratified_concordance(predictions=pred, times=targets.time, events=targets.event)
    assert sum(v["comparable_pairs"] for v in bins["bins"].values()) == bins["total_comparable_pairs"]
    assert set(bins["bins"]) == {"0_to_14d", "over_14_to_28d", "over_28_to_56d", "over_56_to_180d", "over_180d"}
    # Later censored comparable pairs are included in bins (total equals official pair count).
    assert bins["total_comparable_pairs"] == int(official.comparable_pairs)


def test_stage_a_verification_runs_and_passes() -> None:
    result = run_stage_a_verification_m8c3()
    assert result["status"] == "PASS"
    assert result["synthetic_data_only"] is True
    assert result["confirmation_partition_accessed"] is False
    assert result["hidden_test_data_accessed"] is False
    assert all(v["passed"] for v in result["checks"].values())
    assert result["checks"]["pair_conventions"]["event_censor_equal_time_tie_included"] is True
    assert result["checks"]["pair_conventions"]["event_event_tie_excluded"] is True
    assert result["checks"]["uniform_parity_with_accepted_m6"]["fitted_coefficient_max_abs_diff"] <= 1e-12

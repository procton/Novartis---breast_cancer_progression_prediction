from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from novartis_pfs.m13.methods import (
    HORIZONS,
    INTERVAL_BOUNDARIES,
    M13HorizonSupportError,
    M13MethodError,
    build_ipcw_binary_horizon,
    build_person_period_records,
    fit_censoring_km,
    fit_reference_ecdf,
    monotone_progression_projection,
    piecewise_exponential_nll,
    reconstruct_piecewise_exponential,
    require_supported_ipcw_horizon,
    rmst_trapezoid_from_survival,
    run_objective_verification,
    weighted_binary_auc,
    weighted_poisson_loss_from_labels,
)


def test_m13_objective_verification_all_passed() -> None:
    result = run_objective_verification()
    assert result["all_checks_passed"] is True
    assert result["horizon_edge_cases"]["observed_event_before_H_positive"] is True
    assert result["horizon_edge_cases"]["observed_event_on_H_positive"] is True
    assert result["horizon_edge_cases"]["observed_event_after_H_negative"] is True
    assert result["horizon_edge_cases"]["right_censoring_before_H_excluded"] is True
    assert result["horizon_edge_cases"]["right_censoring_on_H_excluded"] is True
    assert result["horizon_edge_cases"]["ipcw_weight_correctness_verified"] is True
    assert result["zero_exposure_rejection"]["zero_time_rejected"] is True
    assert result["zero_exposure_rejection"]["duplicate_boundary_rejected"] is True
    assert result["person_period_exposure_accounting"]["no_zero_exposure"] is True
    assert result["person_period_exposure_accounting"]["censored_at_200_no_post_censor_records"] is True
    assert result["person_period_exposure_accounting"]["terminal_cap_no_event"] is True
    assert result["pwe_objective_and_hazards"]["likelihood_equivalence_verified"] is True
    assert result["pwe_objective_and_hazards"]["absolute_equivalence_error"] < 1e-9
    assert result["pwe_objective_and_hazards"]["hazards_finite_nonnegative"] is True
    assert result["pwe_objective_and_hazards"]["survival_finite_bounded_nonincreasing"] is True
    assert result["monotone_survival_projection"]["verified"] is True
    assert result["rmst_integration_accuracy"]["exact_pwe_constant_hazard_abs_error"] < 1e-9
    assert result["risk_direction_and_ecdf"]["higher_hazard_has_larger_risk"] is True
    assert result["risk_direction_and_ecdf"]["deterministic_ecdf_equal"] is True
    assert result["prediction_row_order_and_batch_invariance"]["all_exact_or_tiny_tolerance"] is True
    assert result["local_cpu_compatibility"]["objective_fits_completed_on_cpu"] is True
    assert result["local_cpu_compatibility"]["no_gpu_used"] is True


def test_m13_horizon_event_censor_ties_and_ipcw_weights() -> None:
    # t=50 event, t=100 event, t=150 event after H, t=80 censored before H.
    t = np.array([50.0, 100.0, 150.0, 80.0])
    e = np.array([1, 1, 1, 0])
    km = fit_censoring_km(t, e)
    # Censoring event at 80: risk set at 80 has t>=80 => {100,150,80}=3 -> G=2/3.
    assert np.allclose(km.survival_after, [2.0 / 3.0])
    policy = {
        "min_positive_events": 1, "min_negative_events": 1, "min_at_risk_at_horizon": 1,
        "min_censoring_survival": 0.01, "max_ipcw_weight": 100.0, "min_effective_sample_size": 1.0,
    }
    res = build_ipcw_binary_horizon(t, e, 100.0, policy, km=km)
    assert res["supported"] is True
    assert res["labels"].tolist() == [1, 1, 0, -1]
    # event at 50 uses G_left(50)=1; event at 100 uses G_left(100)=2/3 -> 1.5; negative at H uses G_at(100)=2/3 -> 1.5.
    assert np.allclose(res["weights"][res["labels"] >= 0], [1.0, 1.5, 1.5])
    assert res["excluded_censored_at_or_before_horizon_count"] == 1
    # event exactly at H positive; censor exactly at H excluded; event after H negative.
    tie = build_ipcw_binary_horizon([100.0, 100.0, 101.0], [1, 0, 1], 100.0, {**policy, "min_positive_events": 1, "min_negative_events": 1, "min_at_risk_at_horizon": 1})
    assert tie["supported"] is True
    assert tie["labels"].tolist() == [1, -1, 0]
    # censoring KM tie: censor in risk set counts c; progression at same time remains in risk set.
    km_tie = fit_censoring_km([10.0, 10.0, 20.0], [1, 0, 1])
    assert np.allclose(km_tie.censor_events, [1]) and int(km_tie.at_risk[0]) == 3


def test_m13_horizon_support_fail_closed() -> None:
    policy = {
        "min_positive_events": 5, "min_negative_events": 5, "min_at_risk_at_horizon": 10,
        "min_censoring_survival": 0.5, "max_ipcw_weight": 2.0, "min_effective_sample_size": 10.0,
    }
    res = build_ipcw_binary_horizon([10.0, 20.0, 30.0], [1, 0, 1], 15.0, policy)
    assert res["supported"] is False and res["labels"] is None and res["weights"] is None
    assert "positive_count_below_minimum" in res["failure_reasons"]
    assert "negative_count_below_minimum" in res["failure_reasons"]
    with pytest.raises(M13HorizonSupportError):
        require_supported_ipcw_horizon(res, context="unit")
    # excessive IPCW weight and unstable censoring survival fail closed.
    res2 = build_ipcw_binary_horizon(
        [50.0, 100.0, 150.0, 80.0], [1, 1, 1, 0], 100.0,
        {**policy, "min_positive_events": 1, "min_negative_events": 1, "min_at_risk_at_horizon": 1,
         "min_effective_sample_size": 1.0, "max_ipcw_weight": 1.1, "min_censoring_survival": 0.01},
    )
    assert res2["supported"] is False
    assert any("weight" in r or "censoring_survival" in r for r in res2["failure_reasons"])
    res3 = build_ipcw_binary_horizon(
        [50.0, 100.0, 150.0, 80.0], [1, 1, 1, 0], 100.0,
        {**policy, "min_positive_events": 1, "min_negative_events": 1, "min_at_risk_at_horizon": 1,
         "min_effective_sample_size": 1.0, "max_ipcw_weight": 100.0, "min_censoring_survival": 0.8},
    )
    assert res3["supported"] is False
    assert "min_censoring_survival_below_threshold" in res3["failure_reasons"]


def test_m13_zero_exposure_and_exact_person_period_accounting() -> None:
    with pytest.raises(M13MethodError):
        build_person_period_records([0.0], [1], np.zeros((1, 2)))
    with pytest.raises(M13MethodError):
        build_person_period_records([10.0], [1], np.zeros((1, 2)), boundaries=(0.0, 90.0, 90.0, 180.0, 365.0, 540.0, 730.0, 1095.0))
    # boundary/event/censor/tie accounting
    tau = np.array([90.0, 90.0, 90.5, 1200.0, 730.5])
    ev = np.array([1, 0, 1, 0, 1], dtype=int)
    X = np.arange(len(tau) * 2, dtype=float).reshape(len(tau), 2)
    rec = build_person_period_records(tau, ev, X, feature_names=["a", "b"])
    assert rec.n_patients == 5
    assert np.all(rec.exposure_days > 0)
    # patient 0 event at 90 -> interval1 exposure90 event1, nothing after
    p0 = rec.patient_index == 0
    assert np.allclose(rec.exposure_days[p0], [90.0]) and rec.event_indicator[p0].tolist() == [1]
    # patient 1 censored at 90 -> interval1 exposure90 event0, nothing after
    p1 = rec.patient_index == 1
    assert np.allclose(rec.exposure_days[p1], [90.0]) and rec.event_indicator[p1].tolist() == [0]
    # patient 2 event at 90.5 -> interval1 exposure90 event0; interval2 exposure0.5 event1
    p2 = rec.patient_index == 2
    assert np.allclose(rec.exposure_days[p2], [90.0, 0.5]) and rec.event_indicator[p2].tolist() == [0, 1]
    # patient 3 tau>1095 -> terminal cap 1095 exposure, no event
    p3 = rec.patient_index == 3
    assert np.isclose(rec.exposure_days[p3].sum(), 1095.0) and rec.event_indicator[p3].sum() == 0
    # patient 4 event at 730.5 -> through interval5 full, interval6 exposure0.5 event1
    p4 = rec.patient_index == 4
    assert np.allclose(rec.exposure_days[p4], [90.0, 90.0, 185.0, 175.0, 190.0, 0.5])
    assert rec.event_indicator[p4].tolist() == [0, 0, 0, 0, 0, 1]
    assert np.allclose(rec.poisson_label, rec.event_indicator / rec.exposure_days)
    assert np.allclose(rec.poisson_weight, rec.exposure_days)


def test_m13_pwe_likelihood_equivalence_and_exact_rmst() -> None:
    tau = np.array([50.0, 200.0, 900.0, 1200.0])
    ev = np.array([1, 0, 1, 1], dtype=int)
    X = np.zeros((4, 1))
    rec = build_person_period_records(tau, ev, X)
    hazards = np.linspace(0.0005, 0.003, rec.n_records)
    nll = piecewise_exponential_nll(rec, hazards)
    wpl = weighted_poisson_loss_from_labels(rec.poisson_label, rec.poisson_weight, hazards)
    assert nll == pytest.approx(wpl, abs=1e-12)
    # constant hazard exact RMST analytic integral (1-exp(-lambda*T))/lambda.
    lam = 0.002
    lam_mat = np.full((1, len(INTERVAL_BOUNDARIES) - 1), lam)
    out = reconstruct_piecewise_exponential(lam_mat)
    analytic = (1.0 - np.exp(-lam * 1095.0)) / lam
    assert out["rmst_days"][0] == pytest.approx(analytic, abs=1e-9)
    assert out["risk_negative_rmst"][0] == pytest.approx(-analytic, abs=1e-9)
    # constant survival RMST=1095; linear survival exact trapezoid RMST=547.5.
    s_const = np.ones((1, len(HORIZONS)))
    assert rmst_trapezoid_from_survival(s_const)["rmst_days"][0] == pytest.approx(1095.0)
    s_lin = (1.0 - np.asarray(HORIZONS) / 1095.0)[None, :]
    assert rmst_trapezoid_from_survival(s_lin)["rmst_days"][0] == pytest.approx(547.5)
    # PWE reconstruct monotone survival and risk direction with higher hazard.
    hi = reconstruct_piecewise_exponential(np.full((1, 6), 0.004))
    lo = reconstruct_piecewise_exponential(np.full((1, 6), 0.001))
    assert hi["risk_negative_rmst"][0] > lo["risk_negative_rmst"][0]
    assert np.all(np.diff(hi["survival"], axis=1) <= 0.0)
    with pytest.raises(M13MethodError):
        reconstruct_piecewise_exponential(np.full((2, 6), -0.1))


def test_m13_monotone_projection_and_weighted_auc() -> None:
    probs = np.array([[0.4, 0.2, 0.3, 0.1, 0.5, 0.45], [0.0, 1.0, 0.5, 0.2, 0.2, 0.2], [np.nan, 0.1, 0.2, 0.3, 0.4, 0.5]])
    with pytest.raises(M13MethodError):
        monotone_progression_projection(probs)
    out = monotone_progression_projection(probs[:2])
    assert np.all(np.diff(out["progression_probabilities"], axis=1) >= 0.0)
    assert np.all(np.diff(out["survival_probabilities"], axis=1) <= 0.0)
    assert out["survival_probabilities"].min() >= 0.0 and out["survival_probabilities"].max() <= 1.0
    assert np.allclose(out["survival_probabilities"], 1.0 - out["progression_probabilities"])
    # Weighted AUC: perfect ranking, tie, and all-equal probabilities.
    assert weighted_binary_auc([1, 1, 0, 0], [0.9, 0.8, 0.2, 0.1], [1, 1, 1, 1]) == pytest.approx(1.0)
    assert weighted_binary_auc([1, 1, 0, 0], [0.5, 0.5, 0.5, 0.5], [1, 1, 1, 1]) == pytest.approx(0.5)
    assert weighted_binary_auc([1, 0], [0.5, 0.5], [2.0, 1.0]) == pytest.approx(0.5)
    assert weighted_binary_auc([1, 1], [0.1, 0.2], [1.0, 1.0]) is None


def test_m13_ecdf_reference_is_deterministic_and_monotone() -> None:
    ref = np.array([-5.0, -3.0, -3.0, 1.0, 2.0])
    ecdf1 = fit_reference_ecdf(ref)
    ecdf2 = fit_reference_ecdf(ref)
    vals = np.array([-10.0, -5.0, -3.0, 0.0, 2.0, 3.0])
    a = ecdf1.transform(vals)
    b = ecdf2.transform(vals)
    assert np.array_equal(a, b)
    assert np.all(np.diff(a) >= 0.0)
    assert a.min() >= 0.0 and a.max() <= 1.0
    assert a[1] == pytest.approx(0.1)  # 0 below + 0.5*1 equal /5
    assert a[2] == pytest.approx(0.4)  # 1 below + 0.5*2 equal /5
    with pytest.raises(M13MethodError):
        fit_reference_ecdf([np.nan, 1.0])

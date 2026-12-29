from __future__ import annotations

import numpy as np

from novartis_pfs.m27a.cox import (
    cox_ll_grad_info,
    efron_loglik_scalar,
    efron_loglik_vectorized,
    efficient_score_test,
    fit_cox,
    harrell_c,
    nested_lrt,
    scalar_breslow_grad_info,
    scalar_breslow_loglik,
    structural_design,
    wald_test,
)
from novartis_pfs.m27a.verification import run_numerical_verification


def test_numerical_verification_suite_all_checks_pass() -> None:
    result = run_numerical_verification()
    assert result["status"] == "PASS"
    assert result["all_checks_passed"] is True
    assert result["failed_checks"] == []
    assert result["check_count"] >= 18
    names = {c["name"] for c in result["checks"]}
    assert "scalar_vs_vectorized_breslow_loglik_tied" in names
    assert "analytic_gradient_vs_finite_difference" in names
    assert "analytic_information_vs_finite_difference" in names
    assert "lifelines_no_tied_event_coefficient_comparison" in names
    assert "efficient_score_schur_formula_manual_oracle" in names


def test_tied_event_breslow_scalar_vectorized_and_efron_sensitivity() -> None:
    rng = np.random.default_rng(270201)
    n = 120
    X = rng.normal(size=(n, 2))
    eta = 0.4 * X[:, 0] - 0.2 * X[:, 1]
    t_event = np.round(rng.weibull(1.2, size=n) * 300.0 * np.exp(-eta) + 10.0)
    t_cens = np.round(rng.exponential(scale=450.0, size=n) + 10.0)
    event = (t_event <= t_cens).astype(np.int8)
    time = np.maximum(1.0, np.minimum(t_event, t_cens))
    beta = np.array([0.3, -0.25])
    vec = cox_ll_grad_info(time, event, X, beta)
    scalar_ll, scalar_g, scalar_i = scalar_breslow_grad_info(time, event, X, beta)
    assert abs(vec["loglik"] - scalar_ll) <= 1e-8
    assert np.max(np.abs(np.asarray(vec["score"]) - scalar_g)) <= 1e-8
    assert np.max(np.abs(np.asarray(vec["information"]) - scalar_i)) <= 1e-8
    assert abs(scalar_breslow_loglik(time, event, X, beta) - scalar_ll) <= 1e-10
    ef_s = efron_loglik_scalar(time, event, X, beta)
    ef_v = efron_loglik_vectorized(time, event, X, beta)
    assert abs(ef_s - ef_v) <= 1e-8
    # With tied event times, Breslow and Efron are distinct objectives.
    assert any(
        np.sum((time == t) & (event == 1)) > 1 for t in np.unique(time[event == 1])
    )
    assert abs(ef_s - scalar_ll) > 1e-8


def test_structural_rank_constant_duplicate_linear_and_near_collinearity() -> None:
    rng = np.random.default_rng(270202)
    n = 100
    x = rng.normal(size=n)
    z = rng.normal(size=n)
    X = np.column_stack([x, z, np.ones(n), z.copy(), x + z, z + 1e-6 * rng.normal(size=n)])
    st = structural_design(X)
    assert st.kept_indices == [0, 1, 5]
    reasons = [e["reason"] for e in st.exclusions]
    assert reasons.count("constant") == 1
    assert reasons.count("duplicate") >= 1
    assert reasons.count("linear_dependence") >= 1
    assert st.near_collinear is True
    assert st.max_vif is not None and st.max_vif > 1e4


def test_nested_lrt_effective_df_constant_duplicate_and_failures() -> None:
    rng = np.random.default_rng(270203)
    n = 180
    X = rng.normal(size=(n, 2))
    eta = 0.4 * X[:, 0] - 0.2 * X[:, 1]
    t_event = rng.weibull(1.2, size=n) * 300.0 * np.exp(-eta)
    t_cens = rng.exponential(scale=500.0, size=n)
    event = (t_event <= t_cens).astype(np.int8)
    time = np.minimum(t_event, t_cens)
    S = X[:, :1]
    # duplicate candidate adds one identifiable direction, not two df
    dup = nested_lrt(time, event, S, np.column_stack([X[:, 1], X[:, 1]]))
    assert dup["status"] == "OK"
    assert dup["df"] == 1
    assert dup["alternative_loglik"] >= dup["null_loglik"] - 1e-9
    # constant candidate adds no rank and returns p=1 with degenerate status
    const = nested_lrt(time, event, S, np.ones((n, 1)))
    assert const["df"] == 0 and const["p_value"] == 1.0
    assert const["status"] == "DEGENERATE_NO_ADDED_RANK"
    # all-censored fixture must fail explicitly, never fabricate a p-value
    zero = nested_lrt(time, np.zeros_like(event), S, X[:, 1:2])
    assert zero["status"] == "FAILED"
    assert zero["statistic"] is None and zero["df"] is None and zero["p_value"] is None
    fit_zero = fit_cox(time, np.zeros_like(event), X)
    assert fit_zero.status == "NO_EVENTS" and not fit_zero.converged


def test_efficient_score_manual_oracle_and_secondary_wald() -> None:
    rng = np.random.default_rng(270204)
    n = 260
    X = rng.normal(size=(n, 2))
    eta = 0.35 * X[:, 0] - 0.15 * X[:, 1]
    t_event = rng.weibull(1.2, size=n) * 350.0 * np.exp(-eta)
    t_cens = rng.exponential(scale=700.0, size=n)
    event = (t_event <= t_cens).astype(np.int8)
    time = np.minimum(t_event, t_cens)
    S = X[:, :1]
    Z = X[:, 1:2]
    res = efficient_score_test(time, event, S, Z)
    assert res["status"] in ("OK", "RANK_REDUCED")
    null_fit = fit_cox(time, event, S)
    beta0 = float(null_fit.beta_kept[0])
    full = cox_ll_grad_info(time, event, np.column_stack([S, Z]), np.array([beta0, 0.0]))
    U = np.asarray(full["score"])[1:]
    I = np.asarray(full["information"])
    I_eff = I[1:, 1:] - I[1:, :1] @ np.linalg.solve(I[:1, :1], I[:1, 1:])
    q_manual = float(U @ np.linalg.solve(I_eff, U))
    assert abs(res["statistic"] - q_manual) <= 1e-8
    alt = fit_cox(time, event, np.column_stack([S, Z]))
    wald = wald_test(time, event, np.column_stack([S, Z]), block_column_start=1, block_n_columns=1, fit=alt)
    assert wald["status"] == "OK" and wald["df"] == 1 and np.isfinite(wald["statistic"])


def test_harrell_c_tie_and_same_day_conventions() -> None:
    time = np.array([5.0, 5.0, 10.0, 15.0])
    event = np.array([1, 0, 1, 1])
    risk = np.array([0.9, 0.1, 0.2, 0.8])
    # event at 5 vs censor at 5 comparable (censored treated longer), event vs later events;
    # event-event ties excluded.
    c = harrell_c(time, event, risk)
    assert 0.0 <= c <= 1.0
    # exact event/censor same-day pair is comparable and higher risk is concordant
    assert harrell_c(np.array([5.0, 5.0]), np.array([1, 0]), np.array([1.0, 0.0])) == 1.0
    # prediction tie contributes 0.5
    assert harrell_c(np.array([5.0, 10.0]), np.array([1, 0]), np.array([1.0, 1.0])) == 0.5

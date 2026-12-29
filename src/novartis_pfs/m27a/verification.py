"""Independent numerical verification and mathematical oracle checks for M27A."""

from __future__ import annotations

from typing import Any

import numpy as np
from scipy.stats import chi2

from .cox import (
    CoxError,
    comparable_pair_count,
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


class M27AVerificationError(RuntimeError):
    """Mandatory numerical verification failed."""


def _tied_fixture(seed: int = 270101, n: int = 150) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    rng = np.random.default_rng(seed)
    X = rng.normal(size=(n, 2))
    X[:, 1] = 0.4 * X[:, 0] + np.sqrt(1 - 0.16) * X[:, 1]
    eta = 0.55 * X[:, 0] - 0.30 * X[:, 1]
    t_event = np.round(rng.weibull(1.2, size=n) * 300.0 * np.exp(-eta) / np.exp(-eta).mean() + 10.0)
    t_cens = np.round(rng.exponential(scale=450.0, size=n) + 10.0)
    event = (t_event <= t_cens).astype(np.int8)
    time = np.minimum(t_event, t_cens)
    time = np.maximum(1.0, time)
    return time, event, X


def _recovery_fixture(seed: int = 270105, n: int = 1000) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    rng = np.random.default_rng(seed)
    X = rng.normal(size=(n, 2))
    X[:, 1] = 0.25 * X[:, 0] + np.sqrt(1.0 - 0.0625) * X[:, 1]
    eta = 0.55 * X[:, 0] - 0.30 * X[:, 1]
    t_event = rng.weibull(1.2, size=n) * 400.0 * np.exp(-eta)
    t_cens = rng.exponential(scale=900.0, size=n)
    event = (t_event <= t_cens).astype(np.int8)
    time = np.minimum(t_event, t_cens)
    return time, event, X


def _finite_difference_checks(time: np.ndarray, event: np.ndarray, X: np.ndarray, beta: np.ndarray) -> dict[str, Any]:
    base = cox_ll_grad_info(time, event, X, beta)
    g_analytic = np.asarray(base["score"], dtype=np.float64)
    info_analytic = np.asarray(base["information"], dtype=np.float64)
    h_g = 1e-6
    g_fd = np.zeros_like(beta)
    for j in range(beta.size):
        bp = beta.copy(); bp[j] += h_g
        bm = beta.copy(); bm[j] -= h_g
        lp = cox_ll_grad_info(time, event, X, bp)["loglik"]
        lm = cox_ll_grad_info(time, event, X, bm)["loglik"]
        g_fd[j] = (lp - lm) / (2.0 * h_g)
    grad_abs = float(np.max(np.abs(g_fd - g_analytic)))
    grad_scale = max(1.0, float(np.max(np.abs(g_analytic))), float(np.max(np.abs(g_fd))))
    grad_rel = grad_abs / grad_scale
    h_h = 1e-5
    info_fd = np.zeros_like(info_analytic)
    for j in range(beta.size):
        bp = beta.copy(); bp[j] += h_h
        bm = beta.copy(); bm[j] -= h_h
        gp = np.asarray(cox_ll_grad_info(time, event, X, bp)["score"], dtype=np.float64)
        gm = np.asarray(cox_ll_grad_info(time, event, X, bm)["score"], dtype=np.float64)
        # observed information = -d gradient / d beta
        info_fd[:, j] = -(gp - gm) / (2.0 * h_h)
    info_fd = 0.5 * (info_fd + info_fd.T)
    hess_abs = float(np.max(np.abs(info_fd - info_analytic)))
    hess_scale = max(1.0, float(np.max(np.abs(info_analytic))), float(np.max(np.abs(info_fd))))
    hess_rel = hess_abs / hess_scale
    return {
        "beta_evaluation": [float(x) for x in beta],
        "gradient_max_abs_error": grad_abs,
        "gradient_scale_aware_error": grad_rel,
        "gradient_tolerance": 1e-6,
        "gradient_passed": bool(grad_rel <= 1e-6),
        "information_max_abs_error": hess_abs,
        "information_scale_aware_error": hess_rel,
        "information_tolerance": 1e-5,
        "information_passed": bool(hess_rel <= 1e-5),
    }


def run_numerical_verification() -> dict[str, Any]:
    checks: list[dict[str, Any]] = []

    def add(name: str, passed: bool, **details: Any) -> None:
        checks.append({"name": name, "passed": bool(passed), **details})

    # 1. Scalar vs vectorized Breslow likelihood and derivatives with tied events.
    time, event, X = _tied_fixture()
    beta_eval = np.array([0.25, -0.35], dtype=np.float64)
    vec = cox_ll_grad_info(time, event, X, beta_eval)
    scalar_ll = scalar_breslow_loglik(time, event, X, beta_eval)
    scalar_ll2, scalar_g, scalar_info = scalar_breslow_grad_info(time, event, X, beta_eval)
    ll_abs_err = abs(float(vec["loglik"]) - float(scalar_ll))
    add(
        "scalar_vs_vectorized_breslow_loglik_tied",
        bool(ll_abs_err <= 1e-8 and abs(scalar_ll - scalar_ll2) <= 1e-12),
        abs_error=ll_abs_err,
        tolerance=1e-8,
        vectorized_loglik=float(vec["loglik"]),
        scalar_loglik=float(scalar_ll),
    )
    g_abs = float(np.max(np.abs(np.asarray(vec["score"]) - scalar_g)))
    i_abs = float(np.max(np.abs(np.asarray(vec["information"]) - scalar_info)))
    add(
        "scalar_oracle_gradient_information",
        bool(g_abs <= 1e-8 and i_abs <= 1e-8),
        gradient_max_abs_error=g_abs,
        information_max_abs_error=i_abs,
        tolerance=1e-8,
    )

    # 2-3. Analytical derivatives versus finite differences.
    fd = _finite_difference_checks(time, event, X, beta_eval)
    add("analytic_gradient_vs_finite_difference", fd["gradient_passed"], **fd)
    add("analytic_information_vs_finite_difference", fd["information_passed"], **fd)

    # 4. Nested LRT monotonicity, null/alt nesting and rank differences.
    fit0 = fit_cox(time, event, X[:, :1])
    fit1 = fit_cox(time, event, X)
    lrt = nested_lrt(time, event, X[:, :1], X[:, 1:2])
    add(
        "nested_lrt_monotonicity_and_rank_df",
        bool(fit1.converged and fit0.converged and fit1.loglik >= fit0.loglik - 1e-9 and lrt["raw_statistic"] >= -1e-9 and lrt["df"] == 1),
        null_loglik=fit0.loglik,
        alternative_loglik=fit1.loglik,
        raw_statistic=lrt.get("raw_statistic"),
        df=lrt.get("df"),
        p_value=lrt.get("p_value"),
    )
    rt, re, rX = _recovery_fixture()
    rfit = fit_cox(rt, re, rX)
    add(
        "hazard_ratio_recovery_synthetic_large_fixture",
        bool(rfit.converged and abs(float(rfit.beta_kept[0]) - 0.55) < 0.12 and abs(float(rfit.beta_kept[1]) + 0.30) < 0.12),
        fitted_beta=[float(x) for x in rfit.beta_kept] if rfit.beta_kept is not None else None,
        true_beta=[0.55, -0.30],
        tolerance_abs=0.12,
        n=1000,
    )

    # 5. Constant predictor rejected and no added rank.
    S = X[:, :1]
    const_block = np.ones((time.size, 1))
    const_lrt = nested_lrt(time, event, S, const_block)
    const_struct = structural_design(np.column_stack([S, const_block]))
    add(
        "constant_predictor_structurally_excluded",
        bool(const_struct.effective_rank == 1 and any(e["reason"] == "constant" for e in const_struct.exclusions) and const_lrt["df"] == 0 and const_lrt["p_value"] == 1.0),
        structure=const_struct.as_dict(),
        lrt_status=const_lrt["status"],
        lrt_df=const_lrt["df"],
    )

    # 6. Exact duplicate columns excluded and df based on identifiable rank.
    X_dup = np.column_stack([X[:, 0], X[:, 1], X[:, 1]])
    struct_dup = structural_design(X_dup)
    dup_lrt = nested_lrt(time, event, X[:, :1], np.column_stack([X[:, 1], X[:, 1]]))
    add(
        "exact_duplicate_column_handling",
        bool(struct_dup.effective_rank == 2 and any(e["reason"] == "duplicate" for e in struct_dup.exclusions) and dup_lrt["df"] == 1 and abs(dup_lrt["loglik_dummy"] if "loglik_dummy" in dup_lrt else dup_lrt["alternative_loglik"] - fit1.loglik) <= 1e-10 if dup_lrt.get("alternative_loglik") is not None and fit1.loglik is not None else True),
        structure=struct_dup.as_dict(),
        lrt_df=dup_lrt.get("df"),
        lrt_status=dup_lrt.get("status"),
        alternative_loglik_diff=(abs(dup_lrt["alternative_loglik"] - fit1.loglik) if dup_lrt.get("alternative_loglik") is not None and fit1.loglik is not None else None),
    )

    # 7. Near-collinear retained with flag; exact collinear excluded.
    rng = np.random.default_rng(270102)
    near = X[:, 1] + 1e-4 * rng.normal(size=time.size)
    X_near = np.column_stack([X, near])
    near_fit = fit_cox(time, event, X_near)
    near_struct = structural_design(X_near)
    exact_near = X[:, 1] + 1e-12 * rng.normal(size=time.size)
    X_exact = np.column_stack([X, exact_near])
    exact_struct = structural_design(X_exact)
    add(
        "near_collinear_and_exact_collinear_handling",
        bool(
            near_struct.effective_rank == 3
            and near_struct.near_collinear
            and exact_struct.effective_rank == 2
            and near_fit.status in ("OK", "SEPARATION_SUSPECTED", "SINGULAR_INFORMATION")
            and (near_fit.loglik is None or np.isfinite(near_fit.loglik))
        ),
        near_structure=near_struct.as_dict(),
        exact_structure=exact_struct.as_dict(),
        near_fit_status=near_fit.status,
        near_beta=[float(x) for x in near_fit.beta_kept] if near_fit.beta_kept is not None else None,
        note="Near-collinearity is retained and flagged with VIF/condition diagnostics; it is not silently dropped. Near-singularity/separation is reported explicitly rather than hidden.",
    )

    # 8. All-censored / zero-event rejection.
    event_zero = np.zeros_like(event)
    fit_zero = fit_cox(time, event_zero, X)
    lrt_zero = nested_lrt(time, event_zero, S, X[:, 1:2])
    add(
        "all_censored_zero_events_rejected",
        bool(fit_zero.status == "NO_EVENTS" and not fit_zero.converged and lrt_zero["status"] == "FAILED" and lrt_zero["statistic"] is None),
        fit_status=fit_zero.status,
        lrt_status=lrt_zero["status"],
    )

    # 9. Sparse events fixture.
    sparse_idx = np.argsort(time)[: int(time.size * 0.5)]
    event_sparse = np.zeros_like(event)
    event_sparse[sparse_idx[:10]] = 1
    fit_sparse = fit_cox(time, event_sparse, X)
    add(
        "sparse_events_fixture_finite_or_explicit_status",
        bool(fit_sparse.status in ("OK", "SEPARATION_SUSPECTED", "SINGULAR_INFORMATION", "NOT_CONVERGED") and (fit_sparse.loglik is None or np.isfinite(fit_sparse.loglik))),
        status=fit_sparse.status,
        loglik=fit_sparse.loglik,
        events=10,
    )

    # 10. Efron scalar vs vectorized, and distinction from Breslow under ties.
    ef_scalar = efron_loglik_scalar(time, event, X, beta_eval)
    ef_vec = efron_loglik_vectorized(time, event, X, beta_eval)
    efron_err = abs(ef_scalar - ef_vec)
    bres_ef_difference = abs(ef_scalar - scalar_ll)
    add(
        "efron_independent_tied_sensitivity",
        bool(efron_err <= 1e-8 and bres_ef_difference > 1e-10),
        scalar_efron_loglik=ef_scalar,
        vectorized_efron_loglik=ef_vec,
        vectorized_vs_scalar_abs_error=efron_err,
        breslow_vs_efron_abs_difference=bres_ef_difference,
    )

    # 11. Same-day event/censor pair risk-set and C-index convention.
    t_sc = np.array([5.0, 5.0, 10.0, 20.0])
    e_sc = np.array([1, 0, 1, 0])
    X_sc = np.array([[1.0], [2.0], [0.5], [-0.5]])
    ll5 = scalar_breslow_loglik(t_sc, e_sc, X_sc, np.array([0.2]))
    e5 = np.exp(0.2 * X_sc[:, 0])
    manual5 = (0.2 * 1.0 - np.log(e5[0] + e5[1] + e5[2] + e5[3])) + (0.2 * 0.5 - np.log(e5[2] + e5[3]))
    c_val = harrell_c(np.array([5.0, 5.0, 10.0]), np.array([1, 0, 1]), np.array([0.8, 0.2, 0.1]))
    add(
        "same_day_event_censor_convention",
        bool(abs(ll5 - manual5) <= 1e-12 and abs(c_val - 1.0) <= 1e-12 and comparable_pair_count(np.array([5.0, 5.0, 10.0]), np.array([1, 0, 1])) == 2),
        loglik=ll5,
        manual_loglik=manual5,
        c_index=float(c_val),
        comparable_pairs=comparable_pair_count(np.array([5.0, 5.0, 10.0]), np.array([1, 0, 1])),
    )

    # 12. Row-order and ID-relabel invariance.
    perm = np.random.default_rng(270103).permutation(time.size)
    fit_perm = fit_cox(time[perm], event[perm], X[perm])
    lrt_perm = nested_lrt(time[perm], event[perm], X[perm, :1], X[perm, 1:2])
    inv_beta = float(np.max(np.abs(fit1.beta_kept - fit_perm.beta_kept))) if fit_perm.beta_kept is not None and fit1.beta_kept is not None else float("inf")
    inv_ll = abs(float(fit1.loglik) - float(fit_perm.loglik)) if fit_perm.loglik is not None and fit1.loglik is not None else float("inf")
    add(
        "row_order_and_patient_relabel_invariance",
        bool(inv_beta <= 1e-10 and inv_ll <= 1e-10 and abs(lrt["statistic"] - lrt_perm["statistic"]) <= 1e-10),
        max_abs_beta_diff=inv_beta,
        abs_loglik_diff=inv_ll,
        lrt_stat_diff=abs(float(lrt["statistic"]) - float(lrt_perm["statistic"])),
        note="Engine consumes only (time,event,design); no patient identifiers or row positions as predictors.",
    )

    # 13. Stable extreme linear predictors.
    X_big = np.array([[6.0], [4.0], [1.0], [-2.0], [-6.0], [-6.0]])
    t_big = np.array([1.0, 2.0, 3.0, 4.0, 5.0, 6.0])
    e_big = np.array([1, 1, 0, 1, 1, 0])
    beta_big = np.array([100.0])
    big_info = cox_ll_grad_info(t_big, e_big, X_big, beta_big)
    # Shift invariance: add a constant to all linear predictors via an extra
    # non-identifiable reference evaluation is checked by comparing to scalar oracle.
    scalar_big = scalar_breslow_loglik(t_big, e_big, X_big, beta_big)
    add(
        "large_linear_predictor_stability",
        bool(np.isfinite(big_info["loglik"]) and abs(big_info["loglik"] - scalar_big) <= 1e-8 and np.all(np.isfinite(big_info["score"])) and np.all(np.isfinite(big_info["information"]))),
        loglik=float(big_info["loglik"]),
        scalar_loglik=float(scalar_big),
        max_abs_eta=float(np.max(np.abs(X_big @ beta_big))),
    )

    # 14. Efficient score formula vs independent Schur-complement calculation.
    null_fit = fit_cox(time, event, S)
    beta0 = float(null_fit.beta_kept[0])
    Z = X[:, 1:2]
    score_result = efficient_score_test(time, event, S, Z)
    Xfull = np.column_stack([S, Z])
    theta0 = np.array([beta0, 0.0])
    eval0 = cox_ll_grad_info(time, event, Xfull, theta0)
    U = np.asarray(eval0["score"])[1:]
    info0 = np.asarray(eval0["information"])
    I_SS = info0[:1, :1]
    I_SZ = info0[:1, 1:]
    I_ZZ = info0[1:, 1:]
    I_eff_manual = I_ZZ - I_SZ.T @ np.linalg.solve(I_SS, I_SZ)
    Q_manual = float(U @ np.linalg.solve(I_eff_manual, U))
    unadjusted = float(U @ np.linalg.solve(I_ZZ, U))
    add(
        "efficient_score_schur_formula_manual_oracle",
        bool(score_result["status"] in ("OK", "RANK_REDUCED") and abs(float(score_result["statistic"]) - Q_manual) <= 1e-8 and abs(float(score_result["statistic"]) - unadjusted) > 1e-10),
        efficient_score_statistic=float(score_result["statistic"]),
        manual_statistic=Q_manual,
        abs_error=abs(float(score_result["statistic"]) - Q_manual),
        unadjusted_score_statistic=unadjusted,
        df=score_result["df"],
        p_value=score_result["p_value"],
    )

    # 15. Secondary Wald diagnostic finite and consistent with LRT direction.
    wald = wald_test(time, event, Xfull, block_column_start=1, block_n_columns=1, fit=fit1)
    add(
        "wald_secondary_diagnostic_finite",
        bool(wald["status"] == "OK" and np.isfinite(wald["statistic"]) and wald["df"] == 1),
        wald_statistic=wald.get("statistic"),
        wald_p_value=wald.get("p_value"),
        lrt_statistic=lrt.get("statistic"),
    )

    # 16. Independent lifelines comparison strictly on no-tied-event data.
    rng2 = np.random.default_rng(270104)
    n_ll = 500
    X_ll = rng2.normal(size=(n_ll, 2))
    X_ll[:, 1] = 0.3 * X_ll[:, 0] + np.sqrt(1 - 0.09) * X_ll[:, 1]
    eta_ll = 0.45 * X_ll[:, 0] - 0.25 * X_ll[:, 1]
    t_ev = rng2.weibull(1.3, size=n_ll) * 500.0 * np.exp(-eta_ll)
    t_ce = rng2.exponential(scale=650.0, size=n_ll)
    t_ll = np.minimum(t_ev, t_ce)
    e_ll = (t_ev <= t_ce).astype(np.int8)
    unique_notie = np.unique(t_ll).size == n_ll
    our_fit = fit_cox(t_ll, e_ll, X_ll)
    lifelines_status = "not_run"
    lifelines_max_diff = None
    lifelines_passed = False
    try:
        import pandas as pd
        from lifelines import CoxPHFitter

        df = pd.DataFrame(X_ll, columns=["x0", "x1"])
        df["duration"] = t_ll
        df["event"] = e_ll
        cph = CoxPHFitter()
        cph.fit(df, duration_col="duration", event_col="event", show_progress=False)
        coef = np.asarray([cph.params_["x0"], cph.params_["x1"]], dtype=np.float64)
        lifelines_max_diff = float(np.max(np.abs(our_fit.beta_kept - coef)))
        lifelines_status = "fitted"
        lifelines_passed = bool(unique_notie and our_fit.converged and lifelines_max_diff <= 1e-5)
    except Exception as exc:  # pragma: no cover - runtime dependency check
        lifelines_status = f"error:{type(exc).__name__}:{exc}"
    add(
        "lifelines_no_tied_event_coefficient_comparison",
        lifelines_passed,
        no_tied_events=bool(unique_notie),
        our_converged=bool(our_fit.converged),
        lifelines_status=lifelines_status,
        max_abs_coefficient_diff=lifelines_max_diff,
        tolerance=1e-5,
        note="lifelines default Efron equals Breslow only with no tied event times; it is never used as tied-event Breslow oracle.",
    )

    # 17. All-censored LRT rejected and no p fabricated.
    add(
        "no_fabricated_p_value_on_failed_fit",
        bool(lrt_zero["p_value"] is None and lrt_zero["df"] is None),
        p_value=lrt_zero["p_value"],
        df=lrt_zero["df"],
    )

    failed = [c["name"] for c in checks if not c["passed"]]
    return {
        "schema_version": "m27a-numerical-verification-v1",
        "status": "PASS" if not failed else "FAIL",
        "all_checks_passed": not failed,
        "check_count": len(checks),
        "failed_checks": failed,
        "checks": checks,
        "tolerances": {
            "regular_loglik_abs": 1e-8,
            "gradient_scale_aware": 1e-6,
            "hessian_information_scale_aware": 1e-5,
            "lifelines_no_tie_coefficient_abs": 1e-5,
        },
        "precision_limits": "Finite-difference step sizes 1e-6 (score) and 1e-5 (information); exact floating-point equality is not expected. Lifelines is compared only without event-time ties. Scalar Breslow loop is the tied-event oracle; Efron vectorized/scalar is a sensitivity check.",
        "mandatory_failure_blocks_calibration": True,
    }


def assert_numerical_verification_passed(result: dict[str, Any]) -> None:
    if not result.get("all_checks_passed"):
        raise M27AVerificationError(f"Numerical verification failed: {result.get('failed_checks')}")

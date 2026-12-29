"""Synthetic differential checks against independently enumerated Cox risk sets."""

import argparse
import json
from pathlib import Path
import resource
import time as clock

import numpy as np
from scipy.optimize import bisect, root
from scipy.stats import chi2, ncx2, norm

from cox_oracle import Cohort, scalar_terms
from novartis_pfs.m27a.cox import (
    cox_ll_grad_info, efficient_score_test, fit_cox, nested_lrt, structural_design, wald_test,
)
from novartis_pfs.m27a.equivalence import tost_equivalence
from novartis_pfs.m27a.information import heldout_ll_contributions
from novartis_pfs.m27a.simulation import (
    apply_train_only_block_preprocessor, fit_train_only_block_preprocessor,
)


def centered_rank(x):
    return int(np.linalg.matrix_rank(x - x.mean(axis=0)))


def solution(t, e, x):
    def equations(beta):
        _, score, information = scalar_terms(t, e, x, beta)
        return score, -information
    fit = root(equations, np.zeros(x.shape[1]), jac=True, tol=1e-10)
    value, score, information = scalar_terms(t, e, x, fit.x)
    if np.max(np.abs(score)) > 1e-6 or np.linalg.eigvalsh(information).min() <= 0.0:
        raise AssertionError(fit.message)
    return value, fit.x


def checks():
    rng = np.random.default_rng(86421)
    n = 140
    x = rng.normal(size=(n, 3))
    event_time = rng.exponential(size=n) / np.exp(x @ [0.55, 0.26, -0.15])
    censor_time = rng.exponential(size=n) / np.exp(-0.2 + 0.4 * x[:, 0])
    e = event_time < censor_time
    t = np.ceil(20 * np.minimum(event_time, censor_time))
    beta = np.array([0.62, -0.23, 0.28])
    ll, u, info = scalar_terms(t, e, x, beta)
    h = 2e-5
    deltas = np.eye(3) * h
    finite_u = np.array([(scalar_terms(t, e, x, beta + d)[0] -
                          scalar_terms(t, e, x, beta - d)[0]) / (2 * h) for d in deltas])
    finite_info = -np.column_stack([(scalar_terms(t, e, x, beta + d)[1] -
                                    scalar_terms(t, e, x, beta - d)[1]) / (2 * h) for d in deltas])
    fast = Cohort(t, e, x).terms(beta)
    existing = cox_ll_grad_info(t, e, x, beta)
    errors = {
        "finite_difference_score": float(np.max(np.abs(finite_u - u))),
        "finite_difference_information": float(np.max(np.abs(finite_info - info))),
        "independent_grouped_max_error": max(float(np.max(np.abs(a - b)))
                                             for a, b in zip(fast, (ll, u, info))),
        "m27a_likelihood_abs_error": abs(existing["loglik"] - ll),
        "m27a_score_max_abs_error": float(np.max(np.abs(existing["score"] - u))),
        "m27a_information_max_abs_error": float(np.max(np.abs(existing["information"] - info))),
    }

    ll0, b0 = solution(t, e, x[:, :1])
    ll1, b1 = solution(t, e, x)
    _, score0, info0 = scalar_terms(t, e, x, np.r_[b0, 0, 0])
    eff = info0[1:, 1:] - np.outer(info0[1:, 0], info0[0, 1:]) / info0[0, 0]
    q = score0[1:] @ np.linalg.solve(eff, score0[1:])
    _, _, info1 = scalar_terms(t, e, x, b1)
    w = b1[1:] @ np.linalg.solve(np.linalg.inv(info1)[1:, 1:], b1[1:])
    tests = [nested_lrt(t, e, x[:, :1], x[:, 1:]),
             efficient_score_test(t, e, x[:, :1], x[:, 1:]),
             wald_test(t, e, x, block_column_start=1, block_n_columns=2)]
    for label, ref, result in zip(("lrt", "score", "wald"), (2*(ll1-ll0), q, w), tests):
        errors[label + "_statistic"] = float(abs(ref - result["statistic"]))
        errors[label + "_chi_square_p"] = float(abs(chi2.sf(ref, 2) - result["p_value"]))
    errors["independent_newton_coef"] = float(np.max(np.abs(Cohort(t, e, x).fit()[1] - b1)))
    held = heldout_ll_contributions(t, e, x, beta)
    errors["heldout_fixed_likelihood"] = float(abs(held["sum"] - ll))
    t0 = np.array([1., 1., 1., 2.])
    e0 = np.array([1, 1, 0, 0])
    tied_expected = np.log(2) - 2*np.log(10)
    tied_actual = scalar_terms(t0, e0, np.log([[1.], [2.], [3.], [4.]]), np.ones(1))[0]
    errors["same_day_event_censor_manual"] = float(abs(tied_expected - tied_actual))

    d = np.column_stack((x[:, 0], x[:, 1], x[:, 1], np.ones(n), x[:, 0] + x[:, 1] + 1))
    near = x[:, 1] + 2e-7 * x[:, 2]
    near_result = efficient_score_test(t, e, x[:, 0], np.column_stack((x[:, 1], near)))
    s = np.r_[np.ones(6), np.zeros(74)]
    event_sep = np.r_[np.ones(6), np.zeros(74)]
    t_sep = np.r_[np.arange(1., 7.), np.full(74, 8.)]
    sep = fit_cox(t_sep, event_sep, s)
    monotone = [scalar_terms(t_sep, event_sep, s[:, None], np.array([b]))[0]
                for b in (1., 8., 16., 32.)]
    rare = fit_cox(t_sep, event_sep, (np.arange(80) == 79).astype(float))
    zero = fit_cox(t_sep, np.zeros(80), s)
    flat = fit_cox(t_sep, event_sep, np.ones(80))
    prep = fit_train_only_block_preprocessor(np.array([[np.nan, 0], [1, 1], [3, 0], [4, 0]]))
    transformed = apply_train_only_block_preprocessor(prep, np.array([[10., 0], [np.nan, 1]]))
    old_rank = structural_design(d).effective_rank
    added_constant = nested_lrt(t, e, x[:, :1], np.column_stack((x[:, 1], x[:, 1] + 1)))
    shifted = efficient_score_test(t, e, x[:, :1], x[:, 1] * 1e-7)
    base = efficient_score_test(t, e, x[:, :1], x[:, 1])
    matrix = np.array([[2., 1.], [0.4, 0.5]])
    v = np.cov(x[:, 1:].T)
    coefficient = b1[1:]
    inverse = np.linalg.solve(matrix, coefficient)
    errors["quadratic_basis_change"] = float(abs(coefficient @ v @ coefficient -
                                                    inverse @ matrix.T @ v @ matrix @ inverse))
    margin = 0.1
    se = 1/np.sqrt(257.5)
    z = norm.ppf(0.95)
    g_exact = {}
    for gamma in (0., margin, -margin):
        lo, hi = -margin + z*se, margin - z*se
        g_exact[str(gamma)] = max(0., float(norm.cdf((hi-gamma)/se) - norm.cdf((lo-gamma)/se)))
    tost = tost_equivalence(0., 0.04, margin=margin)
    power = []
    for events in (257.5, 515):
        for df in (1, 2, 4, 8):
            for alpha in (0.05, 0.05/8):
                threshold = chi2.isf(alpha, df)
                calc = lambda g: ncx2.sf(threshold, df, events * g*g)
                mde = bisect(lambda g: calc(g) - 0.8, 0., 1., xtol=1e-12)
                power.append({"events": events, "df": df, "alpha": alpha,
                              "power_hr_1_13": float(calc(np.log(1.13))),
                              "mde_hr_80": float(np.exp(mde))})
    assert max(errors.values()) < 2e-6, errors
    assert old_rank > centered_rank(d)
    assert all(a < b for a, b in zip(monotone, monotone[1:]))
    assert prep["indicator_columns"] == [0] and transformed[:, -1].tolist() == [0., 1.]
    return {
        "regular_checks": "PASS",
        "seed": 86421,
        "max_absolute_errors": errors,
        "regular_fixture_events": int(e.sum()),
        "affine_collinearity": {"independent_centered_rank": centered_rank(d),
                                "m27a_structural_rank": old_rank,
                                "m27a_lrt_df_added_affine_duplicate": added_constant["df"],
                                "m27a_lrt_status": added_constant["status"]},
        "near_collinear": {"m27a_status": near_result["status"], "m27a_df": near_result["df"],
                           "independent_centered_rank": centered_rank(np.column_stack((x[:, 1], near))),
                           "m27a_efficient_eigenvalues": near_result["efficient_information_eigenvalues"]},
        "rescaled_same_span": {"original_score_df": base["df"], "scaled_score_df": shifted["df"]},
        "monotone_fixture": {"increasing_scalar_ll": monotone, "m27a_status": sep.status,
                             "m27a_converged": sep.converged,
                             "m27a_separation_suspected": sep.separation_suspected},
        "rare_binary": {"m27a_status": rare.status, "m27a_converged": rare.converged},
        "zero_event": {"m27a_status": zero.status, "m27a_converged": zero.converged},
        "constant": {"m27a_status": flat.status, "m27a_effective_rank": flat.effective_rank},
        "missing_indicator": {"train_median": prep["medians"][0],
                              "training_indicator_columns": len(prep["indicator_columns"]),
                              "held_values_have_frozen_train_transform": True},
        "exact_gaussian_tost_exclusion_at_half_information": g_exact,
        "m27a_tost_toy": tost,
        "local_power_and_mde": power,
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    start = clock.monotonic()
    report = checks()
    report["wall_seconds"] = round(clock.monotonic() - start, 3)
    report["peak_rss_kib"] = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    args.output.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")

"""M23.1a Correction C: controlled-correlation selection optimism simulation."""

from __future__ import annotations

import hashlib
import math
import time
from typing import Any, Mapping, Sequence

import numpy as np
from scipy.optimize import brentq
from scipy.special import expit
from scipy.stats import norm, rankdata

from .joint_sim import _censoring_params, order_stat_ci, wilson_ci


def _calibration_pair_outcome(beta: float, censor_fraction: float, n_pairs: int, seed: int) -> tuple[np.ndarray, np.ndarray, int]:
    """Draw comparable anchor Z differences for independent synthetic pair samples."""
    params = _censoring_params(beta, censor_fraction, "independent_random_exponential")
    rng = np.random.default_rng(int(seed))
    deltas = []
    comp_total = 0
    total = 0
    rem = int(n_pairs)
    while rem > 0:
        b = min(100000, rem)
        z1 = rng.standard_normal(b)
        z2 = rng.standard_normal(b)
        e1 = rng.exponential(1.0, size=b) * np.exp(-beta * z1)
        e2 = rng.exponential(1.0, size=b) * np.exp(-beta * z2)
        c1 = rng.exponential(1.0, size=b) / params["gamma"]
        c2 = rng.exponential(1.0, size=b) / params["gamma"]
        t1 = np.minimum(e1, c1)
        t2 = np.minimum(e2, c2)
        ev1 = e1 <= c1
        ev2 = e2 <= c2
        first = t1 < t2
        second = t2 < t1
        comp = (first & ev1) | (second & ev2)
        d = np.zeros(b, dtype=np.float64)
        d[first & ev1] = (z1 - z2)[first & ev1]
        d[second & ev2] = (z2 - z1)[second & ev2]
        deltas.append(d[comp])
        comp_total += int(comp.sum())
        total += b
        rem -= b
    return np.concatenate(deltas), np.asarray([comp_total, total]), comp_total


def calibrate_candidate_signal(target_c: float, *, beta: float, censor_fraction: float, n_pairs: int, seed: int) -> dict[str, Any]:
    """Calibrate fixed prediction signal a (with b=1) to population candidate C.

    Candidate prediction for subject is P = a*Z + E, E~N(0,1), independent of outcomes.
    For a comparable pair where anchor subject has higher risk if P_anchor>P_other,
    conditional concordance probability is Phi(a*(Z_anchor-Z_other)/sqrt(2)).
    Pair sample and outcome/censoring realization are fixed across a -> deterministic.
    """
    deltas, counts, comp = _calibration_pair_outcome(beta, censor_fraction, n_pairs, seed)
    if len(deltas) == 0:
        raise RuntimeError("No comparable calibration pairs")
    sqrt2 = math.sqrt(2.0)

    def c_of_a(a: float) -> float:
        return float(np.mean(norm.cdf(a * deltas / sqrt2)))
    a_hi = 1.0
    while c_of_a(a_hi) < target_c and a_hi < 1e6:
        a_hi *= 2.0
    if c_of_a(a_hi) < target_c - 1e-9:
        raise RuntimeError(f"Unable to calibrate candidate signal for target C={target_c}")
    a = float(brentq(lambda x: c_of_a(x) - target_c, 0.0, a_hi, xtol=1e-9, rtol=1e-9))
    b = 1.0
    achieved = c_of_a(a)
    w_signal = (a * a) / (a * a + b * b)
    return {
        "target_candidate_c_index": float(target_c),
        "a": a, "b": b,
        "calibrated_large_pair_c_index": achieved,
        "calibration_pairs_requested": int(n_pairs),
        "calibration_comparable_pairs": int(comp),
        "calibration_comparability_fraction": float(comp / counts[1]),
        "w_signal_variance_fraction": float(w_signal),
        "minimum_achievable_total_prediction_correlation": float(w_signal),
        "note": "a,b fixed at calibration across all requested total-correlation settings; marginal candidate quality held fixed. Outcome beta and censoring process independent of candidate error setting.",
    }


def _fast_c_many_candidates(risk: np.ndarray, times: np.ndarray, events: np.ndarray, a_idx: np.ndarray, b_idx: np.ndarray) -> np.ndarray:
    """Harrell C for candidates: risk shape (C,n) and fixed comparable pair indices."""
    if len(a_idx) == 0:
        return np.full(risk.shape[0], np.nan)
    ri = risk[:, a_idx]
    rj = risk[:, b_idx]
    conc = (ri > rj).sum(axis=1).astype(np.float64)
    tie = (ri == rj).sum(axis=1).astype(np.float64)
    return (conc + 0.5 * tie) / float(len(a_idx))


def _pairs(times: np.ndarray, events: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    ti = times[:, None]
    tj = times[None, :]
    ei = events[:, None] == 1
    ej = events[None, :] == 1
    adm = ei & ((ej & (tj > ti)) | ((~ej) & (tj >= ti)))
    ai, bi = np.where(adm)
    return ai, bi


def _generate_cohort(rng: np.random.Generator, n: int, beta: float, gamma: float, n_candidates: int, a: float, rho_error: float, b: float = 1.0) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    z = rng.standard_normal(n)
    e = rng.exponential(1.0, size=n) * np.exp(-beta * z)
    c = rng.exponential(1.0, size=n) / gamma
    t = np.minimum(e, c)
    ev = (e <= c).astype(int)
    shared = rng.standard_normal(n)
    indep = rng.standard_normal((n_candidates, n))
    noise = math.sqrt(rho_error) * shared[None, :] + math.sqrt(max(1.0 - rho_error, 0.0)) * indep
    risk = a * z[None, :] + b * noise
    return t, ev, risk


def _mean_offdiag_corr_scores(risk: np.ndarray) -> float:
    C, n = risk.shape
    if C <= 1:
        return float("nan")
    Pc = risk - risk.mean(axis=1, keepdims=True)
    norms = np.sqrt((Pc ** 2).sum(axis=1, keepdims=True))
    Z = np.divide(Pc, norms, out=np.zeros_like(Pc), where=norms > 0)
    S = Z.sum(axis=0)
    return float(((S ** 2).sum() - C) / (C * (C - 1)))


def _q(values: Sequence[float] | np.ndarray, qs: Sequence[float]) -> dict[str, float]:
    a = np.asarray(values, dtype=float)
    return {f"{q:.3f}": float(np.quantile(a, q, method="linear")) for q in qs}


def _binary_threshold_stats(arr: np.ndarray, thresholds: Sequence[float]) -> dict[str, Any]:
    out = {}
    n = len(arr)
    for th in thresholds:
        th = float(th)
        k_raw = int(np.sum(arr > th))
        k_rnd = int(np.sum(np.floor(arr * 100.0 + 0.5) / 100.0 >= th - 1e-12))
        out[f"{th:.2f}"] = {
            "raw_exceedance_count": k_raw,
            "raw_exceedance_frequency": k_raw / n if n else None,
            "raw_wilson_95_ci": wilson_ci(k_raw, n),
            "raw_zero_exceedance_one_sided_95_upper_bound": (1.0 - 0.05 ** (1.0 / n)) if n and k_raw == 0 else None,
            "rounded_display_threshold_count": k_rnd,
            "rounded_display_threshold_frequency": k_rnd / n if n else None,
        }
    return out


def simulate_selection_setting(
    *,
    scenario_id: str,
    target_r: float, target_t: float,
    a_r: float, a_t: float,
    w_r: float, w_t: float,
    rho_total: float,
    candidate_counts: Sequence[int],
    n_public_r: int, n_public_t: int, n_eval_r: int, n_eval_t: int,
    censor_fraction: float, beta_outcome: float,
    n_replicates: int, seed: int,
    thresholds: Sequence[float],
) -> dict[str, Any]:
    min_feasible = max(w_r, w_t)
    feasible = bool(rho_total >= min_feasible - 1e-12)
    if not feasible:
        return {
            "scenario_id": scenario_id,
            "requested_total_correlation": float(rho_total),
            "minimum_feasible_total_correlation": float(min_feasible),
            "feasibility": "INFEASIBLE_AT_FIXED_MARGINAL_SIGNAL",
            "simulation_executed": False,
        }
    rho_err_r = (rho_total - w_r) / max(1.0 - w_r, 1e-12) if w_r < 1.0 else 0.0
    rho_err_t = (rho_total - w_t) / max(1.0 - w_t, 1e-12) if w_t < 1.0 else 0.0
    rho_err_r = min(max(rho_err_r, 0.0), 1.0)
    rho_err_t = min(max(rho_err_t, 0.0), 1.0)
    max_c = max(int(k) for k in candidate_counts)
    counts = sorted(int(k) for k in candidate_counts)
    pr = _censoring_params(beta_outcome, censor_fraction, "independent_random_exponential")
    gamma = pr["gamma"]
    rng = np.random.default_rng(int(seed))
    auc_pub = np.full((n_replicates, max_c), np.nan, dtype=np.float64)
    auc_eval = np.full((n_replicates, max_c), np.nan, dtype=np.float64)
    c_r_pub_mean = np.full(n_replicates, np.nan)
    c_t_pub_mean = np.full(n_replicates, np.nan)
    c_r_eval_mean = np.full(n_replicates, np.nan)
    c_t_eval_mean = np.full(n_replicates, np.nan)
    corr_pub_r = np.full(n_replicates, np.nan)
    corr_pub_t = np.full(n_replicates, np.nan)
    corr_eval_r = np.full(n_replicates, np.nan)
    corr_eval_t = np.full(n_replicates, np.nan)
    valid = np.zeros(n_replicates, dtype=bool)
    for rep in range(n_replicates):
        # Independent public-like cohorts and candidate scores.
        tr_p, evr_p, riskr_p = _generate_cohort(rng, n_public_r, beta_outcome, gamma, max_c, a_r, rho_err_r)
        tt_p, evt_p, riskt_p = _generate_cohort(rng, n_public_t, beta_outcome, gamma, max_c, a_t, rho_err_t)
        # Independent evaluation cohorts; same candidate identity/error mechanism parameters.
        tr_e, evr_e, riskr_e = _generate_cohort(rng, n_eval_r, beta_outcome, gamma, max_c, a_r, rho_err_r)
        tt_e, evt_e, riskt_e = _generate_cohort(rng, n_eval_t, beta_outcome, gamma, max_c, a_t, rho_err_t)
        arp, brp = _pairs(tr_p, evr_p)
        atp, btp = _pairs(tt_p, evt_p)
        are, bre = _pairs(tr_e, evr_e)
        ate, bte = _pairs(tt_e, evt_e)
        crp = _fast_c_many_candidates(riskr_p, tr_p, evr_p, arp, brp)
        ctp = _fast_c_many_candidates(riskt_p, tt_p, evt_p, atp, btp)
        cre = _fast_c_many_candidates(riskr_e, tr_e, evr_e, are, bre)
        cte = _fast_c_many_candidates(riskt_e, tt_e, evt_e, ate, bte)
        if not (np.isfinite(crp).all() and np.isfinite(ctp).all() and np.isfinite(cre).all() and np.isfinite(cte).all()):
            continue
        auc_pub[rep] = 0.5 * crp + 0.5 * ctp
        auc_eval[rep] = 0.5 * cre + 0.5 * cte
        c_r_pub_mean[rep] = float(np.mean(crp))
        c_t_pub_mean[rep] = float(np.mean(ctp))
        c_r_eval_mean[rep] = float(np.mean(cre))
        c_t_eval_mean[rep] = float(np.mean(cte))
        corr_pub_r[rep] = _mean_offdiag_corr_scores(riskr_p)
        corr_pub_t[rep] = _mean_offdiag_corr_scores(riskt_p)
        corr_eval_r[rep] = _mean_offdiag_corr_scores(riskr_e)
        corr_eval_t[rep] = _mean_offdiag_corr_scores(riskt_e)
        valid[rep] = True
    valid_n = int(valid.sum())
    by_k = {}
    for k in counts:
        pub_k = auc_pub[valid, :k]
        eval_k = auc_eval[valid, :k]
        n = valid_n
        best_idx = np.argmax(pub_k, axis=1)
        best_pub = pub_k[np.arange(n), best_idx]
        selected_eval = eval_k[np.arange(n), best_idx]
        mean_eval_all = eval_k.mean(axis=1)
        optimism = best_pub - selected_eval
        winner_curse = best_pub - mean_eval_all
        thresholds_res = {
            "best_public_like_combined": _binary_threshold_stats(best_pub, thresholds),
            "selected_independent_eval_combined": _binary_threshold_stats(selected_eval, thresholds),
        }
        by_k[f"k={k}"] = {
            "candidate_count": k,
            "marginal_public_like_candidate_quality_mean": float(np.mean(pub_k)),
            "marginal_independent_eval_candidate_quality_mean": float(np.mean(eval_k)),
            "expected_best_public_like_score_mean": float(np.mean(best_pub)),
            "expected_best_public_like_score_median": float(np.median(best_pub)),
            "expected_best_public_like_score_quantiles": _q(best_pub, [0.05, 0.10, 0.50, 0.90, 0.95, 0.99, 0.999]),
            "best_public_like_mean_mc_se": float(np.std(best_pub, ddof=1) / math.sqrt(n)) if n > 1 else None,
            "independent_performance_selected_candidate_mean": float(np.mean(selected_eval)),
            "independent_performance_selected_candidate_median": float(np.median(selected_eval)),
            "independent_performance_selected_candidate_quantiles": _q(selected_eval, [0.05, 0.10, 0.50, 0.90, 0.95, 0.99, 0.999]),
            "selection_optimism_public_minus_selected_eval_mean": float(np.mean(optimism)),
            "selection_optimism_median": float(np.median(optimism)),
            "selection_optimism_quantiles": _q(optimism, [0.05, 0.10, 0.50, 0.90, 0.95, 0.99]),
            "selection_optimism_mean_mc_se": float(np.std(optimism, ddof=1) / math.sqrt(n)) if n > 1 else None,
            "winner_curse_best_public_minus_mean_eval_mean": float(np.mean(winner_curse)),
            "winner_curse_median": float(np.median(winner_curse)),
            "winner_curse_quantiles": _q(winner_curse, [0.05, 0.10, 0.50, 0.90, 0.95, 0.99]),
            "frequency_large_public_minus_eval_discrepancy": {
                "ge_0.02": float(np.mean(optimism >= 0.02)),
                "ge_0.05": float(np.mean(optimism >= 0.05)),
                "ge_0.10": float(np.mean(optimism >= 0.10)),
                "ge_0.15": float(np.mean(optimism >= 0.15)),
                "expected_count_ge_0.05": float(np.sum(optimism >= 0.05)),
                "mc_se_ge_0.05": float(math.sqrt(np.mean(optimism >= 0.05) * (1 - np.mean(optimism >= 0.05)) / n)),
            },
            "threshold_exceedance": thresholds_res,
        }
    return {
        "scenario_id": scenario_id,
        "target_marginal_candidate_c_index": {"registry": float(target_r), "trial": float(target_t)},
        "requested_total_correlation": float(rho_total),
        "minimum_feasible_total_correlation": float(min_feasible),
        "feasibility": "FEASIBLE",
        "simulation_executed": True,
        "rho_error_registry": float(rho_err_r),
        "rho_error_trial": float(rho_err_t),
        "valid_replicates": valid_n,
        "invalid_replicates": int(n_replicates - valid_n),
        "requested_replicates": int(n_replicates),
        "achieved_marginal_candidate_quality_public": {
            "registry_c_mean": float(np.nanmean(c_r_pub_mean[valid])),
            "trial_c_mean": float(np.nanmean(c_t_pub_mean[valid])),
            "combined_c_mean": float(np.nanmean(0.5 * c_r_pub_mean[valid] + 0.5 * c_t_pub_mean[valid])),
        },
        "achieved_marginal_candidate_quality_eval": {
            "registry_c_mean": float(np.nanmean(c_r_eval_mean[valid])),
            "trial_c_mean": float(np.nanmean(c_t_eval_mean[valid])),
            "combined_c_mean": float(np.nanmean(0.5 * c_r_eval_mean[valid] + 0.5 * c_t_eval_mean[valid])),
        },
        "achieved_total_prediction_correlations": {
            "registry_public_mean": float(np.nanmean(corr_pub_r[valid])),
            "registry_public_sd": float(np.nanstd(corr_pub_r[valid], ddof=1)) if valid_n > 1 else None,
            "trial_public_mean": float(np.nanmean(corr_pub_t[valid])),
            "trial_public_sd": float(np.nanstd(corr_pub_t[valid], ddof=1)) if valid_n > 1 else None,
            "registry_eval_mean": float(np.nanmean(corr_eval_r[valid])),
            "trial_eval_mean": float(np.nanmean(corr_eval_t[valid])),
            "registry_min": float(np.nanmin(corr_pub_r[valid])) if valid_n else None,
            "registry_max": float(np.nanmax(corr_pub_r[valid])) if valid_n else None,
            "trial_min": float(np.nanmin(corr_pub_t[valid])) if valid_n else None,
            "trial_max": float(np.nanmax(corr_pub_t[valid])) if valid_n else None,
            "realized_formula_note": "Within each study total corr = w_signal + (1-w_signal)*rho_error; candidate signal a fixed, b=1.",
        },
        "by_candidate_count": by_k,
    }

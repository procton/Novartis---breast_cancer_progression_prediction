"""Multiplicity adjustments and eight-block family simulations for M27A."""

from __future__ import annotations

from typing import Any

import numpy as np
from scipy.stats import chi2

from .config import seed_for
from .cox import _prepare_risk_set, fit_cox
from .permutation import efficient_score_q_with_cache
from .power import wilson_interval
from .simulation import _cholesky_psd, _equicorr


def benjamini_hochberg(p_values: list[float] | np.ndarray, q: float = 0.10) -> dict[str, Any]:
    p = np.asarray(p_values, dtype=np.float64).reshape(-1)
    m = p.size
    order = np.argsort(p, kind="mergesort")
    ranked = p[order]
    adj = np.empty(m, dtype=np.float64)
    running = 1.0
    for i in range(m - 1, -1, -1):
        val = ranked[i] * m / float(i + 1)
        running = min(running, val)
        adj[i] = min(1.0, running)
    out = np.empty(m, dtype=np.float64)
    out[order] = adj
    return {
        "procedure": "BH",
        "threshold": float(q),
        "adjusted_p_values": [float(x) for x in out],
        "selected": [bool(x <= q) for x in out],
    }


def holm_adjust(p_values: list[float] | np.ndarray, alpha: float = 0.05) -> dict[str, Any]:
    p = np.asarray(p_values, dtype=np.float64).reshape(-1)
    m = p.size
    order = np.argsort(p, kind="mergesort")
    ranked = p[order]
    adj = np.empty(m, dtype=np.float64)
    running = 0.0
    for i in range(m):
        val = (m - i) * ranked[i]
        running = max(running, val)
        adj[i] = min(1.0, running)
    out = np.empty(m, dtype=np.float64)
    out[order] = adj
    return {
        "procedure": "Holm",
        "threshold": float(alpha),
        "adjusted_p_values": [float(x) for x in out],
        "selected": [bool(x <= alpha) for x in out],
    }


def benjamini_yekutieli(p_values: list[float] | np.ndarray, q: float = 0.10) -> dict[str, Any]:
    p = np.asarray(p_values, dtype=np.float64).reshape(-1)
    m = p.size
    c_m = float(np.sum(1.0 / np.arange(1, m + 1))) if m else 1.0
    order = np.argsort(p, kind="mergesort")
    ranked = p[order]
    adj = np.empty(m, dtype=np.float64)
    running = 1.0
    for i in range(m - 1, -1, -1):
        val = c_m * ranked[i] * m / float(i + 1)
        running = min(running, val)
        adj[i] = min(1.0, running)
    out = np.empty(m, dtype=np.float64)
    out[order] = adj
    return {
        "procedure": "BY",
        "threshold": float(q),
        "adjusted_p_values": [float(x) for x in out],
        "selected": [bool(x <= q) for x in out],
        "c_m": c_m,
    }


def apply_procedure(name: str, p_values: list[float] | np.ndarray, cfg: dict[str, Any]) -> dict[str, Any]:
    if name == "unadjusted":
        alpha = float(cfg["procedures"]["unadjusted"]["alpha"])
        sel = [bool(p <= alpha) for p in np.asarray(p_values, dtype=np.float64)]
        return {"procedure": "unadjusted", "threshold": alpha, "adjusted_p_values": [float(p) for p in p_values], "selected": sel}
    if name == "BH":
        return benjamini_hochberg(p_values, float(cfg["procedures"]["BH"]["q"]))
    if name == "Holm":
        return holm_adjust(p_values, float(cfg["procedures"]["Holm"]["alpha"]))
    if name == "BY":
        return benjamini_yekutieli(p_values, float(cfg["procedures"]["BY"]["q"]))
    raise ValueError(f"unknown procedure: {name}")


def _generate_family_dataset(
    cfg: dict[str, Any],
    params: dict[str, Any],
    scenario: dict[str, Any],
    replicate: int,
) -> dict[str, Any]:
    n = int(cfg["population"]["n"])
    m = int(cfg["multiplicity"]["family_size"])
    block_r = float(cfg["multiplicity"]["block_baseline_correlation"])
    pair_r = float(cfg["multiplicity"]["strong_dependence_block_pair_correlation"] if scenario.get("strong_dependence") else cfg["multiplicity"]["block_pair_correlation"])
    active = set(int(i) for i in scenario.get("active_blocks", []))
    redundant = set(int(i) for i in scenario.get("redundant_blocks", []))
    rng_cov = np.random.default_rng(seed_for(cfg["random_seeds"]["streams"]["covariates"], "multiplicity", scenario["id"], replicate))
    rng_time = np.random.default_rng(seed_for(cfg["random_seeds"]["streams"]["event_times"], "multiplicity", scenario["id"], replicate))
    rng_cens = np.random.default_rng(seed_for(cfg["random_seeds"]["streams"]["censoring_times"], "multiplicity", scenario["id"], replicate))
    S = rng_cov.normal(size=n)
    # Shared factor creates block-block correlation; block-specific innovations
    # carry active signals so that inactive blocks remain true nulls given S
    # even though they are correlated with active blocks.
    common = rng_cov.normal(size=n)
    idio = rng_cov.normal(size=(n, m))
    Z = block_r * S[:, None] + np.sqrt(1.0 - block_r * block_r) * (
        np.sqrt(pair_r) * common[:, None] + np.sqrt(max(0.0, 1.0 - pair_r)) * idio
    )
    if redundant:
        rng_red = np.random.default_rng(seed_for(cfg["random_seeds"]["streams"]["covariates"], "multiplicity_redundant", scenario["id"], replicate))
        red_corr = float(cfg["multiplicity"]["redundant_block_pair_correlation"])
        red_factor = rng_red.normal(size=n)
        red_idio = rng_red.normal(size=n)
        base = np.sqrt(red_corr) * red_factor + np.sqrt(max(0.0, 1.0 - red_corr)) * red_idio
        for j in sorted(redundant):
            Z[:, j] = block_r * S + np.sqrt(1.0 - block_r * block_r) * base
    g = float(cfg["multiplicity"]["active_effect_size"])
    signal = np.zeros(n)
    for j in active:
        if j not in redundant:
            signal += g * idio[:, j]
    shape = float(params["shape"])
    theta = float(params["theta"])
    scale = float(params["weibull_scale_days"])
    cens_scale = float(params["censoring_exponential_scale_days"])
    U = rng_time.random(n)
    eta = theta * S + signal
    T = scale * (-np.log(np.maximum(U, 1e-300)) / np.exp(eta)) ** (1.0 / shape)
    C = rng_cens.exponential(scale=cens_scale, size=n)
    event = (T <= C).astype(np.int8)
    time = np.maximum(1.0, np.rint(np.minimum(T, C)))
    return {
        "time": time,
        "event": event,
        "S": S,
        "Z": Z,
        "active": active,
        "redundant": redundant,
    }


def run_multiplicity_simulation(cfg: dict[str, Any], params: dict[str, Any]) -> dict[str, Any]:
    mcfg = cfg["multiplicity"]
    m = int(mcfg["family_size"])
    reps = int(mcfg["replicates"])
    procedures = ["unadjusted", "BH", "Holm", "BY"]
    scenario_outputs: dict[str, Any] = {}
    for scenario in mcfg["scenarios"]:
        sid = str(scenario["id"])
        active = set(int(i) for i in scenario.get("active_blocks", []))
        redundant = set(int(i) for i in scenario.get("redundant_blocks", []))
        per_proc: dict[str, list[dict[str, Any]]] = {p: [] for p in procedures}
        marginal_fp = np.zeros(m, dtype=int)
        for rep in range(reps):
            ds = _generate_family_dataset(cfg, params, scenario, rep)
            t = ds["time"]
            e = ds["event"]
            S = ds["S"]
            Z = ds["Z"]
            null_fit = fit_cox(t, e, S.reshape(-1, 1))
            if not null_fit.converged:
                raise RuntimeError("multiplicity null fit failed")
            beta0 = float(null_fit.beta_kept[0])
            cache = _prepare_risk_set(t, e)
            pvals = []
            for j in range(m):
                res = efficient_score_q_with_cache(S, beta0, Z[:, j : j + 1], cache)
                p = float(res["p_value"]) if res.get("p_value") is not None else 1.0
                pvals.append(p)
                if p <= 0.05 and j not in active:
                    marginal_fp[j] += 1
            for proc in procedures:
                res = apply_procedure(proc, pvals, mcfg)
                selected = set(i for i, flag in enumerate(res["selected"]) if flag)
                true_active = active
                fp = selected - true_active
                tp = selected & true_active
                fdp = float(len(fp) / len(selected)) if selected else 0.0
                per_proc[proc].append(
                    {
                        "n_selected": len(selected),
                        "n_false_positive": len(fp),
                        "n_true_positive": len(tp),
                        "fdp": fdp,
                        "any_fp": len(fp) > 0,
                        "any_active_detected": len(tp) > 0,
                        "redundant_selected": len(selected & redundant),
                        "any_redundant_declared": len(selected & redundant) > 0,
                        "any_null_block_declared": len(fp) > 0,
                    }
                )
        proc_summary = {}
        for proc in procedures:
            recs = per_proc[proc]
            n = len(recs)
            fw = sum(1 for r in recs if r["any_fp"])
            fp_total = sum(r["n_false_positive"] for r in recs)
            tp_total = sum(r["n_true_positive"] for r in recs)
            sel_total = sum(r["n_selected"] for r in recs)
            active_n = len(active)
            tpr = None
            if active_n > 0:
                tpr = tp_total / float(active_n * n)
            fdp_arr = np.asarray([r["fdp"] for r in recs], dtype=np.float64)
            fdp_expected = float(np.mean(fdp_arr)) if n else None
            fdr_ratio = float(fp_total / sel_total) if sel_total > 0 else 0.0
            fdp_sorted = np.sort(fdp_arr)
            q90 = float(np.quantile(fdp_sorted, 0.90)) if n else None
            q95 = float(np.quantile(fdp_sorted, 0.95)) if n else None
            fdr_mc_se = float(np.std(fdp_arr, ddof=1) / np.sqrt(n)) if n > 1 else None
            if fdr_mc_se is not None and fdp_expected is not None:
                fdr_ci = [max(0.0, fdp_expected - 1.959963984540054 * fdr_mc_se), min(1.0, fdp_expected + 1.959963984540054 * fdr_mc_se)]
            else:
                fdr_ci = [None, None]
            proc_summary[proc] = {
                "replicates": n,
                "empirical_fdr_expected_fdp": fdp_expected,
                "empirical_fdr_expected_fdp_mc_se": fdr_mc_se,
                "empirical_fdr_expected_fdp_normal_95ci": fdr_ci,
                "empirical_fdr_ratio_false_to_discoveries": fdr_ratio,
                "family_wise_error_rate": float(fw / n) if n else None,
                "fw_error_wilson_95ci": wilson_interval(fw, n)["wilson_95ci"],
                "true_positive_rate": tpr,
                "probability_any_active_detected": (
                    float(np.mean([r["any_active_detected"] for r in recs])) if active_n > 0 and n else None
                ),
                "probability_false_redundant_declaration": (
                    float(np.mean([r["any_redundant_declared"] for r in recs])) if redundant and n else 0.0
                ),
                "probability_any_null_block_declared": float(np.mean([r["any_null_block_declared"] for r in recs])) if n else None,
                "fdp_quantile_90": q90,
                "fdp_quantile_95": q95,
                "mean_discoveries": float(sel_total / n) if n else None,
                "mean_false_positives": float(fp_total / n) if n else None,
            }
        scenario_outputs[sid] = {
            "scenario": scenario,
            "marginal_false_positive_rate_by_block": [
                float(marginal_fp[j] / reps) if reps else None for j in range(m)
            ],
            "marginal_false_positive_rate_overall_null_blocks": None,
            "procedures": proc_summary,
        }
        null_blocks = [j for j in range(m) if j not in active]
        if null_blocks:
            scenario_outputs[sid]["marginal_false_positive_rate_overall_null_blocks"] = float(
                sum(marginal_fp[j] for j in null_blocks) / (reps * len(null_blocks))
            )
    return {
        "schema_version": "m27a-multiple-testing-v1",
        "family_size": m,
        "replicates_per_scenario": reps,
        "procedures": list(procedures),
        "marginal_p_value_source": "Nuisance-adjusted efficient score test with oracle known baseline score; valid marginal p-values by construction in this family-operating-characteristic simulation.",
        "invalid_marginal_p_values_not_repaired_by_bh": True,
        "dependence_note": "BH depends on independence/PRDS; Holm is arbitrary-dependence conservative; BY is arbitrary-dependence conservative sensitivity. Correlation/redundancy here are simulated and cannot certify real-block dependence.",
        "scenarios": scenario_outputs,
    }

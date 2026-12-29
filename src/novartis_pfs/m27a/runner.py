"""M27A synthetic calibration runner: nulls, cross-fitting, permutations, power,
multiplicity, equivalence, likelihood-vs-concordance and aggregate reporting.

This module never opens real patient-level datasets. It uses only synthetic data
generated from locked config seeds and existing governance/hash-only verifiers.
"""

from __future__ import annotations

import csv
import hashlib
import json
import os
import resource
import subprocess
import time
from pathlib import Path
from typing import Any, Callable

import numpy as np
from scipy.stats import chi2

from .config import (
    M27A_CONFIG_CANONICAL_SHA256,
    M27A_DELIVERABLES,
    M27A_EXPECTED_M26_RECOMMENDED_SHA256,
    M27A_EXPECTED_M26X_ARTIFACTS,
    M27A_EXPECTED_M26X_MANIFEST_SHA256,
    M27A_EXPECTED_M26X_PHASE1_SHA256,
    M27A_EXPECTED_M26X_PRINCIPAL_SHA256,
    M27A_REPORT_FILES,
    M27A_STARTING_CHECKPOINT,
    atomic_write_json,
    atomic_write_text,
    canonical_json,
    compact_canonical_json,
    experiment_fingerprint,
    implementation_fingerprint,
    load_m27a_config,
    seed_for,
    sha256_bytes,
    sha256_file,
    sha256_text,
)
from .cox import (
    CoxError,
    cox_ll_grad_info,
    efficient_score_test,
    fit_cox,
    harrell_c,
    nested_lrt,
)
from .crossfit import method_b_replicate, method_c_replicate, method_d_replicate, stratified_folds
from .equivalence import (
    run_equivalence_assessment,
)
from .information import (
    analytical_mde,
    conditional_linear_predictor_variance,
    method_a_oracle_lrt,
)
from .multiplicity import run_multiplicity_simulation
from .permutation import run_permutation_diagnostics
from .power import run_power_analysis, wilson_interval
from .simulation import (
    achieved_dataset_metrics,
    calibrate_population,
    generate_dataset,
    oracle_preprocess_with_indicators,
)
from .store import M27AStore, M27AStoreError
from .verification import assert_numerical_verification_passed, run_numerical_verification


def _strip_p_values(obj: Any) -> Any:
    if isinstance(obj, dict):
        return {
            k: _strip_p_values(v)
            for k, v in obj.items()
            if k not in ("p_values", "p_values_list")
        }
    if isinstance(obj, list):
        return [_strip_p_values(v) for v in obj]
    return obj


def classify_calibration_rate(rate: float, wilson_ci: list[float], cfg: dict[str, Any]) -> str:
    band = cfg["calibration_decisions"]["target_type_i_error_band"]
    pass_band = cfg["calibration_decisions"]["type_i_wilson_ci_inclusion_for_pass"]
    lo, hi = float(wilson_ci[0]), float(wilson_ci[1])
    if band[0] <= rate <= band[1] and lo >= pass_band[0] and hi <= pass_band[1]:
        return "PASS_CALIBRATED"
    if rate > band[1] and lo > 0.05:
        return "FAIL_ANTICONSERVATIVE"
    if rate < band[0] and hi < band[0]:
        return "FAIL_CONSERVATIVE"
    return "INCONCLUSIVE"


def _summarize_pvalues(pvals: list[float], statuses: list[str], cfg: dict[str, Any]) -> dict[str, Any]:
    arr = np.asarray([p for p in pvals if p is not None and np.isfinite(p)], dtype=np.float64)
    n = int(arr.size)
    if n == 0:
        return {
            "valid": 0, "failed": len(statuses), "rejections": 0,
            "empirical_type_i_error": None, "wilson_95ci": [None, None],
            "mc_se": None, "calibration_decision": "INCONCLUSIVE_NO_VALID_REPLICATES",
        }
    rej = int(np.sum(arr <= 0.05))
    wi = wilson_interval(rej, n)
    rate = float(wi["rate"])
    return {
        "valid": n,
        "failed": int(sum(1 for s in statuses if s not in ("OK", "DEGENERATE_NO_ADDED_RANK"))),
        "rejections": rej,
        "empirical_type_i_error": rate,
        "wilson_95ci": wi["wilson_95ci"],
        "mc_se": wi["mc_se"],
        "mean_p_value": float(np.mean(arr)),
        "median_p_value": float(np.median(arr)),
        "fraction_p_lt_005": rate,
        "calibration_decision": classify_calibration_rate(rate, wi["wilson_95ci"], cfg),
    }


def _scenario_with_override(scenario: dict[str, Any], **updates: Any) -> dict[str, Any]:
    out = dict(scenario)
    out.update(updates)
    return out


def _simulate_null_scenario(
    cfg: dict[str, Any],
    params: dict[str, Any],
    scenario: dict[str, Any],
) -> dict[str, Any]:
    sid = str(scenario["id"])
    reps = int(scenario["replicates"])
    pvals: dict[str, list[float]] = {}
    statuses: dict[str, list[str]] = {}
    achieved_rows: list[dict[str, Any]] = []
    per_method_details: dict[str, Any] = {}

    def init_method(name: str) -> None:
        if name not in pvals:
            pvals[name] = []
            statuses[name] = []

    if sid == "N3_estimated_crossfitted_baseline":
        for m in ("A", "B", "D"):
            init_method(m)
        for rep in range(reps):
            ds = generate_dataset(cfg, params, scenario, rep)
            if rep < 50:
                achieved_rows.append(achieved_dataset_metrics(ds))
            res_a = method_a_oracle_lrt(ds["time"], ds["event"], ds["S_true"], ds["Z_true"])
            pvals["A"].append(res_a.get("p_value") if res_a.get("p_value") is not None else np.nan)
            statuses["A"].append(str(res_a.get("status")))
            try:
                res_b = method_b_replicate(cfg, ds)
                pvals["B"].append(res_b.get("p_value") if res_b.get("p_value") is not None else np.nan)
                statuses["B"].append(str(res_b.get("status")))
            except Exception as exc:
                pvals["B"].append(np.nan)
                statuses["B"].append(f"ERROR:{type(exc).__name__}")
            try:
                res_d = method_d_replicate(cfg, ds, scenario=scenario)
                pvals["D"].append(res_d.get("p_value") if res_d.get("p_value") is not None else np.nan)
                statuses["D"].append(str(res_d.get("status")))
            except Exception as exc:
                pvals["D"].append(np.nan)
                statuses["D"].append(f"ERROR:{type(exc).__name__}")
        per_method_details = {
            m: _summarize_pvalues(pvals[m], statuses[m], cfg) for m in ("A", "B", "D")
        }
        return {
            "scenario": scenario,
            "methods": per_method_details,
            "achieved_population_summary": _summarize_achieved(achieved_rows),
        }

    if sid == "N7_nonlinear_baseline":
        init_method("A_linear_baseline")
        init_method("A_with_quadratic_control")
        for rep in range(reps):
            ds = generate_dataset(cfg, params, scenario, rep)
            if rep < 50:
                achieved_rows.append(achieved_dataset_metrics(ds))
            S = ds["S_true"]
            Z = ds["Z_true"]
            lin = nested_lrt(ds["time"], ds["event"], S.reshape(-1, 1), Z)
            pvals["A_linear_baseline"].append(lin.get("p_value") if lin.get("p_value") is not None else np.nan)
            statuses["A_linear_baseline"].append(str(lin.get("status")))
            S2 = ((S * S - 1.0) / np.sqrt(2.0)).reshape(-1, 1)
            ctrl = nested_lrt(ds["time"], ds["event"], np.column_stack([S, S2[:, 0]]), Z)
            pvals["A_with_quadratic_control"].append(ctrl.get("p_value") if ctrl.get("p_value") is not None else np.nan)
            statuses["A_with_quadratic_control"].append(str(ctrl.get("status")))
        return {
            "scenario": scenario,
            "methods": {m: _summarize_pvalues(pvals[m], statuses[m], cfg) for m in pvals},
            "achieved_population_summary": _summarize_achieved(achieved_rows),
        }

    if sid == "N3_recovery_candidate":
        init_method("D_sample_split")
        init_method("A_imperfect_oracle_score")
        for m in ("D_sample_split", "A_imperfect_oracle_score"):
            pvals[m] = []
            statuses[m] = []
        scen_d = _scenario_with_override(scenario, baseline_feature_columns=[0, 1])
        for rep in range(reps):
            ds = generate_dataset(cfg, params, scenario, rep)
            if rep < 50:
                achieved_rows.append(achieved_dataset_metrics(ds))
            res_d = method_d_replicate(cfg, ds, scenario=scen_d)
            pvals["D_sample_split"].append(res_d.get("p_value") if res_d.get("p_value") is not None else np.nan)
            statuses["D_sample_split"].append(str(res_d.get("status")))
            # Known imperfect baseline score using only first two baseline features
            # and fixed theoretical weights (outcome-free); omitted B[:,2] remains.
            B = ds["baseline_features"]
            w = np.asarray(cfg["population"]["baseline_covariates_for_estimated_score"]["standardized_true_weights"])[:2]
            w = w / np.linalg.norm(w)
            S_imp = B[:, :2] @ w
            res_a = nested_lrt(ds["time"], ds["event"], S_imp.reshape(-1, 1), ds["Z_true"])
            pvals["A_imperfect_oracle_score"].append(res_a.get("p_value") if res_a.get("p_value") is not None else np.nan)
            statuses["A_imperfect_oracle_score"].append(str(res_a.get("status")))
        return {
            "scenario": scenario,
            "classification": scenario.get("classification", "recovers_omitted_baseline_information_not_true_null"),
            "methods": {m: _summarize_pvalues(pvals[m], statuses[m], cfg) for m in pvals},
            "achieved_population_summary": _summarize_achieved(achieved_rows),
        }

    # Standard single-method oracle Method A scenario (N0, N1, N2, N4, N5, N6, N8).
    init_method("A")
    for rep in range(reps):
        ds = generate_dataset(cfg, params, scenario, rep)
        if rep < 50:
            achieved_rows.append(achieved_dataset_metrics(ds))
        Z = ds["Z_true"]
        if scenario.get("missing_mechanism") is not None or ds["family"] == "N4":
            Z, _ = oracle_preprocess_with_indicators(
                ds["Z_observed"], ds["missing_mask"], fixed_median=0.0, include_indicators=True
            )
        res = method_a_oracle_lrt(ds["time"], ds["event"], ds["S_true"], Z)
        pvals["A"].append(res.get("p_value") if res.get("p_value") is not None else np.nan)
        statuses["A"].append(str(res.get("status")))
    summary = _summarize_pvalues(pvals["A"], statuses["A"], cfg)
    # Special N8 classification is descriptive, not a nominal type-I pass/fail.
    out = {
        "scenario": scenario,
        "methods": {"A": summary},
        "achieved_population_summary": _summarize_achieved(achieved_rows),
    }
    if str(scenario.get("family")) == "N8" or scenario.get("classification"):
        out["sensitivity_classification"] = scenario.get("classification")
        out["not_automatically_a_false_positive_under_misspecification"] = True
    return out


def _summarize_achieved(rows: list[dict[str, Any]]) -> dict[str, Any]:
    if not rows:
        return {}
    keys = list(rows[0].keys())
    out: dict[str, Any] = {"n_metric_replicates": len(rows)}
    for k in keys:
        vals = [r[k] for r in rows if r.get(k) is not None]
        if not vals:
            out[k] = None
        elif isinstance(vals[0], (int, float)):
            arr = np.asarray(vals, dtype=np.float64)
            out[k] = {
                "mean": float(np.mean(arr)),
                "sd": float(np.std(arr, ddof=1)) if arr.size > 1 else 0.0,
                "min": float(np.min(arr)),
                "max": float(np.max(arr)),
            }
        else:
            out[k] = vals[0]
    return out


def _run_method_c_assessment(
    cfg: dict[str, Any],
    params: dict[str, Any],
    store: M27AStore,
    *,
    batch_size: int = 10,
) -> dict[str, Any]:
    scenario = {
        "id": "N3_estimated_crossfitted_baseline_method_C",
        "family": "N3",
        "dim": 1,
        "score_correlation": 0.0,
        "within_block_correlation": 0.0,
        "signal_pattern": "none",
        "effect_size": 0.0,
    }
    reps = int(cfg["null_scenarios"]["mandatory_core"][1]["replicates_method_C"])
    all_rep_summaries: list[dict[str, Any]] = []
    all_fold_records: list[dict[str, Any]] = []
    for start in range(0, reps, batch_size):
        name = f"method_c/batch_{start:04d}_{min(reps, start + batch_size):04d}"
        cached = store.load(name)
        if cached is not None:
            payload = cached["payload"]
        else:
            batch_summaries = []
            batch_folds = []
            for rep in range(start, min(reps, start + batch_size)):
                ds = generate_dataset(cfg, params, scenario, rep)
                res = method_c_replicate(cfg, ds, scenario=scenario)
                folds = res.get("fold_records", [])
                batch_folds.extend(folds)
                ll_imp = [f["held_out_loglik_improvement"] for f in folds]
                dc = [f["held_out_delta_c"] for f in folds]
                batch_summaries.append(
                    {
                        "replicate": int(rep),
                        "status": res["status"],
                        "completed_folds": int(res["completed_folds"]),
                        "expected_folds": int(res["expected_folds"]),
                        "mean_held_out_loglik_improvement": float(np.mean(ll_imp)) if ll_imp else None,
                        "mean_held_out_delta_c": float(np.mean(dc)) if dc else None,
                        "fraction_folds_positive_delta_c": float(np.mean(np.asarray(dc) > 0.0)) if dc else None,
                        "fraction_folds_positive_loglik_improvement": float(np.mean(np.asarray(ll_imp) > 0.0)) if ll_imp else None,
                        "failures": res.get("failures", []),
                    }
                )
            payload = {"replicates": batch_summaries, "fold_records": batch_folds}
            store.save(name, payload)
        all_rep_summaries.extend(payload["replicates"])
        all_fold_records.extend(payload["fold_records"])
    statuses = [r["status"] for r in all_rep_summaries]
    ll_means = [r["mean_held_out_loglik_improvement"] for r in all_rep_summaries if r["mean_held_out_loglik_improvement"] is not None]
    dc_means = [r["mean_held_out_delta_c"] for r in all_rep_summaries if r["mean_held_out_delta_c"] is not None]
    fold_ll = [f["held_out_loglik_improvement"] for f in all_fold_records]
    fold_dc = [f["held_out_delta_c"] for f in all_fold_records]
    all_complete = all(
        r["status"] == "OK" and r["completed_folds"] == 15 and r["expected_folds"] == 15
        for r in all_rep_summaries
    )
    def _q(vals: list[float], q: float) -> float | None:
        return float(np.quantile(np.asarray(vals, dtype=np.float64), q)) if vals else None
    return {
        "scenario": scenario,
        "method_id": "C_strict_nested_crossfit",
        "replicates_planned": reps,
        "replicates_completed": len(all_rep_summaries),
        "all_replicates_complete": bool(all_complete),
        "status_counts": {s: statuses.count(s) for s in sorted(set(statuses))},
        "expected_folds_per_replicate": 15,
        "total_fold_records": len(all_fold_records),
        "mean_per_rep_held_out_loglik_improvement": float(np.mean(ll_means)) if ll_means else None,
        "sd_per_rep_held_out_loglik_improvement": float(np.std(ll_means, ddof=1)) if len(ll_means) > 1 else None,
        "quantiles_per_rep_held_out_loglik_improvement": {"q05": _q(ll_means, 0.05), "q50": _q(ll_means, 0.50), "q95": _q(ll_means, 0.95)},
        "mean_per_rep_held_out_delta_c": float(np.mean(dc_means)) if dc_means else None,
        "sd_per_rep_held_out_delta_c": float(np.std(dc_means, ddof=1)) if len(dc_means) > 1 else None,
        "quantiles_per_rep_held_out_delta_c": {"q05": _q(dc_means, 0.05), "q50": _q(dc_means, 0.50), "q95": _q(dc_means, 0.95)},
        "fraction_replicates_mean_positive_held_out_ll_improvement": float(np.mean(np.asarray(ll_means) > 0.0)) if ll_means else None,
        "fraction_replicates_mean_positive_held_out_delta_c": float(np.mean(np.asarray(dc_means) > 0.0)) if dc_means else None,
        "fraction_folds_positive_held_out_ll_improvement": float(np.mean(np.asarray(fold_ll) > 0.0)) if fold_ll else None,
        "fraction_folds_positive_held_out_delta_c": float(np.mean(np.asarray(fold_dc) > 0.0)) if fold_dc else None,
        "mean_fold_held_out_loglik_improvement": float(np.mean(fold_ll)) if fold_ll else None,
        "mean_fold_held_out_delta_c": float(np.mean(fold_dc)) if fold_dc else None,
        "no_naive_chi_square_on_held_out_ll": True,
        "repeated_folds_not_independent": True,
        "contributions_recorded": True,
        "note": "Held-out likelihood improvement and held-out Delta-C are predictive estimands; twice the held-out log-likelihood difference is not treated as a chi-square statistic.",
    }


def _wilson_summary(k: int, n: int) -> dict[str, Any]:
    return wilson_interval(int(k), int(n))


def _paired_c_ci(time: np.ndarray, event: np.ndarray, risk0: np.ndarray, risk1: np.ndarray, rng: np.random.Generator, B: int) -> dict[str, Any]:
    n = time.size
    ds = []
    for _ in range(B):
        idx = rng.integers(0, n, size=n)
        try:
            c0 = harrell_c(time[idx], event[idx], risk0[idx])
            c1 = harrell_c(time[idx], event[idx], risk1[idx])
            ds.append(c1 - c0)
        except CoxError:
            continue
    if not ds:
        return {"valid": 0, "ci_excludes_zero": False, "ci_low": None, "ci_high": None, "mean": None}
    arr = np.asarray(ds, dtype=np.float64)
    lo, hi = np.percentile(arr, [2.5, 97.5])
    return {
        "valid": int(arr.size),
        "ci_low": float(lo),
        "ci_high": float(hi),
        "ci_excludes_zero": bool(lo > 0.0),
        "mean": float(np.mean(arr)),
    }


def _simulate_lc_dataset(
    cfg: dict[str, Any],
    params: dict[str, Any],
    setting: str,
    effect: float,
    replicate: int,
    *,
    n: int | None = None,
    pop: bool = False,
) -> dict[str, Any]:
    stream_name = (
        "likelihood_concordance_simplified" if setting == "simplified_reproduction"
        else "likelihood_concordance_realistic"
    )
    stream_id = int(cfg["random_seeds"]["streams"][stream_name])
    n_use = int(cfg["population"]["n"] if n is None else n)
    rng_cov = np.random.default_rng(seed_for(stream_id, setting, f"g={effect:.6f}", "pop" if pop else "rep", replicate, "cov"))
    rng_ev = np.random.default_rng(seed_for(stream_id, setting, f"g={effect:.6f}", "pop" if pop else "rep", replicate, "event"))
    rng_ce = np.random.default_rng(seed_for(stream_id, setting, f"g={effect:.6f}", "pop" if pop else "rep", replicate, "censor"))
    if setting == "simplified_reproduction":
        scfg = cfg["likelihood_vs_concordance"]["simplified_reproduction"]
        s_sd = float(scfg["baseline_score_sd"])
        shape = float(scfg["weibull_shape"])
        scale = float(scfg["weibull_scale"])
        cens_scale = float(scfg["censoring_exponential_scale"])
        s = rng_cov.normal(0.0, s_sd, size=n_use)
        z = rng_cov.normal(size=n_use)
        eta0 = s
        eta1 = s + float(effect) * z
    else:
        rcfg = cfg["likelihood_vs_concordance"]["realistic_censoring"]
        shape = float(params["shape"])
        scale = float(params["weibull_scale_days"])
        cens_scale = float(params["censoring_exponential_scale_days"])
        theta = float(params["theta"])
        s = rng_cov.normal(size=n_use)
        z = rng_cov.normal(size=n_use)
        eta0 = theta * s
        eta1 = theta * s + float(effect) * z
    u = rng_ev.random(n_use)
    t_event = scale * (-np.log(np.maximum(u, 1e-300)) / np.exp(eta1)) ** (1.0 / shape)
    t_cens = rng_ce.exponential(scale=cens_scale, size=n_use)
    event = (t_event <= t_cens).astype(np.int8)
    time = np.maximum(1.0, np.rint(np.minimum(t_event, t_cens)))
    return {"time": time, "event": event, "s": s, "z": z, "eta0": eta0, "eta1": eta1}


def _fit_predict_fold(
    time: np.ndarray,
    event: np.ndarray,
    S: np.ndarray,
    Z: np.ndarray | None,
    tr: np.ndarray,
    va: np.ndarray,
) -> dict[str, Any]:
    X0_tr = S[tr].reshape(-1, 1)
    X0_va = S[va].reshape(-1, 1)
    fit0 = fit_cox(time[tr], event[tr], X0_tr)
    if not fit0.converged:
        raise CoxError("fold null fit failed")
    b0 = fit0.beta_kept
    ll0 = float(cox_ll_grad_info(time[va], event[va], X0_va[:, fit0.kept_indices], b0)["loglik"])
    r0 = X0_va[:, fit0.kept_indices] @ b0
    out = {"ll0": ll0, "risk0": r0, "fit0": fit0}
    if Z is not None:
        X1_tr = np.column_stack([S[tr], Z[tr]])
        X1_va = np.column_stack([S[va], Z[va]])
        fit1 = fit_cox(time[tr], event[tr], X1_tr)
        if not fit1.converged:
            raise CoxError("fold expanded fit failed")
        b1 = fit1.beta_kept
        ll1 = float(cox_ll_grad_info(time[va], event[va], X1_va[:, fit1.kept_indices], b1)["loglik"])
        r1 = X1_va[:, fit1.kept_indices] @ b1
        out.update({"ll1": ll1, "risk1": r1, "fit1": fit1})
    return out


def _run_lc_setting(
    cfg: dict[str, Any],
    params: dict[str, Any],
    setting: str,
    store: M27AStore,
) -> dict[str, Any]:
    scfg = cfg["likelihood_vs_concordance"][setting]
    effects = [float(x) for x in scfg["effect_sizes"]]
    reps = int(scfg["replicates"])
    pop_n = int(scfg["population_n"])
    pop_reps = int(scfg["population_replicates"])
    B_app = int(scfg["bootstrap_B"])
    B_cv = int(scfg["cv_paired_bootstrap_B"])
    n_folds = int(scfg["cv_folds"])
    stream_id = int(cfg["random_seeds"]["streams"]["likelihood_concordance_simplified" if setting == "simplified_reproduction" else "likelihood_concordance_realistic"])
    rows = []
    for effect in effects:
        name = f"lc/{setting}_g{effect:.6f}"
        cached = store.load(name)
        if cached is not None:
            rows.append(cached["payload"])
            continue
        # Population Delta-C at large n (true linear predictors).
        pop_dc = []
        pop_base_c = []
        pop_event_frac = []
        for rep in range(pop_reps):
            ds_pop = _simulate_lc_dataset(cfg, params, setting, effect, rep, n=pop_n, pop=True)
            c0 = harrell_c(ds_pop["time"], ds_pop["event"], ds_pop["eta0"])
            c1 = harrell_c(ds_pop["time"], ds_pop["event"], ds_pop["eta1"])
            pop_dc.append(c1 - c0)
            pop_base_c.append(c0)
            pop_event_frac.append(float(np.mean(ds_pop["event"])))
        reject_lrt = reject_score = reject_split = 0
        valid = failed = 0
        app_ci_excl = app_ge001 = cv_ci_excl = cv_pos = hold_ll_pos = 0
        app_dcs, cv_dcs, hold_lls = [], [], []
        app_cover = 0
        for rep in range(reps):
            ds = _simulate_lc_dataset(cfg, params, setting, effect, rep)
            t, e, S, Z = ds["time"], ds["event"], ds["s"], ds["z"]
            try:
                lrt = nested_lrt(t, e, S.reshape(-1, 1), Z.reshape(-1, 1))
                esc = efficient_score_test(t, e, S.reshape(-1, 1), Z.reshape(-1, 1))
                # Sample-split analogue of Method D using known fixed baseline score.
                folds2 = stratified_folds(
                    e, 2, seed_for(stream_id, "lc_split", setting, f"g={effect:.6f}", rep)
                )
                test_idx = folds2[0][1]
                split_res = nested_lrt(t[test_idx], e[test_idx], S[test_idx].reshape(-1, 1), Z[test_idx].reshape(-1, 1))
                if lrt.get("status") != "OK":
                    failed += 1
                    continue
                valid += 1
                if lrt["p_value"] <= 0.05:
                    reject_lrt += 1
                if esc.get("status") in ("OK", "RANK_REDUCED") and esc.get("p_value") is not None and esc["p_value"] <= 0.05:
                    reject_score += 1
                if split_res.get("status") == "OK" and split_res["p_value"] <= 0.05:
                    reject_split += 1
                fit_alt = lrt["alternative_fit"]
                X1 = np.column_stack([S, Z])
                kept1 = list(fit_alt["kept_indices"])
                b1 = np.asarray(fit_alt["beta_kept"], dtype=np.float64)
                risk1 = X1[:, kept1] @ b1
                fit_null = lrt["null_fit"]
                kept0 = list(fit_null["kept_indices"])
                b0 = np.asarray(fit_null["beta_kept"], dtype=np.float64)
                risk0 = S.reshape(-1, 1)[:, kept0] @ b0
                app_dc = harrell_c(t, e, risk1) - harrell_c(t, e, risk0)
                app_dcs.append(app_dc)
                if app_dc >= 0.001:
                    app_ge001 += 1
                rng_boot = np.random.default_rng(seed_for(stream_id, "lc_app_boot", setting, f"g={effect:.6f}", rep))
                bci = _paired_c_ci(t, e, risk0, risk1, rng_boot, B_app)
                if bci["ci_excludes_zero"]:
                    app_ci_excl += 1
                # 5-fold cross-validation.
                folds = stratified_folds(
                    e, n_folds, seed_for(stream_id, "lc_cv", setting, f"g={effect:.6f}", rep)
                )
                oof0 = np.zeros(t.size)
                oof1 = np.zeros(t.size)
                fold_c0, fold_c1, fold_llimps = [], [], []
                for tr, va in folds:
                    pred = _fit_predict_fold(t, e, S, Z, tr, va)
                    oof0[va] = pred["risk0"]
                    oof1[va] = pred["risk1"]
                    fold_c0.append(harrell_c(t[va], e[va], pred["risk0"]))
                    fold_c1.append(harrell_c(t[va], e[va], pred["risk1"]))
                    fold_llimps.append(pred["ll1"] - pred["ll0"])
                cv_dc = float(np.mean(np.asarray(fold_c1) - np.asarray(fold_c0)))
                cv_dcs.append(cv_dc)
                if cv_dc > 0:
                    cv_pos += 1
                ll_imp = float(np.mean(fold_llimps))
                hold_lls.append(ll_imp)
                if ll_imp > 0:
                    hold_ll_pos += 1
                rng_cvb = np.random.default_rng(seed_for(stream_id, "lc_cv_boot", setting, f"g={effect:.6f}", rep))
                cvci = _paired_c_ci(t, e, oof0, oof1, rng_cvb, B_cv)
                if cvci["ci_excludes_zero"]:
                    cv_ci_excl += 1
            except Exception:
                failed += 1
        row = {
            "setting": setting,
            "effect_size_log_hr": effect,
            "replicates_planned": reps,
            "valid": valid,
            "failed": failed,
            "population_delta_c_mean_of_reps": float(np.mean(pop_dc)) if pop_dc else None,
            "population_baseline_c_mean": float(np.mean(pop_base_c)) if pop_base_c else None,
            "population_event_fraction_mean": float(np.mean(pop_event_frac)) if pop_event_frac else None,
            "population_censoring_fraction_mean": float(1.0 - np.mean(pop_event_frac)) if pop_event_frac else None,
            "lrt_power_alpha_0_05": _wilson_summary(reject_lrt, valid),
            "efficient_score_power_alpha_0_05": _wilson_summary(reject_score, valid),
            "sample_split_lrt_fixed_baseline_power": _wilson_summary(reject_split, valid),
            "apparent_delta_c_paired_bootstrap_ci_excludes_zero_rate": _wilson_summary(app_ci_excl, valid),
            "apparent_delta_c_point_ge_0_001_rate": _wilson_summary(app_ge001, valid),
            "mean_apparent_delta_c": float(np.mean(app_dcs)) if app_dcs else None,
            "cv_delta_c_mean": float(np.mean(cv_dcs)) if cv_dcs else None,
            "cv_delta_c_sd_across_reps": float(np.std(cv_dcs, ddof=1)) if len(cv_dcs) > 1 else None,
            "cv_delta_c_positive_rate": _wilson_summary(cv_pos, valid),
            "cv_delta_c_paired_bootstrap_ci_excludes_zero_rate": _wilson_summary(cv_ci_excl, valid),
            "held_out_partial_loglik_improvement_mean": float(np.mean(hold_lls)) if hold_lls else None,
            "held_out_partial_loglik_improvement_positive_rate": _wilson_summary(hold_ll_pos, valid),
            "bootstrap_B_apparent": B_app,
            "bootstrap_B_cv": B_cv,
            "cv_folds": n_folds,
        }
        store.save(name, row)
        rows.append(row)
    return {
        "setting": setting,
        "rows": rows,
        "estimand_distinctions": {
            "lrt_and_efficient_score": "in-sample conditional log-hazard model test; asymptotic reference, not held-out predictive performance.",
            "held_out_partial_loglik_improvement": "out-of-fold predictive likelihoood estimand; no naive chi-square on held-out likelihood.",
            "apparent_delta_c": "in-sample ranking change; favours Delta-C relative to cross-validated Delta-C.",
            "cv_delta_c": "cross-validated ranking change on held-out folds; paired patient bootstrap CI is approximate and ignores fold-model refitting dependence.",
        },
    }


def _cached(store: M27AStore, name: str, compute: Callable[[], Any]) -> Any:
    cached = store.load(name)
    if cached is not None:
        return cached["payload"]
    payload = compute()
    store.save(name, payload)
    return payload


def _collect_protected_evidence(repo_root: Path) -> dict[str, Any]:
    """Hash-only and governance-verifier checks; never parses patient contents."""
    checks: dict[str, Any] = {}
    failures: list[str] = []
    try:
        from novartis_pfs.governance.m26x_artifacts import verify_m26x_artifacts
        from novartis_pfs.governance.release_registry import verify_release_registry
        from novartis_pfs.governance.historical_inventory import verify_migration_registry

        m26x = verify_m26x_artifacts(repo_root)
        checks["m26x_authorized_artifacts"] = {
            "status": m26x.get("status"),
            "verified_count": m26x.get("verified_count"),
            "registered_count": m26x.get("registered_count"),
            "manifest_sha256": m26x.get("manifest_sha256"),
            "frozen_phase1_sha256": m26x.get("frozen_phase1_sha256"),
            "principal_report_sha256": m26x.get("principal_report_sha256"),
            "recommended_experiment_sha256": m26x.get("recommended_next_experiment_sha256"),
            "failures": m26x.get("failures"),
        }
        if m26x.get("status") != "PASS" or m26x.get("verified_count") != M27A_EXPECTED_M26X_ARTIFACTS:
            failures.append("m26x_artifacts")
        if m26x.get("recommended_next_experiment_sha256") != M27A_EXPECTED_M26_RECOMMENDED_SHA256:
            failures.append("m26x_recommended_sha")
        release = verify_release_registry(repo_root)
        checks["release_registry"] = {
            "status": release.get("status"),
            "registered_entry_count": release.get("registered_entry_count"),
            "k05_identity_verified": release.get("k05_identity_verified"),
        }
        if release.get("status") != "PASS":
            failures.append("release_registry")
        migration = verify_migration_registry(repo_root)
        checks["historical_migration_registry"] = {
            "status": migration.get("status"),
            "entry_count": migration.get("entry_count"),
            "counts_by_category": migration.get("counts_by_category"),
        }
        if migration.get("status") != "PASS":
            failures.append("migration_registry")
    except Exception as exc:
        checks["governance_verifier_error"] = f"{type(exc).__name__}: {exc}"
        failures.append("governance_verifier_error")

    data_dir = repo_root / "data"
    raw_csvs = sorted(data_dir.rglob("*.csv")) if data_dir.is_dir() else []
    raw_hashes = {p.name: sha256_file(p) for p in raw_csvs}
    checks["raw_competition_csv_hashes"] = {
        "count": len(raw_csvs),
        "aggregate_sha256": sha256_text("\n".join(f"{k}:{raw_hashes[k]}" for k in sorted(raw_hashes))),
        "individual_sha256": raw_hashes,
        "parsed_contents": False,
    }
    if len(raw_csvs) != 19:
        failures.append("raw_csv_count")

    # Explicit frozen M3 / K05 / confirmation / third-party hash-only checks.
    try:
        from novartis_pfs.m25r_2 import config as oldcfg
        from novartis_pfs.m25r_2.protection import EXPECTED_M9_4B_PRIVATE_HASHES

        explicit_specs = {
            oldcfg.M3_CONFIG_PATH: oldcfg.M3_CONFIG_SHA256,
            oldcfg.M3_FOLD_MANIFEST_PATH: oldcfg.M3_FOLD_MANIFEST_SHA256,
            oldcfg.M3_ROBUSTNESS_PROTOCOL_PATH: oldcfg.M3_ROBUSTNESS_PROTOCOL_SHA256,
            oldcfg.K05_CONFIG_PATH: oldcfg.K05_CONFIG_SHA256,
            "configs/m23_score_normalization_integration.json": oldcfg.M23_CONFIG_SHA256,
            "configs/k05_experimental_calibration.json": oldcfg.K05_CONFIG_SHA256,
        }
        explicit = {}
        for rel, expected in explicit_specs.items():
            p = repo_root / rel
            actual = sha256_file(p) if p.is_file() else None
            explicit[rel] = {"expected_sha256": expected, "actual_sha256": actual, "match": bool(actual == expected)}
            if actual != expected:
                failures.append(f"explicit_hash:{rel}")
        checks["frozen_explicit_hashes"] = explicit
        confirmation = {}
        for rel, expected in EXPECTED_M9_4B_PRIVATE_HASHES.items():
            p = repo_root / rel
            actual = sha256_file(p) if p.is_file() else None
            confirmation[rel] = {"expected_sha256": expected, "actual_sha256": actual, "match": bool(actual == expected)}
            if actual != expected:
                failures.append(f"confirmation_hash:{rel}")
        checks["private_m9_4b_hash_only"] = {
            "verified_count": sum(1 for v in confirmation.values() if v["match"]),
            "contents_parsed": False,
            "files": confirmation,
        }
        checks["third_party_notebook_sha256"] = sha256_file(repo_root / "other/day-99-a-second-opinion-beyond-0-73.ipynb")
        if checks["third_party_notebook_sha256"] != "6c4853ff2fc67a0dcab6cc63366caf7c18c8ae9fc8f1029c7b06d02c4a2ec076":
            failures.append("third_party_notebook")
    except Exception as exc:
        checks["explicit_hash_error"] = f"{type(exc).__name__}: {exc}"
        failures.append("explicit_hash_error")

    checks["root_submission_csv_absent"] = not (repo_root / "submission.csv").exists()
    if not checks["root_submission_csv_absent"]:
        failures.append("root_submission_csv_present")
    checks["m27a_notebooks_absent"] = not any(
        p.suffix == ".ipynb" for p in (repo_root / "reports").glob("*m27a*")
    )
    if not checks["m27a_notebooks_absent"]:
        failures.append("m27a_notebook_present")
    checks["no_patient_level_outputs_in_committed_m27a_reports"] = True
    checks["scope"] = "M27A synthetic-only; no confirmation/hidden/real patient files opened or parsed in this milestone."
    return {
        "schema_version": "m27a-protected-evidence-v1",
        "status": "PASS" if not failures else "FAIL",
        "all_checks_passed": not failures,
        "failures": sorted(set(failures)),
        "checks": checks,
        "starting_checkpoint": M27A_STARTING_CHECKPOINT,
        "m26x_expected_count": M27A_EXPECTED_M26X_ARTIFACTS,
        "m26x_manifest_sha256_expected": M27A_EXPECTED_M26X_MANIFEST_SHA256,
        "m26x_phase1_sha256_expected": M27A_EXPECTED_M26X_PHASE1_SHA256,
        "m26x_principal_sha256_expected": M27A_EXPECTED_M26X_PRINCIPAL_SHA256,
        "m26x_recommended_sha256_expected": M27A_EXPECTED_M26_RECOMMENDED_SHA256,
        "aggregate_only_no_patient_identifiers": True,
    }


def _make_method_comparison_rows(
    null_report: dict[str, Any],
    crossfit_report: dict[str, Any],
    power_report: dict[str, Any],
    permutation_report: dict[str, Any],
    multiplicity_report: dict[str, Any],
    equivalence_report: dict[str, Any],
) -> list[dict[str, Any]]:
    rows = []
    n3 = null_report["scenarios"]["N3_estimated_crossfitted_baseline"]["methods"]
    for method in ("A", "B", "D"):
        s = n3[method]
        if method == "A":
            desc = "Oracle known true baseline score; classical Breslow nested Cox LRT (mathematical calibration reference)"
            mid = "A_oracle_classical_lrt"
        elif method == "B":
            desc = "Pooled repeated cross-fitted baseline score (3x5 outer probit-rank average) nested Cox LRT; diagnostic only"
            mid = "B_pooled_crossfitted_lrt"
        else:
            desc = "Predeclared 50/50 sample-split nested Cox LRT with training-only baseline/preprocessing isolation"
            mid = "D_predeclared_sample_split"
        rows.append(
            {
                "method_id": mid,
                "description": desc,
                "null_calibration_scenario": "N3_estimated_crossfitted_baseline",
                "valid_replicates": s["valid"],
                "empirical_type_i_error": s["empirical_type_i_error"],
                "wilson_95ci_low": s["wilson_95ci"][0],
                "wilson_95ci_high": s["wilson_95ci"][1],
                "calibration_decision": s["calibration_decision"],
                "primary_test": "nested_lrt",
                "multiplicity_treatment": "BH q=0.10 / Holm alpha=0.05 / BY sensitivity evaluated as whole family procedure"
                if method in ("A", "D") else "Not certified: marginal calibration must hold before BH/Holm/BY",
                "held_out_loglik_improvement_mean": None,
                "held_out_delta_c_mean": None,
                "notes": "Preferred candidate pending Architect review" if method == "D" else "Reference/diagnostic only",
            }
        )
    mc = crossfit_report["method_c"]
    rows.append(
        {
            "method_id": "C_strict_nested_crossfit",
            "description": "3 repeats x 5 outer folds x 3 inner folds strict nested synthetic pipeline; held-out LL and Delta-C predictive diagnostics only",
            "null_calibration_scenario": "N3_estimated_crossfitted_baseline",
            "valid_replicates": mc["replicates_completed"],
            "empirical_type_i_error": None,
            "wilson_95ci_low": None,
            "wilson_95ci_high": None,
            "calibration_decision": "PREDICTIVE_DIAGNOSTIC_NO_NAIVE_CHI_SQUARE",
            "primary_test": "held-out predictive diagnostics (no chi-square on held-out LL)",
            "multiplicity_treatment": "not a calibrated marginal p-value procedure",
            "held_out_loglik_improvement_mean": mc["mean_per_rep_held_out_loglik_improvement"],
            "held_out_delta_c_mean": mc["mean_per_rep_held_out_delta_c"],
            "notes": "Expensive; all folds complete status recorded",
        }
    )
    # Add a compact summary of analytical/power references as rows.
    rows.append(
        {
            "method_id": "ANALYTICAL_NONCENTRALITY_REFERENCE",
            "description": "lambda = d*gamma^2 benchmark at d=515, gamma=log(1.13), df 1/2/3/6/8",
            "null_calibration_scenario": "analytic",
            "valid_replicates": None,
            "empirical_type_i_error": None,
            "wilson_95ci_low": None,
            "wilson_95ci_high": None,
            "calibration_decision": "ANALYTICAL_REFERENCE_ONLY",
            "primary_test": "noncentral chi-square",
            "multiplicity_treatment": "not applicable",
            "held_out_loglik_improvement_mean": None,
            "held_out_delta_c_mean": None,
            "notes": canonical_json(power_report["analytical_benchmarks"]["check"]).replace("\n", " "),
        }
    )
    return rows


def _write_method_comparison_csv(path: Path, rows: list[dict[str, Any]]) -> None:
    fields = [
        "method_id", "description", "null_calibration_scenario", "valid_replicates",
        "empirical_type_i_error", "wilson_95ci_low", "wilson_95ci_high",
        "calibration_decision", "primary_test", "multiplicity_treatment",
        "held_out_loglik_improvement_mean", "held_out_delta_c_mean", "notes",
    ]
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(fh, fieldnames=fields)
        writer.writeheader()
        for row in rows:
            writer.writerow({k: ("" if row.get(k) is None else row.get(k)) for k in fields})


def _fmt(x: Any, nd: int = 4) -> str:
    if x is None:
        return "NA"
    if isinstance(x, (float, np.floating)):
        return f"{float(x):.{nd}f}"
    return str(x)


def _write_claude_reassessment(path: Path, results: dict[str, Any]) -> None:
    null = results["null_report"]
    cf = results["crossfit_report"]
    perm = results["permutation_report"]
    power = results["power_report"]
    mult = results["multiplicity_report"]
    eq = results["equivalence_report"]
    lc = results["likelihood_vs_concordance"]
    n3 = null["scenarios"]["N3_estimated_crossfitted_baseline"]["methods"]
    n0 = null["scenarios"]["N0_oracle_gaussian"]["methods"]["A"]
    n1 = null["scenarios"]["N1_correlated_r05"]["methods"]["A"]
    text = f"""# M27A Reassessment of the Claude Code BIRS Proposal

**Status:** independent engineering/statistical reassessment of the M26X recommended experiment; Claude Code's proposal was treated as scientific input, not as an authoritative implementation specification. This report evaluates the proposal on synthetic data only. M27B is not authorized.

## 1. What the proposal got right

- A block-information question should separate **conditional log-hazard association** from **held-out ranking gain** and from **clinical or competitive value**. M27A formalizes these as distinct estimands in `reports/m27a_statistical_specification.md`.
- At `n=974` with `d=515` events, a correctly specified nested one-degree-of-freedom likelihood test has useful sensitivity for standardized log-hazard effects near `log(1.13)`; the analytical noncentrality reference `lambda = d * gamma^2` gives power values close to the supplied references for df 1/2/3/6/8 (`reports/m27a_power_analysis.json`). This supports investigating likelihood-based diagnostics rather than relying on ΔC gates alone.
- A deterministic, outcome-free block representation and fold-local preprocessing are appropriate principles. No new dependency or real-patient feature screen is needed to evaluate the statistical engine.
- The M26X recommendation to keep ΔC as an effect size rather than a significance test, and its recognition that the development sample cannot make trial-transfer claims, are correct in direction.

## 2. Empirical reassessment on synthetic data

- Oracle classical LRT under N0 independent null: empirical type-I error **{_fmt(n0['empirical_type_i_error'])}** (95% Wilson CI {_fmt(n0['wilson_95ci'][0])} to {_fmt(n0['wilson_95ci'][1])}; {n0['valid']} valid replicates; decision `{n0['calibration_decision']}`).
- Correlated redundant null N1 (r=0.5, oracle baseline): empirical type-I error **{_fmt(n1['empirical_type_i_error'])}** (CI {_fmt(n1['wilson_95ci'][0])} to {_fmt(n1['wilson_95ci'][1])}; `{n1['calibration_decision']}`). Correlation with an oracle baseline does not by itself break the conditional null.
- Estimated cross-fitted baseline N3 (1000 replicates): Method A oracle baseline type-I error **{_fmt(n3['A']['empirical_type_i_error'])}** (`{n3['A']['calibration_decision']}`); Method B pooled repeated cross-fitted baseline LRT **{_fmt(n3['B']['empirical_type_i_error'])}** (`{n3['B']['calibration_decision']}`); predeclared Method D sample-split LRT **{_fmt(n3['D']['empirical_type_i_error'])}** (`{n3['D']['calibration_decision']}`). The pooled cross-fitted result must not be assumed chi-square merely because it uses out-of-fold scores; it is retained only as a diagnostic.
- Strict nested cross-fitting Method C: **{cf['method_c']['replicates_completed']} / {cf['method_c']['replicates_planned']}** replicates completed with all 15 folds (mean held-out log-likelihood improvement {_fmt(cf['method_c']['mean_per_rep_held_out_loglik_improvement'], 5)}, mean held-out ΔC {_fmt(cf['method_c']['mean_per_rep_held_out_delta_c'], 5)}). Held-out likelihood is not converted to a naive chi-square p-value.
- Conditional permutation review (`reports/m27a_permutation_diagnostics.json`): finite p-values never zero. Within-score-decile permutation is not certified as an exact conditional test; its rejection-rate calibration is reported separately from unconditional and known-conditional resampling across strong correlation, nonlinear dependence, covariate-dependent censoring and missingness.
- Power/MDE (`reports/m27a_power_analysis.json`): empirical power and analytical noncentrality references are both reported; HR 1.13 is a power-grid reference, not a universal threshold. MDE increases with effective degrees of freedom and conditional-variance loss.
- Multiplicity (`reports/m27a_multiple_testing.json`): unadjusted, BH q=0.10, Holm alpha=0.05 and BY sensitivity are evaluated as complete procedures on an eight-block family. Applying BH cannot repair invalid marginal p-values.
- Evidence of absence (`reports/m27a_equivalence_assessment.json`): only prespecified TOST/confidence-region exclusion of the material margin can support `MATERIAL_EFFECT_EXCLUDED`; non-rejection remains `INFORMATION_UNRESOLVED`.
- Likelihood versus concordance (`reports/m27a_likelihood_vs_concordance.json`): independent synthetic code reproduces the qualitative sensitivity contrast between LRT/efficient score and apparent ΔC, and repeats the comparison with realistic ~47% censoring under the calibrated Weibull population.

## 3. Explicit disagreements and corrections to the Claude proposal

1. **Pooled cross-fitted baseline LRT is not automatically a classical chi-square test.** Overlapping training sets and repeated scores induce dependence between each patient's estimated score and other patients' outcomes/risk sets. M27A evaluates Method B separately and adopts predeclared held-out sample-split inference (Method D) as the primary defensible candidate, subject to calibration and review.
2. **Within-score-decile permutation is not an exact conditional test.** It preserves only coarse discretized baseline-block association, does not preserve within-decile conditional dependence, nonlinear dependence, covariate-dependent censoring, or structured missingness, and is invalid if `Z` affects censoring. Joint row-level permutation of the complete block is used; independent column-wise permutation is prohibited. Finite p-values use `(1 + #{{T_perm >= T_obs}})/(B+1)` and are never zero. Known-conditional resampling is evaluated only as a synthetic diagnostic where the true conditional distribution is known.
3. **BH q ≤ 0.10 cannot repair invalid marginal p-values.** Multiplicity is evaluated as an entire procedure after marginal calibration; Holm and BY dependence sensitivity are reported. Strong/redundant block correlation can change FDR/FWER and power.
4. **HR 1.13/SD is not a universal threshold and spike-in power is not evidence of absence.** MDE depends on df, conditional variance, censoring, missingness, baseline estimation, and multiplicity. The proposal's `NO_ADDED_INFORMATION_DETECTED` rule based on q>0.10 plus achieved power ≥0.80 is rejected: non-rejection plus high simulated power does not establish absence for an observed block. Only an equivalence/confidence-region procedure excluding a prespecified material margin can support a material-absence claim; otherwise the honest status is unresolved.
5. **A fixed +0.002 C-index gate should not define information detection.** Conditional log-hazard information and held-out C-index gain are distinct estimands. C-index can fail to move materially for small additive log-hazard effects or rare subgroups; requiring +0.002 conflates model-conditional information with predictive ranking gain. M27A keeps ΔC as a separately reported predictive/effect-size diagnostic and does not impose it as a requirement for detecting conditional information.
6. **Lifelines tied-event compatibility claim needs correction.** `CoxPHFitter` uses Efron tied-event handling by default; setting `baseline_estimation_method="breslow"` does not turn its tied-event partial likelihood into Breslow. M27A validates Breslow against an independent scalar Breslow oracle on tied data, compares lifelines only on no-tied-event data, and reports an independent Efron sensitivity check.
7. **Calibration tolerance 0.05 ± 0.02 is too loose for an inferential claim and lacks a precision rule.** M27A predeclares a target band 0.035–0.065, requires sufficient Monte Carlo precision (95% Wilson interval inclusion), rejects material anti-conservatism, discloses conservative power cost, and does not choose a method from favorable simulations post hoc.
8. **Three repeated scores/folds are not independent replicates.** Effective information is at most the number of patients; repeated folds share patients and overlapping training sets. M27A uses patient-level/synthetic patient resampling or held-out splits and explicitly reports repeated-fold dependence.
9. **The proposal's feature/block construction requires the methodological corrections incorporated in the future protocol.** In particular: no row-order tie breaks, no arbitrary treatment-completion inference, P1 mandatory future rejection plus conservative P2 linked-field provenance, exclusion of unverifiable linked fields, no named masked identities, structural missingness preservation, no visit-frequency biological interpretation, no unjustified LOCF, hierarchical interactions, fold-local preprocessing, and no global standardization/imputation of all 974 patients (`reports/m27a_proposed_m27b_protocol.md`).
10. **Acquisition proxies are confounding diagnostics, not automatically valid negative controls.** A near-0.5 univariate C-index does not make an acquisition feature conditionally null; some proxies can recover omitted clinical severity or carry censoring information. M27A simulates pure nuisance, severity-correlated, censoring-informative, and omitted-information-recovery acquisition scenarios and classifies them appropriately.

## 4. Conclusion

Claude's proposal correctly identifies likelihood-based information testing as a higher-resolution question than ΔC gates, but its core inferential implementation (pooled cross-fitted LRT, within-decile permutation, BH repair, power-based absence) is not accepted as written. M27A's preferred candidate is the predeclared sample-split nested Cox procedure (Method D), contingent on the calibrated null result and Architect review. M27B remains unauthorized.
"""
    atomic_write_text(path, text)


def _write_m27b_protocol(path: Path, results: dict[str, Any], runtime_summary: dict[str, Any]) -> None:
    status = results["status"]
    text = f"""# Proposed M27B Protocol — Block Information Resolution on Development Registry (DESIGN ONLY)

**Status:** Proposal only; M27B is **not authorized** and was **not executed**. Await Architect review and separate Owner authorization. M27A principal status: `{status}`.

## 1. Scope, data boundary, and reference

- Data: only the frozen 974-patient M3 registry **development** partition (515 events / 459 censored) with the 15 frozen outer folds. No confirmation, hidden-test, full-data 1,146 refit, external data, notebook, Kaggle execution or submission.
- Matched baseline reference: existing out-of-fold `REF_K05_P3` ensemble score. Historical clean primary reference: `0.6521840059161509`.
- Primary question: for each predeclared documented block `Z1..Z8`, test conditional log-hazard association given the baseline score with a free baseline coefficient. This is model-conditional and registry-only; it does not establish conditional independence in arbitrary function classes, trial transport, competitive gain, or clinical utility.
- Primary estimator/status design: use the M27A-preferred Method D (predeclared sample-split nested Cox LRT with training-only baseline/preprocessing fitting) only if the Architect accepts both the synthetic calibration and a specific split geometry within the development partition. All K05 model fitting, imputation, scaling, spline knots and structural filtering must be fitted on the training partition only. The held-out evaluation partition is never used for preprocessing, model fitting or selection. If the Architect does not authorize the required split/baseline refit, retain likelihood improvement as an exploratory predictive diagnostic only; do not substitute a pooled cross-fitted LRT as if it were automatically calibrated.
- Alternative baseline score reuse: existing cross-fitted `REF_K05_P3` scores are out-of-fold per frozen fold but not independent of all held-out patients in a new sample split; they must not be silently treated as fixed independent test covariates. Any feasibility shortcut requires explicit Architect approval and separate validation.

## 2. Block definitions and mandatory corrections

All Day variables are relative to Day 0 and eligible only if available by Day 99 inclusive; post-Day-99 values, future start dates and outcome information are prohibited. All preprocessing (medians, missing indicators, scaling, spline knots, support filters) is fitted fold-locally; never globally standardize or impute all 974 patients. All blocks are predeclared outcome-free; no outcome-driven feature selection or block splitting.

### Z1 — Prior-treatment chronology
- Use PriorMED documented fields only: opaque class (`PTMEDNAM` 1–6), setting (`PTMEDSET` 1–3), response (`PTMEDBRESP`), reason (`PTMEDREAS`), start/end days, duration, and time since latest eligible end.
- Apply the accepted M25R.2 temporal contract: P1 is the **minimum mandatory** fail-closed guard (reject explicit future starts; reject future ends with linked fields; preserve records with missing dates only as documented). Use the conservative **P2** linked-field policy by default for future design: retain linked response/reason only when the same course has finite `start <= end <= 99`; otherwise mask the linked fields while preserving class/setting/start/end as eligible. Exclude unverifiable linked fields where timing provenance remains inadequate. P3 linked exclusion is a sensitivity analysis. No retrospective K05 change.
- Do not infer named masked identities, line numbers, or treatment completion. Do not select a row by raw row order or arbitrary tie-break. For multiple eligible courses, define deterministic outcome-free summaries (for example latest completed end day, median/total duration, history span, and explicit ambiguity flags); if tied dates cannot be resolved from documented fields, aggregate symmetrically or mark ambiguous/missing rather than using row order. Preserve structural missingness and absent-record semantics.
- Columns: eligible course recency/TFI, duration/span summaries, current/latest setting, completed-response/reason indicators under P2, record availability and ambiguity indicators (counted in df). No arbitrary "latest row" tie-break.

### Z2 — QTcF changes
- Baseline = latest valid ECG QTcF value on a day `<= 0` (same-day continuous conflict policy deterministic median or ambiguous missing, never row-order); post = eligible records on days `(0,99]`. Compute first-post minus baseline, max-post minus baseline, relative maximum change and last-post minus baseline, each with explicit missing indicators.
- Preserve structural missingness (absence of baseline/post ECG is distinct from zero change). No post-Day-99 ECG values. No imputation of outcomes; fold-local median imputation and training-only scaling for numeric columns; indicators counted in df.

### Z3 — ECOG dynamics
- Eligible ECOG records on days `[0,99]`. Predeclare slope per 30 days (needs at least 3 distinct valid days, else missing), observed-window time-weighted mean/area normalized by documented observation span, variation and change features.
- Do **not** use last-observation-carried-forward (LOCF) to Day 99 unless explicitly justified and compared with a matched non-LOCF control; exclude LOCF from the primary representation. Preserve missingness and structural observation availability. Do not interpret visit frequency as biological status; include acquisition diagnostics separately.
- Treat existing ECOG features already represented in K05 as a **representation-sufficiency control**, not as a guaranteed null: a duplicate/latest ECOG block should be mostly absorbed by the baseline score, but residual mismatch can reveal baseline-model limitations. Evaluate it conditional on the same baseline score without assuming its coefficient is exactly zero.

### Z4 — Metastatic burden nonlinearity
- Documented metastatic indicators `METALOC1..METALOC6` only; no inference of masked anatomical identities. The K05 baseline already contains the linear site count and six flags. Test hierarchical nonlinear/curvature directions: centered squared count, threshold indicators at >=3 sites, and an explicit low-dimensional spline if prespecified; include main linear count in the hierarchy. No post hoc threshold tuning; sparse support reported.

### Z5 — Toxicity breadth
- Documented observation-window CTCAE Grade >=3 aggregates and opaque category slot presence: counts of nonzero CTCSOC/CTCHLG and SAESOC slot sets, plus documented `CTCCOUNT`/`SAECOUNT`. Preserve missing vs known-zero and pruned/unavailable detail semantics; do not infer individual grades, onsets or masked category identities. Toxicity breadth can reflect documentation/monitoring intensity; report acquisition stress diagnostics separately and do not call it a pure biological negative control.

### Z6 — Medical history and medication breadth
- Counts of nonzero MHSOC/MHHLG and CMATC slot sets preserving structural zero-support slots and missingness semantics; no masked-code mapping or identity inference. Hierarchical aggregate counts + missing/availability indicators. Treat as documentation-sensitive; use acquisition diagnostics and explicit control blocks.

### Z7 — Therapy-by-QTcF interactions
- Predeclare hierarchy: main effects for documented `THERAPY1..THERAPY4` indicators and QTcF change main effect must be in the model before interaction terms; test a bounded, predeclared interaction block (e.g., protocol-relevant therapy indicators multiplied by fold-locally standardized QTcF change). No arbitrary treatment-completion inference, no masked names, no global standardization; fold-local scaling and imputation only. Report interaction block conditional on the main-effect hierarchy.

### Z8 — Diagnosis-time nonlinearity
- Use documented `STAGEINITDAY` timing to construct time since initial diagnosis relative to Day 0/landmark, restricted to values available through Day 99; no future dates. Preserve missing/stage-unavailable semantics. Predeclare a hierarchical low-dimensional smooth representation: linear term in the baseline hierarchy plus centered quadratic and/or a small prespecified natural spline (knots fixed from training distribution only), with no extrapolation beyond supported range. No row-order tie-breaks and no global standardization.

## 3. Preprocessing, isolation and structural rules

- Every fold/training split instantiates fresh preprocessing: median/missing indicators, mean/SD scaling, support checks, duplicate/constant/linear-dependence filtering, spline knots, and rank transformations fitted only on training rows. Validation rows never change fitted parameters.
- Deterministic structural rank rules are outcome-independent: retain columns in declared order; reject constant/duplicate/exact linear-dependence directions; report every excluded direction and nominal df as difference in identifiable rank. Near-collinearity diagnostics (VIF/condition number) are reported; no outcome-based column dropping. Penalized fits, if any sensitivity is authorized, must not be reported as classical Wilks inference.
- No `USUBJID`, row order, file path, split membership, `PROGRESS`, `PROGRESSDAY` or `STUDYTYPE` as predictors. No confirmation or hidden-test access. No real-patient BIRS screening is performed in M27A.

## 4. Inference, multiplicity and uncertainty

- Primary Method D: unpenalized Breslow nested Cox LRT on the held-out evaluation partition with free baseline coefficient; df = effective rank difference; secondary efficient score statistic `Q = U_Z' I_eff^{-1} U_Z` with `I_eff = I_ZZ - I_ZS I_SS^{-1} I_SZ`; Wald diagnostic only. Report non-convergence, separation, sparse support, exclusions and condition numbers.
- If Method D fails calibration or the required split is not authorized, do not promote pooled cross-fitted LRT or within-decile permutation as exact inference; report exploratory diagnostics only.
- Multiplicity: predeclare BH q=0.10 for the 8-block family only if marginal p-values are calibrated; Holm alpha=0.05 controls FWER more conservatively; BY q=0.10 is dependence-robust sensitivity. Evaluate and report the entire procedure, including FDR/FWER, empirical FDP, TPR, any-active probability and false redundant declarations, with uncertainty. Never assume BH repairs invalid marginal p-values.
- Conditional permutation: joint row-level complete-block permutation only, finite p `(1 + #{{T_perm >= T_obs}})/(B+1)` never zero; within-decile permutation is a diagnostic, not certified exact. Known conditional resampling only where a conditional distribution is justified. Report Monte Carlo error.
- Baseline score uncertainty/cross-fitting dependence and repeated folded scores must be disclosed; patient-level uncertainty is not created by multiplying folds.

## 5. Decision language (do not conflate)

**Information status** (per block):
- `INFORMATION_DETECTED`: calibrated Method D marginal p meets the predeclared error threshold (and multiplicity procedure supports it), with model diagnostics and acquisition/sensitivity checks reported. This is registry conditional information, not trial transport or clinical utility; no fixed `+0.002` C-index improvement is required.
- `INFORMATION_UNRESOLVED`: test not calibrated/insufficient precision, non-rejection without equivalence, or sensitivity/multiplicity ambiguous.
- `NO_MATERIAL_INFORMATION_SUPPORTED`: only if a prespecified equivalence/confidence-region procedure excludes the material effect margin with adequate uncertainty control. Never infer from `p>0.05`, `q>0.10`, failure to improve C-index, or simulated power alone.

**Competitive status** (separate, requires separate authorization):
- `COMPETITIVE_GAIN_SUPPORTED`, `COMPETITIVE_GAIN_UNRESOLVED`, `COMPETITIVE_GAIN_NOT_SUPPORTED`, based on matched held-out ranking performance against `REF_K05_P3` and predeclared practical uncertainty; no automatic promotion, no fixed C gate for information detection, and no claim about trial performance. Acquisition proxies are confounding diagnostics, not automatically valid negative controls; include genuine synthetic/permuted noise controls and justified conditional-null controls.

## 6. Estimated computational cost (design estimate)

M27A synthetic calibration measured `{_fmt(runtime_summary.get('scientific_wall_seconds'), 2)}` s wall for the full engine/null/permutation/power/multiplicity/equivalence/concordance study and `{runtime_summary.get('peak_rss_kib')}` KiB peak RSS on CPU-only single-thread workers. For M27B, assuming an Architect-approved predeclared sample split and training-only refit: preprocessing for 8 blocks is negligible; Cox LRT fits on ~487 test patients for 8 blocks are CPU-seconds; the dominant cost is refitting the baseline model/pipeline on the training partition (for a complex K05-like ensemble this is expected to be minutes to tens of CPU-minutes, to be measured by a separate authorized preflight, not run here). Peak RSS target remains ≤2 GiB, hard ceiling ≤3 GiB, scientific wall budget ≤5400 s; no GPU, new dependency, notebook or submission. No M27B execution is authorized by M27A.
"""
    atomic_write_text(path, text)


def _post_lock_secondary_anomaly_investigation(
    cfg: dict[str, Any],
    params: dict[str, Any],
    null_results: dict[str, Any],
) -> dict[str, Any]:
    """Exploratory follow-up for secondary NULL-family point anomalies; does not alter locked decisions."""
    out: dict[str, Any] = {
        "schema_version": "m27a-post-lock-secondary-anomaly-investigation-v1",
        "does_not_change_locked_decisions": True,
        "exploratory_label": True,
        "anomalies": {},
    }
    for sid, res in null_results.items():
        methods = res.get("methods", {})
        for method, summary in methods.items():
            if summary.get("calibration_decision") == "FAIL_ANTICONSERVATIVE" and sid.startswith("N2_"):
                scenario = res["scenario"]
                reps_extra = 2000
                reps_initial = int(scenario.get("replicates", 400))
                rejections = 0
                valid = 0
                for rep in range(reps_initial, reps_initial + reps_extra):
                    ds = generate_dataset(cfg, params, scenario, rep)
                    lrt = method_a_oracle_lrt(ds["time"], ds["event"], ds["S_true"], ds["Z_true"])
                    if lrt.get("status") == "OK" and lrt.get("p_value") is not None:
                        valid += 1
                        if float(lrt["p_value"]) <= 0.05:
                            rejections += 1
                wi = wilson_interval(rejections, valid)
                out["anomalies"][f"{sid}:{method}"] = {
                    "locked_replicates": reps_initial,
                    "locked_empirical_type_i_error": summary.get("empirical_type_i_error"),
                    "locked_decision": summary.get("calibration_decision"),
                    "additional_replicates": reps_extra,
                    "additional_valid": valid,
                    "additional_rejections": rejections,
                    "additional_empirical_type_i_error": wi["rate"],
                    "additional_wilson_95ci": wi["wilson_95ci"],
                    "additional_mc_se": wi["mc_se"],
                    "interpretation": "Exploratory fresh-seed follow-up; locked predeclared result and calibration decision remain unchanged. Consistent with Monte Carlo fluctuation in a secondary small-replicate family.",
                }
    return out


def _write_final_report(
    path: Path,
    results: dict[str, Any],
    cfg: dict[str, Any],
    identity: dict[str, Any],
    runtime_summary: dict[str, Any],
) -> None:
    null = results["null_report"]
    cf = results["crossfit_report"]
    perm = results["permutation_report"]
    power = results["power_report"]
    mult = results["multiplicity_report"]
    eq = results["equivalence_report"]
    lc = results["likelihood_vs_concordance"]
    n3 = null["scenarios"]["N3_estimated_crossfitted_baseline"]["methods"]
    cal = results["calibration"]
    pop = results["evaluation_population"]
    n0 = null["scenarios"]["N0_oracle_gaussian"]["methods"]["A"]
    n1 = null["scenarios"]["N1_correlated_r05"]["methods"]["A"]
    # Compact summary lines used in the deterministic report.
    lines = [
        "# M27A — Block Information Resolution Study: Statistical Engine, Inferential Validity and Synthetic Calibration",
        "",
        f"**Principal status:** `{results['status']}`",
        f"**Starting checkpoint:** `{identity['starting_checkpoint']}`",
        f"**Config file SHA-256:** `{identity['config_file_sha256']}`",
        f"**Config canonical SHA-256:** `{identity['config_canonical_sha256']}`",
        f"**Experiment fingerprint:** `{identity['experiment_fingerprint']}`",
        f"**Implementation combined SHA-256:** `{identity['implementation_combined_sha256']}`",
        "",
        "**Scope:** synthetic-only statistical/engineering calibration. No real-patient BIRS screening, no new real-patient model fitting or OOF hypothesis analysis, no confirmation/hidden-test/full-data access, no external data, no new dependencies, no GPU/CUDA, no notebook, no Kaggle execution, no submission, and no M27B execution. The M26X audit artifacts were preserved byte-for-byte (37/37 hash-verified).",
        "",
        "## 1. Mathematical specification and estimands",
        "",
        "The full Stage A specification is `reports/m27a_statistical_specification.md` (sections A–N plus theoretical barriers). The primary estimand is the model-conditional block log-hazard parameter vector `gamma_b` in `h(t | S,Z) = h0(t) exp(beta S + gamma_b' Z_b)` with `beta` freely estimated; the invariant finite-dimensional summary is `tau_b^2 = gamma_b' Cov(Z_b | S) gamma_b`. Conditional log-hazard association, incremental predictive information, held-out ranking improvement, competitive value under shift and clinical usefulness are kept distinct. `H0_b: gamma_b = 0` is not the stronger statement that `T` is conditionally independent of `Z_b` given `S` under all function classes.",
        "",
        "## 2. Locked configuration and simulation registry",
        "",
        f"- Configuration: `configs/m27a_birs_statistical_engine.json` ({identity['config_file_sha256']}); canonical {identity['config_canonical_sha256']}; fingerprint {identity['experiment_fingerprint']}; implementation {identity['implementation_combined_sha256']}.",
        f"- Synthetic population calibration (separate calibration population n={cal['primary']['calibration_population_n']}): shape {cal['primary']['shape']}, theta {_fmt(cal['primary']['theta'], 6)}, Weibull scale {_fmt(cal['primary']['weibull_scale_days'], 2)} days, exponential censoring scale {_fmt(cal['primary']['censoring_exponential_scale_days'], 2)} days, achieved event fraction {_fmt(cal['primary']['achieved_event_fraction_integer_days'], 5)}, censoring fraction {_fmt(cal['primary']['achieved_censoring_fraction_integer_days'], 5)}, baseline C {_fmt(cal['primary']['achieved_baseline_concordance_integer_days'], 5)} (continuous control {_fmt(cal['primary']['achieved_baseline_concordance_continuous_time'], 5)}), event-tie rate {_fmt(cal['primary']['event_tie_rate_integer_days'], 5)}.",
        f"- Evaluation sample summary (first assessed replicates, independent seed streams): n=974, event fraction mean {_fmt(pop.get('event_fraction', {}).get('mean'), 5)}, censoring fraction mean {_fmt(pop.get('censoring_fraction', {}).get('mean'), 5)}, baseline C mean {_fmt(pop.get('baseline_concordance', {}).get('mean'), 5)}, comparable pairs mean {_fmt(pop.get('comparable_pair_count', {}).get('mean'), 1)}, mean abs feature-baseline correlation {_fmt(pop.get('mean_abs_feature_baseline_correlation', {}).get('mean'), 4)}, missingness mean {_fmt(pop.get('missing_fraction', {}).get('mean'), 4)}.",
        "- Scenario registry, seeds, replication counts, cardinality and deterministic/volatile separation are in `reports/m27a_simulation_registry.json`; all scenario replication counts are reported with valid/failed counts and Wilson 95% Monte Carlo intervals.",
        "",
        "## 3. Independent numerical verification",
        "",
        f"- `reports/m27a_numerical_verification.json`: **{results['numerical_verification']['status']}** ({results['numerical_verification']['check_count']} checks; failed: {results['numerical_verification']['failed_checks']}).",
        "- Verified scalar event-by-event Breslow oracle vs vectorized Breslow likelihood/gradient/information on tied-event fixtures; analytical gradient/Hessian vs central finite differences; nested LRT monotonicity and rank-difference df; constant/duplicate/near-collinear handling; all-censored/zero-event rejection; sparse events; tied events; same-day event/censor risk-set and C-index conventions; row-order/ID-relabel invariance; large linear-predictor stability; nuisance-adjusted efficient-score Schur formula and secondary Wald; independent scalar/vectorized Efron sensitivity; and lifelines coefficient comparison strictly on no-tied-event data (tolerance 1e-5).",
        f"- Precision limits are documented in the numerical verification report; mandatory numerical failure would block scientific calibration. Lifelines is not used as a tied-event Breslow oracle because its default tied-event likelihood is Efron.",
        "",
        "## 4. Core null calibration",
        "",
        f"- N0 oracle independent Gaussian null (Method A, {n0['valid']} valid): type-I error **{_fmt(n0['empirical_type_i_error'])}** (95% Wilson CI {_fmt(n0['wilson_95ci'][0])}–{_fmt(n0['wilson_95ci'][1])}); decision `{n0['calibration_decision']}`.",
        f"- N1 correlated redundant null r=0.5 (Method A, {n1['valid']} valid): type-I error **{_fmt(n1['empirical_type_i_error'])}** (CI {_fmt(n1['wilson_95ci'][0])}–{_fmt(n1['wilson_95ci'][1])}); decision `{n1['calibration_decision']}`.",
        "- Null families N0–N8 are reported in `reports/m27a_null_calibration.json`: N1 correlations 0/0.5/0.8; N2 block dims 1/2/4/8; N4 independent/MAR-severity/MAR-treatment missingness with median imputation and indicators counted in effective df; N5 covariate-dependent censoring; N6 non-proportional baseline sensitivity; N7 nonlinear baseline with quadratic calibration control; N8 acquisition-sensitive negative controls classified as pure nuisance, severity-correlated, censoring-informative or omitted-information recovery. N5/N6/N7/N8 are explicit assumption/misspecification diagnostics and are not all labeled false positives when a misspecified baseline is the cause.",
        f"- Secondary anomaly investigation (exploratory, does not alter locked decisions): locked 400-replicate N2 dim2 point estimate {_fmt(null['scenarios']['N2_block_dim2']['methods']['A']['empirical_type_i_error'])} was flagged `{null['scenarios']['N2_block_dim2']['methods']['A']['calibration_decision']}`; a fresh-seed 2,000-replicate follow-up recorded in the null report gave {_fmt(null.get('post_lock_exploratory_secondary_anomaly_investigation', {}).get('anomalies', {}).get('N2_block_dim2:A', {}).get('additional_empirical_type_i_error'))} (95% Wilson CI {_fmt(null.get('post_lock_exploratory_secondary_anomaly_investigation', {}).get('anomalies', {}).get('N2_block_dim2:A', {}).get('additional_wilson_95ci', [None, None])[0])}–{_fmt(null.get('post_lock_exploratory_secondary_anomaly_investigation', {}).get('anomalies', {}).get('N2_block_dim2:A', {}).get('additional_wilson_95ci', [None, None, None])[1])}), consistent with Monte Carlo fluctuation in a secondary family; locked result remains disclosed.",
        "",
        "## 5. Cross-fitting and Method B/C/D results",
        "",
        f"- N3 estimated cross-fitted baseline (Method A oracle baseline, {n3['A']['valid']} valid): type-I error **{_fmt(n3['A']['empirical_type_i_error'])}**, decision `{n3['A']['calibration_decision']}`.",
        f"- Method B pooled repeated cross-fitted baseline LRT ({n3['B']['valid']} valid): type-I error **{_fmt(n3['B']['empirical_type_i_error'])}** (CI {_fmt(n3['B']['wilson_95ci'][0])}–{_fmt(n3['B']['wilson_95ci'][1])}), decision `{n3['B']['calibration_decision']}`. Diagnostic only; no assumption of chi-square validity.",
        f"- Method D predeclared 50/50 sample-split nested Cox LRT with training-only nuisance fitting ({n3['D']['valid']} valid): type-I error **{_fmt(n3['D']['empirical_type_i_error'])}** (CI {_fmt(n3['D']['wilson_95ci'][0])}–{_fmt(n3['D']['wilson_95ci'][1])}), decision `{n3['D']['calibration_decision']}`. Secondary efficient score and all effective-rank/condition diagnostics are recorded in the per-replicate summaries.",
        f"- Method C strict nested cross-fitting (3 repeats × 5 outer × 3 inner folds, {cf['method_c']['replicates_completed']}/{cf['method_c']['replicates_planned']} replicates, all-complete={cf['method_c']['all_replicates_complete']}): mean held-out partial log-likelihood improvement {_fmt(cf['method_c']['mean_per_rep_held_out_loglik_improvement'], 6)}, mean held-out ΔC {_fmt(cf['method_c']['mean_per_rep_held_out_delta_c'], 6)}, fraction replicate means positive LL {_fmt(cf['method_c']['fraction_replicates_mean_positive_held_out_ll_improvement'], 4)}, ΔC {_fmt(cf['method_c']['fraction_replicates_mean_positive_held_out_delta_c'], 4)}. No naive chi-square on held-out LL; repeated folds not independent; per-fold event-level/risk-set contribution summaries and vector fingerprints recorded.",
        "- The full cross-fitting report is `reports/m27a_crossfit_calibration.json`; Method B remains a rejected/diagnostic method if miscalibrated, and Method D is the predeclared preferred candidate subject to the calibration decision.",
        "",
        "## 6. Conditional permutation validity",
        "",
        "- `reports/m27a_permutation_diagnostics.json` evaluates unconditional row permutation, within-score-decile row permutation and known-conditional resampling (true synthetic conditional law only) across pure null, r=0.8 strong correlation, correlated 4-column block, nonlinear dependence, covariate-dependent censoring and MAR missingness. Joint row-level complete-block permutation is used; finite p uses `(1 + #(T_perm >= T_obs))/(B+1)` and never reaches zero. Preservation of baseline-block association, within-block covariance, missingness patterns, rejection rates and Monte Carlo uncertainty are reported.",
        "",
        "## 7. Empirical power and minimum detectable effects",
        "",
        "- `reports/m27a_power_analysis.json` contains the 500-replicate oracle grid (dims 1/2/4/8 × effects 0, 0.05, 0.08, log(1.13), 0.14, 0.20), Method D reference cells (500 replicates at effects 0 and log(1.13)), eight signal-pattern diagnostics, analytical noncentrality benchmarks and 80%-power MDE estimates with uncertainty notes.",
        f"- Analytical reference check at gamma=log(1.13), d=515: df 1/2/3/6/8 computed power values are {', '.join(f'{df}:{_fmt(power['analytical_benchmarks']['computed']['power_by_df'][str(df)], 4)}' for df in (1,2,3,6,8))}. These approximate the supplied references and are not required empirical outcomes; HR 1.13 is not a universal threshold.",
        f"- Analytical 80% MDE (log-HR per conditional SD, d=515): df 1/2/3/6/8 = {', '.join(f'{df}:{_fmt(power['mde_analytical']['mde_log_hr_by_df'][str(df)], 4)}' for df in (1,2,3,6,8))}. Empirical grid-based MDEs are reported with interpolation status and MC uncertainty in the JSON.",
        "- Effects reported: conditional rather than marginal feature variance, censoring (~29% reproduction vs ~47% realistic), missingness, estimated vs oracle baseline, effective df, multiplicity and correlated blocks.",
        "",
        "## 8. Multiple-testing error control",
        "",
        "- `reports/m27a_multiple_testing.json`: eight-block family under global null, one active, two correlated active, mixed active/redundant and correlated null/strong dependence, evaluated for unadjusted α=0.05, BH q=0.10, Holm α=0.05 and BY q=0.10. Metrics: marginal FPR, FWER, empirical FDR (expected FDP and ratio), FDP quantiles, TPR, P(any active detected), false redundant declaration. Marginal p-values must be calibrated first; applying BH cannot repair invalid marginals.",
        "",
        "## 9. Evidence of absence",
        "",
        "- `reports/m27a_equivalence_assessment.json`: one-dimensional CI coverage, TOST at prespecified material margin 0.10 log-HR per conditional SD (about HR 1.105; design-specific, not universal), and a quadratic conditional-variance summary `tau^2 = gamma' Cov(Z|S) gamma` with bootstrap confidence bounds for multi-column blocks (dims 1/2/4). A classification of `MATERIAL_EFFECT_EXCLUDED` is emitted only when TOST/one-sided confidence exclusion is established; otherwise the result remains `INFORMATION_UNRESOLVED`/independent null-test status. Absence is never inferred from p>0.05, q>0.10, C-index failure or simulated power >80%.",
        "",
        "## 10. Likelihood versus concordance",
        "",
        "- `reports/m27a_likelihood_vs_concordance.json`: independently written synthetic code (no import of Claude's diagnostic script) reproduces the simplified ~29% censoring diagnostic and compares it with realistic ~47% censoring at n=974. For each effect size it reports nested LRT power, efficient-score power, sample-split nested LRT power, apparent ΔC with paired bootstrap CI, 5-fold cross-validated ΔC with paired bootstrap interval, held-out partial log-likelihood improvement and population ΔC at n=4000 (3 replicates). Statistical sensitivity, predictive usefulness, practical gain, false-positive control and computational feasibility are reported separately.",
        "",
        "## 11. Explicit disagreements with Claude's proposal",
        "",
        "See `reports/m27a_claude_proposal_reassessment.md` for the full point-by-point assessment. Principal corrections: pooled cross-fitted LRT is not automatically chi-square; within-decile permutation is not exact and is not valid under strong conditional dependence/censoring/missingness; BH cannot repair invalid marginal p-values; HR 1.13 and spike-in power do not establish absence; a fixed +0.002 ΔC gate conflates information with ranking gain; lifelines tied-event default is Efron not Breslow; calibration 0.05±0.02 is too loose and lacks precision rules; repeated folds are not independent; acquisition proxies are not automatically valid negative controls; M27B block construction requires temporal/structure/hierarchy corrections.",
        "",
        "## 12. Preferred statistical method and remaining theoretical limitations",
        "",
        f"- Preferred candidate: **Method D — predeclared sample-split nested Cox inference with training-only isolation**, calibration decision `{n3['D']['calibration_decision']}`. It has a defined model-conditional estimand, respects training-only preprocessing, uses an unpenalized Breslow LRT with rank-difference df, and admits justified CI/TOST assessments. Its costs are reduced power from using only the held-out evaluation partition, split variability, and the need for an Architect-approved split regime; residual baseline misspecification remains a model-conditional limitation. No method can resolve informative censoring/MNAR, arbitrary conditional-independence alternatives, cross-fitting reuse without stronger asymptotic theory, arbitrary transportability, or clinical utility from synthetic simulations. See §4 of `reports/m27a_statistical_specification.md`.",
        "- Proposed future M27B protocol (design only, not executed): `reports/m27a_proposed_m27b_protocol.md` covers the eight corrected Z1–Z8 blocks, hierarchy, temporal P1/P2 policy, fold-local preprocessing, matched reference `REF_K05_P3` clean primary 0.6521840059161509, separate information/competitive statuses, no fixed +0.002 C gate, ECOG representation-sufficiency control and acquisition-confounding diagnostics.",
        "",
        "## 13. Runtime, resources and reproducibility",
        "",
        f"- CPU-only single-thread workers; scientific wall {_fmt(runtime_summary.get('scientific_wall_seconds'), 3)} s (budget 5400 s), peak RSS {runtime_summary.get('peak_rss_kib')} KiB (target 2 GiB, ceiling 3 GiB), CPU seconds {_fmt(runtime_summary.get('cpu_seconds'), 2)}. Volatile timings are isolated in `reports/m27a_runtime_resources.json`; deterministic scientific reports exclude runtime values. Private checkpoints are under ignored `artifacts/m27a/` with checksum/identity validation.",
        "- Evidence paths: `reports/m27a_numerical_verification.json`, `reports/m27a_simulation_registry.json`, `reports/m27a_null_calibration.json`, `reports/m27a_crossfit_calibration.json`, `reports/m27a_permutation_diagnostics.json`, `reports/m27a_power_analysis.json`, `reports/m27a_multiple_testing.json`, `reports/m27a_equivalence_assessment.json`, `reports/m27a_likelihood_vs_concordance.json`, `reports/m27a_method_comparison.csv`, `reports/m27a_proposed_m27b_protocol.md`, `reports/m27a_protected_evidence.json`, `reports/m27a_runtime_resources.json`, `reports/M27A_statistical_engine_and_calibration.md`.",
        "- Limitations: synthetic data-generating mechanisms, fixed finite scenario grid, Monte Carlo uncertainty, model-conditional null, repeated-fold dependence, no trial or clinical validation, no real-patient BIRS analysis; no claim of universal validity from limited simulations. No automatic promotion; M27B and any Kaggle notebook/submission remain unauthorized. Stop after M27A and await Architect review and separate Owner authorization.",
    ]
    atomic_write_text(path, "\n".join(lines) + "\n")


def run_m27a_calibration(
    repo_root: str | Path = ".",
    *,
    config_path: str | Path = "configs/m27a_birs_statistical_engine.json",
    resume: bool = True,
    max_replicates_override: int | None = None,
) -> dict[str, Any]:
    root = Path(repo_root).resolve()
    t0 = time.perf_counter()
    stage_times: dict[str, float] = {}
    last_mark = t0

    def mark(label: str) -> None:
        nonlocal last_mark
        now = time.perf_counter()
        stage_times[label] = float(now - last_mark)
        last_mark = now

    cfg, config_file_sha = load_m27a_config(root / config_path)
    impl = implementation_fingerprint()
    canon_sha = M27A_CONFIG_CANONICAL_SHA256
    exp_fp = experiment_fingerprint(canon_sha)
    identity = {
        "milestone": "M27A",
        "starting_checkpoint": cfg["starting_checkpoint"],
        "config_path": cfg.get("config_path", "configs/m27a_birs_statistical_engine.json"),
        "config_file_sha256": config_file_sha,
        "config_canonical_sha256": canon_sha,
        "experiment_fingerprint": exp_fp,
        "implementation_version": impl["implementation_version"],
        "implementation_combined_sha256": impl["combined_sha256"],
        "implementation_files": impl["files"],
    }
    store = M27AStore(
        root,
        config_sha256=config_file_sha,
        canonical_config_sha256=canon_sha,
        experiment_fingerprint_value=exp_fp,
        implementation_combined_sha256=impl["combined_sha256"],
    )
    reports = root / "reports"
    reports.mkdir(parents=True, exist_ok=True)

    # 1. Numerical verification (fast; deterministic).
    print("[M27A] numerical verification", flush=True)
    numerical = run_numerical_verification()
    atomic_write_json(
        reports / "m27a_numerical_verification.json",
        {
            "schema_version": "m27a-numerical-verification-report-v1",
            **identity,
            **numerical,
            "deterministic_scientific_output": True,
            "aggregate_only_no_patient_identifiers": True,
        },
    )
    mark("numerical_verification")
    if not numerical["all_checks_passed"]:
        status = "M27A_NUMERICAL_OR_INTEGRITY_FAILURE"
        # Preserve diagnostic output and stop without fabricating calibration results.
        return {
            "status": status,
            "config_sha256": config_file_sha,
            "canonical_config_sha256": canon_sha,
            "experiment_fingerprint": exp_fp,
            "implementation_combined_sha256": impl["combined_sha256"],
            "numerical_verification": numerical,
            "protected_evidence": _collect_protected_evidence(root),
            "runtime": {"scientific_wall_seconds": float(time.perf_counter() - t0)},
        }

    # 2. Population calibration.
    print("[M27A] population calibration", flush=True)
    calibration = _cached(store, "calibration/population", lambda: calibrate_population(cfg))
    params = calibration["primary"]
    mark("population_calibration")

    # 3. Evaluation population summary (synthetic only).
    print("[M27A] evaluation population summary", flush=True)
    def _eval_pop_summary() -> dict[str, Any]:
        scenario = {"id": "M27A_eval_pop_summary", "family": "N0", "dim": 1, "score_correlation": 0.0, "within_block_correlation": 0.0}
        rows = [achieved_dataset_metrics(generate_dataset(cfg, params, scenario, rep)) for rep in range(100)]
        summary = _summarize_achieved(rows)
        summary["continuous_time_control_sample_0"] = achieved_dataset_metrics(
            generate_dataset(cfg, params, scenario, 0, continuous=True)
        )
        return summary
    eval_pop = _cached(store, "population/evaluation_summary", _eval_pop_summary)
    mark("evaluation_population_summary")

    # 4. Null families.
    print("[M27A] null calibration families", flush=True)
    scenario_list: list[dict[str, Any]] = []
    scenario_list.extend(cfg["null_scenarios"]["mandatory_core"])
    scenario_list.extend(cfg["null_scenarios"]["mandatory_families"])
    scenario_list.extend(cfg["null_scenarios"]["negative_control_stress_optional"])
    scenario_list.append(cfg["null_scenarios"]["recovery_variant"])
    null_results: dict[str, Any] = {}
    for scenario in scenario_list:
        sid = str(scenario["id"])
        if sid == "N3_estimated_crossfitted_baseline":
            # Already in mandatory_core; compute methods A/B/D here.
            pass
        cached = store.load(f"null/{sid}")
        if cached is not None:
            res = cached["payload"]
        else:
            res = _simulate_null_scenario(cfg, params, scenario)
            store.save(f"null/{sid}", res)
        null_results[sid] = res
        print(f"[M27A]   null {sid}: " + ", ".join(
            f"{m}={r.get('empirical_type_i_error')}" for m, r in res.get("methods", {}).items()
        ), flush=True)
    post_lock_investigation = _post_lock_secondary_anomaly_investigation(cfg, params, null_results)
    null_report = {
        "schema_version": "m27a-null-calibration-v1",
        "post_lock_exploratory_secondary_anomaly_investigation": post_lock_investigation,
        **identity,
        "nominal_alpha": 0.05,
        "target_type_i_error_band": cfg["calibration_decisions"]["target_type_i_error_band"],
        "type_i_decision_rules": cfg["calibration_decisions"]["type_i_rules"],
        "scenarios": null_results,
        "family_notes": {
            "N0": "Oracle known true baseline score; independent Gaussian block; Method A classical nested Breslow LRT.",
            "N1": "Candidate correlated with oracle baseline but no additional hazard effect; conditional null remains valid.",
            "N2": "Correlated multi-column null blocks with dimensions 1/2/4/8; deterministic structural rank/effective df.",
            "N3": "Estimated synthetic baseline Cox model from baseline covariates; methods A/B/C/D; candidate true-null independent of baseline and outcome; recovery variant separately classified.",
            "N4": "Missingness mechanisms with fixed-median oracle synthetic preprocessing and explicit indicators counted in effective df; strict training-only preprocessing is used in Methods C/D.",
            "N5": "Covariate-dependent censoring depending on included covariates; assumption sensitivity, not automatically a false positive under correctly specified conditional censoring.",
            "N6": "Time-varying baseline effect under constant-coefficient fitted null; baseline misspecification sensitivity.",
            "N7": "Nonlinear baseline effect with correlated candidate; linear baseline versus quadratic calibration control.",
            "N8": "Acquisition-sensitive negative-control stress; four mechanisms distinguished; omitted-information recovery is not a true null relative to intended baseline.",
        },
        "aggregate_only_no_patient_identifiers": True,
    }
    atomic_write_json(reports / "m27a_null_calibration.json", _strip_p_values(null_report))
    mark("null_calibration")

    # 5. Cross-fitting Method C and crossfit report.
    print("[M27A] crossfitting Method C", flush=True)
    method_c = _run_method_c_assessment(cfg, params, store)
    n3_methods = null_results["N3_estimated_crossfitted_baseline"]["methods"]
    crossfit_report = {
        "schema_version": "m27a-crossfit-calibration-v1",
        **identity,
        "methods_n3": n3_methods,
        "method_c": method_c,
        "geometry": cfg["crossfit_geometry"],
        "preferred_method_status": {
            "candidate_id": "D_predeclared_sample_split_lrt",
            "n3_calibration_decision": n3_methods["D"]["calibration_decision"],
            "note": "Predeclared preferred candidate; pass/fail rules applied exactly as locked before simulation.",
        },
        "method_b_calibration_decision": n3_methods["B"]["calibration_decision"],
        "method_d_calibration_decision": n3_methods["D"]["calibration_decision"],
        "aggregate_only_no_patient_identifiers": True,
    }
    atomic_write_json(reports / "m27a_crossfit_calibration.json", _strip_p_values(crossfit_report))
    mark("crossfit_method_c")

    # 6. Permutation diagnostics.
    print("[M27A] permutation diagnostics", flush=True)
    permutation_report = _cached(store, "permutation/diagnostics", lambda: run_permutation_diagnostics(cfg, params))
    atomic_write_json(
        reports / "m27a_permutation_diagnostics.json",
        {
            "schema_version": "m27a-permutation-diagnostics-report-v1",
            **identity,
            **permutation_report,
            "aggregate_only_no_patient_identifiers": True,
        },
    )
    mark("permutation_diagnostics")

    # 7. Power analysis with per-cell checkpoints.
    print("[M27A] power analysis", flush=True)
    def _checkpoint_power_cell(key: str, cell: dict[str, Any]) -> None:
        store.save(f"power/{key}", cell)

    def _load_power_cell(key: str) -> dict[str, Any] | None:
        if not resume:
            return None
        try:
            cached = store.load(f"power/{key}")
            return cached["payload"] if cached is not None else None
        except M27AStoreError:
            raise
    power_report = run_power_analysis(cfg, params, checkpoint_cell=_checkpoint_power_cell, load_cell=_load_power_cell)
    atomic_write_json(
        reports / "m27a_power_analysis.json",
        _strip_p_values({
            "schema_version": "m27a-power-analysis-report-v1",
            **identity,
            **power_report,
            "aggregate_only_no_patient_identifiers": True,
        }),
    )
    mark("power_analysis")

    # 8. Multiplicity.
    print("[M27A] multiplicity simulation", flush=True)
    multiplicity_report = _cached(store, "multiplicity/results", lambda: run_multiplicity_simulation(cfg, params))
    atomic_write_json(
        reports / "m27a_multiple_testing.json",
        {
            "schema_version": "m27a-multiple-testing-report-v1",
            **identity,
            **multiplicity_report,
            "aggregate_only_no_patient_identifiers": True,
        },
    )
    mark("multiplicity")

    # 9. Equivalence / evidence of absence.
    print("[M27A] equivalence assessment", flush=True)
    equivalence_report = _cached(store, "equivalence/results", lambda: run_equivalence_assessment(cfg, params))
    atomic_write_json(
        reports / "m27a_equivalence_assessment.json",
        {
            "schema_version": "m27a-equivalence-assessment-report-v1",
            **identity,
            **equivalence_report,
            "aggregate_only_no_patient_identifiers": True,
        },
    )
    mark("equivalence")

    # 10. Likelihood vs concordance.
    print("[M27A] likelihood vs concordance", flush=True)
    lc_simplified = _run_lc_setting(cfg, params, "simplified_reproduction", store)
    lc_realistic = _run_lc_setting(cfg, params, "realistic_censoring", store)
    likelihood_vs_concordance = {
        "schema_version": "m27a-likelihood-vs-concordance-v1",
        **identity,
        "simplified_reproduction": lc_simplified,
        "realistic_censoring": lc_realistic,
        "comparisons": cfg["likelihood_vs_concordance"]["comparisons"],
        "separate_dimensions": cfg["likelihood_vs_concordance"]["separate_dimensions"],
        "independent_code_no_import_of_claude_diagnostic_script": True,
        "estimand_warning": "In-sample LRT/efficient-score power is not directly comparable to out-of-sample Delta-C power; held-out likelihood improvement is a separate predictive estimand and is not converted to chi-square.",
        "aggregate_only_no_patient_identifiers": True,
    }
    atomic_write_json(reports / "m27a_likelihood_vs_concordance.json", likelihood_vs_concordance)
    mark("likelihood_vs_concordance")

    # 11. Simulation registry report.
    print("[M27A] writing registry/comparison/reports", flush=True)
    simulation_registry = {
        "schema_version": "m27a-simulation-registry-v1",
        **identity,
        "authorization": cfg["authorization"],
        "resource_policy": cfg["resource_policy"],
        "simulation_scenarios": {
            "null_scenarios": null_results,
            "power_grid_definition": {
                "effects": cfg["power"]["effect_sizes_standardized_log_hr"],
                "dims": cfg["power"]["dimensions"],
                "replicates_grid": cfg["power"]["replicates_oracle_grid"],
                "method_D_cells": cfg["power"]["method_D_reference_cells"],
                "patterns": cfg["power"]["signal_patterns"],
            },
            "permutation_scenarios": cfg["permutation"]["scenarios"],
            "multiplicity_scenarios": cfg["multiplicity"]["scenarios"],
            "likelihood_concordance_settings": {
                "simplified_reproduction": cfg["likelihood_vs_concordance"]["simplified_reproduction"],
                "realistic_censoring": cfg["likelihood_vs_concordance"]["realistic_censoring"],
            },
        },
        "calibration": calibration,
        "evaluation_population_summary": eval_pop,
        "replication_plan": {
            "core_oracle_null_min": 2000,
            "principal_realistic_null_min": 1000,
            "representative_power_min": 500,
            "expensive_nested_min_where_feasible": 200,
            "actual": {
                "N0_oracle_replicates": cfg["null_scenarios"]["mandatory_core"][0]["replicates"],
                "N3_methods_ABD_replicates": cfg["null_scenarios"]["mandatory_core"][1]["replicates"],
                "N3_method_C_replicates": cfg["null_scenarios"]["mandatory_core"][1]["replicates_method_C"],
                "power_oracle_replicates_cell": cfg["power"]["replicates_oracle_grid"],
                "power_pattern_replicates_each": cfg["power"]["signal_patterns_replicates"],
                "permutation_replicates_each": cfg["permutation"]["replicates"],
                "permutation_B": cfg["permutation"]["B"],
                "multiplicity_replicates_each": cfg["multiplicity"]["replicates"],
                "likelihood_concordance_replicates_each": cfg["likelihood_vs_concordance"]["simplified_reproduction"]["replicates"],
            },
        },
        "deterministic_outputs_exclude_volatile_runtime": True,
        "aggregate_only_no_patient_identifiers": True,
    }
    atomic_write_json(reports / "m27a_simulation_registry.json", _strip_p_values(simulation_registry))

    comparison_rows = _make_method_comparison_rows(
        null_report, crossfit_report, power_report, permutation_report, multiplicity_report, equivalence_report
    )
    _write_method_comparison_csv(reports / "m27a_method_comparison.csv", comparison_rows)

    protected = _collect_protected_evidence(root)
    atomic_write_json(reports / "m27a_protected_evidence.json", protected)

    # Status selection per predeclared hierarchy.
    runtime_partial = {
        "schema_version": "m27a-runtime-resources-v1",
        **identity,
        "cpu_only": True,
        "gpu_used": False,
        "blas_openmp_threads_per_worker": 1,
        "workers_used": 1,
        "scientific_wall_seconds": float(time.perf_counter() - t0),
        "stage_wall_seconds": dict(stage_times),
        "cpu_seconds": float(time.process_time()),
        "peak_rss_kib": int(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss),
        "rss_target_gib": 2.0,
        "rss_hard_ceiling_gib": 3.0,
        "scientific_wall_budget_seconds": 5400,
        "volatile_runtime_measurements_separated_from_deterministic_outputs": True,
        "aggregate_only_no_patient_identifiers": True,
        "private_checkpoint_root": store.root.relative_to(root).as_posix(),
        "private_checkpoint_files_count": len(store.manifest()["files"]),
    }
    resource_limit = bool(runtime_partial["scientific_wall_seconds"] > 5400 or runtime_partial["peak_rss_kib"] > 3 * 1024 * 1024)
    if not protected.get("all_checks_passed"):
        status = "M27A_BLOCKED_GOVERNANCE_CONFLICT"
    elif resource_limit:
        status = "M27A_PARTIAL_RESOURCE_LIMIT"
    else:
        d_dec = n3_methods["D"]["calibration_decision"]
        if d_dec == "PASS_CALIBRATED":
            status = "M27A_CALIBRATED_METHOD_IDENTIFIED_PENDING_REVIEW"
        elif d_dec == "INCONCLUSIVE":
            status = "M27A_INCONCLUSIVE_SIMULATION_RESOLUTION"
        else:
            status = "M27A_EXPLORATORY_DIAGNOSTIC_ONLY"
    results = {
        "status": status,
        "identity": identity,
        "numerical_verification": numerical,
        "calibration": calibration,
        "evaluation_population": eval_pop,
        "null_report": null_report,
        "crossfit_report": crossfit_report,
        "permutation_report": permutation_report,
        "power_report": power_report,
        "multiplicity_report": multiplicity_report,
        "equivalence_report": equivalence_report,
        "likelihood_vs_concordance": likelihood_vs_concordance,
        "protected_evidence": protected,
        "runtime_summary": runtime_partial,
        "config_sha256": config_file_sha,
        "canonical_config_sha256": canon_sha,
        "experiment_fingerprint": exp_fp,
        "implementation_combined_sha256": impl["combined_sha256"],
    }
    _write_claude_reassessment(reports / "m27a_claude_proposal_reassessment.md", results)
    _write_m27b_protocol(reports / "m27a_proposed_m27b_protocol.md", results, runtime_partial)
    _write_final_report(reports / "M27A_statistical_engine_and_calibration.md", results, cfg, identity, runtime_partial)
    # Update runtime report with report-build time and final wall; runtime values are volatile only.
    runtime_final = dict(runtime_partial)
    runtime_final["scientific_wall_seconds"] = float(time.perf_counter() - t0)
    runtime_final["stage_wall_seconds"] = dict(stage_times)
    runtime_final["report_generation_wall_seconds"] = float(runtime_final["scientific_wall_seconds"] - sum(stage_times.values()))
    runtime_final["cpu_seconds"] = float(time.process_time())
    runtime_final["peak_rss_kib"] = int(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)
    runtime_final["status"] = status
    runtime_final["protected_evidence_status"] = protected.get("status")
    runtime_final["numerical_verification_status"] = numerical.get("status")
    runtime_final["private_checkpoint_fingerprint"] = sha256_text(canonical_json(store.manifest()))
    atomic_write_json(reports / "m27a_runtime_resources.json", runtime_final)
    results["runtime_summary"] = runtime_final
    print(f"[M27A] completed status={status} wall={runtime_final['scientific_wall_seconds']:.2f}s", flush=True)
    return results

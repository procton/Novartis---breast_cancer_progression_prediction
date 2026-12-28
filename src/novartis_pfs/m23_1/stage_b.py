"""M23.1 Stage B: leaderboard plausibility, empirical sampling, synthetic survival and selection optimism."""

from __future__ import annotations

import math
import time
from collections import defaultdict
from typing import Any, Mapping, Sequence

import numpy as np
from scipy.optimize import brentq
from scipy.special import expit, logit
from scipy.stats import rankdata

from novartis_pfs.modeling.m6_models import build_comparable_pairs

from .config import audit_identity, canonical_json
from novartis_pfs.metric_utils import verify_official_metric_conventions


def build_leaderboard_algebra(context: Any) -> dict[str, Any]:
    cfg = context.config["stage_b_metric_and_simulation"]
    alg = cfg["algebra"]
    half = float(alg["published_rounding_half_width"])
    combined = [float(x) for x in alg["combined_scores"]]
    registry = [float(x) for x in alg["registry_scores"]]
    rows = []
    feasible_count = 0
    impossible_count = 0
    for c in combined:
        by_reg = {}
        feasible_regs = []
        for r in registry:
            trial = 2.0 * c - r
            feasible = bool(0.0 <= trial <= 1.0)
            lo_round = 2.0 * (c - half) - r
            hi_round = 2.0 * (c + half) - r
            feasible_rounding = bool((lo_round <= 1.0) and (hi_round >= 0.0))
            by_reg[f"{r:.2f}"] = {
                "registry_c_index": r,
                "implied_trial_c_index": float(trial),
                "algebraically_feasible_in_0_1": feasible,
                "rounding_interval_trial_at_combined_half_width": [float(lo_round), float(hi_round)],
                "feasible_under_some_rounding": feasible_rounding,
                "trial_sensitivity_to_registry_plus_minus_0_01": [float(trial - 0.02), float(trial + 0.02)],
            }
            feasible_count += int(feasible)
            impossible_count += int(not feasible)
            if feasible:
                feasible_regs.append(r)
        rows.append({
            "combined_c_index": c,
            "by_registry_c_index": by_reg,
            "minimum_feasible_registry_at_combined": float(max(0.0, 2.0 * c - 1.0)),
            "maximum_feasible_registry_at_combined": float(min(1.0, 2.0 * c)),
            "feasible_registry_range_in_grid": [float(min(feasible_regs)), float(max(feasible_regs))] if feasible_regs else None,
            "feasible_registry_count_in_grid": len(feasible_regs),
        })
    metric_verification = verify_official_metric_conventions(context.config)
    # Explicit illustrative table at registry 0.66 without assuming it is true.
    illustrative_066 = {}
    for c in combined:
        t = 2.0 * c - 0.66
        illustrative_066[f"{c:.2f}"] = {
            "implied_trial_at_registry_0.66": float(t),
            "algebraically_feasible": bool(0.0 <= t <= 1.0),
            "note": "illustrative sensitivity only; 0.66 is not assumed as true leading-team registry performance",
        }
    return {
        **audit_identity(context.config, context.config_sha, context.fingerprint),
        "schema_version": "m23-1-leaderboard-algebra-v1",
        "status": "PASS",
        "scope": {
            "formula": "C_trial = 2*C_combined - C_registry",
            "combined_c_index_definition": "0.5*C_registry + 0.5*C_trial; official within-study Harrell concordance separately by STUDYTYPE",
            "grid_sizes": {"combined": len(combined), "registry": len(registry)},
            "plausible_bounds": [0.0, 1.0],
            "published_rounding_half_width": half,
            "rounding_interpretation": "reported decimal score may represent true value within half-width; derived trial interval computed from combined-score rounding only; separate registry uncertainty sensitivity ±0.01 moves implied trial by ∓0.02",
            "important_limitation": "Algebraic feasibility in [0,1] is only a consistency condition; it says nothing about empirical likelihood, trial sample size, censoring, selection or data construction. No registry value (including 0.66) is assumed.",
        },
        "metric_verification": metric_verification,
        "impossible_combination_count": int(impossible_count),
        "feasible_combination_count": int(feasible_count),
        "feasibility_boundary": {
            "for_combined_gt_0_5": "C_registry must lie in [2*C_combined-1, min(1,2*C_combined)] to yield trial C in [0,1]",
            "leading_score_examples": {
                "0.78": {"required_registry_range_for_feasible_trial": [0.56, 1.0], "implied_trial_if_registry_0.66": 0.90, "implied_trial_if_registry_0.70": 0.86, "implied_trial_if_registry_0.74": 0.82},
                "0.80": {"required_registry_range_for_feasible_trial": [0.60, 1.0], "implied_trial_if_registry_0.66": 0.94, "implied_trial_if_registry_0.70": 0.90, "implied_trial_if_registry_0.74": 0.86},
                "0.82": {"required_registry_range_for_feasible_trial": [0.64, 1.0], "implied_trial_if_registry_0.66": 0.98, "implied_trial_if_registry_0.70": 0.94, "implied_trial_if_registry_0.74": 0.90},
            },
        },
        "matrix": rows,
        "illustrative_registry_0_66_sensitivity_not_assumption": illustrative_066,
    }


# ---------------------------------------------------------------------------
# B2 empirical patient-level resampling
# ---------------------------------------------------------------------------

def _allocate_stratified_counts(sizes: np.ndarray, n: int, *, cap_by_sizes: bool) -> np.ndarray | None:
    sizes = np.asarray(sizes, dtype=int)
    C = len(sizes)
    if n < C or n > int(sizes.sum()):
        return None
    counts = np.ones(C, dtype=int)
    rem = int(n - C)
    capacities = (sizes - 1).astype(float) if cap_by_sizes else np.full(C, np.inf)
    guard = 0
    while rem > 0 and guard < 1000:
        guard += 1
        active = capacities > 0 if cap_by_sizes else np.ones(C, dtype=bool)
        if not active.any():
            break
        p = sizes[active].astype(float)
        p = p / p.sum()
        quotas = rem * p
        floor_add = np.floor(quotas).astype(int)
        if cap_by_sizes:
            floor_add = np.minimum(floor_add, capacities[active].astype(int))
        left = rem - int(floor_add.sum())
        if left > 0:
            frac = quotas - np.floor(quotas)
            order = np.argsort(-frac)
            for idx in order:
                if left <= 0:
                    break
                if (not cap_by_sizes) or floor_add[idx] < int(capacities[active][idx]):
                    floor_add[idx] += 1
                    left -= 1
            while left > 0:
                progressed = False
                for idx in range(len(floor_add)):
                    if left <= 0:
                        break
                    if (not cap_by_sizes) or floor_add[idx] < int(capacities[active][idx]):
                        floor_add[idx] += 1
                        left -= 1
                        progressed = True
                if not progressed:
                    break
        counts[active] += floor_add
        rem = n - int(counts.sum())
        if cap_by_sizes:
            capacities = np.where(counts < sizes, (sizes - counts).astype(float), 0.0)
        if int(floor_add.sum()) == 0:
            break
    if int(counts.sum()) != n:
        return None
    if cap_by_sizes and np.any(counts > sizes):
        return None
    return counts


def _sample_weights(
    rng: np.random.Generator,
    *,
    n_fold: int,
    n_sample: int,
    mode: str,
    stratified: bool,
    strata_indices: list[np.ndarray] | None,
    strata_counts: np.ndarray | None,
) -> np.ndarray | None:
    if mode == "without_replacement":
        if n_sample > n_fold:
            return None
        if not stratified:
            W = np.zeros((1, n_fold), dtype=np.float64)
            idx = rng.choice(n_fold, size=n_sample, replace=False)
            W[0, idx] = 1.0
            return W
        assert strata_indices is not None and strata_counts is not None
        W = np.zeros((1, n_fold), dtype=np.float64)
        for sidx, cnt in zip(strata_indices, strata_counts):
            if cnt > 0:
                chosen = rng.choice(len(sidx), size=int(cnt), replace=False)
                W[0, sidx[chosen]] = 1.0
        return W
    # bootstrap with replacement (caller passes a batch of replicates for efficiency)
    raise AssertionError("batch sampler used below")


def _sample_weights_batch(
    rng: np.random.Generator,
    *,
    B: int,
    n_fold: int,
    n_sample: int,
    mode: str,
    stratified: bool,
    strata_indices: list[np.ndarray] | None,
    strata_counts: np.ndarray | None,
) -> np.ndarray:
    if B == 0:
        return np.zeros((0, n_fold), dtype=np.float64)
    if mode == "without_replacement":
        if n_sample > n_fold:
            return np.zeros((0, n_fold), dtype=np.float64)
        if not stratified:
            W = np.zeros((B, n_fold), dtype=np.float64)
            keys = rng.random((B, n_fold))
            idx = np.argpartition(keys, n_sample - 1, axis=1)[:, :n_sample]
            np.put_along_axis(W, idx, 1.0, axis=1)
            return W
        assert strata_indices is not None and strata_counts is not None
        W = np.zeros((B, n_fold), dtype=np.float64)
        rows_base = np.arange(B)
        for sidx, cnt in zip(strata_indices, strata_counts):
            cnt = int(cnt)
            if cnt == 0:
                continue
            keys = rng.random((B, len(sidx)))
            chosen = np.argpartition(keys, cnt - 1, axis=1)[:, :cnt]
            cols = sidx[chosen]
            W[np.repeat(rows_base, cnt), cols.reshape(-1)] = 1.0
        return W
    if mode == "bootstrap_with_replacement":
        W = np.zeros((B, n_fold), dtype=np.float64)
        if not stratified:
            draws = rng.integers(0, n_fold, size=(B, n_sample))
            rows = np.repeat(np.arange(B), n_sample)
            np.add.at(W, (rows, draws.reshape(-1)), 1.0)
            return W
        assert strata_indices is not None and strata_counts is not None
        for sidx, cnt in zip(strata_indices, strata_counts):
            cnt = int(cnt)
            if cnt == 0:
                continue
            draws = rng.integers(0, len(sidx), size=(B, cnt))
            cols = sidx[draws]
            rows = np.repeat(np.arange(B), cnt)
            np.add.at(W, (rows, cols.reshape(-1)), 1.0)
        return W
    raise AssertionError(f"Unknown sampling mode {mode}")


def _pair_matrices(events: np.ndarray, times: np.ndarray, risk: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    ti = times[:, None]
    tj = times[None, :]
    ei = (events[:, None] == 1)
    ej = (events[None, :] == 1)
    admissible = ei & ((ej & (tj > ti)) | ((~ej) & (tj >= ti)))
    ri = risk[:, None]
    rj = risk[None, :]
    conc = admissible & (ri > rj)
    tie = admissible & (ri == rj)
    return admissible.astype(np.float32), conc.astype(np.float32), tie.astype(np.float32)


def _quantiles(vals: np.ndarray, qs: Sequence[float]) -> dict[str, float]:
    a = np.asarray(vals, dtype=float)
    return {f"{q:.3f}": float(np.quantile(a, q, method="linear")) for q in qs}


def _prop_summary(values: np.ndarray, thresholds: Sequence[float]) -> dict[str, Any]:
    p = float(np.mean(values > 0.0))
    # Exact one-sided zero-exceedance 95% upper bound for probability of positive delta.
    # Here values are score-threshold exceedance probabilities handled separately.
    return {"mean": p, "sd": float(np.std(values, ddof=1)) if len(values) > 1 else 0.0}


def build_empirical_sampling(context: Any) -> dict[str, Any]:
    t0 = time.perf_counter()
    cfg = context.config["stage_b_metric_and_simulation"]["empirical_sampling"]
    master_seed = int(context.config["master_seed"])
    models = list(cfg["models"])
    sizes = [int(x) for x in cfg["sizes"]]
    modes = list(cfg["sampling_modes"])
    strats = list(cfg["stratifications"])
    B = int(cfg["n_replicates"])
    thresholds = [float(x) for x in context.config["stage_b_metric_and_simulation"]["thresholds_for_exceedance"]]
    max_size = max(sizes)
    # Prepare fold data.
    labeled = context.bundle.labeled.set_index("USUBJID")
    fold_data = []
    for key in sorted(context.fold_index):
        meta = context.fold_index[key]
        val_ids = [str(v) for v in meta["val_ids"]]
        times = np.asarray([context.dev_target_lookup[p][1] for p in val_ids], dtype=float)
        events = np.asarray([context.dev_target_lookup[p][0] for p in val_ids], dtype=int)
        cells = np.asarray([str(labeled.loc[p, "cell"]) for p in val_ids], dtype=object)
        ck = context.m23_checkpoints[key]
        preds = {m: np.asarray(ck["clean_arrays"][m], dtype=float) for m in models}
        matrices = {}
        for m in models:
            A, C, T = _pair_matrices(events, times, preds[m])
            matrices[m] = (A, C, T)
        uniq = sorted(set(cells))
        strata_idx = [np.where(cells == u)[0] for u in uniq]
        fold_data.append({
            "key": key,
            "repeat_seed": int(key[0]),
            "n": len(val_ids),
            "events": events,
            "cells": cells,
            "strata_indices": strata_idx,
            "strata_sizes": np.asarray([len(x) for x in strata_idx], dtype=int),
            "matrices": matrices,
            "event_n": int(events.sum()),
        })
    # Results.
    scenarios = []
    scenario_index = 0
    primary_valid_min = B
    for mode in modes:
        for strat in strats:
            stratified = strat == "stratified_event_time_bin"
            for size in sizes:
                scenario_index += 1
                # All folds with N>=size are eligible. Deterministic fold assignment.
                eligible = [i for i, fd in enumerate(fold_data) if fd["n"] >= size]
                if not eligible:
                    scenarios.append({
                        "sampling_mode": mode, "stratification": strat, "sample_size": size,
                        "status": "NOT_SUPPORTED_BY_FOLD_SIZES", "eligible_folds": [],
                    })
                    continue
                rng = np.random.default_rng(master_seed + 10000 * scenario_index + size + (0 if mode == "without_replacement" else 100000))
                fold_assignment = rng.integers(0, len(eligible), size=B)
                cvals = {m: np.full(B, np.nan, dtype=float) for m in models}
                invalid = np.zeros(B, dtype=bool)
                draw_event_frac = np.full(B, np.nan)
                draw_censor_frac = np.full(B, np.nan)
                unique_event_frac = np.full(B, np.nan)
                pair_count = np.full(B, np.nan)
                unique_count = np.full(B, np.nan)
                fold_means = {m: {} for m in models}
                fold_sds = {m: {} for m in models}
                fold_rep_counts = {}
                for local_pos, f_idx in enumerate(eligible):
                    rep_positions = np.where(fold_assignment == local_pos)[0]
                    if len(rep_positions) == 0:
                        continue
                    fd = fold_data[f_idx]
                    counts = None
                    if stratified:
                        counts = _allocate_stratified_counts(fd["strata_sizes"], size, cap_by_sizes=(mode == "without_replacement"))
                        if counts is None:
                            # fallback skip; should not occur
                            invalid[rep_positions] = True
                            continue
                    W = _sample_weights_batch(
                        rng, B=len(rep_positions), n_fold=fd["n"], n_sample=size,
                        mode=mode, stratified=stratified,
                        strata_indices=fd["strata_indices"] if stratified else None,
                        strata_counts=counts if stratified else None,
                    )
                    if W.shape[0] == 0:
                        invalid[rep_positions] = True
                        continue
                    draw_n = W.sum(axis=1)
                    events = fd["events"]
                    unique_mask = W > 0
                    unique_n = unique_mask.sum(axis=1)
                    draw_event_frac[rep_positions] = (W @ events) / draw_n
                    draw_censor_frac[rep_positions] = 1.0 - draw_event_frac[rep_positions]
                    unique_event_frac[rep_positions] = (unique_mask @ events) / unique_n
                    unique_count[rep_positions] = unique_n
                    for m in models:
                        A, C, T = fd["matrices"][m]
                        denom = ((W @ A) * W).sum(axis=1)
                        num = ((W @ C) * W).sum(axis=1) + 0.5 * ((W @ T) * W).sum(axis=1)
                        good = denom > 0
                        vals = np.full(len(rep_positions), np.nan)
                        vals[good] = num[good] / denom[good]
                        cvals[m][rep_positions] = vals
                        pair_count[rep_positions] = denom
                        invalid[rep_positions] |= ~good
                        # Store per-fold summaries for valid reps.
                        gv = vals[good]
                        if len(gv) > 0:
                            fold_means[m][f"{fd['key'][0]}:{fd['key'][1]}"] = float(np.mean(gv))
                            fold_sds[m][f"{fd['key'][0]}:{fd['key'][1]}"] = float(np.std(gv, ddof=1)) if len(gv) > 1 else 0.0
                        fold_rep_counts[f"{fd['key'][0]}:{fd['key'][1]}"] = int(good.sum())
                summary = {
                    "sampling_mode": mode,
                    "stratification": strat,
                    "sample_size": size,
                    "status": "COMPLETE",
                    "requested_replicates": B,
                    "eligible_folds": [f"{fold_data[i]['key'][0]}:{fold_data[i]['key'][1]}" for i in eligible],
                    "fold_assignment_counts": {f"{fold_data[f_idx]['key'][0]}:{fold_data[f_idx]['key'][1]}": int((fold_assignment == lp).sum()) for lp, f_idx in enumerate(eligible)},
                    "distribution": {
                        "draw_weighted_event_fraction_mean": float(np.nanmean(draw_event_frac)),
                        "draw_weighted_event_fraction_sd": float(np.nanstd(draw_event_frac, ddof=1)),
                        "draw_weighted_censoring_fraction_mean": float(np.nanmean(draw_censor_frac)),
                        "unique_patient_event_fraction_mean": float(np.nanmean(unique_event_frac)),
                        "unique_patient_count_mean": float(np.nanmean(unique_count)),
                        "comparable_pairs_mean": float(np.nanmean(pair_count)),
                        "comparable_pairs_min": float(np.nanmin(pair_count)),
                        "comparable_pairs_max": float(np.nanmax(pair_count)),
                    },
                    "models": {},
                }
                for m in models:
                    vals = cvals[m]
                    valid_mask = ~invalid & np.isfinite(vals)
                    valid_vals = vals[valid_mask]
                    valid_count = int(valid_mask.sum())
                    invalid_count = int(B - valid_count)
                    primary_valid_min = min(primary_valid_min, valid_count)
                    qs = _quantiles(valid_vals, [0.05, 0.10, 0.50, 0.90, 0.95, 0.99, 0.999])
                    mean = float(np.mean(valid_vals)) if valid_count else None
                    sd = float(np.std(valid_vals, ddof=1)) if valid_count > 1 else None
                    exceed = {}
                    for th in thresholds:
                        k = int(np.sum(valid_vals >= th))
                        phat = float(k / valid_count) if valid_count else None
                        mc_se = float(math.sqrt(max(phat * (1.0 - phat), 0.0) / valid_count)) if valid_count and phat is not None else None
                        upper95 = float(1.0 - 0.05 ** (1.0 / valid_count)) if valid_count and k == 0 else None
                        exceed[f"{th:.2f}"] = {
                            "count": k,
                            "frequency": phat,
                            "monte_carlo_se": mc_se,
                            "zero_exceedance_one_sided_95_upper_bound": upper95,
                        }
                    # Between-fold and repeat dependence.
                    by_rep: dict[str, list[float]] = defaultdict(list)
                    for fk, mv in fold_means[m].items():
                        by_rep[fk.split(":")[0]].append(mv)
                    repeat_means = {r: float(np.mean(v)) for r, v in sorted(by_rep.items())}
                    repeat_sds = {r: float(np.std(v, ddof=1)) if len(v) > 1 else 0.0 for r, v in sorted(by_rep.items())}
                    fold_mean_vals = np.asarray(list(fold_means[m].values()), dtype=float)
                    within_sds = [fold_sds[m][fk] for fk in fold_means[m] if np.isfinite(fold_sds[m][fk])]
                    summary["models"][m] = {
                        "valid_replicates": valid_count,
                        "invalid_replicates": invalid_count,
                        "mean": mean,
                        "sd_ddof1": sd,
                        "median": float(np.median(valid_vals)) if valid_count else None,
                        "quantiles": qs,
                        "monte_carlo_se_of_mean": float(sd / math.sqrt(valid_count)) if valid_count > 1 and sd is not None else None,
                        "threshold_exceedance": exceed,
                        "fold_dependence": {
                            "per_fold_mean_c": fold_means[m],
                            "per_fold_sd_c": fold_sds[m],
                            "per_fold_valid_counts": fold_rep_counts,
                            "between_fold_sd_of_fold_means": float(np.std(fold_mean_vals, ddof=1)) if len(fold_mean_vals) > 1 else 0.0,
                            "mean_within_fold_sd": float(np.mean(within_sds)) if within_sds else 0.0,
                            "repeat_means": repeat_means,
                            "repeat_sds_of_fold_means": repeat_sds,
                        },
                    }
                scenarios.append(summary)
    report = {
        **audit_identity(context.config, context.config_sha, context.fingerprint),
        "schema_version": "m23-1-empirical-sampling-sensitivity-v1",
        "status": "PASS",
        "scope": {
            "models_used": models,
            "source": "accepted M23 clean development OOF predictions from checksum-verified checkpoints; within-fold predictions only",
            "patients": 974,
            "outer_folds": 15,
            "repeat_seeds": [2027, 2028, 2029],
            "sizes": sizes,
            "sampling_modes": modes,
            "stratifications": strats,
            "primary_requested_replicates_per_scenario": B,
            "primary_min_valid_replicates": int(primary_valid_min),
            "fold_selection": cfg["fold_selection"],
            "stratification_definition": cfg["stratification_definition"],
            "invalid_replicate_policy": cfg["invalid_replicate_policy"],
            "no_cross_fold_or_cross_repeat_score_pooling_in_a_replicate": True,
            "registry_resampling_is_not_empirical_trial_performance_distribution": True,
            "computational_budget_note": "deterministic NumPy simulation; no new predictive model fitting; all reported frequencies descriptive",
        },
        "scenarios": scenarios,
        "thresholds": thresholds,
    }
    return report


# ---------------------------------------------------------------------------
# B3 synthetic survival simulation
# ---------------------------------------------------------------------------

def _population_c_theory(beta: float) -> float:
    if beta <= 0.0:
        return 0.5
    from scipy.integrate import quad
    # D = Z_i - Z_j ~ N(0, 2); pdf = exp(-d^2/4)/sqrt(4*pi)
    val, _err = quad(
        lambda d: 2.0 * math.exp(-d * d / 4.0) / math.sqrt(4.0 * math.pi) * expit(beta * d),
        0.0, np.inf, epsabs=1e-12, epsrel=1e-12, limit=200,
    )
    return float(val)


def _calibrate_beta(target_c: float) -> float:
    from scipy.optimize import brentq
    if target_c <= 0.5:
        return 0.0
    if target_c >= 0.999999:
        raise ValueError("Target C too close to 1")
    return float(brentq(lambda b: _population_c_theory(b) - target_c, 0.0, 12.0, xtol=1e-12, rtol=1e-12))


def _gauss_hermite_nodes(n: int = 80) -> tuple[np.ndarray, np.ndarray]:
    x, w = np.polynomial.hermite.hermgauss(n)
    return math.sqrt(2.0) * x, w / math.sqrt(math.pi)


_GH_Z, _GH_W = _gauss_hermite_nodes()


def _calibrate_random_censor_gamma(beta: float, target_censor: float) -> float:
    def f(logg: float) -> float:
        g = math.exp(logg)
        return float(np.sum(_GH_W * g / (g + np.exp(beta * _GH_Z))) - target_censor)
    return float(math.exp(brentq(lambda x: f(x), -40.0, 40.0, xtol=1e-12, rtol=1e-12)))


def _calibrate_administrative_tau(beta: float, target_censor: float) -> float:
    def f(logt: float) -> float:
        t = math.exp(logt)
        return float(np.sum(_GH_W * np.exp(-t * np.exp(beta * _GH_Z))) - target_censor)
    return float(math.exp(brentq(lambda x: f(x), -40.0, 40.0, xtol=1e-12, rtol=1e-12)))


def _calibrate_informative_gamma0(beta: float, target_censor: float, phi: float) -> float:
    def f(logg: float) -> float:
        g = math.exp(logg)
        return float(np.sum(_GH_W * g / (g + np.exp((beta - phi) * _GH_Z))) - target_censor)
    return float(math.exp(brentq(lambda x: f(x), -40.0, 40.0, xtol=1e-12, rtol=1e-12)))


def _harrell_c_batch(times: np.ndarray, events: np.ndarray, risk: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Vectorized within-batch Harrell C; arrays shape (R,n)."""
    ti = times[:, :, None]
    tj = times[:, None, :]
    ei = (events[:, :, None] == 1)
    ej = (events[:, None, :] == 1)
    admissible = ei & ((ej & (tj > ti)) | ((~ej) & (tj >= ti)))
    ri = risk[:, :, None]
    rj = risk[:, None, :]
    conc = admissible & (ri > rj)
    tie = admissible & (ri == rj)
    denom = admissible.sum(axis=(1, 2)).astype(float)
    num = conc.sum(axis=(1, 2)).astype(float) + 0.5 * tie.sum(axis=(1, 2)).astype(float)
    c = np.full(len(times), np.nan, dtype=float)
    good = denom > 0
    c[good] = num[good] / denom[good]
    return c, denom


def _simulate_survival_cell(
    *,
    beta: float,
    n: int,
    censor_fraction: float,
    mechanism: str,
    n_replicates: int,
    seed: int,
    batch_size: int,
    thresholds: Sequence[float],
    censor_phi: float | None = None,
) -> dict[str, Any]:
    if mechanism == "independent_random_exponential":
        gamma = _calibrate_random_censor_gamma(beta, censor_fraction)
        tau = None
        gamma0 = gamma
    elif mechanism == "administrative_fixed_horizon":
        tau = _calibrate_administrative_tau(beta, censor_fraction)
        gamma = None
        gamma0 = None
    elif mechanism == "informative_random_exponential":
        if censor_phi is None:
            raise ValueError("Informative mechanism requires censor_phi")
        gamma0 = _calibrate_informative_gamma0(beta, censor_fraction, censor_phi)
        gamma = None
        tau = None
    else:
        raise ValueError(f"Unknown censoring mechanism: {mechanism}")
    rng = np.random.default_rng(int(seed))
    cvals = []
    cens_frac = []
    event_frac = []
    pair_counts = []
    for start in range(0, n_replicates, batch_size):
        b = min(batch_size, n_replicates - start)
        z = rng.standard_normal((b, n))
        unit_event = rng.exponential(1.0, size=(b, n))
        t_event = unit_event * np.exp(-beta * z)
        if mechanism == "independent_random_exponential":
            unit_c = rng.exponential(1.0, size=(b, n))
            t_censor = unit_c / gamma
            obs = np.minimum(t_event, t_censor)
            ev = (t_event <= t_censor).astype(int)
        elif mechanism == "administrative_fixed_horizon":
            obs = np.minimum(t_event, float(tau))
            ev = (t_event <= float(tau)).astype(int)
        else:
            unit_c = rng.exponential(1.0, size=(b, n))
            rate_c = gamma0 * np.exp(float(censor_phi) * z)
            t_censor = unit_c / rate_c
            obs = np.minimum(t_event, t_censor)
            ev = (t_event <= t_censor).astype(int)
        c_batch, pairs_batch = _harrell_c_batch(obs, ev, z)
        cvals.extend(c_batch.tolist())
        pair_counts.extend(pairs_batch.tolist())
        cens_frac.extend((1.0 - ev.mean(axis=1)).tolist())
        event_frac.extend(ev.mean(axis=1).tolist())
    arr = np.asarray(cvals, dtype=float)
    valid = np.isfinite(arr)
    arr_v = arr[valid]
    qs = _quantiles(arr_v, [0.05, 0.10, 0.50, 0.90, 0.95, 0.99, 0.999])
    exc = {}
    valid_n = int(valid.sum())
    for th in thresholds:
        k = int(np.sum(arr_v >= th)) if valid_n else 0
        phat = float(k / valid_n) if valid_n else None
        mc_se = float(math.sqrt(max(phat * (1.0 - phat), 0.0) / valid_n)) if valid_n and phat is not None else None
        upper = float(1.0 - 0.05 ** (1.0 / valid_n)) if valid_n and k == 0 else None
        exc[f"{th:.2f}"] = {
            "count": k,
            "frequency": phat,
            "monte_carlo_se": mc_se,
            "zero_exceedance_one_sided_95_upper_bound": upper,
        }
    return {
        "n_replicates_requested": int(n_replicates),
        "valid_replicates": valid_n,
        "invalid_replicates": int((~valid).sum()),
        "beta_log_hazard_per_sd": float(beta),
        "hazard_ratio_per_sd": float(math.exp(beta)),
        "calibration_scale_parameters": {
            "random_censor_gamma": None if gamma is None else float(gamma),
            "administrative_tau": None if tau is None else float(tau),
            "informative_gamma0": None if gamma0 is None else float(gamma0),
            "informative_phi": None if censor_phi is None else float(censor_phi),
        },
        "realized_censoring_fraction_mean": float(np.mean(cens_frac)),
        "realized_censoring_fraction_sd": float(np.std(cens_frac, ddof=1)) if len(cens_frac) > 1 else 0.0,
        "realized_event_fraction_mean": float(np.mean(event_frac)),
        "comparable_pairs_mean": float(np.mean(pair_counts)),
        "comparable_pairs_min": float(np.min(pair_counts)),
        "comparable_pairs_max": float(np.max(pair_counts)),
        "c_index_mean": float(np.mean(arr_v)) if len(arr_v) else None,
        "c_index_sd_ddof1": float(np.std(arr_v, ddof=1)) if len(arr_v) > 1 else None,
        "c_index_median": float(np.median(arr_v)) if len(arr_v) else None,
        "c_index_quantiles": qs,
        "monte_carlo_se_of_mean": float(np.std(arr_v, ddof=1) / math.sqrt(len(arr_v))) if len(arr_v) > 1 else None,
        "threshold_exceedance": exc,
    }


def build_synthetic_survival(context: Any) -> dict[str, Any]:
    t0 = time.perf_counter()
    cfg = context.config["stage_b_metric_and_simulation"]["synthetic_survival"]
    master_seed = int(context.config["master_seed"])
    targets = [float(x) for x in cfg["target_population_discrimination"]]
    thresholds = [float(x) for x in cfg["thresholds_for_exceedance"]]
    batch_size = int(cfg["batch_size_for_pairwise_cindex"])
    betas = {t: _calibrate_beta(t) for t in targets}
    ref_pairs = int(cfg["reference_validation_sample_pairs"])
    ref_seed_base = master_seed + int(cfg["reference_validation_seed_offset"])
    reference_checks = {}
    for ti, target in enumerate(targets):
        beta = betas[target]
        rng_ref = np.random.default_rng(ref_seed_base + ti)
        total = 0
        conc = 0
        remaining = ref_pairs
        while remaining > 0:
            b = min(50000, remaining)
            z1 = rng_ref.standard_normal(b)
            z2 = rng_ref.standard_normal(b)
            e1 = rng_ref.exponential(1.0, size=b)
            e2 = rng_ref.exponential(1.0, size=b)
            t1 = e1 * np.exp(-beta * z1)
            t2 = e2 * np.exp(-beta * z2)
            ok = ((z1 > z2) & (t1 < t2)) | ((z1 < z2) & (t1 > t2))
            total += b
            conc += int(ok.sum())
            remaining -= b
        ph = float(conc / total)
        theory = _population_c_theory(beta)
        se = math.sqrt(max(ph * (1.0 - ph), 1e-15) / total)
        reference_checks[f"{target:.2f}"] = {
            "beta_log_hazard_per_sd": float(beta),
            "hazard_ratio_per_sd": float(math.exp(beta)),
            "theoretical_population_c_index": float(theory),
            "independent_reference_mc_c_index": ph,
            "mc_se": float(se),
            "abs_difference": abs(ph - theory),
            "reference_pairs": total,
            "calibration_verified_within_0_003": bool(abs(ph - theory) <= 0.003),
        }
    main_cells = []
    cell_idx = 0
    for target in targets:
        beta = betas[target]
        for size_group in ("registry", "trial"):
            for n in [int(x) for x in cfg["sample_sizes"][size_group]]:
                for cen in [float(x) for x in cfg["censoring_fractions"]]:
                    for mechanism in cfg["censoring_mechanisms"]:
                        cell_idx += 1
                        res = _simulate_survival_cell(
                            beta=beta, n=n, censor_fraction=cen, mechanism=mechanism,
                            n_replicates=int(cfg["primary_replicates_per_cell"]),
                            seed=master_seed + 1000 * cell_idx + 17,
                            batch_size=batch_size, thresholds=thresholds,
                        )
                        res.update({
                            "target_population_c_index": target,
                            "size_group": size_group,
                            "sample_size": n,
                            "target_censoring_fraction": cen,
                            "censoring_mechanism": mechanism,
                        })
                        main_cells.append(res)
    focused_cells = []
    fcfg = cfg["focused_high_resolution"]
    f_idx = 0
    for target in [float(x) for x in fcfg["targets"]]:
        beta = betas[target]
        for n in [int(x) for x in fcfg["sample_sizes"]]:
            size_group = "trial" if n == 121 else "registry"
            for cen in [float(x) for x in fcfg["censoring_fractions"]]:
                for mechanism in fcfg["mechanisms"]:
                    f_idx += 1
                    res = _simulate_survival_cell(
                        beta=beta, n=n, censor_fraction=cen, mechanism=mechanism,
                        n_replicates=int(fcfg["replicates_per_cell"]),
                        seed=master_seed + 900000 + 1000 * f_idx + 31,
                        batch_size=batch_size, thresholds=thresholds,
                    )
                    res.update({
                        "target_population_c_index": target,
                        "size_group": size_group,
                        "sample_size": n,
                        "target_censoring_fraction": cen,
                        "censoring_mechanism": mechanism,
                    })
                    focused_cells.append(res)
    informative_cells = []
    icfg = cfg["informative_censoring_sensitivity"]
    i_idx = 0
    for target in [float(x) for x in icfg["targets"]]:
        beta = betas[target]
        for n in [int(x) for x in icfg["sample_sizes"]]:
            for mult in [float(x) for x in icfg["censor_hazard_multipliers"]]:
                phi = float(math.log(mult))
                i_idx += 1
                res = _simulate_survival_cell(
                    beta=beta, n=n, censor_fraction=float(icfg["target_censoring_fraction"]),
                    mechanism="informative_random_exponential", censor_phi=phi,
                    n_replicates=int(icfg["replicates_per_cell"]),
                    seed=master_seed + 1800000 + 1000 * i_idx + 43,
                    batch_size=batch_size, thresholds=thresholds,
                )
                res.update({
                    "target_population_c_index": target,
                    "sample_size": n,
                    "target_censoring_fraction": float(icfg["target_censoring_fraction"]),
                    "censor_hazard_multiplier": mult,
                    "censor_phi": phi,
                })
                informative_cells.append(res)
    ph_table = {
        f"{float(t):.2f}": reference_checks[f"{float(t):.2f}"]
        for t in [float(x) for x in cfg["ph_coefficient_report_targets"]]
    }
    return {
        **audit_identity(context.config, context.config_sha, context.fingerprint),
        "schema_version": "m23-1-synthetic-survival-simulation-v1",
        "status": "PASS",
        "scope": {
            "synthetic_only_no_competition_patients_or_hidden_records": True,
            "latent_prognostic_distribution": cfg["latent_prognostic_distribution"],
            "event_model": cfg["event_model"],
            "population_discrimination_definition": cfg["population_discrimination_definition"],
            "targets": targets,
            "sample_sizes": cfg["sample_sizes"],
            "censoring_fractions": cfg["censoring_fractions"],
            "censoring_mechanisms": cfg["censoring_mechanisms"],
            "primary_replicates_per_cell": int(cfg["primary_replicates_per_cell"]),
            "focused_high_resolution": fcfg,
            "informative_censoring_sensitivity": icfg,
            "no_universal_c_to_hazard_ratio_conversion": True,
            "results_depend_on_assumed_prognostic_distribution_event_time_censoring_observation": True,
            "no_silent_removal_of_unfavorable_or_incompatible_scenarios": True,
        },
        "ph_coefficient_and_hazard_ratio": {
            "note": "Hazard ratio per 1-SD latent prognostic Z; depends on Z distribution, event model, baseline hazard and censoring. No universal one-to-one C-index to hazard ratio mapping.",
            "targets": ph_table,
        },
        "population_discrimination_reference_verification": reference_checks,
        "main_grid": main_cells,
        "focused_high_resolution_results": focused_cells,
        "informative_censoring_sensitivity_results": informative_cells,
        "thresholds": thresholds,
    }


# ---------------------------------------------------------------------------
# B4 selection optimism
# ---------------------------------------------------------------------------

def _binary_concordance_batch(P: np.ndarray, y: np.ndarray) -> np.ndarray:
    """AUC-equivalent binary concordance for P shape (B,C,n) and y (B,n)."""
    B, C, n = P.shape
    ranks = rankdata(P.reshape(B * C, n), axis=1, method="average").reshape(B, C, n)
    n1 = y.sum(axis=1)
    n0 = n - n1
    sum_pos = (ranks * y[:, None, :]).sum(axis=2)
    out = np.full((B, C), np.nan, dtype=float)
    valid = (n1 > 0) & (n0 > 0)
    out[valid] = (sum_pos[valid] - (n1[valid] * (n1[valid] + 1) / 2.0)[:, None]) / (n1[valid] * n0[valid])[:, None]
    return out


def _mean_offdiag_corr(P: np.ndarray) -> np.ndarray:
    """Mean off-diagonal candidate correlation for P shape (B,C,n)."""
    B, C, n = P.shape
    if C <= 1:
        return np.full(B, np.nan)
    Pc = P - P.mean(axis=2, keepdims=True)
    norms = np.sqrt((Pc ** 2).sum(axis=2, keepdims=True))
    valid = norms > 0
    Z = np.divide(Pc, norms, out=np.zeros_like(Pc), where=valid)
    S = Z.sum(axis=1)
    sum_sq = (S ** 2).sum(axis=1)
    return (sum_sq - C) / (C * (C - 1))


def build_selection_optimism(context: Any) -> dict[str, Any]:
    t0 = time.perf_counter()
    cfg = context.config["stage_b_metric_and_simulation"]["selection_optimism"]
    master_seed = int(context.config["master_seed"])
    counts = [int(x) for x in cfg["candidate_counts"]]
    corrs = [float(x) for x in cfg["prediction_correlations"]]
    n_pub = int(cfg["n_public_like"])
    n_eval = int(cfg["n_independent_evaluation"])
    R = int(cfg["n_replicates_per_correlation"])
    max_c = max(counts)
    thresholds = [float(x) for x in cfg["thresholds"]]
    signal = 1.0
    chunk = 20
    results = []
    for ci, rho in enumerate(corrs):
        rng = np.random.default_rng(master_seed + 500000 + 7919 * ci)
        err_sd = float(math.sqrt(signal ** 2 * (1.0 - rho) / rho))
        auc_pub = np.full((R, max_c), np.nan, dtype=float)
        auc_eval = np.full((R, max_c), np.nan, dtype=float)
        realized_corr = np.full(R, np.nan, dtype=float)
        for start in range(0, R, chunk):
            b = min(chunk, R - start)
            theta_pub = rng.standard_normal((b, n_pub))
            theta_eval = rng.standard_normal((b, n_eval))
            y_pub = (rng.random((b, n_pub)) < expit(signal * theta_pub)).astype(int)
            y_eval = (rng.random((b, n_eval)) < expit(signal * theta_eval)).astype(int)
            E_pub = rng.standard_normal((b, max_c, n_pub))
            E_eval = rng.standard_normal((b, max_c, n_eval))
            P_pub = signal * theta_pub[:, None, :] + err_sd * E_pub
            P_eval = signal * theta_eval[:, None, :] + err_sd * E_eval
            auc_pub[start:start + b] = _binary_concordance_batch(P_pub, y_pub)
            auc_eval[start:start + b] = _binary_concordance_batch(P_eval, y_eval)
            realized_corr[start:start + b] = _mean_offdiag_corr(P_pub)
        valid_reps = np.isfinite(auc_pub).all(axis=1) & np.isfinite(auc_eval).all(axis=1)
        valid_count = int(valid_reps.sum())
        candidate_results = {}
        for k in counts:
            if k > max_c:
                continue
            pub_k = auc_pub[valid_reps][:, :k]
            eval_k = auc_eval[valid_reps][:, :k]
            best_idx = np.argmax(pub_k, axis=1)
            best_pub = pub_k[np.arange(valid_count), best_idx]
            selected_eval = eval_k[np.arange(valid_count), best_idx]
            mean_eval_all = eval_k.mean(axis=1)
            optimism = best_pub - selected_eval
            winner_curse_vs_mean = best_pub - mean_eval_all
            exc = {}
            for th in thresholds:
                kp = int(np.sum(best_pub >= th))
                ke = int(np.sum(selected_eval >= th))
                exc[f"{th:.2f}"] = {
                    "best_public_count": kp,
                    "best_public_frequency": float(kp / valid_count),
                    "best_public_zero_exceedance_one_sided_95_upper_bound": float(1.0 - 0.05 ** (1.0 / valid_count)) if kp == 0 else None,
                    "selected_independent_eval_count": ke,
                    "selected_independent_eval_frequency": float(ke / valid_count),
                    "selected_independent_eval_zero_exceedance_one_sided_95_upper_bound": float(1.0 - 0.05 ** (1.0 / valid_count)) if ke == 0 else None,
                }
            candidate_results[f"k={k}"] = {
                "candidate_count": k,
                "mean_best_observed_public_score": float(np.mean(best_pub)),
                "median_best_observed_public_score": float(np.median(best_pub)),
                "best_public_quantiles": _quantiles(best_pub, [0.05, 0.10, 0.50, 0.90, 0.95, 0.99, 0.999]),
                "selection_optimism_public_minus_selected_independent_eval_mean": float(np.mean(optimism)),
                "selection_optimism_median": float(np.median(optimism)),
                "selection_optimism_quantiles": _quantiles(optimism, [0.05, 0.10, 0.50, 0.90, 0.95, 0.99]),
                "winner_curse_best_public_minus_mean_independent_eval_mean": float(np.mean(winner_curse_vs_mean)),
                "winner_curse_quantiles": _quantiles(winner_curse_vs_mean, [0.05, 0.10, 0.50, 0.90, 0.95, 0.99]),
                "independent_eval_selected_mean": float(np.mean(selected_eval)),
                "independent_eval_selected_median": float(np.median(selected_eval)),
                "independent_eval_selected_quantiles": _quantiles(selected_eval, [0.05, 0.10, 0.50, 0.90, 0.95, 0.99, 0.999]),
                "mean_individual_candidate_public": float(np.mean(pub_k)),
                "mean_individual_candidate_independent_eval": float(np.mean(eval_k)),
                "threshold_exceedance": exc,
                "monte_carlo_se_mean_best_public": float(np.std(best_pub, ddof=1) / math.sqrt(valid_count)),
                "monte_carlo_se_mean_optimism": float(np.std(optimism, ddof=1) / math.sqrt(valid_count)),
            }
        corr_vals = realized_corr[valid_reps]
        results.append({
            "target_prediction_correlation": rho,
            "realized_offdiag_correlation_mean": float(np.mean(corr_vals)) if valid_count else None,
            "realized_offdiag_correlation_sd": float(np.std(corr_vals, ddof=1)) if valid_count > 1 else None,
            "realized_offdiag_correlation_min": float(np.min(corr_vals)) if valid_count else None,
            "realized_offdiag_correlation_max": float(np.max(corr_vals)) if valid_count else None,
            "requested_replicates": R,
            "valid_replicates": valid_count,
            "invalid_replicates": int(R - valid_count),
            "by_candidate_count": candidate_results,
        })
    return {
        **audit_identity(context.config, context.config_sha, context.fingerprint),
        "schema_version": "m23-1-selection-optimism-v1",
        "status": "PASS",
        "scope": {
            "offline_synthetic_only_no_leaderboard_probing_or_strategy_recommendation": True,
            "shared_latent_population_and_outcomes_within_replicate": True,
            "outcome_model": cfg["outcome_model"],
            "score": cfg["score"],
            "n_public_like": n_pub,
            "n_independent_evaluation": n_eval,
            "candidate_counts": counts,
            "prediction_correlations": corrs,
            "replicates_per_correlation": R,
            "selection_optimism_definition": "mean(best observed public-like score - score of same selected candidate on newly generated independent evaluation patients); negative/zero values possible due independent evaluation noise",
            "winner_curse_definition": "mean(best observed public-like score - mean evaluation score across all candidates)",
            "thresholds": thresholds,
            "zero_exceedance_policy": "valid one-sided 95% Monte Carlo upper bound 1-0.05^(1/valid_replicates)",
            "candidate_correlations_realized_reported": True,
            "no_actual_leaderboard_or_submission_strategy": True,
        },
        "results": results,
    }

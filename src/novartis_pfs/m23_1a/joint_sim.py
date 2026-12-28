"""M23.1a Correction B: joint two-study synthetic combined C-index simulation."""

from __future__ import annotations

import hashlib
import math
import time
from typing import Any, Mapping, Sequence

import numpy as np
from scipy.optimize import brentq
from scipy.special import expit
from scipy.stats import binom

_GH_X, _GH_W = None, None


def _gh_nodes() -> tuple[np.ndarray, np.ndarray]:
    global _GH_X, _GH_W
    if _GH_X is None:
        x, w = np.polynomial.hermite.hermgauss(96)
        _GH_X = math.sqrt(2.0) * x
        _GH_W = w / math.sqrt(math.pi)
    return _GH_X, _GH_W


def population_c_theory(beta: float) -> float:
    if beta <= 0.0:
        return 0.5
    from scipy.integrate import quad
    val, _ = quad(lambda d: 2.0 * math.exp(-d * d / 4.0) / math.sqrt(4.0 * math.pi) * expit(beta * d), 0.0, np.inf, epsabs=1e-12, epsrel=1e-12, limit=200)
    return float(val)


def calibrate_beta(target_c: float) -> float:
    if target_c <= 0.5:
        return 0.0
    if target_c >= 0.999999:
        raise ValueError("Target C too close to 1")
    return float(brentq(lambda b: population_c_theory(b) - target_c, 0.0, 12.0, xtol=1e-12, rtol=1e-12))


def _censoring_params(beta: float, censor_fraction: float, mechanism: str, phi: float | None = None) -> dict[str, Any]:
    if mechanism == "independent_random_exponential":
        z, w = _gh_nodes()
        f = lambda logg: float(np.sum(w * math.exp(logg) / (math.exp(logg) + np.exp(beta * z))) - censor_fraction)
        gamma = math.exp(brentq(f, -40.0, 40.0, xtol=1e-12, rtol=1e-12))
        return {"gamma": gamma, "tau": None, "gamma0": gamma, "phi": None}
    if mechanism == "administrative_fixed_horizon":
        z, w = _gh_nodes()
        f = lambda logt: float(np.sum(w * np.exp(-math.exp(logt) * np.exp(beta * z))) - censor_fraction)
        tau = math.exp(brentq(f, -40.0, 40.0, xtol=1e-12, rtol=1e-12))
        return {"gamma": None, "tau": tau, "gamma0": None, "phi": None}
    if mechanism == "informative_random_exponential":
        if phi is None:
            raise ValueError("informative mechanism needs phi")
        z, w = _gh_nodes()
        f = lambda logg: float(np.sum(w * math.exp(logg) / (math.exp(logg) + np.exp((beta - phi) * z))) - censor_fraction)
        gamma0 = math.exp(brentq(f, -40.0, 40.0, xtol=1e-12, rtol=1e-12))
        return {"gamma": None, "tau": None, "gamma0": gamma0, "phi": float(phi)}
    raise ValueError(f"Unknown mechanism: {mechanism}")


def observed_population_c(beta: float, censor_fraction: float, mechanism: str, *, phi: float | None, n_pairs: int, seed: int) -> dict[str, Any]:
    """Pair-level Monte Carlo estimate of population Harrell C under censoring.

    For two independent subjects with risks Z1,Z2 and observed (T,E), the pair is
    comparable if the earlier observed subject has an event; concordant if that
    earlier-event subject also has higher risk. No ties in continuous synthetic data.
    """
    params = _censoring_params(beta, censor_fraction, mechanism, phi)
    rng = np.random.default_rng(int(seed))
    total_comparable = 0
    total_concordant = 0
    remaining = int(n_pairs)
    better = 0
    while remaining > 0:
        b = min(100000, remaining)
        z1 = rng.standard_normal(b)
        z2 = rng.standard_normal(b)
        e1 = rng.exponential(1.0, size=b) * np.exp(-beta * z1)
        e2 = rng.exponential(1.0, size=b) * np.exp(-beta * z2)
        if mechanism == "independent_random_exponential":
            c1 = rng.exponential(1.0, size=b) / params["gamma"]
            c2 = rng.exponential(1.0, size=b) / params["gamma"]
        elif mechanism == "administrative_fixed_horizon":
            c1 = np.full(b, params["tau"])
            c2 = np.full(b, params["tau"])
        else:
            c1 = rng.exponential(1.0, size=b) / (params["gamma0"] * np.exp(params["phi"] * z1))
            c2 = rng.exponential(1.0, size=b) / (params["gamma0"] * np.exp(params["phi"] * z2))
        t1 = np.minimum(e1, c1)
        t2 = np.minimum(e2, c2)
        ev1 = e1 <= c1
        ev2 = e2 <= c2
        first = t1 < t2
        second = t2 < t1
        comp = (first & ev1) | (second & ev2)
        conc = (first & ev1 & (z1 > z2)) | (second & ev2 & (z2 > z1))
        total_comparable += int(comp.sum())
        total_concordant += int(conc.sum())
        remaining -= b
    c = total_concordant / total_comparable if total_comparable > 0 else None
    se = math.sqrt(max(c * (1.0 - c), 1e-15) / total_comparable) if c is not None and total_comparable > 0 else None
    return {
        "observed_population_c": c,
        "comparability_fraction": float(total_comparable / n_pairs),
        "comparable_pair_samples": int(total_comparable),
        "mc_se": se,
        "censoring_parameters": params,
    }


def latent_reference_check(beta: float, target: float, n_pairs: int, seed: int) -> dict[str, Any]:
    rng = np.random.default_rng(int(seed))
    total = 0
    conc = 0
    rem = int(n_pairs)
    while rem > 0:
        b = min(100000, rem)
        z1 = rng.standard_normal(b)
        z2 = rng.standard_normal(b)
        e1 = rng.exponential(1.0, size=b) * np.exp(-beta * z1)
        e2 = rng.exponential(1.0, size=b) * np.exp(-beta * z2)
        ok = ((z1 > z2) & (e1 < e2)) | ((z1 < z2) & (e1 > e2))
        conc += int(ok.sum())
        total += b
        rem -= b
    theory = population_c_theory(beta)
    mc = conc / total
    se = math.sqrt(max(mc * (1 - mc), 1e-15) / total)
    return {
        "beta": float(beta),
        "target_latent_population_c": float(target),
        "theory_population_c": float(theory),
        "independent_reference_pair_c": float(mc),
        "mc_se": float(se),
        "abs_diff_vs_target": abs(float(mc) - float(target)),
        "verified_within_0.005": bool(abs(float(mc) - float(target)) <= 0.005),
        "reference_pairs": int(total),
    }


def harrell_c_batch(times: np.ndarray, events: np.ndarray, risk: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Vectorized Patient-level Harrell C; shapes (replicates, n)."""
    ti = times[:, :, None]
    tj = times[:, None, :]
    ei = events[:, :, None] == 1
    ej = events[:, None, :] == 1
    admissible = ei & ((ej & (tj > ti)) | ((~ej) & (tj >= ti)))
    ri = risk[:, :, None]
    rj = risk[:, None, :]
    conc = admissible & (ri > rj)
    tie = admissible & (ri == rj)
    denom = admissible.sum(axis=(1, 2)).astype(np.float64)
    num = conc.sum(axis=(1, 2)).astype(np.float64) + 0.5 * tie.sum(axis=(1, 2)).astype(np.float64)
    c = np.full(len(times), np.nan, dtype=np.float64)
    good = denom > 0
    c[good] = num[good] / denom[good]
    return c, denom


def _quantile(values: np.ndarray, q: float) -> float | None:
    if len(values) == 0:
        return None
    return float(np.quantile(values, q, method="linear"))


def order_stat_ci(values_sorted: np.ndarray, q: float, alpha: float = 0.05) -> dict[str, Any]:
    n = len(values_sorted)
    if n == 0:
        return {"lower": None, "upper": None, "resolution_limited": True}
    # Distribution-free quantile CI via binomial order statistics.
    k_lo = int(binom.ppf(alpha / 2.0, n, q)) + 1
    k_hi = int(binom.ppf(1.0 - alpha / 2.0, n, q)) + 1
    k_lo = max(1, min(n, k_lo))
    k_hi = max(k_lo, min(n, k_hi))
    return {
        "lower": float(values_sorted[k_lo - 1]),
        "upper": float(values_sorted[k_hi - 1]),
        "order_stat_ranks": [int(k_lo), int(k_hi)],
        "n": int(n),
        "effective_tail_count": float(n * (1.0 - q)),
        "resolution_limited": bool(n * (1.0 - q) < 50.0),
    }


def wilson_ci(k: int, n: int, z: float = 1.959963984540054) -> dict[str, Any]:
    if n <= 0:
        return {"lower": None, "upper": None}
    p = k / n
    den = 1.0 + z * z / n
    centre = (p + z * z / (2 * n)) / den
    half = z * math.sqrt(max(p * (1 - p) / n + z * z / (4 * n * n), 0.0)) / den
    return {"lower": max(0.0, centre - half), "upper": min(1.0, centre + half)}


def threshold_stats(values: np.ndarray, thresholds: Sequence[float], *, rounded_display: bool = False) -> dict[str, Any]:
    arr = np.asarray(values, dtype=np.float64)
    n = len(arr)
    out = {}
    for th in thresholds:
        th = float(th)
        if rounded_display:
            # Illustrative half-up display rounding to 2 decimals (floor(x*100+0.5)/100).
            rounded = np.floor(arr * 100.0 + 0.5) / 100.0
            mask = rounded >= th - 1e-12
        else:
            mask = arr > th
        k = int(mask.sum())
        p = k / n if n > 0 else None
        se = math.sqrt(max(p * (1 - p), 0.0) / n) if n > 0 and p is not None else None
        out[f"{th:.2f}"] = {
            "count": k,
            "frequency": p,
            "mc_se": se,
            "wilson_95_ci": wilson_ci(k, n),
            "zero_exceedance_one_sided_95_upper_bound": float(1.0 - 0.05 ** (1.0 / n)) if n > 0 and k == 0 else None,
            "rule": "rounded_half_up_2dp >= threshold" if rounded_display else "raw_value > threshold",
        }
    return out


def simulate_joint_cell(
    *,
    target_r: float, target_t: float, n_r: int, n_t: int, censor_r: float, censor_t: float,
    mechanism: str, phi: float | None, n_replicates: int, seed: int, batch_size: int,
    thresholds: Sequence[float], beta_r: float, beta_t: float,
) -> dict[str, Any]:
    pr = _censoring_params(beta_r, censor_r, mechanism, phi)
    pt = _censoring_params(beta_t, censor_t, mechanism, phi)
    rng = np.random.default_rng(int(seed))
    c_combined = []
    c_r_vals = []
    c_t_vals = []
    pairs_r = []
    pairs_t = []
    events_r = []
    events_t = []
    cens_r = []
    cens_t = []
    for start in range(0, n_replicates, batch_size):
        b = min(batch_size, n_replicates - start)
        # Registry cohort
        zr = rng.standard_normal((b, n_r))
        er = rng.exponential(1.0, size=(b, n_r)) * np.exp(-beta_r * zr)
        # Trial cohort
        zt = rng.standard_normal((b, n_t))
        et = rng.exponential(1.0, size=(b, n_t)) * np.exp(-beta_t * zt)
        if mechanism == "independent_random_exponential":
            cr = rng.exponential(1.0, size=(b, n_r)) / pr["gamma"]
            ct = rng.exponential(1.0, size=(b, n_t)) / pt["gamma"]
        elif mechanism == "administrative_fixed_horizon":
            cr = np.full((b, n_r), pr["tau"])
            ct = np.full((b, n_t), pt["tau"])
        else:
            cr = rng.exponential(1.0, size=(b, n_r)) / (pr["gamma0"] * np.exp(pr["phi"] * zr))
            ct = rng.exponential(1.0, size=(b, n_t)) / (pt["gamma0"] * np.exp(pt["phi"] * zt))
        or_ = np.minimum(er, cr)
        evr = (er <= cr).astype(int)
        ot = np.minimum(et, ct)
        evt = (et <= ct).astype(int)
        cR, pairR = harrell_c_batch(or_, evr, zr)
        cT, pairT = harrell_c_batch(ot, evt, zt)
        comb = 0.5 * cR + 0.5 * cT
        c_combined.extend(comb.tolist())
        c_r_vals.extend(cR.tolist())
        c_t_vals.extend(cT.tolist())
        pairs_r.extend(pairR.tolist())
        pairs_t.extend(pairT.tolist())
        events_r.extend(evr.sum(axis=1).tolist())
        events_t.extend(evt.sum(axis=1).tolist())
        cens_r.extend((1 - evr).sum(axis=1).tolist())
        cens_t.extend((1 - evt).sum(axis=1).tolist())
    comb_arr = np.asarray(c_combined, dtype=np.float64)
    valid_mask = np.isfinite(comb_arr)
    valid = int(valid_mask.sum())
    inv = int(len(comb_arr) - valid)
    vals = comb_arr[valid_mask]
    vals_sorted = np.sort(vals)
    mean = float(np.mean(vals)) if valid else None
    sd = float(np.std(vals, ddof=1)) if valid > 1 else None
    q_levels = (0.05, 0.10, 0.25, 0.50, 0.75, 0.90, 0.95, 0.99, 0.999)
    quantiles = {}
    for q in q_levels:
        val = _quantile(vals, q)
        quantiles[f"{q:.3f}"] = {
            "value": val,
            "order_stat_95_ci": order_stat_ci(vals_sorted, q) if valid else {"lower": None, "upper": None, "resolution_limited": True},
        }
    thresholds_list = [float(x) for x in thresholds]
    return {
        "n_replicates_requested": int(n_replicates),
        "valid_replicates": valid,
        "invalid_replicates": inv,
        "latent_design_targets": {"registry_target_latent_c": float(target_r), "trial_target_latent_c": float(target_t)},
        "calibrated_beta_log_hazard_per_sd": {"registry": float(beta_r), "trial": float(beta_t)},
        "hazard_ratio_per_sd": {"registry": float(math.exp(beta_r)), "trial": float(math.exp(beta_t))},
        "censoring_parameters_registry": pr,
        "censoring_parameters_trial": pt,
        "achieved_mean_registry_c": float(np.nanmean(c_r_vals)) if valid else None,
        "achieved_mean_trial_c": float(np.nanmean(c_t_vals)) if valid else None,
        "combined_score": {
            "mean": mean,
            "median": _quantile(vals, 0.5),
            "sd_ddof1": sd,
            "mean_mc_se": float(sd / math.sqrt(valid)) if valid > 1 and sd is not None else None,
            "mean_mc_ci95_normal": [float(mean - 1.959963984540054 * sd / math.sqrt(valid)), float(mean + 1.959963984540054 * sd / math.sqrt(valid))] if valid > 1 and mean is not None and sd is not None else None,
            "min": float(np.min(vals)) if valid else None,
            "max": float(np.max(vals)) if valid else None,
            "quantiles": quantiles,
            "quantile_resolution_limitations": {
                "n_valid": valid,
                "99.9pct_effective_tail_count": float(valid * 0.001),
                "extreme_quantiles_reported_with_order_stat_intervals": True,
                "note": "With finite Monte Carlo replicates, 99.9% quantile is an order-statistic estimate with few tail observations; intervals/resolution limitation reported explicitly.",
            },
        },
        "threshold_exceedance_raw_strict_greater": threshold_stats(vals, thresholds_list, rounded_display=False),
        "threshold_exceedance_rounded_display_half_up_2dp": threshold_stats(vals, thresholds_list, rounded_display=True),
        "cohort_diagnostics": {
            "registry_events_mean": float(np.mean(events_r)),
            "registry_censored_mean": float(np.mean(cens_r)),
            "registry_censoring_fraction_mean": float(np.mean(cens_r) / n_r),
            "registry_events_sd": float(np.std(events_r, ddof=1)) if len(events_r) > 1 else 0.0,
            "trial_events_mean": float(np.mean(events_t)),
            "trial_censored_mean": float(np.mean(cens_t)),
            "trial_censoring_fraction_mean": float(np.mean(cens_t) / n_t),
            "trial_events_sd": float(np.std(events_t, ddof=1)) if len(events_t) > 1 else 0.0,
            "registry_comparable_pairs_mean": float(np.mean(pairs_r)),
            "registry_comparable_pairs_sd": float(np.std(pairs_r, ddof=1)) if len(pairs_r) > 1 else 0.0,
            "registry_comparable_pairs_min": float(np.min(pairs_r)),
            "registry_comparable_pairs_max": float(np.max(pairs_r)),
            "trial_comparable_pairs_mean": float(np.mean(pairs_t)),
            "trial_comparable_pairs_sd": float(np.std(pairs_t, ddof=1)) if len(pairs_t) > 1 else 0.0,
            "trial_comparable_pairs_min": float(np.min(pairs_t)),
            "trial_comparable_pairs_max": float(np.max(pairs_t)),
        },
    }

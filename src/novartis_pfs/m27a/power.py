"""Power grids, analytical noncentrality benchmarks and MDE calculations for M27A."""

from __future__ import annotations

from typing import Any

import numpy as np

from .config import seed_for
from .crossfit import method_d_replicate
from .information import (
    analytical_lrt_power,
    analytical_mde,
    analytical_mde_table,
    analytical_power_benchmarks,
    method_a_oracle_lrt,
)
from .simulation import generate_dataset, oracle_preprocess_with_indicators


def wilson_interval(k: int, n: int, *, z: float = 1.959963984540054) -> dict[str, Any]:
    if n <= 0:
        return {"successes": int(k), "n": int(n), "rate": None, "wilson_95ci": [None, None], "mc_se": None}
    p = float(k / n)
    denom = 1.0 + z * z / n
    center = (p + z * z / (2.0 * n)) / denom
    half = z * np.sqrt((p * (1.0 - p) + z * z / (4.0 * n)) / n) / denom
    return {
        "successes": int(k),
        "n": int(n),
        "rate": float(p),
        "wilson_95ci": [float(max(0.0, center - half)), float(min(1.0, center + half))],
        "mc_se": float(np.sqrt(p * (1.0 - p) / n)),
    }


def _power_scenario(
    *,
    sid: str,
    dim: int,
    effect: float,
    pattern: str = "one_active",
    score_correlation: float = 0.0,
    within_block_correlation: float = 0.0,
    missing_mechanism: str | None = None,
    missing_probability_max: float = 0.35,
    use_baseline_features: bool = False,
) -> dict[str, Any]:
    return {
        "id": sid,
        "family": "N3" if use_baseline_features else "POWER",
        "use_baseline_features": bool(use_baseline_features),
        "dim": int(dim),
        "score_correlation": float(score_correlation),
        "within_block_correlation": float(within_block_correlation),
        "signal_pattern": pattern,
        "effect_size": float(effect),
        "missing_mechanism": missing_mechanism,
        "missing_probability_max": float(missing_probability_max),
    }


def _oracle_power_cell(
    cfg: dict[str, Any],
    params: dict[str, Any],
    *,
    dim: int,
    effect: float,
    pattern: str,
    reps: int,
    stream_label: str,
) -> dict[str, Any]:
    scenario = _power_scenario(
        sid=f"{stream_label}_d{dim}_g{effect:.6f}_{pattern}",
        dim=dim,
        effect=effect,
        pattern=pattern,
        missing_mechanism="mar_severity" if pattern == "missingness_associated" else None,
    )
    rejections = 0
    valid = 0
    failed = 0
    stats = []
    pvals = []
    for rep in range(reps):
        ds = generate_dataset(cfg, params, scenario, rep)
        Z = ds["Z_observed"] if pattern == "missingness_associated" else ds["Z_true"]
        if pattern == "missingness_associated":
            Z, _ = oracle_preprocess_with_indicators(
                ds["Z_observed"], ds["missing_mask"], fixed_median=0.0, include_indicators=True
            )
        try:
            res = method_a_oracle_lrt(ds["time"], ds["event"], ds["S_true"], Z)
        except Exception:
            failed += 1
            continue
        if res.get("status") not in ("OK", "DEGENERATE_NO_ADDED_RANK") or res.get("p_value") is None:
            failed += 1
            continue
        valid += 1
        pvals.append(float(res["p_value"]))
        stats.append(float(res["statistic"]))
        if float(res["p_value"]) <= 0.05:
            rejections += 1
    return {
        "dim": int(dim),
        "effect_size_log_hr": float(effect),
        "effect_label": ("log(1.13)" if abs(effect - 0.12221763272424924) < 1e-9 else f"{effect:.6g}"),
        "pattern": pattern,
        "replicates_planned": int(reps),
        "valid": int(valid),
        "failed": int(failed),
        **wilson_interval(rejections, valid),
        "mean_test_statistic": float(np.mean(stats)) if stats else None,
        "median_p_value": float(np.median(pvals)) if pvals else None,
        "p_values": pvals,
    }


def _method_d_power_cell(
    cfg: dict[str, Any],
    params: dict[str, Any],
    *,
    dim: int,
    effect: float,
    reps: int,
    stream_label: str,
) -> dict[str, Any]:
    scenario = _power_scenario(
        sid=f"{stream_label}_d{dim}_g{effect:.6f}",
        dim=dim,
        effect=effect,
        pattern="one_active",
        score_correlation=0.0,
        use_baseline_features=True,
    )
    rejections = 0
    valid = 0
    failed = 0
    stats = []
    pvals = []
    for rep in range(reps):
        ds = generate_dataset(cfg, params, scenario, rep)
        try:
            res = method_d_replicate(cfg, ds, scenario=scenario)
        except Exception:
            failed += 1
            continue
        if res.get("status") != "OK" or res.get("p_value") is None:
            failed += 1
            continue
        valid += 1
        pvals.append(float(res["p_value"]))
        stats.append(float(res["statistic"]))
        if float(res["p_value"]) <= 0.05:
            rejections += 1
    return {
        "dim": int(dim),
        "effect_size_log_hr": float(effect),
        "effect_label": ("log(1.13)" if abs(effect - 0.12221763272424924) < 1e-9 else f"{effect:.6g}"),
        "method": "D_predeclared_sample_split_lrt",
        "replicates_planned": int(reps),
        "valid": int(valid),
        "failed": int(failed),
        **wilson_interval(rejections, valid),
        "mean_test_statistic": float(np.mean(stats)) if stats else None,
        "median_p_value": float(np.median(pvals)) if pvals else None,
        "p_values": pvals,
    }


def _empirical_mde_from_grid(rows: list[dict[str, Any]], dim: int) -> dict[str, Any]:
    subset = sorted([r for r in rows if int(r["dim"]) == dim], key=lambda r: float(r["effect_size_log_hr"]))
    crossing = None
    for a, b in zip(subset[:-1], subset[1:]):
        pa = a.get("rate")
        pb = b.get("rate")
        if pa is None or pb is None:
            continue
        if pa < 0.80 <= pb and pb > pa:
            ea = float(a["effect_size_log_hr"])
            eb = float(b["effect_size_log_hr"])
            crossing = ea + (0.80 - pa) * (eb - ea) / (pb - pa)
            break
    return {
        "dim": int(dim),
        "empirical_mde_log_hr_linear_interpolation": crossing,
        "grid_max_effect": float(max(r["effect_size_log_hr"] for r in subset)) if subset else None,
        "max_grid_power": float(max(r["rate"] for r in subset if r["rate"] is not None)) if subset else None,
        "status": "ESTIMATED" if crossing is not None else "ABOVE_GRID_MAX",
    }


def run_power_analysis(
    cfg: dict[str, Any],
    params: dict[str, Any],
    *,
    checkpoint_cell: Any | None = None,
    load_cell: Any | None = None,
) -> dict[str, Any]:
    pcfg = cfg["power"]
    effects = [float(x) for x in pcfg["effect_sizes_standardized_log_hr"]]
    dims = [int(x) for x in pcfg["dimensions"]]
    reps_grid = int(pcfg["replicates_oracle_grid"])
    oracle_grid = []
    for dim in dims:
        for effect in effects:
            key = f"oracle_d{dim}_g{effect:.6f}_one_active"
            cached = load_cell(key) if load_cell is not None else None
            if cached is not None:
                cell = cached
            else:
                cell = _oracle_power_cell(
                    cfg, params, dim=dim, effect=effect, pattern="one_active",
                    reps=reps_grid, stream_label="powerA",
                )
                if checkpoint_cell is not None:
                    checkpoint_cell(key, cell)
            oracle_grid.append(cell)
    dcfg = pcfg["method_D_reference_cells"]
    d_effects = [float(x) for x in dcfg["effect_sizes"]]
    d_dims = [int(x) for x in dcfg["dimensions"]]
    d_reps = int(dcfg["replicates"])
    d_grid = []
    for dim in d_dims:
        for effect in d_effects:
            key = f"method_d_d{dim}_g{effect:.6f}"
            cached = load_cell(key) if load_cell is not None else None
            if cached is not None:
                cell = cached
            else:
                cell = _method_d_power_cell(
                    cfg, params, dim=dim, effect=effect, reps=d_reps,
                    stream_label="powerD",
                )
                if checkpoint_cell is not None:
                    checkpoint_cell(key, cell)
            d_grid.append(cell)
    pattern_rows = []
    pattern_reps = int(pcfg["signal_patterns_replicates"])
    pattern_effect = float(pcfg["signal_patterns_effect_size"])
    for pattern in pcfg["signal_patterns"]:
        key = f"pattern_d4_g{pattern_effect:.6f}_{pattern}"
        cached = load_cell(key) if load_cell is not None else None
        if cached is not None:
            cell = cached
        else:
            cell = _oracle_power_cell(
                cfg, params, dim=4, effect=pattern_effect, pattern=pattern,
                reps=pattern_reps, stream_label=f"powerPattern_{pattern}",
            )
            if checkpoint_cell is not None:
                checkpoint_cell(key, cell)
        pattern_rows.append(cell)
    gamma_ref = float(pcfg["noncentrality_verification"]["gamma_reference"])
    d_events = int(pcfg["noncentrality_verification"]["events_d"])
    benchmark_dims = tuple(int(x) for x in pcfg["noncentrality_verification"]["df_benchmarks"])
    benchmarks = analytical_power_benchmarks(gamma_ref, benchmark_dims, events=d_events)
    expected = pcfg["noncentrality_verification"]["expected_power_references"]
    benchmark_check = {
        df: {
            "computed_power": benchmarks["power_by_df"][str(df)],
            "published_reference_approx": float(expected[str(df)]),
            "abs_diff": abs(benchmarks["power_by_df"][str(df)] - float(expected[str(df)])),
        }
        for df in benchmark_dims
    }
    mde_analytic = analytical_mde_table(tuple(int(x) for x in pcfg["minimum_detectable_effect"]["dims"]), events=d_events)
    # Method D analytical MDE based on expected held-out events ~ d/2.
    d_mde = analytical_mde_table(tuple(dims), events=max(1, int(round(d_events * float(cfg["crossfit_geometry"]["method_D_train_fraction"])))))
    empirical_mde = {
        "oracle_method_A_grid": {
            str(dim): _empirical_mde_from_grid(oracle_grid, dim) for dim in dims
        },
        "method_D_grid": {
            str(dim): _empirical_mde_from_grid(d_grid, dim) for dim in d_dims
        },
    }
    conditional_sensitivity = {
        "formula": "lambda(r) = d * (1-r^2) * gamma_marginal^2 for standardized Z with marginal effect gamma_z and correlation r with S",
        "gamma_reference": gamma_ref,
        "events": d_events,
        "df": 1,
        "rows": [
            {
                "score_correlation": float(r),
                "conditional_variance_fraction": float(1.0 - r * r),
                "lambda": float(d_events * (1.0 - r * r) * gamma_ref ** 2),
                "analytical_power": float(analytical_lrt_power(gamma_ref * np.sqrt(1.0 - r * r), 1, events=d_events)),
            }
            for r in (0.0, 0.5, 0.8)
        ],
    }
    return {
        "schema_version": "m27a-power-analysis-v1",
        "effect_sizes_standardized_log_hr": effects,
        "dimensions": dims,
        "alpha": 0.05,
        "oracle_grid_method_A": oracle_grid,
        "method_D_reference_grid": d_grid,
        "signal_patterns_dim4": pattern_rows,
        "analytical_benchmarks": {
            "gamma_reference": gamma_ref,
            "events_d": d_events,
            "computed": benchmarks,
            "expected_power_references": expected,
            "check": benchmark_check,
            "note": "Published simplified analytical benchmarks are reference checks, not required empirical simulation outcomes; HR 1.13 is not a universal threshold.",
        },
        "mde_analytical": mde_analytic,
        "mde_method_D_analytical_expected_half_events": d_mde,
        "empirical_mde": empirical_mde,
        "conditional_variance_sensitivity": conditional_sensitivity,
        "uncertainty": "Wilson 95% intervals for all empirical rejection rates; grid-based empirical MDEs are linear interpolations and carry Monte Carlo uncertainty not fully propagated in the point interpolation.",
        "hr_113_not_universal_threshold": True,
    }

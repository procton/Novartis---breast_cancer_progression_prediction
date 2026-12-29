"""Conditional permutation diagnostics and finite-permutation p-values for M27A."""

from __future__ import annotations

from typing import Any

import numpy as np
from scipy.stats import chi2

from .config import seed_for
from .cox import (
    CoxError,
    _ll_grad_info_sorted,
    _prepare_risk_set,
    fit_cox,
    structural_design,
)
from .simulation import (
    _equicorr,
    _cholesky_psd,
    generate_dataset,
    oracle_preprocess_with_indicators,
)


def finite_permutation_p(observed: float, permuted: np.ndarray) -> dict[str, Any]:
    """Finite-permutation p-value (1 + exceedances)/(B+1), never zero."""
    arr = np.asarray(permuted, dtype=np.float64).reshape(-1)
    if arr.size == 0 or not np.isfinite(observed) or not np.all(np.isfinite(arr)):
        raise ValueError("finite permutation inputs must be finite and nonempty")
    exceed = int(np.sum(arr >= observed))
    B = int(arr.size)
    p = float((1 + exceed) / (B + 1))
    mcse = float(np.sqrt(p * (1.0 - p) / (B + 1)))
    return {
        "B": B,
        "exceedances": exceed,
        "p_value": p,
        "monte_carlo_standard_error": mcse,
        "never_zero": bool(p > 0.0),
    }


def unconditional_permute_block(
    Z: np.ndarray,
    rng: np.random.Generator,
) -> np.ndarray:
    arr = np.asarray(Z, dtype=np.float64)
    if arr.ndim == 1:
        arr = arr.reshape(-1, 1)
    return arr[rng.permutation(arr.shape[0])].copy()


def within_decile_permute_block(
    Z: np.ndarray,
    score: np.ndarray,
    rng: np.random.Generator,
    *,
    n_deciles: int = 10,
) -> np.ndarray:
    """Joint row-level block permutation within score deciles."""
    arr = np.asarray(Z, dtype=np.float64)
    if arr.ndim == 1:
        arr = arr.reshape(-1, 1)
    S = np.asarray(score, dtype=np.float64).reshape(-1)
    if arr.shape[0] != S.size:
        raise ValueError("Z/score length mismatch")
    if n_deciles < 2:
        raise ValueError("n_deciles must be >= 2")
    edges = np.quantile(S, np.linspace(0.0, 1.0, n_deciles + 1)[1:-1])
    bins = np.searchsorted(edges, S, side="right")
    out = arr.copy()
    for b in np.unique(bins):
        idx = np.flatnonzero(bins == b)
        if idx.size > 1:
            out[idx] = arr[idx[rng.permutation(idx.size)]]
    return out


def known_conditional_resample_block(
    score: np.ndarray,
    *,
    mode: str,
    score_coefficient: float,
    residual_cov: np.ndarray,
    rng: np.random.Generator,
    original_missing_mask: np.ndarray | None = None,
) -> np.ndarray:
    """Resample a block from a known synthetic conditional distribution given S."""
    S = np.asarray(score, dtype=np.float64).reshape(-1)
    C = np.asarray(residual_cov, dtype=np.float64)
    if C.ndim != 2 or C.shape[0] != C.shape[1]:
        raise ValueError("residual_cov must be square")
    d = C.shape[0]
    if mode == "linear":
        mean = float(score_coefficient) * S
    elif mode == "quadratic":
        mean = float(score_coefficient) * (S * S - 1.0) / np.sqrt(2.0)
    else:
        raise ValueError(f"unknown conditional mode: {mode}")
    L = _cholesky_psd(C)
    noise = rng.normal(size=(S.size, d)) @ L.T
    Z = mean[:, None] + noise
    if original_missing_mask is not None:
        mask = np.asarray(original_missing_mask, dtype=bool)
        if mask.shape != Z.shape:
            raise ValueError("original_missing_mask shape mismatch")
        Z = Z.copy()
        Z[~mask] = np.nan
    return Z


def _preprocess_for_q(Z: np.ndarray) -> np.ndarray:
    arr = np.asarray(Z, dtype=np.float64)
    if arr.ndim == 1:
        arr = arr.reshape(-1, 1)
    mask = np.isfinite(arr)
    X, _ = oracle_preprocess_with_indicators(arr, mask, fixed_median=0.0, include_indicators=True)
    return X


def efficient_score_q_with_cache(
    S: np.ndarray,
    beta0: float,
    Z_kept: np.ndarray,
    cache: dict[str, Any],
) -> dict[str, Any]:
    """Fast nuisance-adjusted score statistic at fixed null baseline coefficient."""
    Svec = np.asarray(S, dtype=np.float64).reshape(-1)
    Zk = np.asarray(Z_kept, dtype=np.float64)
    if Zk.ndim == 1:
        Zk = Zk.reshape(-1, 1)
    if Zk.shape[0] != Svec.size or Zk.shape[1] == 0:
        return {"statistic": 0.0, "df": 0, "p_value": 1.0, "status": "DEGENERATE"}
    X = np.column_stack([Svec, Zk])
    theta0 = np.concatenate([[float(beta0)], np.zeros(Zk.shape[1])])
    order = cache["order"]
    Xs = X[order]
    ll, grad, info = _ll_grad_info_sorted(Xs, theta0, cache, need_derivatives=True)
    if grad is None or info is None:
        return {"statistic": 0.0, "df": 0, "p_value": 1.0, "status": "FAILED"}
    p0 = 1
    U_Z = grad[p0:]
    I_SS = info[:p0, :p0]
    I_SZ = info[:p0, p0:]
    I_ZZ = info[p0:, p0:]
    try:
        I_eff = I_ZZ - I_SZ.T @ np.linalg.solve(I_SS, I_SZ)
    except np.linalg.LinAlgError:
        I_eff = I_ZZ - I_SZ.T @ np.linalg.pinv(I_SS, rcond=1e-12) @ I_SZ
    I_eff = 0.5 * (I_eff + I_eff.T)
    eigvals, eigvecs = np.linalg.eigh(I_eff)
    scale = max(1.0, float(np.max(np.abs(eigvals)))) if eigvals.size else 1.0
    pos = eigvals > 1e-10 * scale
    df = int(np.sum(pos))
    if df == 0:
        return {"statistic": 0.0, "df": 0, "p_value": 1.0, "status": "DEGENERATE"}
    inv_eig = np.where(pos, 1.0 / np.maximum(eigvals, 1e-300), 0.0)
    I_pinv = (eigvecs * inv_eig) @ eigvecs.T
    stat = max(0.0, float(U_Z @ I_pinv @ U_Z))
    return {
        "statistic": stat,
        "df": df,
        "p_value": float(chi2.sf(stat, df)),
        "status": "OK" if df == Zk.shape[1] else "RANK_REDUCED",
    }


def _preservation_metrics(
    Z_original: np.ndarray,
    Z_new: np.ndarray,
    S: np.ndarray,
    *,
    baseline_corr_original: float | None = None,
) -> dict[str, Any]:
    Zo = np.asarray(Z_original, dtype=np.float64)
    Zn = np.asarray(Z_new, dtype=np.float64)
    S = np.asarray(S, dtype=np.float64).reshape(-1)
    mask_o = np.isfinite(Zo)
    mask_n = np.isfinite(Zn)

    def col_corrs(Zmat: np.ndarray) -> np.ndarray:
        vals = []
        for j in range(Zmat.shape[1]):
            fin = np.isfinite(Zmat[:, j])
            if np.sum(fin) > 2:
                sd = np.std(Zmat[fin, j])
                if sd > 0 and np.std(S[fin]) > 0:
                    vals.append(abs(float(np.corrcoef(S[fin], Zmat[fin, j])[0, 1])))
                else:
                    vals.append(0.0)
            else:
                vals.append(0.0)
        return np.asarray(vals)

    co = col_corrs(Zo)
    cn = col_corrs(Zn)
    corr_diff = float(np.mean(np.abs(co - cn))) if co.size else 0.0
    corr_max_diff = float(np.max(np.abs(co - cn))) if co.size else 0.0
    # Within-block covariance (median-zero imputed) relative Frobenius change.
    def cov_mat(Zmat: np.ndarray, mask: np.ndarray) -> np.ndarray:
        imp = np.where(mask, Zmat, 0.0)
        if imp.shape[1] == 1:
            return np.array([[float(np.var(imp[:, 0]))]])
        return np.cov(imp, rowvar=False, ddof=0)
    cov_o = cov_mat(Zo, mask_o)
    cov_n = cov_mat(Zn, mask_n)
    denom = max(1e-12, float(np.linalg.norm(cov_o)))
    cov_rel = float(np.linalg.norm(cov_n - cov_o) / denom)
    miss_rate_o = 1.0 - np.mean(mask_o, axis=0)
    miss_rate_n = 1.0 - np.mean(mask_n, axis=0)
    miss_rate_change = float(np.max(np.abs(miss_rate_o - miss_rate_n))) if miss_rate_o.size else 0.0
    row_pattern_match = float(np.mean(np.all(mask_o == mask_n, axis=1)))
    return {
        "mean_abs_baseline_corr_change": corr_diff,
        "max_abs_baseline_corr_change": corr_max_diff,
        "within_block_covariance_relative_frobenius_change": cov_rel,
        "max_abs_column_missing_rate_change": miss_rate_change,
        "row_missing_pattern_match_fraction": row_pattern_match,
    }


def run_permutation_diagnostics(cfg: dict[str, Any], params: dict[str, Any]) -> dict[str, Any]:
    """Evaluate unconditional, within-decile and known-conditional resampling."""
    pcfg = cfg["permutation"]
    B = int(pcfg["B"])
    reps = int(pcfg["replicates"])
    n_deciles = int(pcfg["deciles"])
    alpha = float(pcfg["alpha"])
    base_stream = int(cfg["random_seeds"]["permutation_base_seed"])
    results: dict[str, Any] = {}
    for scenario in pcfg["scenarios"]:
        sid = str(scenario["id"])
        dim = int(scenario.get("dim", 1))
        r = float(scenario.get("score_correlation", 0.0))
        within = float(scenario.get("within_block_correlation", 0.0))
        nonlinear_dep = scenario.get("nonlinear_dependence")
        C = _equicorr(dim, within)
        # Data-generating scenario: event hazard depends only on S; block block has zero coefficient.
        sim_scenario = {
            "id": sid,
            "family": "PERM",
            "dim": dim,
            "score_correlation": r,
            "within_block_correlation": within,
            "signal_pattern": "none",
            "effect_size": 0.0,
            "nonlinear_dependence": nonlinear_dep,
            "missing_mechanism": scenario.get("missing_mechanism"),
            "missing_probability_max": scenario.get("missing_probability_max", 0.35),
            "censoring_block_coefficient": scenario.get("censoring_block_coefficient"),
        }
        method_stats: dict[str, dict[str, Any]] = {
            m: {
                "p_values": [],
                "preservation": [],
                "p_never_zero": True,
                "n_finite_p": 0,
            }
            for m in pcfg["methods"]
        }
        for rep in range(reps):
            ds = generate_dataset(cfg, params, sim_scenario, rep)
            t = np.asarray(ds["time"], dtype=np.float64)
            e = np.asarray(ds["event"], dtype=np.int8)
            S = np.asarray(ds["S_true"], dtype=np.float64)
            Z_obs = np.asarray(ds["Z_observed"], dtype=np.float64)
            null_fit = fit_cox(t, e, S.reshape(-1, 1))
            if not null_fit.converged:
                raise CoxError(f"null fit failed in permutation scenario {sid}")
            beta0 = float(null_fit.beta_kept[0])
            cache = _prepare_risk_set(t, e)
            Z_trans_obs = _preprocess_for_q(Z_obs)
            struct_obs = structural_design(np.column_stack([S, Z_trans_obs]))
            z_kept_cols = [i - 1 for i in struct_obs.kept_indices if i >= 1]
            if not z_kept_cols:
                # All block columns would be structurally excluded; record degenerate.
                for m in method_stats:
                    method_stats[m]["p_values"].append(1.0)
                    method_stats[m]["p_never_zero"] = method_stats[m]["p_never_zero"] and True
                continue
            Z_kept_obs = Z_trans_obs[:, z_kept_cols]
            q_obs = efficient_score_q_with_cache(S, beta0, Z_kept_obs, cache)["statistic"]
            rng_root = np.random.default_rng(seed_for(base_stream, sid, rep, "permutations"))
            spec_mode = "quadratic" if nonlinear_dep else "linear"
            residual_cov = (1.0 - r * r) * C
            orig_mask = np.isfinite(Z_obs)
            for method in pcfg["methods"]:
                # Independent substreams per method and replicate for determinism.
                rng_m = np.random.default_rng(seed_for(base_stream, sid, rep, method))
                perm_stats = np.empty(B, dtype=np.float64)
                first_new = None
                for b in range(B):
                    if method == "unconditional":
                        Zp = unconditional_permute_block(Z_obs, rng_m)
                    elif method == "within_score_deciles":
                        Zp = within_decile_permute_block(Z_obs, S, rng_m, n_deciles=n_deciles)
                    elif method == "known_conditional_resampling":
                        Zp = known_conditional_resample_block(
                            S,
                            mode=spec_mode,
                            score_coefficient=r,
                            residual_cov=residual_cov,
                            rng=rng_m,
                            original_missing_mask=orig_mask if not np.all(orig_mask) else None,
                        )
                    else:
                        raise ValueError(f"unknown permutation method: {method}")
                    Zp_trans = _preprocess_for_q(Zp)
                    if Zp_trans.shape[1] <= max(z_kept_cols):
                        # Degenerate permuted block; assign null statistic.
                        perm_stats[b] = 0.0
                    else:
                        perm_stats[b] = efficient_score_q_with_cache(
                            S, beta0, Zp_trans[:, z_kept_cols], cache
                        )["statistic"]
                    if first_new is None:
                        first_new = Zp
                fp = finite_permutation_p(q_obs, perm_stats)
                method_stats[method]["p_values"].append(fp["p_value"])
                method_stats[method]["p_never_zero"] = (
                    method_stats[method]["p_never_zero"] and fp["never_zero"]
                )
                method_stats[method]["n_finite_p"] += 1
                if first_new is not None and rep < min(reps, 20):
                    method_stats[method]["preservation"].append(
                        _preservation_metrics(Z_obs, first_new, S)
                    )
        scenario_out: dict[str, Any] = {"scenario": scenario, "B": B, "replicates": reps}
        method_out = {}
        for method, data in method_stats.items():
            pvals = np.asarray(data["p_values"], dtype=np.float64)
            pvals = pvals[np.isfinite(pvals)]
            rej = pvals <= alpha
            k = int(np.sum(rej))
            n = int(pvals.size)
            rate = float(k / n) if n else None
            # Wilson 95% interval.
            if n:
                z = 1.959963984540054
                denom = 1.0 + z * z / n
                center = (rate + z * z / (2 * n)) / denom
                half = z * np.sqrt((rate * (1.0 - rate) + z * z / (4 * n)) / n) / denom
                ci = [max(0.0, center - half), min(1.0, center + half)]
            else:
                ci = [None, None]
            pres = data["preservation"]
            pres_avg = {}
            if pres:
                for key in pres[0]:
                    pres_avg[key] = float(np.mean([p[key] for p in pres]))
            method_out[method] = {
                "n_replicates": n,
                "rejections_at_alpha": k,
                "empirical_rejection_rate": rate,
                "wilson_95ci": ci,
                "mean_p_value": float(np.mean(pvals)) if n else None,
                "median_p_value": float(np.median(pvals)) if n else None,
                "p_min": float(np.min(pvals)) if n else None,
                "p_max": float(np.max(pvals)) if n else None,
                "fraction_p_lt_0_01": float(np.mean(pvals < 0.01)) if n else None,
                "p_never_zero": bool(data["p_never_zero"]),
                "finite_p_count": int(n),
                "preservation_metrics_mean_first20_replicates": pres_avg,
            }
        scenario_out["methods"] = method_out
        results[sid] = scenario_out
    return {
        "schema_version": "m27a-permutation-diagnostics-v1",
        "B": B,
        "replicates_per_scenario": reps,
        "deciles": n_deciles,
        "alpha": alpha,
        "finite_p_formula": pcfg["finite_p_formula"],
        "joint_row_level_block_permutation": True,
        "within_decile_not_certified_exact_conditional": True,
        "known_conditional_resampling_synthetic_only": True,
        "statistic": "nuisance-adjusted efficient score Q at fixed fitted null baseline coefficient",
        "scenarios": results,
    }

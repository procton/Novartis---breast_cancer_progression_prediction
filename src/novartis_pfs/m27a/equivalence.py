"""Evidence-of-absence, TOST equivalence and invariant multi-column summaries for M27A."""

from __future__ import annotations

from typing import Any

import numpy as np
from scipy.stats import norm

from .config import seed_for
from .cox import CoxError, fit_cox, nested_lrt
from .crossfit import (
    _fit_baseline_and_predict,
    sample_split_indices,
)
from .information import (
    conditional_covariance,
    conditional_linear_predictor_variance,
    method_a_oracle_lrt,
)
from .simulation import (
    apply_train_only_block_preprocessor,
    fit_train_only_block_preprocessor,
    generate_dataset,
)
from .power import wilson_interval


def tost_equivalence(
    estimate: float,
    standard_error: float,
    margin: float,
    *,
    alpha: float = 0.05,
) -> dict[str, Any]:
    if standard_error <= 0 or not np.isfinite(standard_error):
        raise ValueError("standard_error must be positive and finite")
    if margin <= 0:
        raise ValueError("margin must be positive")
    # Two one-sided tests at level alpha; equivalent to a (1-2alpha) two-sided CI.
    z_low = (estimate + margin) / standard_error
    z_high = (margin - estimate) / standard_error
    p_low = float(norm.sf(z_low))
    p_high = float(norm.sf(z_high))
    p_tost = float(max(p_low, p_high))
    zc = float(norm.ppf(1.0 - alpha))
    ci_low = float(estimate - zc * standard_error)
    ci_high = float(estimate + zc * standard_error)
    equivalent = bool(p_low < alpha and p_high < alpha and ci_low > -margin and ci_high < margin)
    return {
        "estimate": float(estimate),
        "standard_error": float(standard_error),
        "margin": float(margin),
        "alpha": float(alpha),
        "p_lower": p_low,
        "p_upper": p_high,
        "p_tost": p_tost,
        "one_sided_90pct_ci_when_alpha_0_05": [ci_low, ci_high],
        "equivalence_established": equivalent,
    }


def wald_confidence_interval(
    estimate: float,
    standard_error: float,
    *,
    confidence: float = 0.95,
) -> dict[str, Any]:
    zc = float(norm.ppf(0.5 + 0.5 * confidence))
    return {
        "estimate": float(estimate),
        "standard_error": float(standard_error),
        "confidence": float(confidence),
        "ci_low": float(estimate - zc * standard_error),
        "ci_high": float(estimate + zc * standard_error),
    }


def classify_evidence_of_absence(
    *,
    gamma_hat: float,
    se: float,
    p_value: float | None,
    margin: float,
    alpha: float = 0.05,
    null_rejected_p: bool | None = None,
) -> dict[str, Any]:
    """Classify a one-dimensional block without inferring absence from non-rejection.

    It is impossible for this function to return MATERIAL_EFFECT_EXCLUDED unless
    TOST equivalence and a 90% CI inside the margin are both established.
    """
    ci = wald_confidence_interval(gamma_hat, se, confidence=0.95)
    tost = tost_equivalence(gamma_hat, se, margin, alpha=alpha)
    rejected = bool((p_value is not None and p_value <= alpha) if null_rejected_p is None else null_rejected_p)
    material_excluded = bool(tost["equivalence_established"])
    if rejected:
        classification = "NULL_REJECTED"
    elif material_excluded:
        classification = "MATERIAL_EFFECT_EXCLUDED"
    else:
        classification = "INFORMATION_UNRESOLVED"
    return {
        "classification": classification,
        "null_hypothesis_test": "REJECTED" if rejected else "NOT_REJECTED",
        "null_not_rejected": not rejected,
        "material_effect_excluded": material_excluded,
        "evidence_insufficient_to_resolve": not (rejected or material_excluded),
        "confidence_interval_95": ci,
        "tost": tost,
        "absence_not_inferred_from_non_significance_alone": True,
        "c_index_or_power_not_used_for_absence": True,
    }


def quadratic_signal_variance_ci(
    gamma_hat: np.ndarray,
    covariance_gamma: np.ndarray,
    conditional_cov: np.ndarray,
    *,
    B: int = 500,
    seed: int = 0,
    confidence: float = 0.95,
) -> dict[str, Any]:
    """Bootstrap confidence interval for tau2 = gamma' Cov(Z|S) gamma."""
    g = np.asarray(gamma_hat, dtype=np.float64).reshape(-1)
    covg = np.asarray(covariance_gamma, dtype=np.float64)
    V = np.asarray(conditional_cov, dtype=np.float64)
    d = g.size
    if covg.shape != (d, d) or V.shape != (d, d):
        raise ValueError("dimension mismatch in quadratic summary")
    tau2 = float(g @ V @ g)
    # Project covariance to PSD for stable multivariate normal draws.
    vals, vecs = np.linalg.eigh(0.5 * (covg + covg.T))
    vals = np.maximum(vals, 0.0)
    L = vecs @ np.diag(np.sqrt(vals))
    rng = np.random.default_rng(int(seed))
    draws = g[:, None] + L @ rng.normal(size=(d, B))
    tau2_draws = np.einsum("ib,ij,jb->b", draws, V, draws)
    tau2_draws = np.maximum(0.0, tau2_draws)
    alpha = 1.0 - confidence
    lo = float(np.quantile(tau2_draws, alpha / 2.0))
    hi = float(np.quantile(tau2_draws, 1.0 - alpha / 2.0))
    hi_one_sided = float(np.quantile(tau2_draws, confidence))
    return {
        "tau2_estimate": tau2,
        "tau2_draws": tau2_draws,
        "ci_low": lo,
        "ci_high": hi,
        "one_sided_upper_confidence_95": hi_one_sided,
        "B": int(B),
        "seed": int(seed),
    }


def _one_dim_oracle_fit(
    cfg: dict[str, Any],
    params: dict[str, Any],
    effect: float,
    replicate: int,
) -> dict[str, Any]:
    scenario = {
        "id": f"equivalence_oracle_g{effect:.6f}",
        "family": "EQUIV",
        "dim": 1,
        "score_correlation": 0.0,
        "within_block_correlation": 0.0,
        "signal_pattern": "one_active",
        "effect_size": float(effect),
    }
    ds = generate_dataset(cfg, params, scenario, replicate)
    S = ds["S_true"]
    Z = ds["Z_true"]
    lrt = method_a_oracle_lrt(ds["time"], ds["event"], S, Z)
    if lrt.get("status") != "OK":
        return {"status": "FAILED", "lrt": lrt}
    alt = lrt["alternative_fit"]
    beta = np.asarray(alt["beta_kept"], dtype=np.float64)
    from .cox import cox_ll_grad_info

    X = np.column_stack([S, Z])
    kept = list(alt["kept_indices"])
    info = cox_ll_grad_info(ds["time"], ds["event"], X[:, kept], beta)["information"]
    cov = np.linalg.inv(info)
    gamma_hat = float(beta[kept.index(1)]) if 1 in kept else 0.0
    se = float(np.sqrt(max(cov[kept.index(1), kept.index(1)], 1e-300))) if 1 in kept else float("inf")
    return {
        "status": "OK",
        "p_value": float(lrt["p_value"]),
        "gamma_hat": gamma_hat,
        "se": se,
    }


def _one_dim_sample_split_fit(
    cfg: dict[str, Any],
    params: dict[str, Any],
    effect: float,
    replicate: int,
) -> dict[str, Any]:
    scenario = {
        "id": f"equivalence_split_g{effect:.6f}",
        "family": "N3",
        "use_baseline_features": True,
        "dim": 1,
        "score_correlation": 0.0,
        "within_block_correlation": 0.0,
        "signal_pattern": "one_active",
        "effect_size": float(effect),
    }
    ds = generate_dataset(cfg, params, scenario, replicate)
    time = ds["time"]
    event = ds["event"]
    tr, te = sample_split_indices(cfg, event, scenario["id"], replicate)
    s_test, _ = _fit_baseline_and_predict(time, event, ds["baseline_features"], tr, te)
    Zprep = fit_train_only_block_preprocessor(ds["Z_observed"][tr], add_indicators=True)
    Z_te = apply_train_only_block_preprocessor(Zprep, ds["Z_observed"][te])
    lrt = nested_lrt(time[te], event[te], s_test, Z_te)
    if lrt.get("status") != "OK":
        return {"status": "FAILED", "lrt": lrt}
    alt = lrt["alternative_fit"]
    beta = np.asarray(alt["beta_kept"], dtype=np.float64)
    kept = list(alt["kept_indices"])
    # Baseline is column 0; block column input index 1 if retained.
    if 1 not in kept:
        return {"status": "FAILED", "reason": "block column structurally excluded", "lrt": lrt}
    pos = kept.index(1)
    Xte = np.column_stack([s_test, Z_te])
    from .cox import cox_ll_grad_info

    info = cox_ll_grad_info(time[te], event[te], Xte[:, kept], beta)["information"]
    cov = np.linalg.inv(info)
    gamma_hat = float(beta[pos])
    se = float(np.sqrt(max(cov[pos, pos], 1e-300)))
    return {
        "status": "OK",
        "p_value": float(lrt["p_value"]),
        "gamma_hat": gamma_hat,
        "se": se,
        "n_test": int(te.size),
        "events_test": int(np.sum(event[te])),
    }


def run_equivalence_assessment(cfg: dict[str, Any], params: dict[str, Any]) -> dict[str, Any]:
    ecfg = cfg["equivalence"]
    margin = float(ecfg["material_margin_log_hr_one_dimensional"])
    alpha = float(ecfg["tost_alpha"])
    effects = [float(x) for x in ecfg["one_dimensional_effects"]]
    reps = int(ecfg["one_dimensional_replicates"])
    out_1d: dict[str, Any] = {}
    for method_name, fitter in (
        ("oracle_method_A_full_sample", _one_dim_oracle_fit),
        ("method_D_sample_split", _one_dim_sample_split_fit),
    ):
        rows = []
        for effect in effects:
            gammas = []
            ses = []
            pvals = []
            classify_counts: dict[str, int] = {
                "NULL_REJECTED": 0, "NULL_NOT_REJECTED": 0,
                "MATERIAL_EFFECT_EXCLUDED": 0, "INFORMATION_UNRESOLVED": 0,
            }
            covered = 0
            valid = 0
            failed = 0
            for rep in range(reps):
                try:
                    res = fitter(cfg, params, effect, rep)
                except Exception:
                    failed += 1
                    continue
                if res.get("status") != "OK":
                    failed += 1
                    continue
                valid += 1
                gammas.append(res["gamma_hat"])
                ses.append(res["se"])
                pvals.append(res["p_value"])
                cls = classify_evidence_of_absence(
                    gamma_hat=res["gamma_hat"], se=res["se"],
                    p_value=res["p_value"], margin=margin, alpha=alpha,
                )
                if cls["null_hypothesis_test"] == "REJECTED":
                    classify_counts["NULL_REJECTED"] += 1
                else:
                    classify_counts["NULL_NOT_REJECTED"] += 1
                if cls["material_effect_excluded"]:
                    classify_counts["MATERIAL_EFFECT_EXCLUDED"] += 1
                if cls["classification"] == "INFORMATION_UNRESOLVED":
                    classify_counts["INFORMATION_UNRESOLVED"] += 1
                ci = cls["confidence_interval_95"]
                if ci["ci_low"] <= effect <= ci["ci_high"]:
                    covered += 1
            rows.append(
                {
                    "true_gamma": effect,
                    "replicates_planned": reps,
                    "valid": valid,
                    "failed": failed,
                    "mean_gamma_hat": float(np.mean(gammas)) if gammas else None,
                    "mean_se": float(np.mean(ses)) if ses else None,
                    "ci95_coverage_true_effect": float(covered / valid) if valid else None,
                    "rejection_rate_alpha_0_05": float(np.mean(np.asarray(pvals) <= alpha)) if pvals else None,
                    "classification_counts": classify_counts,
                    "material_effect_excluded_rate": float(
                        classify_counts["MATERIAL_EFFECT_EXCLUDED"] / valid
                    ) if valid else None,
                    "unresolved_rate": float(classify_counts["INFORMATION_UNRESOLVED"] / valid) if valid else None,
                    "wilson_95ci_unresolved": wilson_interval(classify_counts["INFORMATION_UNRESOLVED"], valid)["wilson_95ci"] if valid else None,
                }
            )
        out_1d[method_name] = rows
    dims = [int(x) for x in ecfg["multi_column_dimensions"]]
    m_reps = int(ecfg["multi_column_replicates"])
    Bq = int(ecfg["quadratic_bootstrap_B"])
    margin_tau2 = margin * margin
    mult = {}
    from .cox import cox_ll_grad_info

    for dim in dims:
        upper_bounds = []
        estimates = []
        excluded = 0
        rejected = 0
        valid = 0
        failed = 0
        for rep in range(m_reps):
            scenario = {
                "id": f"equivalence_multi_d{dim}",
                "family": "EQUIV",
                "dim": dim,
                "score_correlation": 0.5,
                "within_block_correlation": 0.4,
                "signal_pattern": "none",
                "effect_size": 0.0,
            }
            try:
                ds = generate_dataset(cfg, params, scenario, rep)
                S = ds["S_true"]
                Z = ds["Z_true"]
                lrt = method_a_oracle_lrt(ds["time"], ds["event"], S, Z)
                if lrt.get("status") not in ("OK", "DEGENERATE_NO_ADDED_RANK"):
                    failed += 1
                    continue
                alt = lrt.get("alternative_fit")
                if alt is None or not alt.get("converged", False):
                    failed += 1
                    continue
                # Fit full design directly to get vector gamma and covariance.
                X = np.column_stack([S, Z])
                fit = fit_cox(ds["time"], ds["event"], X)
                if not fit.converged or fit.beta_kept is None:
                    failed += 1
                    continue
                kept = list(fit.kept_indices)
                if 0 not in kept or len(kept) <= 1:
                    failed += 1
                    continue
                info = cox_ll_grad_info(ds["time"], ds["event"], X[:, kept], fit.beta_kept)["information"]
                cov = np.linalg.pinv(info, rcond=1e-12)
                z_positions = [pos for pos, idx in enumerate(kept) if idx >= 1]
                z_cols = [kept[pos] - 1 for pos in z_positions]
                gamma_hat = fit.beta_kept[z_positions]
                cov_gamma = cov[np.ix_(z_positions, z_positions)]
                V = conditional_covariance(Z[:, z_cols], S)
                tau = quadratic_signal_variance_ci(
                    gamma_hat, cov_gamma, V, B=Bq,
                    seed=seed_for(cfg["random_seeds"]["streams"]["equivalence"], "multi", dim, rep),
                )
                valid += 1
                estimates.append(tau["tau2_estimate"])
                upper_bounds.append(tau["one_sided_upper_confidence_95"])
                if tau["one_sided_upper_confidence_95"] < margin_tau2:
                    excluded += 1
                if lrt.get("p_value") is not None and float(lrt["p_value"]) <= alpha:
                    rejected += 1
            except Exception:
                failed += 1
        mult[str(dim)] = {
            "dimension": dim,
            "replicates_planned": m_reps,
            "valid": valid,
            "failed": failed,
            "margin_tau2": margin_tau2,
            "mean_tau2_estimate": float(np.mean(estimates)) if estimates else None,
            "mean_one_sided_upper_95": float(np.mean(upper_bounds)) if upper_bounds else None,
            "material_effect_excluded_rate": float(excluded / valid) if valid else None,
            "null_rejected_rate": float(rejected / valid) if valid else None,
            "empirical_classification_summary": {
                "MATERIAL_EFFECT_EXCLUDED": int(excluded),
                "INFORMATION_UNRESOLVED": int(valid - excluded),
                "NULL_REJECTED": int(rejected),
            },
            "measure_definition": "tau2 = gamma' Cov(Z|S) gamma; bootstrap normal-draw CI conditional on fitted gamma covariance and empirical conditional block covariance",
        }
    return {
        "schema_version": "m27a-equivalence-assessment-v1",
        "material_margin_log_hr": margin,
        "material_margin_tau2": margin_tau2,
        "material_margin_rationale": ecfg["material_margin_rationale"],
        "one_dimensional": out_1d,
        "multi_column": mult,
        "classification_rules": {
            "NULL_REJECTED": "two-sided marginal test p <= alpha",
            "MATERIAL_EFFECT_EXCLUDED": "one-dimensional TOST both p<alpha and 90% CI inside (-margin, margin), or multi-column one-sided 95% upper bound tau2 < margin^2; only valid if confidence procedure holds",
            "INFORMATION_UNRESOLVED": "otherwise; non-rejection alone never yields absence",
            "NULL_NOT_REJECTED": "reported as null-test decision complement; not evidence of absence",
        },
        "absence_never_inferred_from": ["p>0.05", "q>0.10", "failure_to_improve_c_index", "simulated_power_above_80pct"],
        "no_forced_absence_classification": True,
        "limitations": "Quadratic bootstrap intervals are conditional on fitted covariance and normal approximation; representation-invariant tau2 still depends on the chosen block scaling and conditional covariance. TOST margin is design-specific.",
    }

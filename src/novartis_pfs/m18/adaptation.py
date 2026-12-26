"""M18B unsupervised covariate-shift adaptation under controlled registry shifts."""

from __future__ import annotations

import math
import time
from dataclasses import dataclass
from typing import Any, Mapping, Sequence

import numpy as np
import pandas as pd
from scipy.optimize import minimize
from scipy.special import expit
from scipy.stats import rankdata

from novartis_pfs.deployment.k03_pipeline import K03_COMPONENT_A_PARAMS
from novartis_pfs.m14b.k03 import (
    build_clean_preprocessor,
    fit_component_a,
    fit_pairwise_ranking_linear,
    slice_by_ids,
)
from novartis_pfs.m18.config import (
    BOOTSTRAP_RESAMPLES,
    BOOTSTRAP_SEED,
    M18B_IDS,
)
from novartis_pfs.m18.metrics import cindex_on_subset, paired_domain_macro_bootstrap, repeated_primary
from novartis_pfs.modeling.m6_models import build_comparable_pairs
from novartis_pfs.modeling.m7_models import fit_weighted_xgboost_aft_model
from novartis_pfs.modeling.types import SurvivalTargets


class M18AdaptationError(RuntimeError):
    """M18B adaptation/integrity error."""


@dataclass
class WeightedLinearRankingModel:
    config_id: str
    feature_columns: tuple[str, ...]
    coef_: np.ndarray
    diagnostics: dict[str, Any]

    def predict(self, X: pd.DataFrame) -> np.ndarray:
        if tuple(str(c) for c in X.columns) != self.feature_columns:
            raise M18AdaptationError("Weighted ranking feature columns mismatch")
        values = X.to_numpy(dtype=float) @ self.coef_
        if not np.isfinite(values).all():
            raise M18AdaptationError("Weighted ranking produced non-finite predictions")
        return np.asarray(values, dtype=float)


def discriminator_feature_columns(
    ctx: Any, axis_id: str
) -> tuple[list[str], list[str]]:
    """Return allowed covariate columns and excluded domain-defining/derivative columns."""
    axis_specs = {str(a["axis_id"]): a for a in ctx.config["m18b"]["axes"]}
    if axis_id not in axis_specs:
        raise M18AdaptationError(f"Unknown M18B axis: {axis_id}")
    excluded = list(
        axis_specs[axis_id]["discriminator_excluded_domain_defining_or_derivative_columns"]
    )
    forbidden_substrings = ("USUBJID", "STUDYTYPE", "PROGRESS")
    cols = []
    for c in ctx.compact_columns:
        c = str(c)
        if c in excluded:
            continue
        if any(tok in c.upper() for tok in forbidden_substrings):
            continue
        cols.append(c)
    if not cols:
        raise M18AdaptationError("Discriminator has no allowed covariate columns")
    return cols, excluded


def _fit_logistic_discriminator(
    X_train_source: np.ndarray,
    X_target: np.ndarray,
    *,
    l2: float,
    maxiter: int,
    ftol: float,
    gtol: float,
    maxls: int,
) -> tuple[np.ndarray, dict[str, Any]]:
    """Fit regularized logistic domain discriminator with NumPy/SciPy."""
    X = np.vstack([X_train_source, X_target])
    y = np.r_[np.zeros(len(X_train_source)), np.ones(len(X_target))].astype(float)
    X_aug = np.column_stack([np.ones(len(X)), X])

    def fun_grad(params: np.ndarray) -> tuple[float, np.ndarray]:
        z = X_aug @ params
        prob = expit(z)
        loss = float(np.mean(np.logaddexp(0.0, z) - y * z) + 0.5 * l2 * np.sum(params[1:] ** 2))
        grad = X_aug.T @ (prob - y) / float(len(y))
        grad[1:] += l2 * params[1:]
        return loss, grad

    res = minimize(
        fun_grad,
        np.zeros(X_aug.shape[1]),
        jac=True,
        method="L-BFGS-B",
        options={"maxiter": int(maxiter), "ftol": float(ftol), "gtol": float(gtol), "maxls": int(maxls)},
    )
    params = np.asarray(res.x, dtype=float)
    if not np.isfinite(params).all() or not np.isfinite(float(res.fun)):
        raise M18AdaptationError("Discriminator optimizer returned non-finite solution")
    z = X_aug @ params
    prob = expit(z)
    logloss = float(np.mean(np.logaddexp(0.0, z) - y * z))
    # Apparent in-sample AUC (diagnostic only; not a validation metric).
    pos = prob[y == 1]
    neg = prob[y == 0]
    if len(pos) and len(neg):
        ranks = rankdata(np.r_[pos, neg])
        auc = float((ranks[: len(pos)].sum() - len(pos) * (len(pos) + 1) / 2.0) / (len(pos) * len(neg)))
    else:
        auc = 0.5
    grad_inf = float(np.max(np.abs(fun_grad(params)[1])))
    return params, {
        "l2": float(l2),
        "optimizer_method": "L-BFGS-B",
        "optimizer_success": bool(res.success),
        "optimizer_message": str(res.message)[:200],
        "iterations": int(getattr(res, "nit", 0)),
        "objective": float(res.fun),
        "gradient_inf_norm": grad_inf,
        "training_logloss": logloss,
        "training_auc_in_sample": auc,
        "n_source_train": int(len(X_train_source)),
        "n_target_adaptation": int(len(X_target)),
    }


def _quantiles(values: np.ndarray) -> dict[str, float]:
    q = np.quantile(values, [0.0, 0.05, 0.25, 0.5, 0.75, 0.95, 1.0])
    return {
        "min": float(q[0]),
        "p05": float(q[1]),
        "p25": float(q[2]),
        "median": float(q[3]),
        "p75": float(q[4]),
        "p95": float(q[5]),
        "max": float(q[6]),
        "mean": float(np.mean(values)),
        "sd_ddof1": float(np.std(values, ddof=1)) if len(values) > 1 else 0.0,
    }


def compute_importance_weights(
    *,
    source_compact: pd.DataFrame,
    target_adapt_compact: pd.DataFrame,
    source_ids: Sequence[str],
    columns: Sequence[str],
    excluded_columns: Sequence[str],
    config: Mapping[str, Any],
) -> tuple[np.ndarray, dict[str, Any]]:
    """Estimate source density ratios via 3-fold cross-fitted regularized logistic discriminator."""
    disc_cfg = config["m18b"]["density_ratio_discriminator"]
    src = source_compact[list(columns)].astype(float).reset_index(drop=True)
    tgt = target_adapt_compact[list(columns)].astype(float).reset_index(drop=True)
    n_src, n_tgt = len(src), len(tgt)
    if n_src == 0 or n_tgt == 0:
        raise M18AdaptationError("Empty source or target adaptation covariate set")
    fold_ids = np.arange(n_src, dtype=int) % 3
    raw_ratio = np.full(n_src, np.nan, dtype=float)
    fold_diags: list[dict[str, Any]] = []
    for k in range(3):
        held_out = fold_ids == k
        train_rows = ~held_out
        if not held_out.any() or not train_rows.any():
            raise M18AdaptationError("Invalid 3-fold discriminator split")
        # Fit discriminator preprocessing only on permitted adaptation-training inputs.
        fit_src_raw = src.loc[train_rows]
        fit_tgt_raw = tgt
        # Combined source training fold + unlabeled target adaptation covariates only.
        combined = pd.concat([fit_src_raw, fit_tgt_raw], axis=0, ignore_index=True)
        med = combined.median().fillna(0.0)
        filled = combined.fillna(med)
        mu = filled.mean()
        sd = filled.std(ddof=0).replace(0.0, 1.0)
        X_src_fit = ((fit_src_raw.fillna(med) - mu) / sd).to_numpy(dtype=float)
        X_tgt_fit = ((fit_tgt_raw.fillna(med) - mu) / sd).to_numpy(dtype=float)
        X_held = ((src.loc[held_out].fillna(med) - mu) / sd).to_numpy(dtype=float)
        params, diag = _fit_logistic_discriminator(
            X_src_fit,
            X_tgt_fit,
            l2=float(disc_cfg["l2_regularization"]),
            maxiter=int(disc_cfg["optimizer"]["maxiter"]),
            ftol=float(disc_cfg["optimizer"]["ftol"]),
            gtol=float(disc_cfg["optimizer"]["gtol"]),
            maxls=int(disc_cfg["optimizer"]["maxls"]),
        )
        X_held_aug = np.column_stack([np.ones(len(X_held)), X_held])
        p_target = np.clip(expit(X_held_aug @ params), 1e-12, 1.0 - 1e-12)
        odds = p_target / (1.0 - p_target)
        prior_correction = float(len(X_src_fit)) / float(n_tgt)
        ratio = odds * prior_correction
        raw_ratio[held_out] = ratio
        diag = dict(diag)
        diag.update(
            {
                "fold": k,
                "held_out_source_count": int(held_out.sum()),
                "prior_correction_n_source_train_over_n_target": prior_correction,
            }
        )
        fold_diags.append(diag)
        if not bool(diag["optimizer_success"]):
            raise M18AdaptationError(f"Discriminator did not converge on fold {k}")
    if not np.isfinite(raw_ratio).all() or np.any(raw_ratio <= 0):
        raise M18AdaptationError("Non-finite or non-positive raw density ratios")
    clip_lo, clip_hi = [float(v) for v in disc_cfg["clip_weights"]]
    clipped_count = int(np.sum((raw_ratio < clip_lo) | (raw_ratio > clip_hi)))
    clipped = np.clip(raw_ratio, clip_lo, clip_hi)
    weights = clipped / float(np.mean(clipped))
    ess = float((weights.sum() ** 2) / np.sum(weights ** 2))
    ess_fraction = float(ess / float(n_src))
    min_ess_fraction = float(disc_cfg["minimum_effective_sample_size_fraction_of_unweighted_source"])

    # Descriptive overlap diagnostics on permitted covariates only.
    combined_all = pd.concat([src, tgt], axis=0, ignore_index=True)
    med_all = combined_all.median().fillna(0.0)
    filled_all = combined_all.fillna(med_all)
    mu_all = filled_all.mean()
    sd_all = filled_all.std(ddof=0).replace(0.0, 1.0)
    S = ((src.fillna(med_all) - mu_all) / sd_all).to_numpy(dtype=float)
    T = ((tgt.fillna(med_all) - mu_all) / sd_all).to_numpy(dtype=float)
    w = weights[:, None]
    mean_s = S.mean(axis=0)
    mean_t = T.mean(axis=0)
    pooled_sd = np.sqrt(0.5 * (S.var(axis=0) + T.var(axis=0)))
    pooled_sd = np.where(pooled_sd < 1e-8, 1e-8, pooled_sd)
    smd_before = np.abs((mean_t - mean_s) / pooled_sd)
    weighted_mean_s = (w * S).sum(axis=0) / w.sum()
    smd_after = np.abs((mean_t - weighted_mean_s) / pooled_sd)

    eligible = bool(
        np.isfinite(weights).all()
        and np.all(weights > 0)
        and ess_fraction >= min_ess_fraction
    )
    diag = {
        "discriminator": {
            "covariate_columns_used": list(columns),
            "excluded_domain_defining_or_derivative_columns": list(excluded_columns),
            "covariate_count": int(len(columns)),
            "preprocessing": "median imputation and training-input mean/std standardization fitted per discriminator training fold on source training folds + unlabeled target adaptation covariates only",
            "l2_regularization": float(disc_cfg["l2_regularization"]),
            "source_cross_fitting_folds": 3,
            "folds": fold_diags,
            "mean_training_auc_in_sample": float(np.mean([d["training_auc_in_sample"] for d in fold_diags])),
            "all_folds_converged": bool(all(d["optimizer_success"] for d in fold_diags)),
        },
        "weights": {
            "source_n": int(n_src),
            "target_adaptation_n": int(n_tgt),
            "raw_ratio_quantiles": _quantiles(raw_ratio),
            "clip_bounds": [clip_lo, clip_hi],
            "clipped_fraction_raw": float(clipped_count / n_src),
            "clipped_count_raw": int(clipped_count),
            "normalized_weights_quantiles": _quantiles(weights),
            "mean_normalized_to": float(np.mean(weights)),
            "effective_sample_size": ess,
            "unweighted_source_n": n_src,
            "ess_fraction_of_unweighted_source": ess_fraction,
            "minimum_ess_fraction_required": min_ess_fraction,
            "ess_safeguard_passed": bool(ess_fraction >= min_ess_fraction),
        },
        "covariate_overlap": {
            "standardized_mean_difference_before_max_abs": float(np.max(smd_before)),
            "standardized_mean_difference_before_mean_abs": float(np.mean(smd_before)),
            "standardized_mean_difference_after_max_abs": float(np.max(smd_after)),
            "standardized_mean_difference_after_mean_abs": float(np.mean(smd_after)),
            "overlap_limitations": (
                "Domain-defining variables and deterministic derivatives are excluded from the discriminator "
                "to prevent tautological separation. Residual covariate shifts may remain; these diagnostics "
                "measure covariate overlap only, do not use outcomes, and do not certify trial transportability."
            ),
        },
        "adaptation_eligible": eligible,
        "ineligibility_reason": None
        if eligible
        else f"ESS fraction {ess_fraction:.6f} below required {min_ess_fraction:.6f}",
    }
    if not np.isfinite(weights).all() or np.any(weights <= 0):
        raise M18AdaptationError("Invalid normalized importance weights")
    return weights, diag


def fit_weighted_pairwise_ranking(
    X_train: pd.DataFrame,
    targets: SurvivalTargets,
    *,
    sample_weight: Sequence[float] | np.ndarray,
    l2: float = 1.0,
    max_iter: int = 400,
    config_id: str = "M18B_WEIGHTED_RANK",
) -> WeightedLinearRankingModel:
    """Accepted pairwise logistic ranking with normalized pair-weight products."""
    mat = X_train.to_numpy(dtype=float)
    n, p = mat.shape
    w_patient = np.asarray(sample_weight, dtype=float).reshape(-1)
    if len(w_patient) != n or not np.isfinite(w_patient).all() or np.any(w_patient <= 0):
        raise M18AdaptationError("Invalid sample weights for weighted pairwise ranking")
    ev = np.asarray(targets.event, dtype=int).reshape(-1)
    tm = np.asarray(targets.time, dtype=float).reshape(-1)
    if len(ev) != n or len(tm) != n or not np.isfinite(tm).all() or not np.isin(ev, [0, 1]).all():
        raise M18AdaptationError("Invalid targets for weighted pairwise ranking")
    a_idx, b_idx = build_comparable_pairs(ev, tm)
    if len(a_idx) < 10:
        raise M18AdaptationError("Too few comparable training pairs for weighted ranking")
    raw_pair_w = w_patient[a_idx] * w_patient[b_idx]
    mean_pair_w = float(np.mean(raw_pair_w))
    if not np.isfinite(mean_pair_w) or mean_pair_w <= 0:
        raise M18AdaptationError("Invalid pair weights")
    pair_w = raw_pair_w / mean_pair_w
    n_pairs = int(len(a_idx))

    def loss_grad(beta: np.ndarray) -> tuple[float, np.ndarray]:
        scores = mat @ beta
        margins = scores[b_idx] - scores[a_idx]
        loss = float(np.mean(pair_w * np.logaddexp(0.0, margins)) + 0.5 * l2 * float(beta @ beta))
        probs = pair_w * expit(margins) / float(n_pairs)
        acc_b = np.bincount(b_idx, weights=probs, minlength=n)
        acc_a = np.bincount(a_idx, weights=probs, minlength=n)
        grad = mat.T @ (acc_b - acc_a) + l2 * beta
        return loss, grad

    res = minimize(
        loss_grad,
        np.zeros(p, dtype=float),
        jac=True,
        method="L-BFGS-B",
        options={"maxiter": int(max_iter), "ftol": 1e-13, "gtol": 1e-8, "maxls": 50},
    )
    beta = np.asarray(res.x, dtype=float)
    if not np.isfinite(beta).all() or not np.isfinite(float(res.fun)):
        raise M18AdaptationError("Weighted pairwise ranking optimization produced non-finite values")
    loss_val, grad = loss_grad(beta)
    if not bool(res.success):
        raise M18AdaptationError("Weighted pairwise ranking did not converge")
    diag = {
        "objective": "mean pair_weight_product-normalized softplus(r_j-r_i) + 0.5*l2*||w||^2",
        "pair_construction": "exact official comparable pairs; censoring-aware; no sampling",
        "n_pairs": n_pairs,
        "pair_weight_products_mean_normalized_to": 1.0,
        "pair_weight_min": float(np.min(pair_w)),
        "pair_weight_max": float(np.max(pair_w)),
        "pair_weight_ess": float((pair_w.sum() ** 2) / np.sum(pair_w ** 2)),
        "patient_sample_weight_ess": float((w_patient.sum() ** 2) / np.sum(w_patient ** 2)),
        "l2": float(l2),
        "n_features": int(p),
        "n_rows": int(n),
        "iterations": int(getattr(res, "nit", 0)),
        "optimizer_success": bool(res.success),
        "optimizer_message": str(res.message)[:200],
        "objective_value": float(loss_val),
        "gradient_inf_norm": float(np.max(np.abs(grad))),
        "prediction_scale": "linear risk score; higher = greater progression risk",
    }
    return WeightedLinearRankingModel(
        config_id=config_id,
        feature_columns=tuple(str(c) for c in X_train.columns),
        coef_=beta,
        diagnostics=diag,
    )


def traffic_support_stats(event: Sequence[int], time: Sequence[float]) -> dict[str, Any]:
    ev = np.asarray(event, dtype=int).reshape(-1)
    tm = np.asarray(time, dtype=float).reshape(-1)
    a, b = build_comparable_pairs(ev, tm)
    n = int(len(ev))
    events = int(ev.sum())
    return {
        "n_patients": n,
        "events": events,
        "censored": int(n - events),
        "comparable_pairs": int(len(a)),
    }


def compute_full_controls_fold(ctx: Any, key: tuple[int, int]) -> dict[str, Any]:
    """Fit accepted unchanged full-supervised AFT and ranking models on outer-training only."""
    meta = ctx.fold_index[key]
    train_ids = list(meta["train_ids"])
    val_ids = list(meta["val_ids"])
    targets_train = SurvivalTargets(
        event=np.asarray([ctx.targets_lookup[p][0] for p in train_ids], dtype=int),
        time=np.asarray([ctx.targets_lookup[p][1] for p in train_ids], dtype=float),
    )
    compact_train = slice_by_ids(ctx.compact_raw_frames["clean"], train_ids, ctx.dev_ids)[ctx.compact_columns]
    compact_val = slice_by_ids(ctx.compact_raw_frames["clean"], val_ids, ctx.dev_ids)[ctx.compact_columns]
    pre_a = build_clean_preprocessor(ctx.compact_columns, feature_blocks=ctx.compact_blocks)
    pre_a.fit(compact_train)
    model_a = fit_component_a(pre_a.transform(compact_train), targets_train, prefix=f"M18B_FULL_{key[0]}_{key[1]}")
    pred_a = np.asarray(model_a.predict(pre_a.transform(compact_val)), dtype=float)

    transfer_train = slice_by_ids(ctx.transfer_raw_frames["clean"], train_ids, ctx.dev_ids)[ctx.transfer_columns]
    transfer_val = slice_by_ids(ctx.transfer_raw_frames["clean"], val_ids, ctx.dev_ids)[ctx.transfer_columns]
    pre_r = build_clean_preprocessor(ctx.transfer_columns, feature_blocks=ctx.transfer_blocks)
    pre_r.fit(transfer_train)
    model_r = fit_pairwise_ranking_linear(
        pre_r.transform(transfer_train),
        targets_train,
        model_id=f"M18B_FULL_RANK_{key[0]}_{key[1]}",
        config_id=f"M18B_FULL_RANK_{key[0]}_{key[1]}",
        l2=1.0,
        max_iter=400,
    )
    pred_r = np.asarray(model_r.predict(pre_r.transform(transfer_val)), dtype=float)
    if not np.isfinite(pred_a).all() or not np.isfinite(pred_r).all():
        raise M18AdaptationError(f"Non-finite full-control predictions: {key}")
    return {
        "val_ids": val_ids,
        "B_CTRL3_FULL_AFT": pred_a.astype(float).tolist(),
        "B_CTRL3_FULL_RANK": pred_r.astype(float).tolist(),
    }


def fit_adaptation_domain_fold(
    *,
    ctx: Any,
    key: tuple[int, int],
    axis_id: str,
    source_domain: str,
    target_domain: str,
    full_controls: Mapping[str, Any],
) -> dict[str, Any]:
    """Fit all B4 families for one ordered domain and frozen outer fold."""
    if axis_id not in ctx.axis_domains:
        raise M18AdaptationError(f"Unknown axis: {axis_id}")
    if source_domain not in ctx.axis_domains[axis_id] or target_domain not in ctx.axis_domains[axis_id]:
        raise M18AdaptationError("Source/target domain mismatch for axis")
    if source_domain == target_domain:
        raise M18AdaptationError("Source and target domains must differ")
    meta = ctx.fold_index[key]
    train_ids_all = list(meta["train_ids"])
    val_ids_all = list(meta["val_ids"])
    id_to_idx = {pid: i for i, pid in enumerate(ctx.dev_ids)}
    source_ids = [p for p in train_ids_all if ctx.domain_masks[source_domain][id_to_idx[p]]]
    target_adapt_ids = [p for p in train_ids_all if ctx.domain_masks[target_domain][id_to_idx[p]]]
    target_val_ids = [p for p in val_ids_all if ctx.domain_masks[target_domain][id_to_idx[p]]]
    source_ev = np.asarray([ctx.targets_lookup[p][0] for p in source_ids], dtype=int)
    source_tm = np.asarray([ctx.targets_lookup[p][1] for p in source_ids], dtype=float)
    val_ev = np.asarray([ctx.targets_lookup[p][0] for p in target_val_ids], dtype=int)
    val_tm = np.asarray([ctx.targets_lookup[p][1] for p in target_val_ids], dtype=float)
    source_stats = traffic_support_stats(source_ev, source_tm)
    val_stats = traffic_support_stats(val_ev, val_tm)
    base_payload: dict[str, Any] = {
        "axis_id": axis_id,
        "source_domain": source_domain,
        "target_domain": target_domain,
        "ordered_domain_id": f"{source_domain}__to__{target_domain}",
        "repeat_seed": int(key[0]),
        "outer_fold": int(key[1]),
        "split_fingerprint": str(meta["expected"]["fingerprint"]),
        "source_train_support": source_stats,
        "target_adaptation_covariate_count": int(len(target_adapt_ids)),
        "target_validation_support": val_stats,
        "target_validation_ids": target_val_ids,
    }
    adequacy_cfg = ctx.config["m18b"]["adequacy_rule"]
    min_target_adapt = int(adequacy_cfg["additional_minimum_target_domain_covariate_records_in_outer_training"])
    min_source = adequacy_cfg["per_fold_source_min"]
    support_ok = (
        len(source_ids) >= int(min_source["n_patients_min"])
        and source_stats["events"] >= int(min_source["events_min"])
        and source_stats["censored"] >= int(min_source["censored_min"])
        and source_stats["comparable_pairs"] >= int(min_source["comparable_pairs_min"])
        and len(target_adapt_ids) >= min_target_adapt
        and val_stats["comparable_pairs"] > 0
        and len(target_val_ids) > 0
    )
    if not support_ok:
        base_payload.update(
            {
                "adaptation_eligible": False,
                "support_adequate": False,
                "ineligibility_reason": "insufficient source/target support or target validation comparable pairs",
                "predictions": {},
            }
        )
        return base_payload

    pred_cache: dict[str, np.ndarray] = {}
    diagnostics: dict[str, Any] = {
        "support_adequate": True,
        "source_ids_n": len(source_ids),
        "target_adaptation_n": len(target_adapt_ids),
        "target_validation_n": len(target_val_ids),
    }
    compact_train_all = ctx.compact_raw_frames["clean"]
    compact_val_all = ctx.compact_raw_frames["clean"]
    transfer_train_all = ctx.transfer_raw_frames["clean"]
    transfer_val_all = ctx.transfer_raw_frames["clean"]
    source_compact = slice_by_ids(compact_train_all, source_ids, ctx.dev_ids)[ctx.compact_columns]
    target_adapt_compact = slice_by_ids(compact_train_all, target_adapt_ids, ctx.dev_ids)[ctx.compact_columns]
    target_val_compact = slice_by_ids(compact_val_all, target_val_ids, ctx.dev_ids)[ctx.compact_columns]
    source_transfer = slice_by_ids(transfer_train_all, source_ids, ctx.dev_ids)[ctx.transfer_columns]
    target_val_transfer = slice_by_ids(transfer_val_all, target_val_ids, ctx.dev_ids)[ctx.transfer_columns]

    # Importance weights from source covariates + unlabeled target adaptation covariates only.
    disc_cols, excluded_cols = discriminator_feature_columns(ctx, axis_id)
    weights, disc_diag = compute_importance_weights(
        source_compact=source_compact,
        target_adapt_compact=target_adapt_compact,
        source_ids=source_ids,
        columns=disc_cols,
        excluded_columns=excluded_cols,
        config=ctx.config,
    )
    diagnostics["importance_weight_diagnostics"] = disc_diag
    adaptation_eligible = bool(disc_diag["adaptation_eligible"])

    targets_source = SurvivalTargets(event=source_ev, time=source_tm)

    # B-CTRL-1 source-only AFT (accepted compact K02 config).
    t0 = time.perf_counter()
    pre_a = build_clean_preprocessor(ctx.compact_columns, feature_blocks=ctx.compact_blocks)
    pre_a.fit(source_compact)
    X_source_a = pre_a.transform(source_compact)
    X_target_val_a = pre_a.transform(target_val_compact)
    model_src_aft = fit_component_a(X_source_a, targets_source, prefix="M18B_SRC_AFT")
    pred_cache["B_CTRL1_SOURCE_AFT"] = np.asarray(model_src_aft.predict(X_target_val_a), dtype=float)
    diagnostics["B_CTRL1_SOURCE_AFT"] = {
        "fit_and_predict_seconds": float(time.perf_counter() - t0),
        "encoded_feature_count": int(X_source_a.shape[1]),
        "model_params": dict(K03_COMPONENT_A_PARAMS),
        "optimizer_completed": True,
    }

    # B-CTRL-2 source-only ranking (accepted F_SHARED_TRANSFER_V2 linear ranking).
    t0 = time.perf_counter()
    pre_r = build_clean_preprocessor(ctx.transfer_columns, feature_blocks=ctx.transfer_blocks)
    pre_r.fit(source_transfer)
    X_source_r = pre_r.transform(source_transfer)
    X_target_val_r = pre_r.transform(target_val_transfer)
    model_src_rank = fit_pairwise_ranking_linear(
        X_source_r,
        targets_source,
        model_id="M18B_SRC_RANK",
        config_id="M18B_SRC_RANK",
        l2=1.0,
        max_iter=400,
    )
    pred_cache["B_CTRL2_SOURCE_RANK"] = np.asarray(model_src_rank.predict(X_target_val_r), dtype=float)
    diagnostics["B_CTRL2_SOURCE_RANK"] = {
        "fit_and_predict_seconds": float(time.perf_counter() - t0),
        "encoded_feature_count": int(X_source_r.shape[1]),
        "pairwise_ranking_diagnostics": dict(model_src_rank.diagnostics),
    }

    if adaptation_eligible:
        # B-ADAPT-1 covariate-shift-weighted AFT with clipped normalized patient weights.
        t0 = time.perf_counter()
        model_ad_aft = fit_weighted_xgboost_aft_model(
            X_source_a,
            targets_source,
            sample_weight=weights,
            model_id="M18B_ADAPT_AFT",
            config_id="M18B_ADAPT_AFT",
            params=dict(K03_COMPONENT_A_PARAMS),
        )
        pred_cache["B_ADAPT1_WEIGHTED_AFT"] = np.asarray(
            model_ad_aft.predict(X_target_val_a), dtype=float
        )
        diagnostics["B_ADAPT1_WEIGHTED_AFT"] = {
            "fit_and_predict_seconds": float(time.perf_counter() - t0),
            "encoded_feature_count": int(X_source_a.shape[1]),
            "weighted_aft_diagnostics": dict(model_ad_aft.diagnostics),
        }
        # B-ADAPT-2 covariate-shift-weighted pairwise ranking.
        t0 = time.perf_counter()
        model_ad_rank = fit_weighted_pairwise_ranking(
            X_source_r,
            targets_source,
            sample_weight=weights,
            l2=1.0,
            max_iter=400,
            config_id="M18B_ADAPT_RANK",
        )
        pred_cache["B_ADAPT2_WEIGHTED_RANK"] = np.asarray(
            model_ad_rank.predict(X_target_val_r), dtype=float
        )
        diagnostics["B_ADAPT2_WEIGHTED_RANK"] = {
            "fit_and_predict_seconds": float(time.perf_counter() - t0),
            "encoded_feature_count": int(X_source_r.shape[1]),
            "weighted_ranking_diagnostics": dict(model_ad_rank.diagnostics),
        }

    # B-CTRL-3 full supervised controls predicted on same target validation IDs.
    if list(full_controls["val_ids"]) != val_ids_all:
        raise M18AdaptationError("Full control validation alignment mismatch")
    val_index = {pid: i for i, pid in enumerate(val_ids_all)}
    target_val_pos = [val_index[p] for p in target_val_ids]
    for ctrl_id in ("B_CTRL3_FULL_AFT", "B_CTRL3_FULL_RANK"):
        pred_cache[ctrl_id] = np.asarray(full_controls[ctrl_id], dtype=float)[target_val_pos]
    # Accepted K03 reference on the same target validation subset.
    ref_fold = ctx.reference_folds[key]
    ref_pred_all = np.asarray(ref_fold["clean"], dtype=float)
    if list(ref_fold["val_ids"]) != val_ids_all:
        raise M18AdaptationError("K03 reference validation alignment mismatch")
    pred_cache["REF_K03"] = ref_pred_all[target_val_pos]

    for model, pred in pred_cache.items():
        if len(pred) != len(target_val_ids) or not np.isfinite(pred).all():
            raise M18AdaptationError(f"Invalid adaptation predictions: {model}:{key}")
    base_payload.update(
        {
            "adaptation_eligible": adaptation_eligible,
            "support_adequate": True,
            "ineligibility_reason": disc_diag["ineligibility_reason"],
            "predictions": {m: pred_cache[m].astype(float).tolist() for m in sorted(pred_cache)},
            "diagnostics": diagnostics,
        }
    )
    return base_payload


def _domain_primary_from_fold_metrics(
    fold_rows: Sequence[Mapping[str, Any]], model: str
) -> tuple[float, dict[int, float]]:
    rows = [(int(r["repeat_seed"]), float(r["c_index"][model])) for r in fold_rows]
    return repeated_primary(rows)


def build_adaptation_reports(ctx: Any, records: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    """Aggregate B checkpoints into domain transfer, overlap, paired and protocol reports."""
    ordered_domains: list[tuple[str, str, str]] = []
    for axis_spec in ctx.config["m18b"]["axes"]:
        aid = str(axis_spec["axis_id"])
        a, b = ctx.axis_domains[aid]
        ordered_domains.append((aid, a, b))
        ordered_domains.append((aid, b, a))

    # Index checkpoints by ordered domain.
    by_domain: dict[str, list[dict[str, Any]]] = {f"{s}__to__{t}": [] for _, s, t in ordered_domains}
    for rec in records:
        by_domain[str(rec["ordered_domain_id"])].append(dict(rec))
    for d in by_domain:
        by_domain[d].sort(key=lambda r: (int(r["repeat_seed"]), int(r["outer_fold"])))

    domain_results: dict[str, Any] = {}
    overlap_domains: dict[str, Any] = {}
    eligible_domains_by_candidate: dict[str, list[str]] = {
        "B_ADAPT1_WEIGHTED_AFT": [],
        "B_ADAPT2_WEIGHTED_RANK": [],
    }
    all_records_for_bootstrap: list[dict[str, Any]] = []

    for axis_id, source_domain, target_domain in ordered_domains:
        did = f"{source_domain}__to__{target_domain}"
        rlist = by_domain[did]
        expected_folds = {(int(k[0]), int(k[1])) for k in ctx.fold_index}
        seen_folds = {(int(r["repeat_seed"]), int(r["outer_fold"])) for r in rlist}
        complete = seen_folds == expected_folds and len(rlist) == 15
        support_ok = all(bool(r.get("support_adequate", False)) for r in rlist) if rlist else False
        adaptation_ok = all(bool(r.get("adaptation_eligible", False)) for r in rlist) if rlist else False
        for cand in ("B_ADAPT1_WEIGHTED_AFT", "B_ADAPT2_WEIGHTED_RANK"):
            if complete and support_ok and adaptation_ok:
                eligible_domains_by_candidate[cand].append(did)

        fold_metrics: list[dict[str, Any]] = []
        for r in rlist:
            tvid = list(r["target_validation_ids"])
            preds = r.get("predictions", {})
            if not preds:
                continue
            for model in M18B_IDS:
                if model in preds:
                    m = cindex_on_subset(tvid, ctx.targets_lookup, preds[model])
                    # attach c-index under model key.
                    row = next((x for x in fold_metrics if x["repeat_seed"] == r["repeat_seed"] and x["outer_fold"] == r["outer_fold"]), None)
                    if row is None:
                        row = {
                            "repeat_seed": int(r["repeat_seed"]),
                            "outer_fold": int(r["outer_fold"]),
                            "target_validation_n": int(m["n_patients"]),
                            "target_validation_events": int(m["events"]),
                            "target_validation_censored": int(m["censored"]),
                            "target_validation_comparable_pairs": int(m["comparable_pairs"]),
                            "c_index": {},
                        }
                        fold_metrics.append(row)
                    row["c_index"][model] = float(m["c_index"])
        model_domain_primary: dict[str, float] = {}
        model_repeat_means: dict[str, dict[str, float]] = {}
        for model in M18B_IDS:
            model_rows = [fm for fm in fold_metrics if model in fm["c_index"]]
            if model_rows:
                prim, rep = _domain_primary_from_fold_metrics(model_rows, model)
                model_domain_primary[model] = prim
                model_repeat_means[model] = {str(k): v for k, v in sorted(rep.items())}
        deltas: dict[str, float] = {}
        for cand, ctrl in (
            ("B_ADAPT1_WEIGHTED_AFT", "B_CTRL1_SOURCE_AFT"),
            ("B_ADAPT2_WEIGHTED_RANK", "B_CTRL2_SOURCE_RANK"),
        ):
            if cand in model_domain_primary and ctrl in model_domain_primary:
                deltas[cand] = float(model_domain_primary[cand] - model_domain_primary[ctrl])
        domain_results[did] = {
            "axis_id": axis_id,
            "source_domain": source_domain,
            "target_domain": target_domain,
            "folds_expected": 15,
            "folds_complete": complete,
            "folds_present": len(rlist),
            "support_adequate_all_folds": support_ok,
            "adaptation_eligible_all_folds": adaptation_ok,
            "model_fold_counts": {
                model: int(sum(1 for fm in fold_metrics if model in fm["c_index"]))
                for model in M18B_IDS
            },
            "domain_primary_c_index": model_domain_primary,
            "domain_repeat_means": model_repeat_means,
            "matched_deltas": deltas,
            "fold_metrics": fold_metrics,
            "support": {
                "source_train_n_min": min((int(r["source_train_support"]["n_patients"]) for r in rlist), default=None),
                "source_train_events_min": min((int(r["source_train_support"]["events"]) for r in rlist), default=None),
                "target_adaptation_n_min": min((int(r["target_adaptation_covariate_count"]) for r in rlist), default=None),
                "target_validation_n_min": min((int(r["target_validation_support"]["n_patients"]) for r in rlist), default=None),
                "target_validation_pairs_min": min((int(r["target_validation_support"]["comparable_pairs"]) for r in rlist), default=None),
            },
        }
        # Overlap diagnostics entries.
        od = []
        for r in rlist:
            wd = (r.get("diagnostics", {}) or {}).get("importance_weight_diagnostics", {})
            if not wd:
                continue
            od.append(
                {
                    "repeat_seed": int(r["repeat_seed"]),
                    "outer_fold": int(r["outer_fold"]),
                    "source_n": int(wd["weights"]["source_n"]),
                    "target_adaptation_n": int(wd["weights"]["target_adaptation_n"]),
                    "raw_ratio_quantiles": wd["weights"]["raw_ratio_quantiles"],
                    "normalized_weights_quantiles": wd["weights"]["normalized_weights_quantiles"],
                    "clipped_fraction_raw": float(wd["weights"]["clipped_fraction_raw"]),
                    "effective_sample_size": float(wd["weights"]["effective_sample_size"]),
                    "ess_fraction_of_unweighted_source": float(wd["weights"]["ess_fraction_of_unweighted_source"]),
                    "ess_safeguard_passed": bool(wd["weights"]["ess_safeguard_passed"]),
                    "adaptation_eligible": bool(wd["adaptation_eligible"]),
                    "discriminator_mean_training_auc_in_sample": float(wd["discriminator"]["mean_training_auc_in_sample"]),
                    "discriminator_all_folds_converged": bool(wd["discriminator"]["all_folds_converged"]),
                    "smd_before_max_abs": float(wd["covariate_overlap"]["standardized_mean_difference_before_max_abs"]),
                    "smd_after_max_abs": float(wd["covariate_overlap"]["standardized_mean_difference_after_max_abs"]),
                    "covariate_columns_used": wd["discriminator"]["covariate_columns_used"],
                    "excluded_domain_defining_or_derivative_columns": wd["discriminator"]["excluded_domain_defining_or_derivative_columns"],
                }
            )
        overlap_domains[did] = {
            "axis_id": axis_id,
            "source_domain": source_domain,
            "target_domain": target_domain,
            "fold_count": len(od),
            "ess_fraction_min": min((x["ess_fraction_of_unweighted_source"] for x in od), default=None),
            "ess_fraction_mean": float(np.mean([x["ess_fraction_of_unweighted_source"] for x in od])) if od else None,
            "clipped_fraction_mean": float(np.mean([x["clipped_fraction_raw"] for x in od])) if od else None,
            "discriminator_auc_mean_in_sample": float(np.mean([x["discriminator_mean_training_auc_in_sample"] for x in od])) if od else None,
            "smd_before_max_abs_mean": float(np.mean([x["smd_before_max_abs"] for x in od])) if od else None,
            "smd_after_max_abs_mean": float(np.mean([x["smd_after_max_abs"] for x in od])) if od else None,
            "all_folds_adaptation_eligible": bool(od and all(x["adaptation_eligible"] for x in od)),
            "inadequate_folds": [
                {"repeat_seed": x["repeat_seed"], "outer_fold": x["outer_fold"], "ess_fraction": x["ess_fraction_of_unweighted_source"]}
                for x in od if not x["adaptation_eligible"]
            ],
            "fold_diagnostics": od,
        }
        for r in rlist:
            if r.get("predictions"):
                rec = {
                    "domain": did,
                    "repeat_seed": int(r["repeat_seed"]),
                    "outer_fold": int(r["outer_fold"]),
                    "patient_ids": list(r["target_validation_ids"]),
                    "events": [ctx.targets_lookup[p][0] for p in r["target_validation_ids"]],
                    "times": [ctx.targets_lookup[p][1] for p in r["target_validation_ids"]],
                    "predictions": {
                        m: pred for m, pred in r["predictions"].items() if m in M18B_IDS
                    },
                }
                # Only include bootstrap records whose predictions cover all B ids,
                # or fill missing adapted models later by excluding comparisons.
                all_records_for_bootstrap.append(rec)

    # Qualification for each adaptation candidate.
    qual_cfg = ctx.config["m18b"]["qualification_rule"]
    qualifications: dict[str, Any] = {}
    comparisons_for_boot: list[tuple[str, str]] = [
        ("B_ADAPT1_WEIGHTED_AFT", "B_CTRL1_SOURCE_AFT"),
        ("B_ADAPT2_WEIGHTED_RANK", "B_CTRL2_SOURCE_RANK"),
        ("B_CTRL3_FULL_AFT", "B_CTRL1_SOURCE_AFT"),
        ("B_CTRL3_FULL_RANK", "B_CTRL2_SOURCE_RANK"),
        ("REF_K03", "B_CTRL1_SOURCE_AFT"),
        ("REF_K03", "B_CTRL2_SOURCE_RANK"),
        ("B_ADAPT1_WEIGHTED_AFT", "B_CTRL3_FULL_AFT"),
        ("B_ADAPT2_WEIGHTED_RANK", "B_CTRL3_FULL_RANK"),
        ("B_ADAPT1_WEIGHTED_AFT", "REF_K03"),
        ("B_ADAPT2_WEIGHTED_RANK", "REF_K03"),
    ]
    for cand, ctrl in (
        ("B_ADAPT1_WEIGHTED_AFT", "B_CTRL1_SOURCE_AFT"),
        ("B_ADAPT2_WEIGHTED_RANK", "B_CTRL2_SOURCE_RANK"),
    ):
        eligible_domains = eligible_domains_by_candidate[cand]
        dvals = [float(domain_results[d]["matched_deltas"][cand]) for d in eligible_domains if cand in domain_results[d]["matched_deltas"]]
        n_dom = len(dvals)
        macro_delta = float(np.mean(dvals)) if dvals else None
        worst_delta = float(np.min(dvals)) if dvals else None
        pos_frac = float(np.mean([v > 0.0 for v in dvals])) if dvals else None
        leave_one_out = [float(np.mean([v for j, v in enumerate(dvals) if j != i])) for i in range(n_dom)] if n_dom > 1 else []
        loo_min = float(np.min(leave_one_out)) if leave_one_out else None
        repeat_macro = {}
        for rep_seed in ctx.config["validation"]["repeat_seeds"]:
            rep_deltas = []
            for d in eligible_domains:
                dr = domain_results[d]["domain_repeat_means"]
                if cand in dr and ctrl in dr and str(rep_seed) in dr[cand] and str(rep_seed) in dr[ctrl]:
                    rep_deltas.append(dr[cand][str(rep_seed)] - dr[ctrl][str(rep_seed)])
            repeat_macro[str(rep_seed)] = float(np.mean(rep_deltas)) if rep_deltas else None
        safeguards = bool(
            n_dom >= int(qual_cfg["minimum_eligible_domains_for_macro_evaluation"])
            and all(
                domain_results[d]["folds_complete"]
                and domain_results[d]["support_adequate_all_folds"]
                and domain_results[d]["adaptation_eligible_all_folds"]
                for d in eligible_domains
            )
            and all(
                (domain_results[d].get("fold_metrics") is not None)
                for d in eligible_domains
            )
        )
        dominance_ok = bool(
            loo_min is not None
            and loo_min >= 0.002
            and all(v is not None and v > 0.0 for v in repeat_macro.values())
        )
        passed = bool(
            macro_delta is not None
            and macro_delta >= float(qual_cfg["equal_domain_mean_improvement_min"])
            and pos_frac is not None
            and pos_frac >= float(qual_cfg["positive_domain_fraction_min"])
            and worst_delta is not None
            and worst_delta >= float(qual_cfg["worst_domain_deterioration_limit"])
            and safeguards
            and dominance_ok
        )
        qualifications[cand] = {
            "matched_source_only_control": ctrl,
            "eligible_ordered_domains": eligible_domains,
            "inadequate_or_ineligible_domains": [d for d in domain_results if d not in eligible_domains],
            "equal_domain_macro_average_improvement": macro_delta,
            "worst_eligible_domain_improvement": worst_delta,
            "fraction_domains_positive": pos_frac,
            "leave_one_domain_out_macro_min": loo_min,
            "repeat_macro_improvement": repeat_macro,
            "overlap_and_numerical_safeguards_passed": safeguards,
            "dominance_rule_passed": dominance_ok,
            "qualified": passed,
            "thresholds": dict(qual_cfg),
            "note": "Prospective research qualification only; does not imply clinical-trial performance or deployment.",
        }

    # Paired bootstrap using common weights on the identical eligible domain set
    # used by the qualification rule: every domain with all 15 folds adaptation-eligible
    # for both adaptation candidates (8 domains in this data). This avoids mixing
    # partial/ineligible domains into paired macro comparisons.
    bootstrap_domains = sorted(
        set(eligible_domains_by_candidate["B_ADAPT1_WEIGHTED_AFT"])
        & set(eligible_domains_by_candidate["B_ADAPT2_WEIGHTED_RANK"])
    )
    complete_records = []
    for rec in all_records_for_bootstrap:
        if rec["domain"] not in bootstrap_domains:
            continue
        if all(m in rec["predictions"] for m in M18B_IDS):
            complete_records.append(rec)
    bootstrap_payload: dict[str, Any]
    if complete_records:
        bootstrap_payload = paired_domain_macro_bootstrap(
            development_ids=ctx.dev_ids,
            strata_by_id=ctx.strata_by_id,
            records=complete_records,
            model_ids=list(M18B_IDS),
            comparisons=comparisons_for_boot,
            n_resamples=int(ctx.config["m18b"]["evaluation"]["bootstrap_resamples"]),
            seed=int(ctx.config["m18b"]["evaluation"]["bootstrap_seed"]),
        )
        bootstrap_payload["records_in_covariate_complete_panel"] = len(complete_records)
        bootstrap_payload["records_total_available"] = len(all_records_for_bootstrap)
        bootstrap_payload["bootstrap_domains"] = bootstrap_domains
        bootstrap_payload["bootstrap_domain_count"] = len(bootstrap_domains)
        bootstrap_payload["limitation_if_domains_ineligible"] = (
            "Paired bootstrap macro comparisons use only ordered domains that were fully eligible "
            "(15/15 folds) for the adaptation overlap/numerical safeguards. Partially eligible or ineligible "
            "ordered domains remain explicitly reported and excluded from qualification/bootstrap macro comparisons."
        )
    else:
        raise M18AdaptationError("No complete records for M18B paired bootstrap")

    protocol = {
        "schema_version": "m18-adaptation-protocol-v1",
        "milestone": "M18B",
        "config_sha256": ctx.config_sha,
        "hypothesis": ctx.config["m18b"]["hypothesis"],
        "frozen_development_only": True,
        "no_actual_kaggle_target_data": True,
        "axes": ctx.config["m18b"]["axes"],
        "ordered_domains": [f"{s}__to__{t}" for _, s, t in ordered_domains],
        "adequacy_rule": ctx.config["m18b"]["adequacy_rule"],
        "experiment_families": ctx.config["m18b"]["experiment_families"],
        "model_contracts": ctx.config["m18b"]["model_contracts"],
        "density_ratio_discriminator": ctx.config["m18b"]["density_ratio_discriminator"],
        "evaluation": ctx.config["m18b"]["evaluation"],
        "qualification_rule": ctx.config["m18b"]["qualification_rule"],
        "source_target_ordered_direction_rule": "source domain subset and unlabeled target adaptation subset both from the same outer-training partition; target validation subset from corresponding outer-validation partition; no validation covariates participate in fitting, discriminator preprocessing or adaptation",
    }
    overlap_payload = {
        "schema_version": "m18-overlap-diagnostics-v1",
        "milestone": "M18B",
        "config_sha256": ctx.config_sha,
        "domains": overlap_domains,
        "summary": {
            "ordered_domain_count": len(overlap_domains),
            "domains_all_folds_adaptation_eligible": sum(
                1 for x in overlap_domains.values() if x["all_folds_adaptation_eligible"]
            ),
            "global_least_ess_fraction": min(
                (x["ess_fraction_min"] for x in overlap_domains.values() if x["ess_fraction_min"] is not None),
                default=None,
            ),
            "overlap_limitations": (
                "Importance weights estimate source-to-target covariate density ratios after excluding domain-defining variables "
                "and deterministic derivatives; overlap is covariate-only, measured on permitted adaptation-training inputs, never uses outcomes, "
                "and is not a guarantee of trial population overlap or performance."
            ),
        },
    }
    results_payload = {
        "schema_version": "m18-domain-transfer-results-v1",
        "milestone": "M18B",
        "config_sha256": ctx.config_sha,
        "scope": "Frozen 974-patient registry development partition only; simulated observable registry population shifts; no hidden trial data.",
        "reference_models": list(M18B_IDS),
        "domain_count": len(domain_results),
        "domains": domain_results,
        "qualifications": qualifications,
        "full_supervised_context": {
            "note": "B-CTRL-3 is a supervised contextual comparator, not an unsupervised adaptation candidate or theoretical upper bound.",
            "results_in_domain_tables": True,
        },
    }
    return {
        "protocol": protocol,
        "overlap_diagnostics": overlap_payload,
        "domain_transfer_results": results_payload,
        "adaptation_paired_comparisons": bootstrap_payload,
    }

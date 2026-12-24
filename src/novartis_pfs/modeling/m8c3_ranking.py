"""M8C.3 uncertainty-aware weighted survival ranking models.

Reuses exact comparable-pair construction and accepted uniform linear ranking
implementation from M6 while adding normalized weighted pair logistic linear
ranking and shallow regularized XGBoost custom survival ranking.
"""

from __future__ import annotations

import hashlib
import math
import warnings
from dataclasses import dataclass
from typing import Any, Mapping, Sequence

import numpy as np
import pandas as pd
from scipy.optimize import minimize
from scipy.special import expit

from novartis_pfs.modeling.m6_models import (
    M6_MODEL_VERSION,
    FittedPairwiseRankingModel,
    build_comparable_pairs,
    pairwise_linear_objective_gradient,
)
from novartis_pfs.modeling.models import (
    MODEL_WRAPPER_VERSION,
    ModelFitError,
    ModelPredictionError,
    _validate_X,
    _validate_targets,
)
from novartis_pfs.modeling.types import SurvivalTargets

M8C3_RANKING_VERSION = "m8c3-weighted-survival-ranking-v1"
WEIGHT_ALPHA = 0.25
WEIGHT_BETA = 0.75
PAIR_DISTANCE_BINS: tuple[tuple[str, float | None, float | None], ...] = (
    ("0_to_14d", 0.0, 14.0),
    ("over_14_to_28d", 14.0, 28.0),
    ("over_28_to_56d", 28.0, 56.0),
    ("over_56_to_180d", 56.0, 180.0),
    ("over_180d", 180.0, None),
)


def uncertainty_pair_weights(
    event: Sequence[int] | np.ndarray,
    time: Sequence[float] | np.ndarray,
    *,
    H_days: float | None,
    alpha: float = WEIGHT_ALPHA,
    beta: float = WEIGHT_BETA,
) -> dict[str, Any]:
    """Construct exact comparable pairs and uncertainty-aware positive weights.

    w_ab = 0.25 + 0.75 * min(gap_ab / H, 1) where gap_ab = time_b - time_a
    and a is the earlier observed-event patient. Uniform baseline has H=None.
    For a later censored b, gap is a lower bound on the true event-time gap and
    is retained with a positive weight, never treated as confirmed event time.
    """

    ev = np.asarray(event, dtype=int).reshape(-1)
    tm = np.asarray(time, dtype=float).reshape(-1)
    if len(ev) != len(tm):
        raise ModelFitError("Pair weight event/time length mismatch")
    if not np.isfinite(float(alpha)) or not np.isfinite(float(beta)):
        raise ModelFitError("Pair weight alpha/beta must be finite")
    if float(alpha) <= 0.0 or float(beta) < 0.0 or abs(float(alpha) + float(beta) - 1.0) > 1e-12:
        raise ModelFitError("Pair weight requires alpha>0, beta>=0 and alpha+beta=1")
    a_idx, b_idx = build_comparable_pairs(ev, tm)
    gaps = tm[b_idx] - tm[a_idx]
    if not bool(np.isfinite(gaps).all()):
        raise ModelFitError("Non-finite comparable pair gaps")
    if H_days is None:
        weights = np.ones(len(a_idx), dtype=float)
        weighting_label = "uniform_exact_official_comparable_pairs"
    else:
        H = float(H_days)
        if not np.isfinite(H) or H <= 0.0:
            raise ModelFitError("H_days must be positive finite or None for uniform")
        weights = float(alpha) + float(beta) * np.minimum(gaps / H, 1.0)
        weighting_label = "uncertainty_aware_gap_saturating"
    if len(a_idx) and (not np.all(np.isfinite(weights)) or np.any(weights <= 0.0)):
        raise ModelFitError("Pair weights must be finite and strictly positive")
    return {
        "a_idx": a_idx,
        "b_idx": b_idx,
        "gaps_days": gaps,
        "weights": weights,
        "H_days": None if H_days is None else float(H_days),
        "alpha": float(alpha),
        "beta": float(beta),
        "weighting_label": weighting_label,
    }


def pair_weight_diagnostics(
    *,
    event: Sequence[int] | np.ndarray,
    time: Sequence[float] | np.ndarray,
    a_idx: np.ndarray,
    b_idx: np.ndarray,
    gaps_days: np.ndarray,
    weights: np.ndarray,
) -> dict[str, Any]:
    """Aggregate pair-weight distributions, ESS, composition and patient concentration."""

    ev = np.asarray(event, dtype=int).reshape(-1)
    tm = np.asarray(time, dtype=float).reshape(-1)
    w = np.asarray(weights, dtype=float).reshape(-1)
    gaps = np.asarray(gaps_days, dtype=float).reshape(-1)
    n_pairs = len(w)
    n_patients = len(ev)
    if not (len(a_idx) == len(b_idx) == len(gaps) == n_pairs):
        raise ModelFitError("Pair weight diagnostic array length mismatch")
    if n_pairs == 0:
        raise ModelFitError("Pair weight diagnostics require at least one comparable pair")
    sum_w = float(np.sum(w))
    sum_w2 = float(np.sum(w ** 2))
    ess = float((sum_w ** 2) / sum_w2) if sum_w2 > 0 else 0.0
    later_event = ev[b_idx] == 1
    later_censored = ~later_event
    quantiles_w = np.quantile(w, [0.0, 0.05, 0.25, 0.5, 0.75, 0.95, 1.0]).tolist()
    quantiles_g = np.quantile(gaps, [0.0, 0.05, 0.25, 0.5, 0.75, 0.95, 1.0]).tolist()

    # Patient weight concentration: total incident pair weight per patient (sum over pairs involving patient).
    patient_weights = np.bincount(a_idx, weights=w, minlength=n_patients) + np.bincount(
        b_idx, weights=w, minlength=n_patients
    )
    patient_counts = np.bincount(a_idx, minlength=n_patients) + np.bincount(
        b_idx, minlength=n_patients
    )
    involved = patient_weights > 0
    p_w = patient_weights[involved]
    p_sum = float(np.sum(p_w))
    p_sum2 = float(np.sum(p_w ** 2))
    p_ess = float((p_sum ** 2) / p_sum2) if p_sum2 > 0 else 0.0
    p_sorted = np.sort(p_w)[::-1]
    top10 = int(max(1, math.ceil(0.10 * len(p_sorted))))
    # Gini concentration over involved patients.
    n_inv = int(len(p_w))
    if n_inv > 1 and p_sum > 0:
        sorted_asc = np.sort(p_w)
        index = np.arange(1, n_inv + 1, dtype=float)
        gini = float((2.0 * np.sum(index * sorted_asc)) / (n_inv * p_sum) - (n_inv + 1.0) / n_inv)
    else:
        gini = 0.0

    return {
        "n_patients": int(n_patients),
        "n_pairs": int(n_pairs),
        "n_patients_involved_in_pairs": int(np.sum(involved)),
        "weights": {
            "min": float(quantiles_w[0]),
            "p05": float(quantiles_w[1]),
            "p25": float(quantiles_w[2]),
            "median": float(quantiles_w[3]),
            "p75": float(quantiles_w[4]),
            "p95": float(quantiles_w[5]),
            "max": float(quantiles_w[6]),
            "mean": float(np.mean(w)),
            "sd_ddof1": float(np.std(w, ddof=1)) if n_pairs > 1 else 0.0,
            "sum": sum_w,
            "sum_squared": sum_w2,
            "effective_sample_size": ess,
            "effective_sample_size_fraction_of_pairs": float(ess / n_pairs) if n_pairs else 0.0,
            "unique_rounded_6dp_count": int(len(np.unique(np.round(w, 6)))),
        },
        "pair_composition": {
            "earlier_event_later_event_count": int(np.sum(later_event)),
            "earlier_event_later_event_weight_sum": float(np.sum(w[later_event])),
            "earlier_event_later_event_weight_fraction": float(np.sum(w[later_event]) / sum_w) if sum_w > 0 else 0.0,
            "earlier_event_later_censored_count": int(np.sum(later_censored)),
            "earlier_event_later_censored_weight_sum": float(np.sum(w[later_censored])),
            "earlier_event_later_censored_weight_fraction": float(np.sum(w[later_censored]) / sum_w) if sum_w > 0 else 0.0,
            "later_censored_gap_lower_bound_note": "When later patient is censored, gap_ij = time_j - time_i is a lower bound on the true event-time gap; censored patient remains comparable with positive weight and is never converted to an event.",
        },
        "gaps_days": {
            "all": {
                "min": float(quantiles_g[0]),
                "p05": float(quantiles_g[1]),
                "p25": float(quantiles_g[2]),
                "median": float(quantiles_g[3]),
                "p75": float(quantiles_g[4]),
                "p95": float(quantiles_g[5]),
                "max": float(quantiles_g[6]),
                "mean": float(np.mean(gaps)),
            },
            "later_event": {
                "min": float(np.min(gaps[later_event])) if np.any(later_event) else None,
                "median": float(np.median(gaps[later_event])) if np.any(later_event) else None,
                "mean": float(np.mean(gaps[later_event])) if np.any(later_event) else None,
                "p95": float(np.quantile(gaps[later_event], 0.95)) if np.any(later_event) else None,
                "max": float(np.max(gaps[later_event])) if np.any(later_event) else None,
            },
            "later_censored_lower_bound": {
                "min": float(np.min(gaps[later_censored])) if np.any(later_censored) else None,
                "median": float(np.median(gaps[later_censored])) if np.any(later_censored) else None,
                "mean": float(np.mean(gaps[later_censored])) if np.any(later_censored) else None,
                "p95": float(np.quantile(gaps[later_censored], 0.95)) if np.any(later_censored) else None,
                "max": float(np.max(gaps[later_censored])) if np.any(later_censored) else None,
            },
        },
        "patient_weight_concentration": {
            "patient_incident_pair_weight_definition": "sum of pair weights over all comparable pairs involving the patient (as earlier or later member)",
            "patient_pair_incidence_min": float(np.min(p_w)) if len(p_w) else 0.0,
            "patient_pair_incidence_median": float(np.median(p_w)) if len(p_w) else 0.0,
            "patient_pair_incidence_p90": float(np.quantile(p_w, 0.90)) if len(p_w) else 0.0,
            "patient_pair_incidence_max": float(np.max(p_w)) if len(p_w) else 0.0,
            "patient_pair_incidence_max_share": float(np.max(p_w) / p_sum) if len(p_w) and p_sum > 0 else 0.0,
            "top_10pct_patient_weight_share": float(np.sum(p_sorted[:top10]) / p_sum) if len(p_sorted) and p_sum > 0 else 0.0,
            "involved_patient_effective_count": p_ess,
            "involved_patient_count": n_inv,
            "gini_patient_weight_concentration": gini,
            "patient_pair_count_median": float(np.median(patient_counts[involved])) if n_inv else 0.0,
            "patient_pair_count_max": int(np.max(patient_counts)) if n_inv else 0,
        },
    }


def weighted_pairwise_linear_objective_gradient(
    params: np.ndarray,
    X: np.ndarray,
    a_idx: np.ndarray,
    b_idx: np.ndarray,
    weights: np.ndarray,
    l2: float,
) -> tuple[float, np.ndarray]:
    """Normalized weighted log(1+exp(r_j-r_i)) + 0.5*l2*||params||^2."""

    w = np.asarray(weights, dtype=float).reshape(-1)
    if len(w) != len(a_idx) or len(w) != len(b_idx):
        raise ModelFitError("Weighted linear ranking weights/pair length mismatch")
    if bool(np.any(~np.isfinite(w))) or bool(np.any(w <= 0.0)):
        raise ModelFitError("Weighted linear ranking weights must be finite positive")
    sum_w = float(np.sum(w))
    scores = X @ np.asarray(params, dtype=float)
    margins = scores[b_idx] - scores[a_idx]
    loss = float(np.dot(w, np.logaddexp(0.0, margins)) / sum_w) + 0.5 * float(l2) * float(
        params @ params
    )
    probs = expit(margins) * (w / sum_w)
    accum_b = np.bincount(b_idx, weights=probs, minlength=X.shape[0])
    accum_a = np.bincount(a_idx, weights=probs, minlength=X.shape[0])
    gradient = X.T @ (accum_b - accum_a) + float(l2) * params
    return loss, gradient


def fit_weighted_pairwise_ranking_linear(
    X: pd.DataFrame,
    targets: SurvivalTargets,
    *,
    model_id: str,
    config_id: str,
    l2: float,
    max_iter: int = 400,
    H_days: float | None = None,
    alpha: float = WEIGHT_ALPHA,
    beta: float = WEIGHT_BETA,
) -> FittedPairwiseRankingModel:
    """Fit weighted (or exact uniform) linear pairwise survival ranking."""

    frame = _validate_X(X, "m8c3_weighted_linear_ranking_fit")
    _validate_targets(targets, len(frame))
    if not np.isfinite(float(l2)) or float(l2) < 0.0:
        raise ModelFitError("Pairwise ranking l2 must be finite non-negative")
    if int(max_iter) <= 0:
        raise ModelFitError("Pairwise ranking max_iter must be positive")
    pw = uncertainty_pair_weights(
        targets.event, targets.time, H_days=H_days, alpha=alpha, beta=beta
    )
    a_idx, b_idx, weights = pw["a_idx"], pw["b_idx"], pw["weights"]
    if len(a_idx) < 10:
        raise ModelFitError("Too few comparable training pairs for weighted ranking fit")
    matrix = frame.to_numpy(dtype=float)
    d = matrix.shape[1]
    uniform = bool(H_days is None and np.all(weights == 1.0))
    if uniform:
        result = minimize(
            pairwise_linear_objective_gradient,
            np.zeros(d, dtype=float),
            args=(matrix, a_idx, b_idx, float(l2)),
            method="L-BFGS-B",
            jac=True,
            options={"maxiter": int(max_iter), "ftol": 1e-13, "gtol": 1e-8, "maxls": 50},
        )
        final_loss, final_grad = pairwise_linear_objective_gradient(
            result.x, matrix, a_idx, b_idx, float(l2)
        )
    else:
        result = minimize(
            weighted_pairwise_linear_objective_gradient,
            np.zeros(d, dtype=float),
            args=(matrix, a_idx, b_idx, weights, float(l2)),
            method="L-BFGS-B",
            jac=True,
            options={"maxiter": int(max_iter), "ftol": 1e-13, "gtol": 1e-8, "maxls": 50},
        )
        final_loss, final_grad = weighted_pairwise_linear_objective_gradient(
            result.x, matrix, a_idx, b_idx, weights, float(l2)
        )
    if not np.all(np.isfinite(result.x)) or not np.isfinite(float(result.fun)):
        raise ModelFitError(f"{model_id}: weighted ranking produced non-finite parameters")
    if len(a_idx) < 10:
        raise ModelFitError("Too few comparable training pairs for ranking fit")
    converged = bool(result.success) and bool(np.all(np.isfinite(final_grad)))
    if not converged:
        raise ModelFitError(f"{model_id}: weighted linear ranking did not converge: {result.message}")
    feature_columns = tuple(str(c) for c in frame.columns)
    coef = pd.Series(result.x, index=feature_columns, name="coef")
    weight_diag = pair_weight_diagnostics(
        event=targets.event,
        time=targets.time,
        a_idx=a_idx,
        b_idx=b_idx,
        gaps_days=pw["gaps_days"],
        weights=weights,
    )
    diagnostics: dict[str, Any] = {
        "library": "numpy_scipy_weighted_pairwise_ranking",
        "library_version": M8C3_RANKING_VERSION,
        "objective": "sum_ab w_ab*softplus(r_b-r_a)/sum_ab w_ab + 0.5*l2*||w||^2",
        "objective_normalization": "total_pair_weight_sum",
        "pair_construction": "reuse build_comparable_pairs exact official Harrell comparable-pair convention; deterministic row-major order; no pair sampling or dropping",
        "pair_weighting": pw["weighting_label"],
        "H_days": pw["H_days"],
        "weight_alpha": pw["alpha"],
        "weight_beta": pw["beta"],
        "uniform_weight_baseline_exact_path": uniform,
        "pair_weight_diagnostics": weight_diag,
        "n_pairs": int(len(a_idx)),
        "comparable_pair_count": int(len(a_idx)),
        "l2": float(l2),
        "max_iter": int(max_iter),
        "n_features": int(d),
        "n_rows": int(len(frame)),
        "iterations": int(getattr(result, "nit", 0)),
        "optimizer_success": bool(result.success),
        "optimizer_message": str(result.message)[:200],
        "objective_value": float(final_loss),
        "gradient_norm": float(np.linalg.norm(final_grad)),
        "convergence_status": "converged",
        "prediction_scale": "linear risk score; higher = greater progression risk",
        "model_version": M8C3_RANKING_VERSION,
        "m6_uniform_reference_model_version": M6_MODEL_VERSION,
    }
    fitted = FittedPairwiseRankingModel(
        config_id=config_id,
        feature_columns=feature_columns,
        coef_=coef,
        diagnostics=diagnostics,
        spline_spec=None,
    )
    fitted.predict(frame)
    return fitted


def pairwise_xgb_gradient_hessian(
    predictions: np.ndarray,
    a_idx: np.ndarray,
    b_idx: np.ndarray,
    weights: np.ndarray,
    *,
    n_rows: int,
    hessian_floor: float = 1e-6,
) -> tuple[np.ndarray, np.ndarray]:
    """Per-patient gradient and nonnegative diagonal Hessian for pair logistic loss.

    Pair loss L = sum w_ab*softplus(r_b-r_a)/sum_w.
    Gradient aggregates +g_ab at b and -g_ab at a. Diagonal Hessian approximation
    aggregates positive per-pair second-derivative magnitudes to both incident
    patients, ignoring off-diagonal pair coupling and flooring at hessian_floor.
    """

    preds = np.asarray(predictions, dtype=float).reshape(-1)
    w = np.asarray(weights, dtype=float).reshape(-1)
    if len(preds) != int(n_rows):
        raise ModelFitError("Pairwise XGB gradient predictions length mismatch")
    if not (len(a_idx) == len(b_idx) == len(w)):
        raise ModelFitError("Pairwise XGB gradient pair/weight length mismatch")
    if not np.all(np.isfinite(preds)) or not np.all(np.isfinite(w)) or np.any(w <= 0.0):
        raise ModelFitError("Pairwise XGB gradient received invalid predictions/weights")
    sum_w = float(np.sum(w))
    margins = preds[b_idx] - preds[a_idx]
    sig = expit(margins)
    probs = sig * (w / sum_w)
    grad = np.bincount(b_idx, weights=probs, minlength=int(n_rows)) - np.bincount(
        a_idx, weights=probs, minlength=int(n_rows)
    )
    pair_hess = sig * (1.0 - sig) * (w / sum_w)
    hess = np.bincount(b_idx, weights=pair_hess, minlength=int(n_rows)) + np.bincount(
        a_idx, weights=pair_hess, minlength=int(n_rows)
    )
    hess = np.maximum(hess, float(hessian_floor))
    if not np.all(np.isfinite(grad)) or not np.all(np.isfinite(hess)):
        raise ModelFitError("Pairwise XGB gradient/Hessian non-finite")
    if float(np.max(hess)) <= 0.0:
        raise ModelFitError("Pairwise XGB Hessian must be positive")
    return grad, hess


@dataclass
class FittedXGBoostPairwiseRankingModel:
    config_id: str
    feature_columns: tuple[str, ...]
    booster: Any
    diagnostics: dict[str, Any]

    def predict(self, X: pd.DataFrame) -> np.ndarray:
        import xgboost as xgb

        frame = _validate_X(X, "m8c3_xgb_ranking_predict")
        if tuple(str(c) for c in frame.columns) != self.feature_columns:
            raise ModelPredictionError("M8C3 XGB ranking feature columns/order mismatch")
        dmat = xgb.DMatrix(frame.to_numpy(dtype=float), feature_names=list(self.feature_columns))
        values = np.asarray(self.booster.predict(dmat, output_margin=True), dtype=float).reshape(-1)
        if len(values) != len(frame):
            raise ModelPredictionError("M8C3 XGB ranking prediction length mismatch")
        if not np.all(np.isfinite(values)):
            raise ModelPredictionError("M8C3 XGB ranking produced non-finite risk scores")
        return values


def fit_xgboost_pairwise_ranking_model(
    X: pd.DataFrame,
    targets: SurvivalTargets,
    *,
    model_id: str,
    config_id: str,
    params: Mapping[str, Any],
    H_days: float | None = None,
    alpha: float = WEIGHT_ALPHA,
    beta: float = WEIGHT_BETA,
    hessian_floor: float = 1e-6,
) -> FittedXGBoostPairwiseRankingModel:
    """Shallow regularized XGBoost custom survival-ranking objective."""

    import xgboost as xgb

    frame = _validate_X(X, "m8c3_xgb_ranking_fit")
    _validate_targets(targets, len(frame))
    matrix = frame.to_numpy(dtype=float)
    if not np.all(np.isfinite(matrix)):
        raise ModelFitError("M8C3 XGB ranking feature matrix non-finite")
    pw = uncertainty_pair_weights(targets.event, targets.time, H_days=H_days, alpha=alpha, beta=beta)
    a_idx, b_idx, weights = pw["a_idx"], pw["b_idx"], pw["weights"]
    if len(a_idx) < 10:
        raise ModelFitError("Too few comparable training pairs for XGB ranking fit")
    n_rows, d = matrix.shape
    if not np.isfinite(float(hessian_floor)) or float(hessian_floor) <= 0.0:
        raise ModelFitError("hessian_floor must be positive finite")
    raw_params = {
        "objective": None,
        "booster": "gbtree",
        "tree_method": str(params.get("tree_method", "hist")),
        "device": str(params.get("device", "cpu")),
        "seed": int(params.get("seed", 0)),
        "nthread": int(params.get("nthread", 2)),
        "verbosity": 0,
        "max_depth": int(params["max_depth"]),
        "eta": float(params["eta"]),
        "min_child_weight": float(params.get("min_child_weight", 10.0)),
        "subsample": float(params.get("subsample", 0.8)),
        "colsample_bytree": float(params.get("colsample_bytree", 0.8)),
        "reg_lambda": float(params.get("reg_lambda", 10.0)),
        "reg_alpha": float(params.get("reg_alpha", 0.0)),
        "base_score": float(params.get("base_score", 0.0)),
        "disable_default_eval_metric": 1,
    }
    num_boost_round = int(params.get("num_boost_round", 100))
    if num_boost_round <= 0:
        raise ModelFitError("num_boost_round must be positive")
    dmat = xgb.DMatrix(matrix, feature_names=list(frame.columns))
    if hasattr(dmat, "set_base_margin"):
        # base_score=0 provides deterministic zero initial margin for custom gradients.
        pass
    obj_history: list[dict[str, float]] = []

    def _objective(preds: np.ndarray, _dmat: Any) -> tuple[np.ndarray, np.ndarray]:
        grad, hess = pairwise_xgb_gradient_hessian(
            preds,
            a_idx,
            b_idx,
            weights,
            n_rows=n_rows,
            hessian_floor=float(hessian_floor),
        )
        obj_history.append(
            {
                "iteration": len(obj_history),
                "gradient_l2_norm": float(np.linalg.norm(grad)),
                "hessian_min": float(np.min(hess)),
                "hessian_max": float(np.max(hess)),
            }
        )
        return grad, hess

    caught: list[warnings.WarningMessage] = []
    try:
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            booster = xgb.train(
                raw_params,
                dmat,
                num_boost_round=num_boost_round,
                obj=_objective,
                verbose_eval=False,
            )
    except Exception as exc:
        raise ModelFitError(
            f"{model_id}/{config_id}: M8C3 XGB ranking fit failed ({type(exc).__name__}: {str(exc)[:200]})"
        ) from exc
    try:
        build_info = xgb.build_info()
    except Exception:
        build_info = {}
    weight_diag = pair_weight_diagnostics(
        event=targets.event,
        time=targets.time,
        a_idx=a_idx,
        b_idx=b_idx,
        gaps_days=pw["gaps_days"],
        weights=weights,
    )
    diagnostics = {
        "library": "xgboost-cpu_custom_pairwise_survival_ranking",
        "library_version": str(xgb.__version__),
        "objective": "normalized weighted pairwise survival logistic loss (exact comparable pairs; custom gradient and diagonal Hessian)",
        "objective_formula": "sum_ab w_ab*softplus(r_b-r_a)/sum_ab w_ab + tree regularization applied by XGBoost",
        "objective_normalization": "total_pair_weight_sum",
        "pair_construction": "reuse build_comparable_pairs exact official Harrell comparable-pair convention; deterministic row-major order; no sampling or dropping",
        "pair_weighting": pw["weighting_label"],
        "H_days": pw["H_days"],
        "weight_alpha": pw["alpha"],
        "weight_beta": pw["beta"],
        "pair_weight_diagnostics": weight_diag,
        "n_pairs": int(len(a_idx)),
        "comparable_pair_count": int(len(a_idx)),
        "num_boost_round": num_boost_round,
        "fixed_train_budget_no_early_stopping": True,
        "early_stopping_used": False,
        "tree_method": raw_params["tree_method"],
        "device": raw_params["device"],
        "build_use_cuda": bool(build_info.get("USE_CUDA", False)),
        "custom_gradient": "per-patient aggregation of weighted pair sigmoid derivatives (+ at later, - at earlier)",
        "custom_hessian_approximation": (
            "nonnegative diagonal per-patient aggregation of weighted pair sigmoid*(1-sigmoid) magnitudes "
            "at both incident patients, ignoring off-diagonal pair coupling, floored at hessian_floor"
        ),
        "hessian_floor": float(hessian_floor),
        "warnings": [
            {"type": type(item.message).__name__, "message": str(item.message)[:200]}
            for item in caught
        ],
        "convergence_status": "completed_fixed_rounds",
        "n_features": int(d),
        "n_rows": int(n_rows),
        "n_events": int(np.sum(np.asarray(targets.event, dtype=int) == 1)),
        "n_censored": int(np.sum(np.asarray(targets.event, dtype=int) == 0)),
        "model_params": {
            key: raw_params[key]
            for key in (
                "max_depth", "eta", "min_child_weight", "subsample", "colsample_bytree",
                "reg_lambda", "reg_alpha", "seed", "nthread", "base_score",
            )
        },
        "objective_history_summary": {
            "callback_count": len(obj_history),
            "first": obj_history[0] if obj_history else None,
            "last": obj_history[-1] if obj_history else None,
        },
        "prediction_scale": "raw custom-objective margin; higher = greater progression risk",
        "model_version": M8C3_RANKING_VERSION,
        "wrapper_version": MODEL_WRAPPER_VERSION,
    }
    fitted = FittedXGBoostPairwiseRankingModel(
        config_id=config_id,
        feature_columns=tuple(str(c) for c in frame.columns),
        booster=booster,
        diagnostics=diagnostics,
    )
    fitted.predict(frame)
    return fitted

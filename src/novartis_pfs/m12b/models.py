"""Weighted model wrappers and provenance-aware bounded-memory ranking for M12B."""

from __future__ import annotations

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
)
from novartis_pfs.modeling.models import (
    MODEL_WRAPPER_VERSION,
    FittedXGBoostCoxModel,
    ModelFitError,
    ModelPredictionError,
    _validate_X,
    _validate_targets,
    signed_xgboost_survival_labels,
)
from novartis_pfs.modeling.types import SurvivalTargets

M12B_MODEL_VERSION = "m12b-models-v1"


def _normalize_provenance(
    provenance_a: np.ndarray,
    provenance_b: np.ndarray | None,
    n_rows: int,
) -> tuple[np.ndarray, np.ndarray]:
    p1 = np.asarray(provenance_a, dtype=np.int64).reshape(-1)
    if len(p1) != n_rows:
        raise ModelFitError("Provenance primary array length mismatch")
    if provenance_b is None:
        p2 = np.full(n_rows, -1, dtype=np.int64)
    else:
        p2 = np.asarray(provenance_b, dtype=np.int64).reshape(-1)
        if len(p2) != n_rows:
            raise ModelFitError("Provenance secondary array length mismatch")
    if bool(np.any(p1 < 0)):
        raise ModelFitError("Primary provenance identifiers must be non-negative row source indices")
    return p1, p2


def fit_weighted_xgboost_cox_model(
    X_train: pd.DataFrame,
    targets: SurvivalTargets,
    *,
    sample_weight: Sequence[float] | np.ndarray,
    model_id: str,
    config_id: str,
    params: Mapping[str, Any],
) -> FittedXGBoostCoxModel:
    """Native XGBoost survival:cox with explicit positive sample weights."""

    import xgboost as xgb

    frame = _validate_X(X_train, "m12b_weighted_xgboost_cox_fit")
    _validate_targets(targets, len(frame))
    weights = np.asarray(sample_weight, dtype=float).reshape(-1)
    if len(weights) != len(frame):
        raise ModelFitError("Weighted XGBoost Cox requires one weight per row")
    if not bool(np.all(np.isfinite(weights))) or not bool(np.all(weights > 0.0)):
        raise ModelFitError("Weighted XGBoost Cox sample weights must be finite positive")
    if frame.shape[1] == 0:
        raise ModelFitError("XGBoost Cox requires at least one feature")
    labels = signed_xgboost_survival_labels(targets)
    num_boost_round = int(params.get("num_boost_round", 100))
    xgb_params = {
        "objective": "survival:cox",
        "eval_metric": "cox-nloglik",
        "tree_method": "hist",
        "device": "cpu",
        "seed": int(params.get("seed", 0)),
        "nthread": int(params.get("nthread", 2)),
        "verbosity": 0,
        "max_depth": int(params["max_depth"]),
        "eta": float(params["eta"]),
        "min_child_weight": float(params["min_child_weight"]),
        "subsample": float(params["subsample"]),
        "colsample_bytree": float(params["colsample_bytree"]),
        "reg_lambda": float(params["reg_lambda"]),
        "reg_alpha": float(params.get("reg_alpha", 0.0)),
    }
    dmat = xgb.DMatrix(
        frame.to_numpy(dtype=float),
        label=labels,
        weight=weights,
        feature_names=list(frame.columns),
    )
    caught: list[warnings.WarningMessage] = []
    try:
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            booster = xgb.train(
                xgb_params,
                dmat,
                num_boost_round=num_boost_round,
                verbose_eval=False,
            )
    except Exception as exc:
        raise ModelFitError(
            f"{model_id}/{config_id}: weighted XGBoost Cox fit failed ({type(exc).__name__}: {str(exc)[:200]})"
        ) from exc
    try:
        build_info = xgb.build_info()
    except Exception:
        build_info = {}
    diagnostics = {
        "library": "xgboost-cpu",
        "library_version": str(xgb.__version__),
        "objective": "survival:cox",
        "label_convention": "positive label = observed event time; negative label = right-censored time",
        "prediction_scale": "hazard ratio scale exp(margin); higher = greater progression risk",
        "num_boost_round": num_boost_round,
        "fixed_train_budget_no_early_stopping": True,
        "early_stopping_used": False,
        "tree_method": "hist",
        "device": "cpu",
        "build_use_cuda": bool(build_info.get("USE_CUDA", False)),
        "convergence_status": "completed_fixed_rounds",
        "warnings": [
            {"type": type(item.message).__name__, "message": str(item.message)[:200]}
            for item in caught
        ],
        "n_features": int(frame.shape[1]),
        "n_rows": int(len(frame)),
        "model_params": {
            key: xgb_params[key]
            for key in (
                "max_depth",
                "eta",
                "min_child_weight",
                "subsample",
                "colsample_bytree",
                "reg_lambda",
                "reg_alpha",
                "seed",
                "nthread",
            )
        },
        "sample_weight_balance": {
            "row_weight_min": float(np.min(weights)),
            "row_weight_max": float(np.max(weights)),
            "row_weight_sum": float(np.sum(weights)),
            "row_weight_unique_count": int(len(np.unique(np.round(weights, 12)))),
        },
        "sample_weights_consumed_by_objective": True,
        "wrapper_version": MODEL_WRAPPER_VERSION,
        "model_version": M6_MODEL_VERSION,
        "m12b_model_version": M12B_MODEL_VERSION,
    }
    fitted = FittedXGBoostCoxModel(
        config_id=config_id,
        booster=booster,
        feature_columns=tuple(str(c) for c in frame.columns),
        diagnostics=diagnostics,
    )
    fitted.predict(frame)
    return fitted


@dataclass(frozen=True)
class CompiledPairSet:
    """Bounded-memory comparable pair indices with provenance exclusions and weights."""

    a_idx: np.ndarray
    b_idx: np.ndarray
    weights: np.ndarray
    total_weight: float
    candidate_pairs: int
    eligible_pairs: int
    excluded_shared_provenance_pairs: int
    excluded_same_row_pairs: int


def build_eligible_comparable_pairs(
    event: Sequence[int] | np.ndarray,
    time: Sequence[float] | np.ndarray,
    row_weights: Sequence[float] | np.ndarray,
    provenance_primary: Sequence[int] | np.ndarray,
    provenance_secondary: Sequence[int] | np.ndarray | None = None,
    *,
    max_pair_memory_bytes: int = 128 * 1024 * 1024,
) -> CompiledPairSet:
    """Build official comparable pairs, exclude shared-provenance pairs, normalize weights.

    Official conventions reuse M6 build_comparable_pairs: earlier row must be an
    observed event; later row must be a strictly later observed event or a censored
    observation at time >= earlier event time. Event/event ties and censor/censor
    pairs are excluded. Pair weight is the product of row sample weights; the
    objective normalizes by total eligible pair weight, so uniform row weights
    recover the exact unweighted mean-softplus objective.
    """

    ev = np.asarray(event, dtype=int).reshape(-1)
    tm = np.asarray(time, dtype=float).reshape(-1)
    rw = np.asarray(row_weights, dtype=float).reshape(-1)
    n = len(ev)
    if not (len(tm) == len(rw) == n):
        raise ModelFitError("Pair construction length mismatch")
    if len(tm) == 0 or not bool(np.isfinite(tm).all()) or not bool(np.isfinite(rw).all()):
        raise ModelFitError("Pair construction requires finite non-empty time/weights")
    if bool(np.any(rw <= 0.0)):
        raise ModelFitError("Pair construction requires strictly positive row weights")
    if bool(np.any(ev < 0)) or bool(np.any(ev > 1)):
        raise ModelFitError("Pair construction requires binary event indicators")
    p1, p2 = _normalize_provenance(provenance_primary, provenance_secondary, n)
    a_full, b_full = build_comparable_pairs(ev, tm)
    candidate_pairs = int(len(a_full))
    if candidate_pairs == 0:
        raise ModelFitError("No comparable training pairs available")
    # Stream-filter in chunks to bound temporary memory; final arrays are int32 + float64.
    chunk = max(1, min(250_000, candidate_pairs))
    a_parts: list[np.ndarray] = []
    b_parts: list[np.ndarray] = []
    w_parts: list[np.ndarray] = []
    excluded_prov = 0
    excluded_same = 0
    for start in range(0, candidate_pairs, chunk):
        end = min(start + chunk, candidate_pairs)
        aa = a_full[start:end].astype(np.int64)
        bb = b_full[start:end].astype(np.int64)
        same_row = aa == bb
        pa1, pa2 = p1[aa], p2[aa]
        pb1, pb2 = p1[bb], p2[bb]
        shared = np.zeros(len(aa), dtype=bool)
        # -1 denotes absent secondary provenance and never matches anything.
        for x_name, x_vals in (("a1", pa1), ("a2", pa2)):
            for y_name, y_vals in (("b1", pb1), ("b2", pb2)):
                valid = np.ones(len(aa), dtype=bool)
                if x_name == "a2":
                    valid &= x_vals >= 0
                if y_name == "b2":
                    valid &= y_vals >= 0
                shared |= valid & (x_vals == y_vals)
        excluded_same += int(same_row.sum())
        eligible = ~(same_row | shared)
        excluded_prov += int((~same_row & shared).sum())
        if bool(eligible.any()):
            aa_e = aa[eligible]
            bb_e = bb[eligible]
            a_parts.append(aa_e.astype(np.int32))
            b_parts.append(bb_e.astype(np.int32))
            w_parts.append((rw[aa_e] * rw[bb_e]).astype(np.float64))
    if not a_parts:
        raise ModelFitError("All comparable pairs were excluded by provenance rules")
    a_idx = np.concatenate(a_parts)
    b_idx = np.concatenate(b_parts)
    weights = np.concatenate(w_parts)
    memory = int(a_idx.nbytes + b_idx.nbytes + weights.nbytes)
    if memory > int(max_pair_memory_bytes):
        raise ModelFitError(
            f"Pair index memory {memory} exceeds bounded limit {max_pair_memory_bytes}; "
            "reduce augmentation ratio rather than silently dropping pairs"
        )
    total_weight = float(weights.sum())
    if not np.isfinite(total_weight) or total_weight <= 0.0:
        raise ModelFitError("Eligible pair weight total is non-finite/non-positive")
    return CompiledPairSet(
        a_idx=a_idx,
        b_idx=b_idx,
        weights=weights,
        total_weight=total_weight,
        candidate_pairs=candidate_pairs,
        eligible_pairs=int(len(a_idx)),
        excluded_shared_provenance_pairs=int(excluded_prov),
        excluded_same_row_pairs=int(excluded_same),
    )


def weighted_pairwise_objective_gradient(
    coef: np.ndarray,
    X: np.ndarray,
    pairs: CompiledPairSet,
    l2: float,
    *,
    chunk_size: int = 200_000,
) -> tuple[float, np.ndarray]:
    w = np.asarray(coef, dtype=float)
    scores = X @ w
    a = pairs.a_idx
    b = pairs.b_idx
    pw = pairs.weights
    loss_sum = 0.0
    grad_b = np.zeros(X.shape[0], dtype=float)
    grad_a = np.zeros(X.shape[0], dtype=float)
    n_pairs = len(a)
    for start in range(0, n_pairs, chunk_size):
        end = min(start + chunk_size, n_pairs)
        ai = a[start:end]
        bi = b[start:end]
        wi = pw[start:end]
        margins = scores[bi] - scores[ai]
        loss_sum += float(np.sum(wi * np.logaddexp(0.0, margins)))
        probs = wi * expit(margins)
        grad_b += np.bincount(bi, weights=probs, minlength=X.shape[0])
        grad_a += np.bincount(ai, weights=probs, minlength=X.shape[0])
    loss = loss_sum / pairs.total_weight + 0.5 * float(l2) * float(w @ w)
    gradient = X.T @ (grad_b - grad_a) / pairs.total_weight + float(l2) * w
    return float(loss), np.asarray(gradient, dtype=float)


def fit_weighted_pairwise_ranking_linear(
    X: pd.DataFrame,
    targets: SurvivalTargets,
    *,
    row_weights: Sequence[float] | np.ndarray,
    provenance_primary: Sequence[int] | np.ndarray,
    provenance_secondary: Sequence[int] | np.ndarray | None,
    model_id: str,
    config_id: str,
    l2: float,
    max_iter: int = 400,
    max_pair_memory_bytes: int = 128 * 1024 * 1024,
) -> tuple[FittedPairwiseRankingModel, dict[str, Any]]:
    frame = _validate_X(X, "m12b_weighted_ranking_fit")
    _validate_targets(targets, len(frame))
    matrix = frame.to_numpy(dtype=float)
    if not bool(np.isfinite(matrix).all()):
        raise ModelFitError("Weighted ranking feature matrix contains non-finite values")
    if not np.isfinite(float(l2)) or float(l2) < 0.0:
        raise ModelFitError("Weighted ranking l2 must be finite non-negative")
    pairs = build_eligible_comparable_pairs(
        targets.event,
        targets.time,
        row_weights,
        provenance_primary,
        provenance_secondary,
        max_pair_memory_bytes=max_pair_memory_bytes,
    )
    d = matrix.shape[1]
    result = minimize(
        weighted_pairwise_objective_gradient,
        np.zeros(d, dtype=float),
        args=(matrix, pairs, float(l2)),
        method="L-BFGS-B",
        jac=True,
        options={"maxiter": int(max_iter), "ftol": 1e-13, "gtol": 1e-8, "maxls": 50},
    )
    if not np.all(np.isfinite(result.x)) or not np.isfinite(float(result.fun)):
        raise ModelFitError("Weighted pairwise linear ranking produced non-finite parameters")
    objective_value, gradient = weighted_pairwise_objective_gradient(result.x, matrix, pairs, float(l2))
    if not bool(result.success) or not bool(np.isfinite(gradient).all()):
        raise ModelFitError(f"Weighted pairwise linear ranking did not converge: {result.message}")
    feature_columns = tuple(str(c) for c in frame.columns)
    coef = pd.Series(result.x, index=feature_columns, name="coef")
    diagnostics = {
        "library": "numpy_scipy_weighted_pairwise_ranking",
        "library_version": M6_MODEL_VERSION,
        "objective": "weighted normalized mean softplus over eligible exact comparable pairs + 0.5*l2*||w||^2",
        "pair_construction": "all exact oracle-comparable training pairs; deterministic row-major order; bounded-memory chunk filtering",
        "pair_weighting": "pair weight = product of row sample weights; normalized by total eligible pair weight",
        "provenance_exclusion": "pairs sharing any primary/secondary donor provenance are excluded",
        "n_rows": int(len(frame)),
        "n_features": int(d),
        "candidate_comparable_pairs": int(pairs.candidate_pairs),
        "eligible_comparable_pairs": int(pairs.eligible_pairs),
        "excluded_shared_provenance_pairs": int(pairs.excluded_shared_provenance_pairs),
        "excluded_same_row_pairs": int(pairs.excluded_same_row_pairs),
        "total_eligible_pair_weight": float(pairs.total_weight),
        "pair_weight_min": float(pairs.weights.min()),
        "pair_weight_max": float(pairs.weights.max()),
        "pair_index_memory_bytes": int(
            pairs.a_idx.nbytes + pairs.b_idx.nbytes + pairs.weights.nbytes
        ),
        "pair_materialization": "pair indices int32 + pair weights only; no pair x feature matrix",
        "l2": float(l2),
        "iterations": int(getattr(result, "nit", 0)),
        "optimizer_success": bool(result.success),
        "optimizer_message": str(result.message)[:200],
        "objective_value": float(objective_value),
        "convergence_status": "converged",
        "prediction_scale": "linear risk score; higher = greater progression risk",
        "model_version": M6_MODEL_VERSION,
        "m12b_model_version": M12B_MODEL_VERSION,
    }
    fitted = FittedPairwiseRankingModel(
        config_id=config_id,
        feature_columns=feature_columns,
        coef_=coef,
        diagnostics=diagnostics,
        spline_spec=None,
    )
    fitted.predict(frame)
    return fitted, diagnostics

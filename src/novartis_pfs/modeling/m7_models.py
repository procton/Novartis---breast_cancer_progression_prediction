"""M7 weighted AFT wrapper and training-fitted ECDF risk normalization."""

from __future__ import annotations

import math
import warnings
from dataclasses import dataclass
from typing import Any, Mapping, Sequence

import numpy as np
import pandas as pd

from novartis_pfs.modeling.m6_models import (
    M6_MODEL_VERSION,
    POST_LANDMARK_OFFSET_DAYS,
    FittedXGBoostAFTModel,
)
from novartis_pfs.modeling.models import (
    MODEL_WRAPPER_VERSION,
    ModelError,
    ModelFitError,
    ModelPredictionError,
    _validate_X,
    _validate_targets,
)
from novartis_pfs.modeling.types import SurvivalTargets

M7_MODEL_VERSION = "m7-models-v1"


def fit_weighted_xgboost_aft_model(
    X_train: pd.DataFrame,
    targets: SurvivalTargets,
    *,
    sample_weight: Sequence[float] | np.ndarray,
    model_id: str,
    config_id: str,
    params: Mapping[str, Any],
    offset_days: float = POST_LANDMARK_OFFSET_DAYS,
) -> FittedXGBoostAFTModel:
    """Fit native XGBoost survival:aft with explicit patient-controlled row weights.

    The caller must verify patient aggregate weight control. The weighted
    DMatrix uses exactly the same AFT target bounds and prediction orientation
    as the accepted M6/K02 wrapper: tau = time - offset; observed events
    lower=upper=tau; right-censored lower=tau, upper=+inf; risk = negative
    predicted survival time.
    """

    import xgboost as xgb

    frame = _validate_X(X_train, "m7_weighted_xgboost_aft_fit")
    _validate_targets(targets, len(frame))
    weights = np.asarray(sample_weight, dtype=float).reshape(-1)
    if len(weights) != len(frame):
        raise ModelFitError("Weighted XGBoost AFT requires one sample weight per training row")
    if not np.all(np.isfinite(weights)) or not np.all(weights > 0.0):
        raise ModelFitError("Weighted XGBoost AFT sample weights must be finite positive")
    tau = np.asarray(targets.time, dtype=float) - float(offset_days)
    if np.any(tau <= 0.0) or not np.all(np.isfinite(tau)):
        raise ModelFitError("Weighted XGBoost AFT post-landmark times must be finite and > 0")
    event = np.asarray(targets.event, dtype=int)
    num_boost_round = int(params.get("num_boost_round", 100))
    distribution = str(params.get("aft_loss_distribution", "normal"))
    scale = float(params.get("aft_loss_distribution_scale", 1.0))
    if num_boost_round <= 0 or scale <= 0.0:
        raise ModelFitError("Invalid XGBoost AFT rounds/scale")
    raw_params = {
        "objective": "survival:aft",
        "eval_metric": "aft-nloglik",
        "aft_loss_distribution": distribution,
        "aft_loss_distribution_scale": scale,
        "tree_method": str(params.get("tree_method", "hist")),
        "device": str(params.get("device", "cpu")),
        "seed": int(params.get("seed", 0)),
        "nthread": int(params.get("nthread", 2)),
        "verbosity": 0,
        "max_depth": int(params["max_depth"]),
        "eta": float(params["eta"]),
        "min_child_weight": float(params.get("min_child_weight", 5.0)),
        "subsample": float(params.get("subsample", 1.0)),
        "colsample_bytree": float(params.get("colsample_bytree", 1.0)),
        "reg_lambda": float(params.get("reg_lambda", 1.0)),
        "reg_alpha": float(params.get("reg_alpha", 0.0)),
    }
    dmat = xgb.DMatrix(
        frame.to_numpy(dtype=float),
        weight=weights,
        feature_names=list(frame.columns),
    )
    lower = tau.astype(float)
    upper = np.where(event == 1, tau, np.inf).astype(float)
    dmat.set_float_info("label_lower_bound", lower)
    dmat.set_float_info("label_upper_bound", upper)
    caught: list[warnings.WarningMessage] = []
    try:
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            booster = xgb.train(
                raw_params,
                dmat,
                num_boost_round=num_boost_round,
                verbose_eval=False,
            )
    except Exception as exc:
        raise ModelFitError(
            f"{model_id}/{config_id}: weighted XGBoost AFT fit failed "
            f"({type(exc).__name__}: {str(exc)[:200]})"
        ) from exc
    try:
        build_info = xgb.build_info()
    except Exception:
        build_info = {}
    diagnostics = {
        "library": "xgboost-cpu",
        "library_version": str(xgb.__version__),
        "objective": "survival:aft",
        "aft_loss_distribution": distribution,
        "aft_loss_distribution_scale": scale,
        "censoring_handling": (
            "event: label_lower_bound=label_upper_bound=tau; right-censored: "
            "label_lower_bound=tau, label_upper_bound=+inf"
        ),
        "label_bound_convention": (
            "lower=observed follow-up tau; upper=tau for events and +inf for right-censored"
        ),
        "time_transform": f"tau = PROGRESSDAY - {float(offset_days):g}",
        "time_offset_days": float(offset_days),
        "prediction_semantics": (
            "native AFT predicts survival time; risk = negative predicted survival time; "
            "higher = greater progression risk"
        ),
        "num_boost_round": num_boost_round,
        "fixed_train_budget_no_early_stopping": True,
        "early_stopping_used": False,
        "tree_method": raw_params["tree_method"],
        "device": raw_params["device"],
        "build_use_cuda": bool(build_info.get("USE_CUDA", False)),
        "warnings": [
            {"type": type(item.message).__name__, "message": str(item.message)[:200]}
            for item in caught
        ],
        "convergence_status": "completed_fixed_rounds",
        "n_features": int(frame.shape[1]),
        "n_rows": int(len(frame)),
        "n_events": int(np.sum(event == 1)),
        "n_censored": int(np.sum(event == 0)),
        "sample_weight_balance": {
            "row_weight_min": float(np.min(weights)),
            "row_weight_max": float(np.max(weights)),
            "row_weight_sum": float(np.sum(weights)),
            "row_weight_unique_count": int(len(np.unique(np.round(weights, 12)))),
        },
        "model_params": {
            key: raw_params[key]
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
        "wrapper_version": MODEL_WRAPPER_VERSION,
        "model_version": M6_MODEL_VERSION,
        "m7_wrapper_version": M7_MODEL_VERSION,
    }
    fitted = FittedXGBoostAFTModel(
        config_id=config_id,
        feature_columns=tuple(str(c) for c in frame.columns),
        booster=booster,
        diagnostics=diagnostics,
    )
    fitted.predict(frame)
    return fitted


@dataclass(frozen=True)
class TrainingReferenceECDF:
    """Monotonic empirical CDF fitted only on training-reference scores."""

    reference_sorted: np.ndarray
    reference_size: int

    @classmethod
    def fit(cls, reference_scores: Sequence[float] | np.ndarray) -> "TrainingReferenceECDF":
        values = np.asarray(reference_scores, dtype=float).reshape(-1)
        if len(values) == 0 or not bool(np.isfinite(values).all()):
            raise ModelError("ECDF normalization requires non-empty finite training-reference scores")
        return cls(reference_sorted=np.sort(values.copy()), reference_size=int(len(values)))

    def transform(self, scores: Sequence[float] | np.ndarray) -> np.ndarray:
        values = np.asarray(scores, dtype=float).reshape(-1)
        if not bool(np.isfinite(values).all()):
            raise ModelPredictionError("ECDF normalization received non-finite scores")
        left = np.searchsorted(self.reference_sorted, values, side="left")
        right = np.searchsorted(self.reference_sorted, values, side="right")
        return (left.astype(float) + 0.5 * (right - left).astype(float)) / float(
            self.reference_size
        )

    def metadata(self) -> dict[str, Any]:
        return {
            "method": "training_reference_empirical_cdf_midrank",
            "formula": "F(x) = (count(ref < x) + 0.5*count(ref == x)) / n_ref",
            "reference_size": self.reference_size,
            "monotonic_nondecreasing": True,
            "fitted_on_training_only": True,
        }


def average_ecdf_normalized_predictions(
    view_predictions: Sequence[Sequence[float] | np.ndarray],
    view_normalizers: Sequence[TrainingReferenceECDF],
) -> np.ndarray:
    if len(view_predictions) == 0 or len(view_predictions) != len(view_normalizers):
        raise ModelPredictionError("View predictions and ECDF normalizers must be non-empty and aligned")
    arrays = [
        normalizer.transform(predictions)
        for predictions, normalizer in zip(view_predictions, view_normalizers)
    ]
    if len({len(arr) for arr in arrays}) != 1:
        raise ModelPredictionError("View prediction lengths differ")
    return np.mean(np.vstack(arrays), axis=0)

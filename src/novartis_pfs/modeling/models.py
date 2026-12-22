"""Model wrappers for M4 baselines with strict separated inputs and convergence checks."""

from __future__ import annotations

import warnings
from dataclasses import dataclass
from typing import Any, Mapping

import numpy as np
import pandas as pd

from novartis_pfs.validation.isolation import (
    LeakageError,
    assert_no_forbidden_feature_columns,
)

from .types import ModelingDataError, SurvivalTargets

MODEL_WRAPPER_VERSION = "m4-models-v1"


class ModelError(RuntimeError):
    """Base model error."""


class ModelFitError(ModelError):
    """Model fitting failed or did not converge."""


class ModelPredictionError(ModelError):
    """Model prediction invalid."""


def _validate_X(X: pd.DataFrame, context: str) -> pd.DataFrame:
    if not isinstance(X, pd.DataFrame):
        raise ModelingDataError(f"{context}: X must be a pandas DataFrame")
    if len(X) == 0:
        raise ModelingDataError(f"{context}: X must be non-empty")
    assert_no_forbidden_feature_columns(X.columns)
    if len(set(X.columns)) != len(X.columns):
        raise ModelingDataError(f"{context}: X contains duplicate columns")
    for column in X.columns:
        values = pd.to_numeric(X[column], errors="coerce")
        if bool(values.isna().any()) or bool((~np.isfinite(values)).any()):
            raise ModelingDataError(
                f"{context}: X must be finite numeric before model wrapper (column {column})"
            )
    return X


def _validate_targets(targets: SurvivalTargets, expected_rows: int) -> SurvivalTargets:
    if not isinstance(targets, SurvivalTargets):
        raise ModelingDataError("Targets must be a SurvivalTargets object separate from X")
    if len(targets) != expected_rows:
        raise ModelingDataError("X and target row counts differ")
    return targets


@dataclass
class FittedConstantRisk:
    config_id: str
    constant_value: float = 0.0
    diagnostics: dict[str, Any] | None = None

    def predict(self, X: pd.DataFrame) -> np.ndarray:
        _validate_X(X, "constant_predict")
        return np.full(len(X), self.constant_value, dtype=float)


@dataclass
class FittedCoxModel:
    config_id: str
    estimator: Any
    feature_columns: tuple[str, ...]
    diagnostics: dict[str, Any]

    def predict(self, X: pd.DataFrame) -> np.ndarray:
        frame = _validate_X(X, "cox_predict")
        if tuple(frame.columns) != self.feature_columns:
            raise ModelPredictionError("COX prediction feature columns/order mismatch")
        try:
            pred = self.estimator.predict_partial_hazard(frame)
        except Exception as exc:  # prediction failure must be explicit
            raise ModelPredictionError(
                f"COX prediction failed ({type(exc).__name__})"
            ) from exc
        values = np.asarray(pred, dtype=float).reshape(-1)
        if len(values) != len(frame):
            raise ModelPredictionError("COX prediction length mismatch")
        if not np.all(np.isfinite(values)) or not np.all(values > 0):
            raise ModelPredictionError("COX produced non-finite or non-positive partial hazards")
        return values


@dataclass
class FittedXGBoostCoxModel:
    config_id: str
    booster: Any
    feature_columns: tuple[str, ...]
    diagnostics: dict[str, Any]

    def predict(self, X: pd.DataFrame) -> np.ndarray:
        import xgboost as xgb

        frame = _validate_X(X, "xgboost_predict")
        if tuple(frame.columns) != self.feature_columns:
            raise ModelPredictionError("XGBoost prediction feature columns/order mismatch")
        dmat = xgb.DMatrix(
            frame.to_numpy(dtype=float),
            feature_names=list(frame.columns),
        )
        values = np.asarray(self.booster.predict(dmat), dtype=float).reshape(-1)
        if len(values) != len(frame):
            raise ModelPredictionError("XGBoost prediction length mismatch")
        if not np.all(np.isfinite(values)) or not np.all(values > 0):
            raise ModelPredictionError("XGBoost produced non-finite or non-positive hazard predictions")
        return values


def fit_constant_risk(
    config_id: str = "constant_zero",
    constant_value: float = 0.0,
) -> FittedConstantRisk:
    if not np.isfinite(constant_value) or isinstance(constant_value, bool):
        raise ModelFitError("Constant risk value must be finite numeric")
    return FittedConstantRisk(
        config_id=config_id,
        constant_value=float(constant_value),
        diagnostics={
            "library": "local",
            "objective": "constant risk",
            "prediction_scale": "finite constant; tied predictions -> concordance 0.5 when comparable pairs exist",
            "convergence_status": "not_applicable",
            "constant_value": float(constant_value),
            "wrapper_version": MODEL_WRAPPER_VERSION,
        },
    )


def fit_cox_model(
    X_train: pd.DataFrame,
    targets: SurvivalTargets,
    *,
    model_id: str,
    config_id: str,
    penalizer: float,
    l1_ratio: float = 0.0,
) -> FittedCoxModel:
    import lifelines
    from lifelines import CoxPHFitter
    from lifelines.exceptions import ConvergenceError, ConvergenceWarning

    if penalizer < 0 or not (0.0 <= l1_ratio <= 1.0):
        raise ModelFitError("Invalid Cox regularization parameters")
    frame = _validate_X(X_train, "cox_fit")
    _validate_targets(targets, len(frame))
    fit_frame = frame.copy(deep=True)
    duration_col = "__m4_duration"
    event_col = "__m4_event"
    fit_frame[duration_col] = targets.time
    fit_frame[event_col] = targets.event

    estimator = CoxPHFitter(
        baseline_estimation_method="breslow",
        penalizer=float(penalizer),
        l1_ratio=float(l1_ratio),
    )
    caught: list[warnings.WarningMessage] = []
    try:
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            estimator.fit(
                fit_frame,
                duration_col=duration_col,
                event_col=event_col,
                show_progress=False,
            )
    except ConvergenceError as exc:
        raise ModelFitError(
            f"{model_id}/{config_id}: CoxPHFitter failed to converge ({type(exc).__name__})"
        ) from exc
    except Exception as exc:
        raise ModelFitError(
            f"{model_id}/{config_id}: CoxPHFitter fit failed ({type(exc).__name__})"
        ) from exc

    convergence_warnings = [
        item for item in caught if isinstance(item.message, ConvergenceWarning)
    ]
    other_warnings = [
        {
            "type": type(item.message).__name__,
            "message": str(item.message)[:200],
        }
        for item in caught
        if not isinstance(item.message, ConvergenceWarning)
    ]
    params = estimator.params_
    if not isinstance(params, pd.Series):
        raise ModelFitError(f"{model_id}/{config_id}: missing fitted coefficients")
    param_values = params.to_numpy(dtype=float)
    if not np.all(np.isfinite(param_values)):
        raise ModelFitError(f"{model_id}/{config_id}: non-finite fitted coefficients")
    if list(params.index) != list(frame.columns):
        raise ModelFitError(f"{model_id}/{config_id}: fitted coefficient feature order mismatch")
    if convergence_warnings:
        raise ModelFitError(
            f"{model_id}/{config_id}: convergence warning(s) observed ({len(convergence_warnings)})"
        )
    if not hasattr(estimator, "log_likelihood_"):
        raise ModelFitError(f"{model_id}/{config_id}: missing log-likelihood after fit")
    log_likelihood = float(estimator.log_likelihood_)
    if not np.isfinite(log_likelihood):
        raise ModelFitError(f"{model_id}/{config_id}: non-finite log-likelihood")
    active_coefficients = int(np.sum(np.abs(param_values) > 1e-8))
    l1_norm = float(np.sum(np.abs(param_values)))
    l2_norm = float(np.sqrt(np.sum(param_values ** 2)))

    diagnostics = {
        "library": "lifelines",
        "library_version": lifelines.__version__,
        "objective": "Cox partial likelihood (Newton-Raphson, Efron ties, Breslow baseline)",
        "penalizer": float(penalizer),
        "l1_ratio": float(l1_ratio),
        "convergence_status": "converged",
        "convergence_warnings": len(convergence_warnings),
        "other_warnings": other_warnings,
        "n_features": int(frame.shape[1]),
        "n_rows": int(len(frame)),
        "active_coefficients_abs_gt_1e-8": active_coefficients,
        "coefficient_l1_norm": l1_norm,
        "coefficient_l2_norm": l2_norm,
        "log_likelihood": log_likelihood,
        "prediction_scale": "partial hazard exp(linear predictor); higher = greater progression risk",
        "wrapper_version": MODEL_WRAPPER_VERSION,
    }
    # Validate prediction path immediately; failed prediction invalidates fit.
    fitted = FittedCoxModel(
        config_id=config_id,
        estimator=estimator,
        feature_columns=tuple(frame.columns),
        diagnostics=diagnostics,
    )
    fitted.predict(frame)
    return fitted


def signed_xgboost_survival_labels(targets: SurvivalTargets) -> np.ndarray:
    """XGBoost survival:cox convention: positive time for events, negative for censored."""

    if not isinstance(targets, SurvivalTargets):
        raise ModelingDataError("XGBoost labels require SurvivalTargets object")
    return np.where(targets.event == 1, targets.time, -targets.time).astype(float)


def fit_xgboost_cox_model(
    X_train: pd.DataFrame,
    targets: SurvivalTargets,
    *,
    model_id: str,
    config_id: str,
    params: Mapping[str, Any],
) -> FittedXGBoostCoxModel:
    import xgboost as xgb

    frame = _validate_X(X_train, "xgboost_fit")
    _validate_targets(targets, len(frame))
    if frame.shape[1] == 0:
        raise ModelFitError("XGBoost fit requires at least one feature")
    labels = signed_xgboost_survival_labels(targets)
    if not np.all(np.isfinite(labels)):
        raise ModelFitError("XGBoost signed survival labels contain non-finite values")
    num_boost_round = int(params.get("num_boost_round", 100))
    if num_boost_round <= 0:
        raise ModelFitError("num_boost_round must be positive")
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
            f"{model_id}/{config_id}: XGBoost fit failed ({type(exc).__name__}: {str(exc)[:200]})"
        ) from exc
    try:
        build_info = xgb.build_info()
    except Exception:
        build_info = {}
    warnings_record = [
        {"type": type(item.message).__name__, "message": str(item.message)[:200]}
        for item in caught
    ]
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
        "warnings": warnings_record,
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
        "wrapper_version": MODEL_WRAPPER_VERSION,
    }
    fitted = FittedXGBoostCoxModel(
        config_id=config_id,
        booster=booster,
        feature_columns=tuple(frame.columns),
        diagnostics=diagnostics,
    )
    # Immediate prediction sanity check.
    fitted.predict(frame)
    return fitted

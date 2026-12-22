from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from novartis_pfs.modeling.models import (
    ModelError,
    ModelFitError,
    ModelPredictionError,
    fit_constant_risk,
    fit_cox_model,
    fit_xgboost_cox_model,
    signed_xgboost_survival_labels,
)
from novartis_pfs.modeling.types import ModelingDataError, SurvivalTargets
from novartis_pfs.validation.isolation import LeakageError
from novartis_pfs.validation.metric import within_study_concordance


def _synthetic_survival(
    n: int = 180, seed: int = 123
) -> tuple[pd.DataFrame, SurvivalTargets]:
    rng = np.random.default_rng(seed)
    x1 = rng.normal(size=n)
    x2 = rng.normal(size=n)
    # Higher x1 -> higher hazard -> shorter progression time.
    rate = np.exp(0.9 * x1 - 0.4 * x2)
    event_time = rng.exponential(1.0 / rate)
    censor_time = rng.exponential(1.5 / rate)
    observed = event_time <= censor_time
    days = np.maximum(np.minimum(event_time, censor_time), 0.0) * 120.0 + 100.0
    event = observed.astype(int)
    X = pd.DataFrame({"x1": x1, "x2": x2})
    targets = SurvivalTargets(event=event, time=days)
    return X, targets


def test_constant_risk_baseline_and_validation() -> None:
    model = fit_constant_risk("constant_zero", 0.0)
    X = pd.DataFrame({"x1": [1.0, 2.0, 3.0]})
    preds = model.predict(X)
    assert preds.tolist() == [0.0, 0.0, 0.0]
    targets = SurvivalTargets(event=np.array([1, 1, 0]), time=np.array([100.0, 200.0, 300.0]))
    score = within_study_concordance(targets.time, preds, targets.event, minimum_event_time=99.0)
    assert score.c_index == 0.5
    model_nonzero = fit_constant_risk("constant_five", 5.0)
    assert model_nonzero.predict(X).tolist() == [5.0, 5.0, 5.0]
    with pytest.raises(ModelFitError):
        fit_constant_risk("bad", float("nan"))
    with pytest.raises(ModelFitError):
        fit_constant_risk("bad_bool", True)  # type: ignore[arg-type]


def test_ridge_cox_direction_convergence_and_strict_inputs() -> None:
    X, targets = _synthetic_survival()
    fitted = fit_cox_model(
        X, targets, model_id="B01", config_id="ridge_pen_0.1", penalizer=0.1, l1_ratio=0.0
    )
    assert fitted.diagnostics["convergence_status"] == "converged"
    assert fitted.diagnostics["library"] == "lifelines"
    assert fitted.diagnostics["n_features"] == 2
    preds = fitted.predict(X)
    assert len(preds) == len(X)
    assert np.all(np.isfinite(preds)) and np.all(preds > 0)
    # Higher predicted partial hazard should mean higher x1 (higher true risk).
    assert np.corrcoef(preds, X["x1"])[0, 1] > 0.5
    score = within_study_concordance(targets.time, preds, targets.event, minimum_event_time=99.0)
    assert score.c_index > 0.6
    assert fitted.diagnostics["prediction_scale"].startswith("partial hazard")

    elastic = fit_cox_model(
        X, targets, model_id="B03", config_id="enet", penalizer=0.1, l1_ratio=0.5
    )
    assert elastic.diagnostics["convergence_status"] == "converged"
    assert 0 <= elastic.diagnostics["active_coefficients_abs_gt_1e-8"] <= 2

    with pytest.raises(ModelFitError):
        fit_cox_model(X, targets, model_id="B01", config_id="bad", penalizer=-0.1)
    with pytest.raises(LeakageError):
        X_bad = X.copy()
        X_bad["USUBJID"] = "0000000000000001"
        fit_cox_model(X_bad, targets, model_id="B01", config_id="bad", penalizer=0.1)
    with pytest.raises(ModelingDataError):
        X_nan = X.copy()
        X_nan.loc[0, "x1"] = np.nan
        fit_cox_model(X_nan, targets, model_id="B01", config_id="bad", penalizer=0.1)
    with pytest.raises(ModelingDataError):
        fit_cox_model(X, targets.take(np.arange(len(targets) - 1)), model_id="B01", config_id="bad", penalizer=0.1)
    with pytest.raises(ModelPredictionError):
        fitted.predict(X.rename(columns={"x1": "renamed"}))
    with pytest.raises(LeakageError):
        fitted.predict(X.assign(PROGRESS=1))


def test_xgboost_cox_label_convention_direction_and_backend() -> None:
    targets = SurvivalTargets(event=np.array([1, 0, 1]), time=np.array([100.0, 200.0, 300.0]))
    labels = signed_xgboost_survival_labels(targets)
    assert labels.tolist() == [100.0, -200.0, 300.0]
    X, targets = _synthetic_survival(n=200, seed=456)
    params = {
        "num_boost_round": 60,
        "max_depth": 2,
        "eta": 0.1,
        "min_child_weight": 3.0,
        "subsample": 0.8,
        "colsample_bytree": 0.8,
        "reg_lambda": 1.0,
        "reg_alpha": 0.0,
        "seed": 0,
        "nthread": 2,
        "verbosity": 0,
    }
    fitted = fit_xgboost_cox_model(
        X, targets, model_id="B04", config_id="xgb_test", params=params
    )
    assert fitted.diagnostics["objective"] == "survival:cox"
    assert "negative label" in fitted.diagnostics["label_convention"]
    assert fitted.diagnostics["device"] == "cpu"
    assert fitted.diagnostics["early_stopping_used"] is False
    preds = fitted.predict(X)
    assert np.all(np.isfinite(preds)) and np.all(preds > 0)
    assert np.corrcoef(preds, X["x1"])[0, 1] > 0.3
    score = within_study_concordance(targets.time, preds, targets.event, minimum_event_time=99.0)
    assert score.c_index > 0.6
    with pytest.raises(ModelPredictionError):
        fitted.predict(X[["x2", "x1"]])
    with pytest.raises(LeakageError):
        fit_xgboost_cox_model(
            X.assign(PROGRESS=1), targets, model_id="B04", config_id="xgb_bad", params=params
        )
    with pytest.raises(ModelFitError):
        fit_xgboost_cox_model(
            X,
            targets,
            model_id="B04",
            config_id="xgb_bad",
            params={**params, "num_boost_round": 0},
        )

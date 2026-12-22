from __future__ import annotations

import ast
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from novartis_pfs.modeling.cox_numpy import (
    NUMPY_COX_SOLVER_VERSION,
    fit_ridge_cox_numpy,
)
from novartis_pfs.modeling.models import ModelFitError, ModelPredictionError, fit_cox_model
from novartis_pfs.modeling.types import ModelingDataError, SurvivalTargets
from novartis_pfs.validation.isolation import LeakageError

REPO_ROOT = Path(__file__).resolve().parents[1]


def _synthetic_survival(
    n: int = 220,
    seed: int = 314,
    *,
    ties: bool = True,
) -> tuple[pd.DataFrame, SurvivalTargets]:
    rng = np.random.default_rng(seed)
    x1 = rng.normal(size=n)
    x2 = rng.normal(size=n)
    x3 = rng.integers(0, 2, size=n).astype(float)
    rate = np.exp(0.8 * x1 - 0.35 * x2 + 0.25 * x3)
    event_time = rng.exponential(1.0 / rate)
    censor_time = rng.exponential(1.7 / rate)
    observed = event_time <= censor_time
    days = np.minimum(event_time, censor_time) * 120.0 + 100.0
    if ties:
        # Discrete day grid creates tied event and censoring times for Efron handling.
        days = np.round(days / 15.0) * 15.0
        days = np.maximum(days, 105.0)
    event = observed.astype(int)
    X = pd.DataFrame({"x1": x1, "x2": x2, "x3_binary": x3})
    targets = SurvivalTargets(event=event, time=days)
    return X, targets


def test_pure_numpy_ridge_cox_matches_lifelines_with_efron_ties() -> None:
    X, targets = _synthetic_survival(n=240, seed=2718, ties=True)
    assert len(pd.unique(targets.time)) < len(targets)
    reference = fit_cox_model(
        X, targets, model_id="B01", config_id="ridge_pen_0.1", penalizer=0.1, l1_ratio=0.0
    )
    pure = fit_ridge_cox_numpy(
        X, targets, model_id="B01", config_id="ridge_pen_0.1", penalizer=0.1, l1_ratio=0.0
    )
    assert pure.diagnostics["library"] == "numpy_scipy_efron"
    assert pure.diagnostics["implementation_version"] == NUMPY_COX_SOLVER_VERSION
    assert pure.diagnostics["convergence_status"] == "converged"
    params_ref = reference.estimator.params_.to_numpy(dtype=float)
    params_pure = pure.estimator.params_.to_numpy(dtype=float)
    assert np.max(np.abs(params_ref - params_pure)) <= 1e-10
    assert abs(
        reference.diagnostics["log_likelihood"] - pure.diagnostics["log_likelihood"]
    ) <= 1e-8
    pred_ref = reference.predict(X)
    pred_pure = pure.predict(X)
    assert np.max(np.abs(pred_ref - pred_pure)) <= 1e-9
    assert np.array_equal(np.argsort(pred_ref, kind="mergesort"), np.argsort(pred_pure, kind="mergesort"))


def test_pure_numpy_ridge_cox_validation_and_prediction_contracts() -> None:
    X, targets = _synthetic_survival(n=120, seed=99, ties=False)
    fitted = fit_ridge_cox_numpy(
        X, targets, model_id="B01", config_id="ridge_pen_1.0", penalizer=1.0, l1_ratio=0.0
    )
    preds = fitted.predict(X)
    assert np.all(np.isfinite(preds)) and np.all(preds > 0)
    assert fitted.diagnostics["penalizer"] == 1.0
    assert fitted.diagnostics["l1_ratio"] == 0.0
    with pytest.raises(ModelFitError):
        fit_ridge_cox_numpy(X, targets, model_id="B", config_id="bad", penalizer=-0.1)
    with pytest.raises(ModelFitError):
        fit_ridge_cox_numpy(
            X, targets, model_id="B", config_id="bad", penalizer=0.1, l1_ratio=0.5
        )
    with pytest.raises(ModelFitError):
        fit_ridge_cox_numpy(
            X.assign(constant=1.0),
            targets,
            model_id="B",
            config_id="bad",
            penalizer=0.1,
        )
    with pytest.raises(LeakageError):
        fit_ridge_cox_numpy(
            X.assign(USUBJID="0000000000000001"),
            targets,
            model_id="B",
            config_id="bad",
            penalizer=0.1,
        )
    with pytest.raises(ModelingDataError):
        X_bad = X.copy()
        X_bad.loc[0, "x1"] = np.nan
        fit_ridge_cox_numpy(X_bad, targets, model_id="B", config_id="bad", penalizer=0.1)
    with pytest.raises(ModelingDataError):
        fit_ridge_cox_numpy(
            X,
            targets.take(np.arange(len(targets) - 1)),
            model_id="B",
            config_id="bad",
            penalizer=0.1,
        )
    with pytest.raises(ModelPredictionError):
        fitted.predict(X.rename(columns={"x1": "renamed"}))
    with pytest.raises(ModelingDataError):
        fitted.predict(X.iloc[:0])


def test_pure_numpy_ridge_cox_module_has_no_lifelines_dependency() -> None:
    source = (REPO_ROOT / "src" / "novartis_pfs" / "modeling" / "cox_numpy.py").read_text(
        encoding="utf-8"
    )
    tree = ast.parse(source)
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            assert all(alias.name.split(".")[0] != "lifelines" for alias in node.names)
        elif isinstance(node, ast.ImportFrom):
            assert (node.module or "").split(".")[0] != "lifelines"

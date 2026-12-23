from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from novartis_pfs.modeling.m7_models import (
    TrainingReferenceECDF,
    average_ecdf_normalized_predictions,
    fit_weighted_xgboost_aft_model,
)
from novartis_pfs.modeling.types import SurvivalTargets


def _synthetic_survival(n: int = 90, seed: int = 17):
    rng = np.random.default_rng(seed)
    x1 = rng.normal(size=n)
    x2 = rng.normal(size=n)
    risk = np.exp(0.5 * x1 - 0.25 * x2)
    event_t = rng.exponential(1.0 / risk) * 80.0 + 100.0
    censor_t = rng.exponential(1.0 / (0.7 * risk)) * 80.0 + 100.0
    observed = event_t <= censor_t
    time = np.minimum(event_t, censor_t)
    return x1, x2, SurvivalTargets(event=observed.astype(int), time=time)


def test_training_reference_ecdf_is_monotone_training_only_and_tie_consistent() -> None:
    ref = TrainingReferenceECDF.fit([1.0, 2.0, 2.0, 4.0])
    values = np.array([-10.0, 1.0, 2.0, 3.0, 4.0, 100.0])
    out = ref.transform(values)
    assert np.all(np.diff(out) >= 0.0)
    assert out[0] == 0.0
    assert out[1] == pytest.approx(0.125)
    assert out[2] == pytest.approx((1 + 0.5 * 2) / 4.0)
    assert out[3] == pytest.approx(3.0 / 4.0)
    assert out[4] == pytest.approx((3 + 0.5 * 1) / 4.0)
    assert out[5] == 1.0
    assert ref.transform([2.0, 2.0]).tolist() == [pytest.approx(0.5), pytest.approx(0.5)]
    with pytest.raises(Exception):
        TrainingReferenceECDF.fit([])
    with pytest.raises(Exception):
        ref.transform([np.nan])
    a = TrainingReferenceECDF.fit([0.0, 1.0])
    b = TrainingReferenceECDF.fit([10.0, 20.0])
    # Equal-weight normalized risk orientation is preserved.
    norm_a = a.transform([1.0, 0.0])
    norm_b = b.transform([10.0, 20.0])
    avg = average_ecdf_normalized_predictions(
        [[1.0, 0.0], [10.0, 20.0]], [a, b]
    )
    assert avg.tolist() == pytest.approx(((norm_a + norm_b) / 2.0).tolist())
    with pytest.raises(Exception):
        average_ecdf_normalized_predictions([[1.0]], [])


def test_weighted_xgboost_aft_uses_weights_bounds_and_risk_orientation() -> None:
    x1, x2, targets = _synthetic_survival()
    X = pd.DataFrame({"x1": x1, "x2": x2})
    weights = np.full(len(X), 0.5)
    params = {
        "objective": "survival:aft",
        "aft_loss_distribution": "normal",
        "aft_loss_distribution_scale": 1.0,
        "max_depth": 2,
        "eta": 0.08,
        "num_boost_round": 25,
        "min_child_weight": 5.0,
        "subsample": 1.0,
        "colsample_bytree": 1.0,
        "reg_lambda": 1.0,
        "reg_alpha": 0.0,
        "tree_method": "hist",
        "device": "cpu",
        "seed": 0,
        "nthread": 2,
        "verbosity": 0,
    }
    fitted = fit_weighted_xgboost_aft_model(
        X,
        targets,
        sample_weight=weights,
        model_id="M7",
        config_id="weighted_test",
        params=params,
        offset_days=99.0,
    )
    diag = fitted.diagnostics
    assert diag["objective"] == "survival:aft"
    assert diag["label_bound_convention"] == (
        "lower=observed follow-up tau; upper=tau for events and +inf for right-censored"
    )
    assert diag["time_transform"] == "tau = PROGRESSDAY - 99"
    assert diag["time_offset_days"] == 99.0
    assert diag["convergence_status"] == "completed_fixed_rounds"
    assert diag["early_stopping_used"] is False
    assert diag["sample_weight_balance"]["row_weight_sum"] == pytest.approx(0.5 * len(X))
    assert diag["sample_weight_balance"]["row_weight_unique_count"] == 1
    preds = fitted.predict(X)
    assert preds.shape == (len(X),)
    assert np.isfinite(preds).all()
    # Risk = -predicted survival time; higher x1 => greater risk.
    assert np.corrcoef(preds, x1)[0, 1] > 0.5
    # Invalid weights/bounds fail loudly.
    with pytest.raises(Exception):
        fit_weighted_xgboost_aft_model(
            X, targets, sample_weight=np.zeros(len(X)), model_id="M7",
            config_id="bad", params=params,
        )
    with pytest.raises(Exception):
        fit_weighted_xgboost_aft_model(
            X, targets, sample_weight=weights[:-1], model_id="M7",
            config_id="bad", params=params,
        )

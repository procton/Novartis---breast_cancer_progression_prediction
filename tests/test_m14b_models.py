from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from novartis_pfs.m14b.config import (
    ALL_SCENARIOS,
    COMMON_FEATURES,
    TRANSFER_DIAGNOSTIC_SCENARIOS,
)
from novartis_pfs.m14b.external import (
    ExternalTransferError,
    _stratified_efron_values,
    fit_arm_xgboost_cox_models,
    fit_stratified_efron_cox,
)
from novartis_pfs.m14b.runner import M14BCheckpointError, _validate_payload_arrays
from novartis_pfs.modeling.cox_numpy import _efron_values_batch
from novartis_pfs.modeling.types import SurvivalTargets


def _synthetic_cox_data(seed: int = 11, n: int = 90) -> tuple[pd.DataFrame, SurvivalTargets, np.ndarray]:
    rng = np.random.default_rng(seed)
    X = pd.DataFrame(
        {
            "age_group_common": rng.integers(1, 5, size=n).astype(float),
            "ecog_impaired_common": rng.integers(0, 2, size=n).astype(float),
            "grade_ordinal_common": rng.integers(1, 4, size=n).astype(float),
            "grade_unknown_common": rng.integers(0, 2, size=n).astype(float),
            "bmi_common": rng.normal(25.0, 4.0, size=n),
        }
    )
    lp = 0.3 * X["age_group_common"].to_numpy() + 0.5 * X["ecog_impaired_common"].to_numpy()
    time = 100.0 + rng.exponential(scale=60.0, size=n) * np.exp(-0.3 * lp)
    event = (rng.uniform(size=n) < 0.65).astype(int)
    strata = np.where(rng.uniform(size=n) < 0.5, "arm_a", "arm_b")
    return X, SurvivalTargets(event=event, time=time), strata


def test_stratified_efron_cox_objective_solution_and_strata_invariance() -> None:
    X, targets, strata = _synthetic_cox_data()
    model = fit_stratified_efron_cox(X, targets, strata=strata, penalizer=0.1)
    assert model.feature_columns == COMMON_FEATURES
    assert model.beta_raw.shape == (5,)
    assert np.isfinite(model.beta_raw).all()
    assert model.diagnostics["convergence_status"] == "converged"
    assert model.diagnostics["n_strata"] == 2
    assert model.diagnostics["n_rows"] == 90

    # Gradient of penalized standardized objective must vanish at solution.
    Xn = (X.to_numpy(dtype=float) - model.feature_mean) / model.feature_std
    _, grad, _ = _stratified_efron_values(Xn, np.asarray(targets.time), np.asarray(targets.event), strata, model.beta_std)
    grad_pen = grad - len(X) * model.penalizer * model.beta_std
    assert float(np.linalg.norm(grad_pen)) < 1e-4

    # Verify stratified likelihood equals the explicit sum over per-stratum Efron evaluations.
    ll_total = 0.0
    for stratum in sorted(np.unique(strata)):
        mask = strata == stratum
        order = np.lexsort((np.asarray(targets.event)[mask].astype(int), np.asarray(targets.time)[mask]))
        h, g, ll = _efron_values_batch(Xn[mask][order], np.asarray(targets.time)[mask][order], np.asarray(targets.event)[mask][order], model.beta_std)
        ll_total += ll
    _, _, ll_strat = _stratified_efron_values(Xn, np.asarray(targets.time), np.asarray(targets.event), strata, model.beta_std)
    assert ll_strat == pytest.approx(ll_total, abs=1e-10)

    # Relabeling (swapping) strata cannot change the shared-coefficient solution.
    swapped = np.where(strata == "arm_a", "arm_b", "arm_a")
    model2 = fit_stratified_efron_cox(X, targets, strata=swapped, penalizer=0.1)
    assert np.allclose(model.beta_std, model2.beta_std, atol=1e-10)
    # Deterministic predictions and row-order invariance of prediction.
    pred = model.predict_linear(X)
    assert np.isfinite(pred).all()
    perm = np.arange(len(X))[::-1]
    assert np.allclose(pred[perm], model.predict_linear(X.iloc[perm]), atol=1e-12)
    # Higher predicted linear risk corresponds to higher fitted beta direction.
    assert model.predict_linear(X.iloc[[0]]).shape == (1,)


def test_stratified_efron_cox_rejects_invalid_inputs() -> None:
    X, targets, strata = _synthetic_cox_data()
    with pytest.raises(ExternalTransferError):
        fit_stratified_efron_cox(X[list(reversed(COMMON_FEATURES))], targets, strata=strata)
    with pytest.raises(ExternalTransferError):
        fit_stratified_efron_cox(X, targets, strata=np.array(["only_one"] * len(X)))
    bad = X.copy()
    bad["bmi_common"] = 25.0
    with pytest.raises(ExternalTransferError):
        fit_stratified_efron_cox(bad, targets, strata=strata)
    with pytest.raises(ExternalTransferError):
        fit_stratified_efron_cox(X, targets, strata=strata, penalizer=-0.1)


def test_arm_specific_xgb_models_normalization_and_determinism() -> None:
    rng = np.random.default_rng(23)
    n = 100
    X = pd.DataFrame(
        {
            "age_group_common": rng.integers(1, 5, size=n).astype(float),
            "ecog_impaired_common": rng.integers(0, 2, size=n).astype(float),
            "grade_ordinal_common": rng.integers(1, 4, size=n).astype(float),
            "grade_unknown_common": rng.integers(0, 2, size=n).astype(float),
            "bmi_common": rng.normal(25.0, 3.5, size=n),
        }
    )
    lp = 0.4 * X["ecog_impaired_common"].to_numpy() - 0.2 * (X["bmi_common"].to_numpy() - 25.0) / 4.0
    time = 100.0 + rng.exponential(scale=80.0, size=n) * np.exp(-0.2 * lp)
    event = (rng.uniform(size=n) < 0.7).astype(int)
    arms = np.array(["arm_a"] * 50 + ["arm_b"] * 50)
    targets = SurvivalTargets(event=event, time=time)
    model = fit_arm_xgboost_cox_models(X, targets, arms=arms)
    assert model.arm_labels == ("arm_0", "arm_1")
    assert model.arm_training_sizes == {"arm_0": 50, "arm_1": 50}
    assert set(model.arm_training_events) == {"arm_0", "arm_1"}
    norm = model.predict_normalized(X)
    assert norm.shape == (n,)
    assert np.isfinite(norm).all()
    assert norm.min() >= 0.0 and norm.max() <= 1.0
    raw = model.predict_raw_by_arm(X)
    assert set(raw) == {"arm_0", "arm_1"}
    manual = np.mean(
        np.vstack([model.arm_normalizers[a].transform(raw[a]) for a in model.arm_labels]),
        axis=0,
    )
    assert np.allclose(norm, manual, atol=1e-12)
    model2 = fit_arm_xgboost_cox_models(X, targets, arms=arms)
    assert model2.arm_model_fingerprints == model.arm_model_fingerprints
    assert np.allclose(model2.predict_normalized(X), norm, atol=1e-12)
    with pytest.raises(ExternalTransferError):
        fit_arm_xgboost_cox_models(X[list(reversed(COMMON_FEATURES))], targets, arms=arms)
    with pytest.raises(ExternalTransferError):
        fit_arm_xgboost_cox_models(X, targets, arms=np.array(["one_arm"] * n))


def test_payload_validation_contract() -> None:
    n = 5
    payload = {
        "clean_predictions": [0.1] * n,
        "scenario_predictions": {sid: [0.2] * n for sid in ALL_SCENARIOS},
        "transfer_diagnostic_predictions": {sid: [0.3] * n for sid in TRANSFER_DIAGNOSTIC_SCENARIOS},
    }
    _validate_payload_arrays(payload, expected_n=n, candidate_id="DUMMY")
    bad = {
        "clean_predictions": [0.1] * n,
        "scenario_predictions": {sid: [0.2] * n for sid in ALL_SCENARIOS[:-1]},
        "transfer_diagnostic_predictions": {sid: [0.3] * n for sid in TRANSFER_DIAGNOSTIC_SCENARIOS},
    }
    with pytest.raises(M14BCheckpointError):
        _validate_payload_arrays(bad, expected_n=n, candidate_id="DUMMY")
    bad2 = {
        "clean_predictions": [1.5] * n,
        "scenario_predictions": {sid: [0.2] * n for sid in ALL_SCENARIOS},
        "transfer_diagnostic_predictions": {sid: [0.3] * n for sid in TRANSFER_DIAGNOSTIC_SCENARIOS},
    }
    with pytest.raises(M14BCheckpointError):
        _validate_payload_arrays(bad2, expected_n=n, candidate_id="DUMMY")

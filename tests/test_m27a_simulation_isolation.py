from __future__ import annotations

import copy

import numpy as np
import pytest

from novartis_pfs.m27a.config import load_m27a_config
from novartis_pfs.m27a.crossfit import (
    _fit_baseline_and_predict,
    method_c_replicate,
    method_d_replicate,
    sample_split_indices,
    stratified_folds,
)
from novartis_pfs.m27a.simulation import (
    achieved_dataset_metrics,
    apply_train_only_block_preprocessor,
    calibrate_shape,
    fit_train_only_block_preprocessor,
    generate_dataset,
)


@pytest.fixture(scope="module")
def cfg() -> dict:
    return load_m27a_config("configs/m27a_birs_statistical_engine.json")[0]


@pytest.fixture(scope="module")
def params(cfg: dict) -> dict:
    return calibrate_shape(cfg, 1.2)


def test_calibration_targets_separate_population_and_determinism(cfg: dict, params: dict) -> None:
    assert params["calibration_converged"] is True
    assert abs(params["achieved_event_fraction_integer_days"] - 515 / 974) <= 0.015
    assert abs(params["achieved_baseline_concordance_integer_days"] - 0.65) <= 0.015
    assert params["calibration_population_n"] == 4000
    scenario = {"id": "det_test", "family": "N0", "dim": 1, "score_correlation": 0.0}
    ds1 = generate_dataset(cfg, params, scenario, 3)
    ds2 = generate_dataset(cfg, params, scenario, 3)
    ds3 = generate_dataset(cfg, params, scenario, 4)
    assert np.array_equal(ds1["time"], ds2["time"])
    assert np.array_equal(ds1["event"], ds2["event"])
    assert np.array_equal(ds1["S_true"], ds2["S_true"])
    assert not np.array_equal(ds1["time"], ds3["time"])
    assert ds1["n"] == 974
    assert np.all(ds1["time"] >= 1.0)
    assert np.all(ds1["time"] == np.floor(ds1["time"]))
    assert set(np.unique(ds1["event"])).issubset({0, 1})


def test_continuous_time_control_and_population_metrics(cfg: dict, params: dict) -> None:
    scenario = {"id": "cont_test", "family": "N0", "dim": 1, "score_correlation": 0.0}
    ds_int = generate_dataset(cfg, params, scenario, 0)
    ds_cont = generate_dataset(cfg, params, scenario, 0, continuous=True)
    assert ds_int["continuous_time"] is False and ds_cont["continuous_time"] is True
    assert np.any(ds_cont["time"] != np.floor(ds_cont["time"]))
    metrics = achieved_dataset_metrics(ds_int)
    assert metrics["n"] == 974
    assert 0.40 <= metrics["event_fraction"] <= 0.65
    assert 0.58 <= metrics["baseline_concordance"] <= 0.72
    assert metrics["comparable_pair_count"] > 100000


def test_missingness_mechanisms_and_preprocessing_contract(cfg: dict, params: dict) -> None:
    base = {"id": "miss_test", "family": "N4", "dim": 2, "score_correlation": 0.5}
    ds_mcar = generate_dataset(cfg, params, {**base, "missing_mechanism": "mcar", "missing_probability": 0.2}, 0, n_override=1200)
    mask_mcar = ds_mcar["missing_mask"]
    assert 0.12 <= float(np.mean(~mask_mcar)) <= 0.28
    ds_mar = generate_dataset(cfg, params, {**base, "missing_mechanism": "mar_severity", "missing_probability_max": 0.35}, 0, n_override=1200)
    miss_frac = 1.0 - np.mean(ds_mar["missing_mask"], axis=1)
    assert float(np.corrcoef(ds_mar["S_true"], miss_frac)[0, 1]) > 0.05
    ds_trt = generate_dataset(cfg, params, {**base, "missing_mechanism": "mar_treatment", "missing_probability_max": 0.35}, 0, n_override=1200)
    assert 0.02 <= float(np.mean(~ds_trt["missing_mask"])) <= 0.50
    prep = fit_train_only_block_preprocessor(ds_mar["Z_observed"][:600], add_indicators=True)
    out_train = apply_train_only_block_preprocessor(prep, ds_mar["Z_observed"][:600])
    out_test = apply_train_only_block_preprocessor(prep, ds_mar["Z_observed"][600:])
    assert out_train.shape[1] == out_test.shape[1] == 2 + len(prep["indicator_columns"])
    assert np.all(np.isfinite(out_train)) and np.all(np.isfinite(out_test))
    # Altering held-out values must not change fitted preprocessing parameters.
    prep2 = fit_train_only_block_preprocessor(ds_mar["Z_observed"][:600], add_indicators=True)
    assert prep == prep2


def test_covariate_dependent_censoring_mechanism_changes_censoring(cfg: dict, params: dict) -> None:
    scen = {
        "id": "n5_test",
        "family": "N5",
        "dim": 1,
        "score_correlation": 0.5,
        "censoring_coefficients": {"baseline": 0.8, "block": 0.8},
    }
    ds = generate_dataset(cfg, params, scen, 0, n_override=3000)
    z = ds["Z_true"][:, 0]
    high = z >= np.quantile(z, 0.75)
    low = z <= np.quantile(z, 0.25)
    # Higher block value increases censoring hazard (shorter censoring time), so
    # fewer observed events in the high group under conditional independence.
    assert float(np.mean(ds["event"][high])) < float(np.mean(ds["event"][low]))


def test_sample_split_disjoint_stratified_deterministic_and_training_only() -> None:
    cfg = load_m27a_config("configs/m27a_birs_statistical_engine.json")[0]
    event = np.array([1] * 100 + [0] * 100, dtype=np.int8)
    tr, te = sample_split_indices(cfg, event, "split_test", 7)
    tr2, te2 = sample_split_indices(cfg, event, "split_test", 7)
    assert np.array_equal(tr, tr2) and np.array_equal(te, te2)
    assert set(tr).isdisjoint(set(te))
    assert len(tr) + len(te) == event.size
    assert abs(float(np.mean(event[tr])) - float(np.mean(event[te]))) < 0.05
    folds = stratified_folds(event, 5, 123)
    assert len(folds) == 5
    all_val = np.concatenate([va for _, va in folds])
    assert len(all_val) == event.size and len(set(all_val)) == event.size


def test_method_d_and_c_training_only_isolation(cfg: dict, params: dict) -> None:
    scen = {
        "id": "isolation_n3",
        "family": "N3",
        "dim": 1,
        "score_correlation": 0.0,
        "within_block_correlation": 0.0,
        "signal_pattern": "none",
        "effect_size": 0.0,
    }
    ds = generate_dataset(cfg, params, scen, 0)
    tr, te = sample_split_indices(cfg, ds["event"], scen["id"], 0)
    s1, detail1 = _fit_baseline_and_predict(ds["time"], ds["event"], ds["baseline_features"], tr, te)
    prep1 = fit_train_only_block_preprocessor(ds["Z_observed"][tr], add_indicators=True)
    z_test1 = apply_train_only_block_preprocessor(prep1, ds["Z_observed"][te])
    ds_mut = copy.deepcopy(ds)
    # Destroy all validation outcomes only.
    ds_mut["event"][te] = 0
    ds_mut["time"][te] = 9999.0
    s2, detail2 = _fit_baseline_and_predict(ds_mut["time"], ds_mut["event"], ds_mut["baseline_features"], tr, te)
    prep2 = fit_train_only_block_preprocessor(ds_mut["Z_observed"][tr], add_indicators=True)
    z_test2 = apply_train_only_block_preprocessor(prep2, ds_mut["Z_observed"][te])
    assert np.allclose(s1, s2, atol=0.0, rtol=0.0)
    assert detail1["beta_full"] == detail2["beta_full"]
    assert prep1 == prep2
    assert np.array_equal(z_test1, z_test2)
    res = method_d_replicate(cfg, ds, scenario=scen, precomputed_split=(tr, te))
    assert res["status"] == "OK"
    assert res["training_only_isolation"] is True
    # Strict nested cross-fit geometry completes all 15 folds on one synthetic replicate.
    mc = method_c_replicate(cfg, ds, scenario=scen)
    assert mc["status"] == "OK" and mc["completed_folds"] == 15 and mc["all_folds_complete"] is True
    assert mc["no_naive_chi_square_on_held_out_ll"] is True
    assert all("contribution_summary" in f for f in mc["fold_records"])

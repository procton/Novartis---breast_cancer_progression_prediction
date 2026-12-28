from __future__ import annotations

import copy
import json
import math
import tempfile
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from novartis_pfs.m26.config import (
    AXIS_NAMES,
    COMPACT_RAW_COLUMNS,
    LAMBDA_BETA,
    LAMBDA_GAMMA,
    M26_CONFIG_FILE_SHA256,
    M26_CONFIG_PATH,
    PANEL_IDS,
    experiment_fingerprint,
    load_m26_config,
)
from novartis_pfs.m26.exposure import (
    M26ExposureError,
    build_piecewise_data,
    check_interval_event_support,
)
from novartis_pfs.m26.hazards import (
    CONTRAST_BASIS,
    AxisPreprocessor,
    M26HazardError,
    extract_axis_raw_values,
    fit_piecewise_exponential,
    piecewise_objective_gradient,
    verify_contrast_basis,
)
from novartis_pfs.m26.pairwise import (
    M26PairwiseError,
    interval_start_survival,
    negative_rmst_score,
    pair_component_matrix,
    pair_score_against_reference,
    ph_analytic_pair_matrix,
    rmst_exact,
    survival_at_time,
)
from novartis_pfs.m26.store import M26Store, M26StoreError, array_fingerprint
from novartis_pfs.m26.verification import run_numerical_verification

ROOT = Path(__file__).resolve().parents[1]


def _synthetic_piecewise(n: int = 60, seed: int = 11):
    rng = np.random.default_rng(seed)
    tau = np.exp(rng.uniform(np.log(20.0), np.log(1500.0), size=n))
    event = (rng.uniform(size=n) < 0.7).astype(int)
    return build_piecewise_data(tau + 99.0, event), rng


def test_mandatory_numerical_verification_all_checks_pass() -> None:
    report = run_numerical_verification()
    assert report["synthetic_only"] is True
    assert report["all_checks_passed"] is True
    assert report["check_count"] == 28
    assert report["failed_checks"] == []
    checks = report["checks"]
    assert checks["04_analytical_gradient_finite_difference"]["max_scale_aware_error"] <= 1e-6
    assert checks["08_ph_analytic_identity"]["max_abs_general_vs_tanh"] <= 1e-10
    assert checks["09_pairwise_antisymmetry"]["max_abs_antisymmetry_error"] <= 1e-10
    assert checks["10_self_comparison_zero"]["max_abs_self_diagonal"] <= 1e-15
    assert checks["14_exact_rmst_vs_quadrature"]["max_abs_error_vs_quad"] <= 1e-10
    assert checks["15_exact_pair_functional_vs_quadrature"]["max_abs_error_infinite_vs_quad"] <= 1e-10
    assert checks["16_infinite_tail_analytic_verification"]["max_abs_tail_closure_error"] <= 1e-10
    assert checks["19_non_crossing_proportional_hazard_examples"]["passed"] is True
    assert checks["20_extreme_numerically_valid_hazards"]["passed"] is True
    extra = report["extra_diagnostics"]
    nc = extra["permuted_time_interaction_negative_control"]
    assert nc["permuted_interaction_eliminated"] is True
    assert nc["used_for_hyperparameter_optimization"] is False
    assert nc["ratio_unpermuted_over_permuted"] > 4.0
    assert extra["monte_carlo_pair_probability"]["abs_error_in_standard_errors"] < 4.0


def test_locked_config_identity_and_mutation_rejection(tmp_path: Path) -> None:
    cfg, sha = load_m26_config(ROOT / M26_CONFIG_PATH)
    assert sha == M26_CONFIG_FILE_SHA256
    assert len(experiment_fingerprint(sha)) == 64
    assert cfg["milestone"] == "M26"
    assert tuple(row["id"] for row in cfg["panel"]) == PANEL_IDS
    assert len(cfg["panel"]) == 11
    assert len(set(PANEL_IDS)) == 11
    assert cfg["ensemble"]["weights"] == {"base": 0.8, "new_normalized": 0.2}
    assert float(cfg["hazard_model"]["objective"]["lambda_beta"]) == LAMBDA_BETA == 0.10
    assert float(cfg["hazard_model"]["objective"]["lambda_gamma"]) == LAMBDA_GAMMA == 0.50
    assert tuple(cfg["feature_representation"]["raw_feature_columns"]) == COMPACT_RAW_COLUMNS
    assert len(COMPACT_RAW_COLUMNS) == 30
    assert cfg["time_partition"]["residual_day_boundaries"] == [266.0, 631.0]
    assert cfg["feature_representation"]["time_interaction_axes"][0]["feature"] == "ecog_worst"
    assert cfg["feature_representation"]["time_interaction_axes"][1]["feature"] == "metastatic_site_count"
    assert all(not x["missingness_indicator_used_as_axis"] for x in cfg["feature_representation"]["time_interaction_axes"])
    # Mutation rejection, including subtle parameter changes and schema/sha mismatch.
    base = json.loads((ROOT / M26_CONFIG_PATH).read_text(encoding="utf-8"))
    mutations = []
    m = copy.deepcopy(base); m["hazard_model"]["objective"]["lambda_beta"] = 0.2; mutations.append(m)
    m = copy.deepcopy(base); m["ensemble"]["weights"]["base"] = 0.9; mutations.append(m)
    m = copy.deepcopy(base); m["panel"] = m["panel"][:-1]; mutations.append(m)
    m = copy.deepcopy(base); m["time_partition"]["residual_day_boundaries"] = [200.0, 631.0]; mutations.append(m)
    m = copy.deepcopy(base); m["authorization"]["cpu_only"] = False; mutations.append(m)
    m = copy.deepcopy(base); m["scenario_protocol"]["unique_effective_frozen_11"] = ["S02_75pct"]; mutations.append(m)
    for idx, mutated in enumerate(mutations):
        p = tmp_path / f"bad_{idx}.json"
        p.write_text(json.dumps(mutated, indent=2, sort_keys=True) + "\n", encoding="utf-8")
        with pytest.raises(Exception):
            load_m26_config(p)
    # Even a schema-valid altered file must fail the locked SHA.
    m = copy.deepcopy(base); m["description"] = str(m["description"]) + " tampered"
    p = tmp_path / "bad_desc.json"
    p.write_text(json.dumps(m, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    with pytest.raises(Exception):
        load_m26_config(p)


def test_interval_exposure_boundary_and_censoring_contracts() -> None:
    data = build_piecewise_data([99.0 + 266.0, 99.0 + 631.0, 99.0 + 100.0, 99.0 + 1000.0], [1, 1, 0, 0])
    assert data.exposures.shape == (4, 3)
    assert np.allclose(data.exposures.sum(axis=1), [266.0, 631.0, 100.0, 1000.0])
    assert np.array_equal(data.interval_events[:, 0], [1, 0, 0, 0])
    assert np.array_equal(data.interval_events[:, 1], [0, 1, 0, 0])
    assert np.array_equal(data.interval_events[:, 2], [0, 0, 0, 0])
    assert [int(x) for x in data.interval_events.sum(axis=0)] == [1, 1, 0]
    with pytest.raises(M26ExposureError):
        build_piecewise_data([99.0], [1])
    with pytest.raises(M26ExposureError):
        build_piecewise_data([105.0], [2])
    with pytest.raises(M26ExposureError):
        build_piecewise_data([105.0], [True])
    support_times = np.concatenate([np.full(20, 150.0), np.full(20, 400.0), np.full(20, 800.0)])
    support_events = np.ones(60, dtype=int)
    support = check_interval_event_support(build_piecewise_data(support_times, support_events))
    assert support["supported"] is True
    assert support["observed_events_per_interval"] == [20, 20, 20]
    unsupported = check_interval_event_support(build_piecewise_data(np.full(25, 110.0), np.ones(25)))
    assert unsupported["supported"] is False and unsupported["failed_intervals"] == [2, 3]


def test_objective_gradient_convexity_and_zero_sum_parameterization() -> None:
    basis = verify_contrast_basis()
    assert basis["passed"] is True
    assert CONTRAST_BASIS.shape == (3, 2)
    theta = np.asarray([[0.4, -0.7], [0.2, 0.3]])
    gamma = CONTRAST_BASIS @ theta.T
    assert np.max(np.abs(gamma.sum(axis=0))) <= 1e-15
    assert abs(float(np.sum(gamma ** 2) - np.sum(theta ** 2))) <= 1e-15
    piecewise, rng = _synthetic_piecewise(48, seed=12)
    X = rng.normal(size=(48, 3)); X = (X - X.mean(axis=0)) / X.std(axis=0)
    z = rng.normal(size=(48, 2)); z = (z - z.mean(axis=0)) / z.std(axis=0)
    params = np.concatenate([[np.log(0.001), np.log(0.001), np.log(0.001)], [0.12, -0.08, 0.04], [0.1, -0.2, 0.05, 0.15]])
    f0, g0 = piecewise_objective_gradient(params, X, z, piecewise, time_varying=True)
    assert np.isfinite(f0) and np.isfinite(g0).all()
    # Central finite-difference gradient verification.
    fd = np.zeros_like(params)
    for j in range(len(params)):
        h = 1e-6 * max(1.0, abs(float(params[j])))
        up = params.copy(); up[j] += h
        dn = params.copy(); dn[j] -= h
        fp, _ = piecewise_objective_gradient(up, X, z, piecewise, time_varying=True)
        fm, _ = piecewise_objective_gradient(dn, X, z, piecewise, time_varying=True)
        fd[j] = (fp - fm) / (2.0 * h)
    scaled = np.max(np.abs(fd - g0) / np.maximum(1.0, np.abs(g0)))
    assert scaled <= 1e-6
    # Convexity along a line.
    other = params + rng.normal(scale=0.02, size=len(params))
    f_other, _ = piecewise_objective_gradient(other, X, z, piecewise, time_varying=True)
    f_mid, _ = piecewise_objective_gradient(0.5 * (params + other), X, z, piecewise, time_varying=True)
    assert f_mid <= 0.5 * (f0 + f_other) + 1e-10
    fit = fit_piecewise_exponential(X, z, piecewise, feature_names=["a", "b", "c"], time_varying=True, model_id="TEST_TV")
    assert fit.diagnostics["convergence_status"] == "converged"
    assert fit.diagnostics["gradient_max_abs"] <= 1e-4
    assert fit.gamma_matrix().shape == (3, 2)
    assert float(np.max(np.abs(fit.gamma_matrix().sum(axis=0)))) <= 1e-10
    assert fit.diagnostics["hessian_rank"] == fit.diagnostics["hessian_dimension"]
    assert np.isfinite(fit.diagnostics["hessian_condition_number"])
    # PH structurally zero gamma.
    fit_ph = fit_piecewise_exponential(X, z, piecewise, feature_names=["a", "b", "c"], time_varying=False, model_id="TEST_PH")
    assert fit_ph.theta_gamma is None
    assert np.all(fit_ph.gamma_matrix() == 0.0)
    assert fit_ph.effective_dimension == 3 + 3


def test_axis_construction_standardization_and_overflow_handling() -> None:
    frame = pd.DataFrame({"ecog_worst": [0.0, 2.0, np.nan, 4.0, 1.0, 3.0]})
    for i, col in enumerate(("metastatic_location_slot_1", "metastatic_location_slot_2", "metastatic_location_slot_3",
                             "metastatic_location_slot_4", "metastatic_location_slot_5", "metastatic_location_slot_6")):
        frame[col] = [1.0, 0.0, 1.0, 1.0, 0.0, 1.0] if i < 2 else [0.0, 1.0, 0.0, 1.0, 0.0, 1.0]
    frame.loc[2, "metastatic_location_slot_1"] = np.nan
    raw, info = extract_axis_raw_values(frame)
    assert raw.shape == (6, 2)
    assert np.isnan(raw[2, 1]) and np.isnan(raw[2, 0])
    assert np.allclose(raw[0], [0.0, 2.0])
    pre = AxisPreprocessor.fit(raw)
    desc = pre.describe()
    assert list(desc["axis_names"]) == list(AXIS_NAMES)
    assert desc["missingness_indicator_used_as_axis"] is False
    z = pre.transform(raw)
    assert np.isfinite(z).all()
    assert abs(float(np.mean(z[:, 0]))) < 1e-12
    assert abs(float(np.std(z[:, 0], ddof=0)) - 1.0) < 1e-12
    # Training-only transform: validation batch composition and extra NaNs do not alter fitted state.
    desc_before = json.dumps(pre.describe(), sort_keys=True)
    z_extra = pre.transform(np.asarray([[np.nan, np.nan], [0.0, 2.0]]))
    assert np.isfinite(z_extra).all()
    assert json.dumps(pre.describe(), sort_keys=True) == desc_before
    # Overflow fail-loudly, no silent clipping.
    data, rng = _synthetic_piecewise(30, seed=15)
    X = rng.normal(size=(30, 1))
    zaxis = rng.normal(size=(30, 2))
    fit = fit_piecewise_exponential(X, zaxis, data, feature_names=["a"], time_varying=False, model_id="OVF")
    huge_beta_threshold = math.log(np.finfo(np.float64).max) + 100.0
    # Construct a synthetic param vector directly to invoke overflow handling.
    huge = np.asarray([huge_beta_threshold, 0.0, 0.0, 0.0])
    with pytest.raises(M26HazardError):
        piecewise_objective_gradient(huge, np.ones((30, 1)), zaxis, data, time_varying=False)
    # Extreme but valid hazard matrix remains finite, bounded and antisymmetric.
    lam_ext = np.asarray([[0.0, 0.0, 0.0], [1e-12, 0.0, 0.0], [1e3, 5e2, 1e2]])
    D = pair_component_matrix(lam_ext, lam_ext)
    assert np.isfinite(D).all() and np.max(np.abs(D)) <= 1.0 + 1e-12
    assert np.max(np.abs(D + D.T)) <= 1e-12
    assert np.max(np.abs(np.diag(D))) <= 1e-15


def test_pairwise_ph_identity_rmst_and_store_tamper() -> None:
    lp_q = np.asarray([-1.0, 0.2, 1.1, -0.3])
    lp_r = np.asarray([-0.8, 0.0, 0.7, 1.3, -0.2])
    base = np.asarray([0.0012, 0.0008, 0.0011])
    lam_q = np.exp(np.log(base)[None, :] + lp_q[:, None])
    lam_r = np.exp(np.log(base)[None, :] + lp_r[:, None])
    D = pair_component_matrix(lam_q, lam_r)
    A = ph_analytic_pair_matrix(lp_q, lp_r)
    assert np.max(np.abs(D - A)) <= 1e-10
    assert np.max(np.abs(D + pair_component_matrix(lam_r, lam_q).T)) <= 1e-10
    assert np.max(np.abs(np.diag(pair_component_matrix(lam_q, lam_q)))) <= 1e-15
    scores, _ = pair_score_against_reference(lam_q, lam_r)
    assert scores.shape == (4,)
    assert np.all((scores >= -1.0 - 1e-12) & (scores <= 1.0 + 1e-12))
    # Monotone in linear predictor after averaging against a fixed reference.
    order = np.argsort(lp_q)
    assert np.all(np.diff(scores[order]) >= -1e-15)
    # RMST exact and zero-rate limit.
    zero = np.asarray([[0.0, 0.0, 0.0]])
    assert abs(float(rmst_exact(zero, 631.0)[0]) - 631.0) <= 1e-12
    assert abs(float(negative_rmst_score(zero, 631.0)[0]) + 631.0) <= 1e-12
    full_surv = interval_start_survival(lam_q)
    assert np.all(full_surv[:, 0] == 1.0)
    surv_seq = np.vstack([survival_at_time(lam_q[:1], t) for t in (0.0, 100.0, 266.0, 500.0, 631.0, 1000.0)])
    assert np.all(np.diff(surv_seq, axis=0) <= 1e-12)
    # Store roundtrip and tamper rejection.
    with tempfile.TemporaryDirectory(prefix="m26_store_") as tmp:
        store = M26Store(tmp, config_sha="cfg", fingerprint="fp", impl_sha="impl")
        payload = {
            "split_fingerprint": "split",
            "train_membership_sha256": "train",
            "val_membership_sha256": "val",
            "prediction": [0.1, 0.2, 0.3],
            "array_fp": array_fingerprint([0.1, 0.2, 0.3]),
        }
        store.save_fold((2027, 0), payload)
        loaded = store.load_fold((2027, 0), split_fingerprint="split", train_membership_sha256="train", val_membership_sha256="val")
        assert loaded is not None and loaded["array_fp"] == payload["array_fp"]
        p = store.fold_path((2027, 0))
        raw = json.loads(p.read_text(encoding="utf-8"))
        raw["prediction"][0] = 0.9
        p.write_text(json.dumps(raw), encoding="utf-8")
        with pytest.raises(M26StoreError):
            store.load_fold((2027, 0), split_fingerprint="split", train_membership_sha256="train", val_membership_sha256="val")

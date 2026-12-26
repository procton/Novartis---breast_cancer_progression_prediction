"""M19B residual objectives, numerical stability and structural fallback tests."""

from __future__ import annotations

import math
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest
from scipy.special import expit

from novartis_pfs.m19.config import (
    CORRECTION_CAP,
    LINEAR_LAMBDA,
    NEGATIVE_CONTROL_PERMUTATION_SEED,
    RESIDUAL_TAU,
    XGB_BASE_SCORE,
    XGB_NUM_BOOST_ROUND,
)
from novartis_pfs.m19.features import (
    ResidualFeaturePreprocessor,
    prior_modalities_available,
    toxicity_modality_available,
)
from novartis_pfs.m19.objectives import (
    M19ObjectiveError,
    ResidualObjectiveData,
    build_inner_group_objective_data,
    center_and_cap,
    fit_linear_residual,
    fit_xgboost_residual,
    linear_residual_objective,
    locked_xgboost_params,
    make_xgboost_custom_objective,
    permutation_within_groups,
)
from novartis_pfs.m19.residual import apply_residual_correction
from novartis_pfs.m19.store import M19CheckpointError, M19Store
from novartis_pfs.m19.verification import run_stage_b0_verification

ROOT = Path(__file__).resolve().parents[1]


def _small_data() -> ResidualObjectiveData:
    n = 12
    r = np.linspace(0.1, 0.9, n)
    events = np.asarray([1, 1, 0, 1, 0, 0] * 2, dtype=int)
    times = np.asarray([10.0, 12.0, 15.0, 20.0, 25.0, 30.0] * 2, dtype=float)
    groups = np.repeat([0, 1, 2], 4)
    return build_inner_group_objective_data(
        r=r, event=events, time=times, inner_group=groups, tau=RESIDUAL_TAU
    )


def test_stage_b0_verification_all_22_checks_pass() -> None:
    report = run_stage_b0_verification(repo_root=ROOT)
    assert report["checks_total"] == 22
    assert report["checks_failed"] == 0
    assert report["checks_passed"] == 22
    assert report["all_checks_passed"] is True
    assert report["failed_checks"] == []
    assert report["synthetic_only"] is True and report["no_real_outcomes_used"] is True
    # Cross-check against committed report evidence.
    committed = __import__("json").loads(
        (ROOT / "reports/m19b_objective_verification.json").read_text(encoding="utf-8")
    )
    assert committed["all_checks_passed"] is True
    assert committed["checks_total"] == 22
    assert committed["checks_passed"] == 22
    assert committed["checks"]["09_analytic_gradients_vs_independent_brute_force_pairs"]["max_abs_diff"] < 1e-11
    assert committed["checks"]["04_nonlinear_objective_gradients_and_diagonal_hessians"]["hessian_positive_all"] is True


def test_official_comparable_pair_semantics_and_ties() -> None:
    from novartis_pfs.modeling.m6_models import build_comparable_pairs

    events = np.asarray([1, 1, 0, 1, 0, 1, 0, 0], dtype=int)
    times = np.asarray([10.0, 10.0, 10.0, 20.0, 15.0, 25.0, 30.0, 5.0], dtype=float)
    a, b = build_comparable_pairs(events, times)
    pairs = set(zip(a.tolist(), b.tolist()))
    brute = {
        (i, j)
        for i in range(len(events))
        for j in range(len(events))
        if events[i] == 1
        and (
            (events[j] == 1 and times[j] > times[i])
            or (events[j] == 0 and times[j] >= times[i])
        )
    }
    assert pairs == brute
    assert (0, 1) not in pairs  # event-event tie excluded
    assert (0, 2) in pairs and (1, 2) in pairs  # event-censored same-time comparable
    assert all(events[i] == 1 for i, _ in pairs)  # censored first index never comparable
    assert all(not (events[i] == 0 and events[j] == 0) for i, j in pairs)


def test_equal_inner_fold_objective_weighting_and_linear_gradient() -> None:
    data = _small_data()
    assert data.group_pair_counts[0] > 0 and data.group_pair_counts[1] > 0
    # Group weight sums all equal 1/3.
    groups = np.repeat([0, 1, 2], 4)
    for g in (0, 1, 2):
        mask = groups[data.pairs_i] == g
        assert abs(float(data.pair_weights[mask].sum()) - 1.0 / 3.0) < 1e-12
    rng = np.random.default_rng(123)
    Z = rng.normal(size=(12, 3))
    beta = rng.normal(size=3) * 0.1
    j, grad, g = linear_residual_objective(beta, Z, data, lam=LINEAR_LAMBDA)
    assert math.isfinite(j) and np.isfinite(grad).all()
    eps = 1e-6
    fd = np.zeros(3)
    for k in range(3):
        bp, bm = beta.copy(), beta.copy()
        bp[k] += eps
        bm[k] -= eps
        jp, _, _ = linear_residual_objective(bp, Z, data, lam=LINEAR_LAMBDA)
        jm, _, _ = linear_residual_objective(bm, Z, data, lam=LINEAR_LAMBDA)
        fd[k] = (jp - jm) / (2 * eps)
    assert np.max(np.abs(fd - grad)) < 1e-6
    assert np.array_equal(g, Z @ beta)
    # Fit recovers a stable convex optimum and is deterministic.
    fit1 = fit_linear_residual(Z, data, lam=LINEAR_LAMBDA)
    fit2 = fit_linear_residual(Z, data, lam=LINEAR_LAMBDA)
    assert fit1["optimizer"]["converged"] is True
    assert np.array_equal(fit1["beta"], fit2["beta"])
    assert fit1["gradient_max_abs"] <= 1e-5


def test_correction_sign_constant_offset_and_cap() -> None:
    n_groups = 3
    r = np.full(6, 0.5)
    events = np.tile([1, 0], n_groups)
    times = np.tile([10.0, 20.0], n_groups)
    groups = np.repeat(np.arange(3), 2)
    data = build_inner_group_objective_data(r=r, event=events, time=times, inner_group=groups)
    Z = np.tile([1.0, -1.0], n_groups).reshape(-1, 1)
    fit = fit_linear_residual(Z, data, lam=LINEAR_LAMBDA)
    assert fit["beta"][0] > 0.0
    g = (Z @ fit["beta"]).reshape(-1)
    assert np.all(g[0::2] > g[1::2])
    assert data.loss_only(g) < data.loss_only(np.zeros(6))
    # Constant offset invariance of objective.
    loss0, grad0, _ = data.patient_grad_hess(g, need_hess=False)
    loss1, grad1, _ = data.patient_grad_hess(g + 0.41, need_hess=False)
    assert abs(loss0 - loss1) < 1e-12 and np.max(np.abs(grad0 - grad1)) < 1e-12
    # Cap enforcement.
    capped, centered = center_and_cap(np.asarray([10.0, -10.0, 0.02]), center_mean=0.0, cap=CORRECTION_CAP)
    assert capped.tolist() == [CORRECTION_CAP, -CORRECTION_CAP, 0.02]
    assert centered.tolist() == [10.0, -10.0, 0.02]


def test_xgboost_custom_objective_raw_margin_scaling_and_zero_tree() -> None:
    data = _small_data()
    rng = np.random.default_rng(777)
    Z = rng.normal(size=(12, 3))
    xfit = fit_xgboost_residual(Z, data, num_boost_round=5)
    assert xfit["num_boost_round"] == 5
    assert xfit["base_margin_used"] is False
    assert xfit["raw_margin_output"] is True
    assert xfit["initial_prediction_max_abs"] == 0.0
    assert xfit["outer_patient_count_scale"] == 12
    assert abs(xfit["train_objective_uncapped"] - data.loss_only(xfit["g_raw"])) < 1e-12
    # Raw prediction function equals stored training correction on training rows.
    assert np.max(np.abs(xfit["predict_raw"](Z) - xfit["g_raw"])) < 1e-12
    # Custom objective returns scaled normalized gradient/hessian.
    obj = make_xgboost_custom_objective(data, outer_patient_count_scale=12)
    g_test = rng.normal(scale=0.05, size=12)
    gx, hx = obj(g_test)
    _l, gn, hn = data.patient_grad_hess(g_test, need_hess=True)
    assert np.max(np.abs(gx - gn * 12)) < 1e-12
    assert np.max(np.abs(hx - hn * 12)) < 1e-12
    assert np.all(hx >= 0.0) and np.any(hx > 0.0)
    params = locked_xgboost_params()
    assert params["max_depth"] == 2 and params["eta"] == 0.03
    assert params["base_score"] == XGB_BASE_SCORE and params["device"] == "cpu"
    assert XGB_NUM_BOOST_ROUND == 40


def test_structural_absence_exact_fallback_and_preprocessing_isolation() -> None:
    cols = ["CTCCOUNT", "SAECOUNT", "AEACNRIB", "CTCSOC_1", "CTCHLG_1", "SAESOC_1", "SAEHLG_1"]
    blank = pd.DataFrame([[""] * 7, [" "] * 7], columns=cols)
    zero = pd.DataFrame([["0"] * 7, ["0"] * 7], columns=cols)
    positive = pd.DataFrame([["0"] * 7, ["2"] + ["0"] * 6], columns=cols)
    assert toxicity_modality_available(blank) is False
    assert toxicity_modality_available(zero) is True
    assert toxicity_modality_available(positive) is True
    assert toxicity_modality_available(pd.DataFrame([["1"]], columns=["OTHER"])) is False
    assert prior_modalities_available(SimpleNamespace(supplementary_sources={})) is False
    assert prior_modalities_available(
        SimpleNamespace(supplementary_sources={"PriorMED": pd.DataFrame(), "PriorRAD": pd.DataFrame()})
    ) is False
    assert prior_modalities_available(
        SimpleNamespace(supplementary_sources={"PriorMED": pd.DataFrame({"USUBJID": ["a"]})})
    ) is True
    # Preprocess training-only and median imputation.
    train = pd.DataFrame(
        {"x": [1.0, 2.0, np.nan, 4.0, 5.0, 6.0], "const": [1.0] * 6, "low": [np.nan] * 5 + [2.0]}
    )
    pre = ResidualFeaturePreprocessor(raw_columns=("x", "const", "low"), min_support=2).fit(train)
    assert pre.kept_columns == ("x",)
    assert "const" in pre.dropped and "low" in pre.dropped
    snapshot = (dict(pre.medians), dict(pre.means), dict(pre.scales))
    q = pre.transform(pd.DataFrame({"x": [np.nan, 100.0]}))
    assert snapshot == (dict(pre.medians), dict(pre.means), dict(pre.scales))
    assert abs(float(q.iloc[0, 0]) - (pre.medians["x"] - pre.means["x"]) / pre.scales["x"]) < 1e-12
    # Structural fallback preserves K03 bit-for-bit and caps are not clipped to unit interval.
    rng = np.random.default_rng(999)
    train_z = pd.DataFrame(rng.normal(size=(30, 2)), columns=["a", "b"])
    pre2 = ResidualFeaturePreprocessor(raw_columns=("a", "b")).fit(train_z)
    model = {
        "preprocessor": pre2,
        "correction_effective": "linear",
        "beta": np.asarray([100.0, -100.0]),
        "center_mean": 0.0,
        "cap": CORRECTION_CAP,
    }
    query = pd.DataFrame(rng.normal(size=(4, 2)), columns=["a", "b"])
    k03 = np.asarray([0.01, 0.5, 0.9, 0.99])
    out_abs = apply_residual_correction(model, raw_query_z=query, k03_risk=k03, required_modality_available=False)
    assert np.array_equal(out_abs["final_risk"], k03)
    assert np.all(out_abs["correction_final"] == 0.0)
    assert out_abs["structural_fallback_zero_correction"] is True
    out_av = apply_residual_correction(model, raw_query_z=query, k03_risk=k03, required_modality_available=True)
    assert np.max(out_av["final_risk"]) == 1.04
    assert np.min(out_av["final_risk"]) == -0.04
    assert np.all(np.abs(out_av["correction_final"]) <= CORRECTION_CAP + 1e-15)


def test_negative_control_permutation_and_checkpoint_tamper(tmp_path: Path) -> None:
    n = 12
    frame = pd.DataFrame({"f0": np.arange(n, dtype=float), "f1": np.arange(n, dtype=float) * 7.0 + 3.0})
    groups = np.repeat([0, 1, 2], 4)
    p1, m1 = permutation_within_groups(frame, groups, seed=NEGATIVE_CONTROL_PERMUTATION_SEED)
    p2, m2 = permutation_within_groups(frame, groups, seed=NEGATIVE_CONTROL_PERMUTATION_SEED)
    assert p1.equals(p2) and m1 == m2
    assert m1["seed"] == 19041 and m1["feature_count"] == 2
    # Complete row-block coherence within groups.
    for out_idx in range(n):
        row = p1.iloc[out_idx].to_numpy()
        matches = [j for j in range(n) if groups[j] == groups[out_idx] and np.array_equal(frame.iloc[j].to_numpy(), row)]
        assert len(matches) >= 1
    # Store checksum/identity tamper detection and resume.
    store = M19Store(tmp_path, "f" * 64, "c" * 64)
    saved = store.save_m19b((2027, 0), "s" * 64, {"x": 1})
    loaded = store.load_m19b((2027, 0), "s" * 64)
    assert loaded is not None and loaded["checkpoint_sha256"] == saved["checkpoint_sha256"]
    path = store._path("m19b_fold", (2027, 0))  # type: ignore[attr-defined]
    data = __import__("json").loads(path.read_text())
    data["x"] = 2
    path.write_text(__import__("json").dumps(data, sort_keys=True, separators=(",", ":")))
    with pytest.raises(M19CheckpointError):
        store.load_m19b((2027, 0), "s" * 64)
    with pytest.raises(M19CheckpointError):
        M19Store(tmp_path, "f" * 64, "d" * 64)

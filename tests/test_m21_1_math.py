from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from novartis_pfs.m21_1.config import load_m21_1_config
from novartis_pfs.m21_1.math_core import (
    M21_1MathError,
    build_projection_transform,
    duplicate_audit,
    fit_qr_generalized_transform,
    fit_svd_compression,
    pairwise_loss_gradient,
)
from novartis_pfs.m21_1.verification import _make_multiplicity_matrix, _make_ranker_fixture, run_synthetic_verification

ROOT = Path(__file__).resolve().parents[1]


def test_synthetic_verification_passes_all_predeclared_checks() -> None:
    cfg, _ = load_m21_1_config(ROOT / "configs/m21_1_regularization_decomposition.json")
    report = run_synthetic_verification(cfg)
    assert report["all_checks_passed"] is True
    assert report["check_count"] == 33
    for name, rec in report["checks"].items():
        assert rec["passed"] is True, name
    for key in (
        "duplicate_multiplicity_2_3_5_historical_counter_vs_unordered_pairs",
        "synthetic_signed_classes_contain_multiplicity_3_4_5_signed_negatives_and_canonical_prefers_x",
        "projection_orthogonality_and_rank_decomposition_identity",
        "r03_matches_direct_multiplicity_adjusted_ridge_high_precision",
        "r04_svd_rank_compression_matches_r01_raw_prediction_and_objective",
        "r05_qr_generalized_ridge_matches_r01_raw_prediction_beta_and_objective",
        "r06_residual_categorical_maps_to_original_space_and_preserves_scale",
        "r07_projected_geometry_matches_direct_generalized_penalty_on_X",
        "duplicate_penalty_identity_signed_multiplicity_2_3_5_effective_lambda_over_m",
        "analytical_gradient_finite_difference_discrepancy_le_1e-6",
        "positive_definite_penalty_enforced_reject_non_spd",
        "nonfinite_input_rejection_fail_closed",
        "zero_residual_handling_discards_all_residual_directions",
        "constant_column_handling_dropped_without_nonfinite_standardization",
        "rank_cutoff_behavior_retains_above_and_drops_below_predeclared_tolerance",
        "fitted_state_immutability_and_serialization_reload_parity",
    ):
        assert key in report["checks"], key


def test_duplicate_counting_conventions_and_signed_equivalence() -> None:
    M = _make_multiplicity_matrix()
    names = [f"m{i}" for i in range(M.shape[1])]
    d = duplicate_audit(
        M, names, x_count=3,
        numerical_identity_abs_tol=1e-12,
        signed_equivalence_abs_tol=1e-12,
    )
    b = d["byte_identical"]
    s = d["signed_equivalence"]
    assert b["historical_repeated_column_counter"] == 7
    assert b["redundant_columns"] == 7
    assert b["duplicate_equivalence_classes"] == 3
    assert b["unordered_duplicate_pairs"] == 14
    assert b["max_group_multiplicity"] == 5
    assert s["redundant_columns"] == 7 and s["unordered_pairs"] == 14
    assert s["max_group_multiplicity"] == 5
    # Signed fixture classes have size 3,4,5 and negatives; canonical prefers X.
    fx = _make_ranker_fixture()
    d2 = duplicate_audit(
        fx["W"], fx["W_names"], x_count=fx["X"].shape[1],
        numerical_identity_abs_tol=1e-12, signed_equivalence_abs_tol=1e-12,
    )
    multi = d2["signed_equivalence"]["non_singleton_classes"]
    assert sorted(c["multiplicity"] for c in multi) == [3, 4, 5]
    assert d2["signed_equivalence"]["redundant_columns"] == 9
    assert d2["signed_equivalence"]["unordered_pairs"] == 19
    assert d2["signed_equivalence"]["exact_negative_unordered_pairs"] >= 4
    assert any(c["negative_relative_sign_count"] > 0 for c in multi)


def test_projection_compression_and_penalty_fail_closed() -> None:
    fx = _make_ranker_fixture()
    X, Z, W = fx["X"], fx["Z"], fx["W"]
    proj, stats = build_projection_transform(X, Z, rank_abs_tol=1e-10, rank_rel_tol=1e-10)
    assert stats["rank_w"] == stats["rank_x"] + stats["rank_z_residual"]
    assert stats["orthogonality_XT_Zresidual_max_abs"] <= 1e-8
    Zquery = np.random.default_rng(19).normal(size=(len(fx["Xv"]), fx["Z"].shape[1]))
    Qzero = proj.residual_coordinates(fx["Xv"], Zquery)
    assert stats["rank_z_residual"] > 0 and Qzero.shape == (len(fx["Xv"]), stats["rank_z_residual"])
    svd_t, svd_s = fit_svd_compression(W, rank_abs_tol=1e-10, rank_rel_tol=1e-10)
    assert svd_s["reconstruction_max_abs_error"] <= 1e-10
    qr_t, qr_s = fit_qr_generalized_transform(W, rank_abs_tol=1e-10, rank_rel_tol=1e-10)
    assert qr_t.penalty_min_eigenvalue > 0.0 and qr_s["qr_reconstruction_max_abs_error"] <= 1e-8
    # Reload parity
    assert np.max(np.abs(type(proj).from_state(proj.state_dict()).residual_coordinates(X, Z) - proj.residual_coordinates(X, Z))) <= 1e-12
    assert np.max(np.abs(type(svd_t).from_state(svd_t.state_dict()).transform(W) - svd_t.transform(W))) <= 1e-12
    theta = np.linspace(0.01, 0.02, qr_t.rank)
    assert np.max(np.abs(type(qr_t).from_state(qr_t.state_dict()).predict_from_thetal(theta, W) - qr_t.predict_from_thetal(theta, W))) <= 1e-12
    # Non-SPD generalized penalty matrix rejected directly by normal equations utility.
    with pytest.raises(M21_1MathError):
        build_projection_transform(np.array([[1.0, np.nan], [2.0, 3.0]]), np.ones((2, 1)), rank_abs_tol=1e-10, rank_rel_tol=1e-10)
    # Gradient discrepancy bounded.
    w = np.linspace(-0.02, 0.03, 10)
    a = np.arange(0, 30)
    b = np.arange(1, 31)
    M = np.random.default_rng(5).normal(size=(31, 10))
    Q = np.eye(10) * 0.8
    loss, grad = pairwise_loss_gradient(M, w, a, b, Q)
    eps = 1e-6
    err = 0.0
    for j in range(10):
        wp = w.copy(); wp[j] += eps
        wm = w.copy(); wm[j] -= eps
        lp, _ = pairwise_loss_gradient(M, wp, a, b, Q)
        lm, _ = pairwise_loss_gradient(M, wm, a, b, Q)
        err = max(err, abs((lp - lm) / (2 * eps) - grad[j]))
    assert np.isfinite(loss) and err <= 1e-6

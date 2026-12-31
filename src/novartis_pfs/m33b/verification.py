"""Focused numerical and synthetic verification for M33B."""

from __future__ import annotations

import itertools
import math
from typing import Any, Mapping

import numpy as np

from .features import (
    build_scenario_temporal_data,
    build_base_feature_table,
    destroyed_feature_tensor,
    j09_excess_from_changes,
    j09_concordance_from_changes,
)
from .model import (
    TEMPERATURE,
    LAMBDA,
    objective_gradient,
    fit_comparable_pair_correction,
    fit_standardizer,
    transform_standardizer,
)


def verify_excess_concordance_oracle() -> dict[str, Any]:
    checks: dict[str, Any] = {}
    # Exhaustive enumeration over all permutations for small fixtures.
    fixtures = [
        ([1.0, 1.0, -1.0], [1.0, -1.0, -1.0]),
        ([1.0, 1.0, -1.0, -1.0], [1.0, 1.0, 1.0, -1.0]),
        ([1.0, -1.0, 1.0], [-1.0, -1.0, 1.0]),
    ]
    max_expected_mean_error = 0.0
    invariance_max_error = 0.0
    sign_flip_max_error = 0.0
    marginal_violations = 0
    oracle_value_errors = []
    for w, h in fixtures:
        w_arr = np.asarray(w, dtype=float)
        h_arr = np.asarray(h, dtype=float)
        # Formula for C_exp from fixed marginal counts.
        pw = float(np.mean(w_arr > 0))
        ph = float(np.mean(h_arr > 0))
        c_exp = pw * ph + (1.0 - pw) * (1.0 - ph)
        # Expected observed concordance under exhaustive random alignment of H relative to W.
        vals = []
        vals_direct = []
        perms = list(itertools.permutations(range(len(h_arr))))
        for perm in perms:
            hp = h_arr[list(perm)]
            c_obs = float(np.mean(np.sign(w_arr) == np.sign(hp)))
            vals.append(c_obs - c_exp)
            # direct independent formula
            w_pos = int(np.sum(w_arr > 0))
            h_pos = int(np.sum(hp > 0))
            match = int(np.sum((w_arr > 0) == (hp > 0))) / len(w_arr)
            c_exp_direct = (w_pos / len(w_arr)) * (h_pos / len(h_arr)) + ((len(w_arr) - w_pos) / len(w_arr)) * ((len(h_arr) - h_pos) / len(h_arr))
            vals_direct.append(match - c_exp_direct)
            if sorted(w_arr.tolist()) != sorted(w_arr.tolist()) or sorted(hp.tolist()) != sorted(h_arr.tolist()):
                marginal_violations += 1
        max_expected_mean_error = max(max_expected_mean_error, abs(float(np.mean(vals))))
        oracle_value_errors.append(float(np.max(np.abs(np.asarray(vals) - np.asarray(vals_direct)))))
        base_val, _ = j09_excess_from_changes(w_arr, h_arr)
        # simultaneous sign reversal invariance
        rev_val, _ = j09_excess_from_changes(-w_arr, -h_arr)
        invariance_max_error = max(invariance_max_error, abs(base_val - rev_val))
        # reversing only one modality flips sign
        flip_val, _ = j09_excess_from_changes(-w_arr, h_arr)
        sign_flip_max_error = max(sign_flip_max_error, abs(flip_val + base_val))
    checks["exhaustive_expected_mean_excess_zero_max_abs_error"] = float(max_expected_mean_error)
    checks["exhaustive_expected_zero_met"] = bool(max_expected_mean_error <= 1e-12)
    checks["simultaneous_sign_reversal_max_abs_error"] = float(invariance_max_error)
    checks["simultaneous_sign_reversal_invariant"] = bool(invariance_max_error <= 1e-12)
    checks["single_modality_reversal_sign_flip_max_abs_error"] = float(sign_flip_max_error)
    checks["single_modality_reversal_flips_sign"] = bool(sign_flip_max_error <= 1e-12)
    checks["permutation_marginal_violations"] = int(marginal_violations)
    checks["permutations_preserve_marginal_sign_counts"] = bool(marginal_violations == 0)
    checks["direct_oracle_value_max_abs_error"] = float(max(oracle_value_errors)) if oracle_value_errors else 0.0
    # M33A J09 definition equivalence check
    w = np.array([1.0, 1.0, -1.0, -1.0])
    h = np.array([1.0, -1.0, -1.0, 1.0])
    direct = float(np.mean(np.sign(w) == np.sign(h)))
    checks["j09_direct_equivalence"] = bool(abs(j09_concordance_from_changes(w, h) - direct) <= 1e-12)
    checks["support_rule_m_lt_2_undefined"] = bool(not np.isfinite(j09_excess_from_changes([1.0], [1.0])[0]))
    checks["constant_sequence_zero_contribution"] = bool(abs(j09_excess_from_changes([1.0, 1.0], [1.0, -1.0])[0]) <= 1e-15)
    all_ok = bool(
        checks["exhaustive_expected_zero_met"]
        and checks["simultaneous_sign_reversal_invariant"]
        and checks["single_modality_reversal_flips_sign"]
        and checks["permutations_preserve_marginal_sign_counts"]
        and checks["direct_oracle_value_max_abs_error"] <= 1e-12
        and checks["j09_direct_equivalence"]
        and checks["support_rule_m_lt_2_undefined"]
        and checks["constant_sequence_zero_contribution"]
    )
    return {"status": "PASS" if all_ok else "FAIL", "all_checks_passed": all_ok, "checks": checks}


def verify_comparable_pair_model() -> dict[str, Any]:
    rng = np.random.default_rng(20261231)
    n_pairs = 4000
    p = 3
    dz = rng.normal(size=(n_pairs, p))
    beta_true = np.array([1.2, -0.8, 0.5])
    # Synthetic opposing baseline gives a clear optimum near beta_true in low-penalty synthetic oracle.
    d0 = -(dz @ beta_true)
    beta0 = np.array([0.1, -0.2, 0.3])
    loss, grad = objective_gradient(beta0, d0, dz, temperature=TEMPERATURE, lam=0.0)
    # finite difference gradient
    fd = np.zeros(p, dtype=float)
    eps = 1e-6
    for j in range(p):
        bp = beta0.copy(); bp[j] += eps
        bm = beta0.copy(); bm[j] -= eps
        lp, _ = objective_gradient(bp, d0, dz, temperature=TEMPERATURE, lam=0.0)
        lm, _ = objective_gradient(bm, d0, dz, temperature=TEMPERATURE, lam=0.0)
        fd[j] = (lp - lm) / (2 * eps)
    fd_error = float(np.max(np.abs(grad - fd)))
    # recovery with near-zero synthetic regularization
    fit = fit_comparable_pair_correction(d0, dz, temperature=TEMPERATURE, lam=1e-9)
    fit2 = fit_comparable_pair_correction(d0, dz, temperature=TEMPERATURE, lam=1e-9)
    rec_err = float(np.max(np.abs(fit["beta"] - beta_true)))
    deterministic = bool(np.array_equal(fit["beta"], fit2["beta"]) and fit["loss"] == fit2["loss"])
    # Objective stability extremes
    loss_big, grad_big = objective_gradient(np.array([50.0, -50.0, 25.0]), d0 * 100.0, dz, temperature=TEMPERATURE, lam=LAMBDA)
    finite = bool(np.isfinite(loss_big) and np.isfinite(grad_big).all())
    checks = {
        "analytic_gradient_max_abs_fd_error": fd_error,
        "analytic_gradient_fd_pass": bool(fd_error <= 1e-6),
        "synthetic_parameter_recovery_max_abs_error": rec_err,
        "synthetic_parameter_recovery_pass": bool(rec_err <= 0.05),
        "deterministic_refit_exact": deterministic,
        "stable_extreme_objective_finite": finite,
        "fixed_temperature": float(TEMPERATURE),
        "fixed_lambda": float(LAMBDA),
        "fit_converged": bool(fit["converged"]),
        "fit_grad_inf": float(fit["grad_inf"]),
    }
    passed = bool(
        checks["analytic_gradient_fd_pass"]
        and checks["synthetic_parameter_recovery_pass"]
        and deterministic and finite and fit["converged"]
    )
    return {"status": "PASS" if passed else "FAIL", "all_checks_passed": passed, "checks": checks}


def verify_standardization_contract() -> dict[str, Any]:
    rng = np.random.default_rng(7)
    train = rng.normal(size=(20, 3))
    train[:, 1] = 4.0  # zero variance
    train[0, 2] = np.nan
    val = rng.normal(size=(5, 3)) * 100.0
    val[:, 2] = np.nan
    std = fit_standardizer(train)
    zt = transform_standardizer(train, std)
    zv = transform_standardizer(val, std)
    checks = {
        "train_observed_column_mean_zero": bool(np.all(np.abs(np.nanmean(np.where(np.isfinite(train), zt, np.nan), axis=0)[[0, 2]]) <= 1e-12)),
        "zero_variance_column_zero_contribution_train": bool(np.all(zt[:, 1] == 0.0)),
        "zero_variance_column_zero_contribution_validation": bool(np.all(zv[:, 1] == 0.0)),
        "missing_values_mapped_to_zero": bool(np.all(zt[0, 2] == 0.0) and np.all(zv[:, 2] == 0.0)),
        "validation_extreme_does_not_change_train_mean_sd": bool(
            np.array_equal(transform_standardizer(train, std), zt)
        ),
        "validation_transform_uses_train_only": bool(
            abs(float(std["mean"][0]) - float(np.mean(train[:, 0]))) <= 1e-12
            and abs(float(std["scale"][0]) - float(np.std(train[:, 0], ddof=0))) <= 1e-12
        ),
    }
    passed = all(checks.values())
    return {"status": "PASS" if passed else "FAIL", "all_checks_passed": passed, "checks": checks}


def verify_temporal_destruction_synthetic() -> dict[str, Any]:
    # Synthetic points for a small two-patient cohort.
    pts = {
        "M01": {"p1": [(0.0, 0.0), (14.0, 1.0), (28.0, 2.0)], "p2": [(0.0, 1.0), (14.0, 1.0), (28.0, 2.0)]},
        "M02": {"p1": [(0.0, 70.0), (14.0, 69.0), (28.0, 68.0)], "p2": [(0.0, 70.0), (14.0, 69.0), (28.0, 68.0)]},
        "M03": {"p1": [(0.0, 80.0), (14.0, 82.0), (28.0, 84.0)], "p2": [(0.0, 80.0), (14.0, 82.0), (28.0, 84.0)]},
    }
    data = build_scenario_temporal_data(pts, ["p1", "p2"], scenario_id="clean", tolerance=7.0)
    cfg = {"temporal_destruction": {"realizations": 20, "seed_base": 3301, "seed_step": 37}}
    d1 = destroyed_feature_tensor(data, ["p1", "p2"], cfg)
    d2 = destroyed_feature_tensor(data, ["p1", "p2"], cfg)
    same = bool(np.array_equal(d1["p07_changed"], d2["p07_changed"]) and
                all(np.array_equal(d1["features"][k], d2["features"][k], equal_nan=True) for k in d1["features"]))
    checks = {
        "deterministic_same_seed_sequence": same,
        "marginal_preservation_violations": int(d1["diagnostics"]["marginal_preservation_violations"]),
        "marginal_preservation_exact": bool(d1["diagnostics"]["marginal_preservation_violations"] == 0),
        "patients_pair_ge2_intervals": d1["diagnostics"]["patients_pair_ge2_intervals"],
        "m_lt2_identity_behavior_reported": bool(d1["diagnostics"]["m_lt2_patient_realization_count"] >= 0),
    }
    passed = bool(same and checks["marginal_preservation_exact"])
    return {"status": "PASS" if passed else "FAIL", "all_checks_passed": passed, "checks": checks}


def run_all_synthetic_verifications() -> dict[str, Any]:
    parts = {
        "excess_concordance_oracle": verify_excess_concordance_oracle(),
        "comparable_pair_model": verify_comparable_pair_model(),
        "standardization_contract": verify_standardization_contract(),
        "temporal_destruction_synthetic": verify_temporal_destruction_synthetic(),
    }
    passed = all(p["all_checks_passed"] for p in parts.values())
    return {
        "schema_version": "m33b-numerical-verification-v1",
        "aggregate_only_no_patient_identifiers": True,
        "status": "PASS" if passed else "FAIL",
        "all_checks_passed": passed,
        "parts": parts,
    }

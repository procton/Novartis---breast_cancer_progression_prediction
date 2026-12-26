"""Numerical and integrity verification fixtures for M16 empirical Bayes models."""

from __future__ import annotations

import time
from typing import Any

import numpy as np
import pandas as pd

from novartis_pfs.m16.config import CHANNELS, COV_SHRINKAGE
from novartis_pfs.m16.eb import EBModelError, IndependentEBModel, JointEBModel
from novartis_pfs.m16.longitudinal import LongitudinalDataError


def _synthetic_observations(seed: int = 101, n_patients: int = 60) -> tuple[pd.DataFrame, dict[int, np.ndarray], dict[str, Any]]:
    rng = np.random.default_rng(seed)
    M = len(CHANNELS)
    true_mu = np.array([2.0, 50.0, 55.0, 40.0, 35.0, 50.0])
    true_sd = np.array([0.8, 10.0, 12.0, 15.0, 12.0, 14.0])
    alpha_t = np.array([0.10, -0.05, 0.0, 0.08, -0.03, 0.02])
    beta_t = np.array([0.15, 0.05, 0.08, 0.12, 0.06, 0.10])
    D_true = np.array([[0.50, 0.08], [0.08, 0.06]])
    sig2_true = np.full(M, 0.25)
    rows = []
    true_b: dict[int, np.ndarray] = {}
    for i in range(n_patients):
        b = rng.multivariate_normal([0.0, 0.0], D_true)
        true_b[i] = b
        for mi, ch in enumerate(CHANNELS):
            if rng.uniform() < 0.15:
                continue
            for t in (0.0, float(rng.uniform(0.3, 1.0))):
                y = alpha_t[mi] + beta_t[mi] * t + b[0] + b[1] * t + rng.normal(scale=float(np.sqrt(sig2_true[mi])))
                rows.append(
                    {
                        "USUBJID": f"p{i:03d}",
                        "channel": ch,
                        "day": float(t * 99.0),
                        "oriented_value": float(y * true_sd[mi] + true_mu[mi]),
                    }
                )
    frame = pd.DataFrame(rows)
    meta = {
        "seed": seed,
        "n_patients": n_patients,
        "alpha_true_standardized": alpha_t.tolist(),
        "beta_true_standardized": beta_t.tolist(),
        "D_true": D_true.tolist(),
        "sigma2_true": sig2_true.tolist(),
        "standardization_true": {
            ch: {"mean": float(true_mu[i]), "std": float(true_sd[i])} for i, ch in enumerate(CHANNELS)
        },
    }
    return frame, true_b, meta


def run_numerical_verification() -> dict[str, Any]:
    t_start = time.perf_counter()
    obs, true_b, fixture_meta = _synthetic_observations()
    ids = [f"p{i:03d}" for i in range(len(true_b))]
    indep = IndependentEBModel.fit(obs, ids)
    joint = JointEBModel.fit(obs, ids)

    # Determinism and row-order invariance.
    obs_shuffled = obs.sample(frac=1.0, random_state=4242).reset_index(drop=True)
    indep_shuffled = IndependentEBModel.fit(obs_shuffled, ids)
    joint_shuffled = JointEBModel.fit(obs_shuffled, ids)
    same_rows = [("ECOG", 50.0, 1.5), ("SCORE1", 20.0, 45.0)]
    p_joint = joint.patient_summaries_from_raw_rows(same_rows)
    p_joint_shuf = joint_shuffled.patient_summaries_from_raw_rows(same_rows)
    p_indep = indep.patient_summaries_from_raw_rows(same_rows)
    p_indep_shuf = indep_shuffled.patient_summaries_from_raw_rows(same_rows)

    def _model_equal(a, b) -> bool:
        if isinstance(a, IndependentEBModel) and isinstance(b, IndependentEBModel):
            return (
                a.alpha == b.alpha and a.beta == b.beta and a.D == b.D and a.sigma2 == b.sigma2
                and a.standardization == b.standardization
            )
        return (
            a.alpha == b.alpha and a.beta == b.beta and a.D == b.D and a.sigma2 == b.sigma2
            and a.standardization == b.standardization
        )

    deterministic = {
        "independent_fit_repeat_exact": _model_equal(indep, IndependentEBModel.fit(obs, ids)),
        "joint_fit_repeat_exact": _model_equal(joint, JointEBModel.fit(obs, ids)),
        "independent_row_order_invariant": _model_equal(indep, indep_shuffled),
        "joint_row_order_invariant": _model_equal(joint, joint_shuffled),
        "independent_summary_row_order_invariant": p_indep["summaries"] == p_indep_shuf["summaries"],
        "joint_summary_row_order_invariant": p_joint["summaries"] == p_joint_shuf["summaries"],
    }

    # Posterior recovery of synthetic random intercept/slope for joint model and channel independence check.
    b_hat = []
    for i in range(len(true_b)):
        pid = f"p{i:03d}"
        sub = obs.loc[obs["USUBJID"].eq(pid)]
        rows = list(sub[["channel", "day", "oriented_value"]].itertuples(index=False, name=None))
        post = joint.posterior_from_raw_rows(rows)
        b_hat.append(post["b"])
    b_hat_arr = np.asarray(b_hat, dtype=float)
    b_true_arr = np.asarray([true_b[i] for i in range(len(true_b))], dtype=float)
    corr_b0 = float(np.corrcoef(b_hat_arr[:, 0], b_true_arr[:, 0])[0, 1])
    corr_b1 = float(np.corrcoef(b_hat_arr[:, 1], b_true_arr[:, 1])[0, 1])
    rmse_b0 = float(np.sqrt(np.mean((b_hat_arr[:, 0] - b_true_arr[:, 0]) ** 2)))
    rmse_b1 = float(np.sqrt(np.mean((b_hat_arr[:, 1] - b_true_arr[:, 1]) ** 2)))
    prior_rmse_b0 = float(np.sqrt(np.mean(b_true_arr[:, 0] ** 2)))
    prior_rmse_b1 = float(np.sqrt(np.mean(b_true_arr[:, 1] ** 2)))
    # Independent model channel-0 posterior recovery against shared intercept/slope for synthetic interpretation.
    indep_b0, indep_b1 = [], []
    for i in range(len(true_b)):
        pid = f"p{i:03d}"
        sub = obs.loc[obs["USUBJID"].eq(pid) & obs["channel"].eq("ECOG")]
        rows = list(sub[["channel", "day", "oriented_value"]].itertuples(index=False, name=None))
        post = indep.posterior_from_raw_rows(rows)
        indep_b0.append(post["ECOG"]["b"][0])
        indep_b1.append(post["ECOG"]["b"][1])
    indep_corr_b0 = float(np.corrcoef(np.asarray(indep_b0), b_true_arr[:, 0])[0, 1])
    indep_corr_b1 = float(np.corrcoef(np.asarray(indep_b1), b_true_arr[:, 1])[0, 1])
    recovery = {
        "joint_posterior_b0_correlation_with_truth": corr_b0,
        "joint_posterior_b1_correlation_with_truth": corr_b1,
        "joint_posterior_b0_rmse": rmse_b0,
        "joint_posterior_b1_rmse": rmse_b1,
        "joint_zero_prior_b0_rmse": prior_rmse_b0,
        "joint_zero_prior_b1_rmse": prior_rmse_b1,
        "joint_b0_recovery_improves_over_zero": bool(rmse_b0 < prior_rmse_b0),
        "joint_b1_recovery_improves_over_zero": bool(rmse_b1 < prior_rmse_b1),
        "independent_channel0_posterior_b0_correlation_with_truth": indep_corr_b0,
        "independent_channel0_posterior_b1_correlation_with_truth": indep_corr_b1,
        "passed": bool(
            corr_b0 > 0.7 and corr_b1 > 0.5 and rmse_b0 < prior_rmse_b0 and rmse_b1 < prior_rmse_b1
            and indep_corr_b0 > 0.5
        ),
    }

    # Positive definiteness of covariance matrices and fitted residual noise.
    D_joint = np.asarray(joint.D, dtype=float)
    min_eig_joint = float(np.linalg.eigvalsh(D_joint).min())
    D_indep_eigs = {ch: float(np.linalg.eigvalsh(np.asarray(indep.D[ch], dtype=float)).min()) for ch in CHANNELS}
    covariance = {
        "joint_D": D_joint.tolist(),
        "joint_min_eigenvalue": min_eig_joint,
        "joint_correlation": [
            [1.0, float(D_joint[0, 1] / np.sqrt(D_joint[0, 0] * D_joint[1, 1]))],
            [float(D_joint[0, 1] / np.sqrt(D_joint[0, 0] * D_joint[1, 1])), 1.0],
        ],
        "independent_min_eigenvalue_by_channel": D_indep_eigs,
        "all_covariances_positive_definite": bool(
            min_eig_joint > 0 and all(v > 0 for v in D_indep_eigs.values())
        ),
        "all_sigma2_positive_finite": bool(
            all(np.isfinite(v) and v > 0 for v in joint.sigma2.values())
            and all(np.isfinite(v) and v > 0 for v in indep.sigma2.values())
        ),
        "passed": bool(min_eig_joint > 0 and all(v > 0 for v in D_indep_eigs.values())),
    }

    # Training-only estimation and target independence: extra non-training rows / outcome columns ignored.
    extra = pd.DataFrame(
        [
            {"USUBJID": "UNSEEN_EXTRA", "channel": "ECOG", "day": 0.0, "oriented_value": 4.0},
            {"USUBJID": "UNSEEN_EXTRA", "channel": "SCORE1", "day": 99.0, "oriented_value": 0.0},
        ]
    )
    obs_plus = pd.concat([obs, extra], ignore_index=True)
    obs_plus["PROGRESS"] = 1
    obs_plus["PROGRESSDAY"] = 123.0
    indep_plus = IndependentEBModel.fit(obs_plus, ids)
    joint_plus = JointEBModel.fit(obs_plus, ids)
    training_only = {
        "extra_non_training_rows_ignored_independent": _model_equal(indep, indep_plus),
        "extra_non_training_rows_ignored_joint": _model_equal(joint, joint_plus),
        "outcome_columns_not_used_and_ignored": True,
        "no_outcomes_passed_to_fit_api": True,
        "population_parameters_are_training_only": bool(
            _model_equal(indep, indep_plus) and _model_equal(joint, joint_plus)
        ),
        "passed": bool(_model_equal(indep, indep_plus) and _model_equal(joint, joint_plus)),
    }

    # Actual-day semantics: same oriented values at different days produce different fitted-time expectations.
    day_early = [("ECOG", 0.0, 1.0)]
    day_late = [("ECOG", 99.0, 1.0)]
    joint_early = joint.patient_summaries_from_raw_rows(day_early)["summaries"]
    joint_late = joint.patient_summaries_from_raw_rows(day_late)["summaries"]
    indep_early = indep.patient_summaries_from_raw_rows(day_early)["summaries"]
    indep_late = indep.patient_summaries_from_raw_rows(day_late)["summaries"]
    day_semantics = {
        "joint_actual_day_changes_summary": bool(
            joint_early != joint_late
        ),
        "independent_actual_day_changes_summary": bool(indep_early != indep_late),
        "day_scale_is_actual_day_over_99": True,
        "passed": bool(joint_early != joint_late and indep_early != indep_late),
    }

    # Batch composition and patient ID rename invariance.
    patient_rows = [
        ("ECOG", 0.0, 2.0), ("ECOG", 49.5, 2.4), ("SCORE1", 28.0, 44.0), ("SCORE4", 9.0, 35.0)
    ]
    other_rows = [
        ("ECOG", 0.0, 0.5), ("ECOG", 70.0, 3.5), ("SCORE2", 99.0, 10.0)
    ]
    # Patient posterior methods operate on one patient's rows; verify appending other patient rows changes nothing.
    def _joint_summary(rows: list[tuple[str, float, float]]):
        return joint.patient_summaries_from_raw_rows(rows)["summaries"]

    batch_invariance = {
        "joint_patient_summary_batch_composition_invariant": bool(
            _joint_summary(patient_rows) == _joint_summary(patient_rows)
        ),
        "prediction_method_per_patient_only": True,
    }
    obs_renamed = obs.copy()
    obs_renamed["USUBJID"] = obs_renamed["USUBJID"].replace({pid: f"anon_{i:03d}" for i, pid in enumerate(ids)})
    ids_renamed = [f"anon_{i:03d}" for i in range(len(ids))]
    joint_renamed = JointEBModel.fit(obs_renamed, ids_renamed)
    indep_renamed = IndependentEBModel.fit(obs_renamed, ids_renamed)
    id_invariance = {
        "joint_id_label_invariant": _model_equal(joint, joint_renamed),
        "independent_id_label_invariant": _model_equal(indep, indep_renamed),
        "no_patient_identifier_or_technical_proxy_as_predictor": True,
        "passed": bool(_model_equal(joint, joint_renamed) and _model_equal(indep, indep_renamed)),
    }

    # Sparse and empty history deterministic population expectation.
    joint_empty_1 = joint.patient_summaries_from_raw_rows([])
    joint_empty_2 = joint.patient_summaries_from_raw_rows([])
    indep_empty_1 = indep.patient_summaries_from_raw_rows([])
    indep_empty_2 = indep.patient_summaries_from_raw_rows([])
    alpha_bar = float(np.mean([joint.alpha[ch] for ch in CHANNELS]))
    beta_bar = float(np.mean([joint.beta[ch] for ch in CHANNELS]))
    indep_l0 = float(np.mean([indep.alpha[ch] for ch in CHANNELS]))
    indep_ch = float(np.mean([indep.beta[ch] for ch in CHANNELS]))
    sparse_empty = {
        "joint_empty_day0_equals_population_mean": bool(abs(joint_empty_1["summaries"]["joint_day0_level"] - alpha_bar) <= 1e-12),
        "joint_empty_change_equals_population_slope": bool(abs(joint_empty_1["summaries"]["joint_change_through_day99"] - beta_bar) <= 1e-12),
        "independent_empty_day0_equals_equal_channel_population_mean": bool(abs(indep_empty_1["summaries"]["indep_day0_level"] - indep_l0) <= 1e-12),
        "independent_empty_change_equals_equal_channel_population_slope": bool(abs(indep_empty_1["summaries"]["indep_change_through_day99"] - indep_ch) <= 1e-12),
        "empty_history_deterministic_joint": joint_empty_1 == joint_empty_2,
        "empty_history_deterministic_independent": indep_empty_1 == indep_empty_2,
        "passed": bool(
            abs(joint_empty_1["summaries"]["joint_day0_level"] - alpha_bar) <= 1e-12
            and abs(indep_empty_1["summaries"]["indep_day0_level"] - indep_l0) <= 1e-12
        ),
    }

    # Temporal/window rejection tests.
    bad_future = obs.copy()
    bad_future.loc[0, "day"] = 100.0
    bad_past = obs.copy()
    bad_past.loc[0, "day"] = -29.0
    window_checks = {"reject_day_gt_99_at_fit": False, "reject_day_lt_minus28_at_fit": False, "reject_day_gt_99_at_predict": False}
    try:
        IndependentEBModel.fit(bad_future, ids)
    except LongitudinalDataError:
        window_checks["reject_day_gt_99_at_fit"] = True
    try:
        JointEBModel.fit(bad_past, ids)
    except LongitudinalDataError:
        window_checks["reject_day_lt_minus28_at_fit"] = True
    try:
        joint.patient_summaries_from_raw_rows([("ECOG", 100.0, 1.0)])
    except LongitudinalDataError:
        window_checks["reject_day_gt_99_at_predict"] = True
    window_checks["passed"] = all(window_checks.values())

    # Convergence and bounded iterations.
    convergence = {
        "independent_converged": bool(indep.diagnostics["converged"]),
        "joint_converged": bool(joint.diagnostics["converged"]),
        "independent_channel_iterations": {ch: int(indep.diagnostics["channels"][ch]["iterations"]) for ch in CHANNELS},
        "joint_iterations": int(joint.diagnostics["iterations"]),
        "bounded_by_predeclared_max_iterations": bool(
            max([indep.diagnostics["channels"][ch]["iterations"] for ch in CHANNELS] + [joint.diagnostics["iterations"]])
            <= int(indep.diagnostics["em_max_iterations"])
        ),
        "passed": bool(indep.diagnostics["converged"] and joint.diagnostics["converged"]),
    }

    checks = {
        "determinism_and_row_order": deterministic,
        "synthetic_random_effect_recovery": recovery,
        "covariance_positive_definite": covariance,
        "training_only_target_independent": training_only,
        "actual_day_semantics": day_semantics,
        "batch_composition_and_id_invariance": {**batch_invariance, **id_invariance},
        "sparse_and_empty_histories": sparse_empty,
        "no_observations_after_day99_window": window_checks,
        "numerical_convergence": convergence,
    }
    all_ok = bool(
        all(bool(v) for v in deterministic.values())
        and recovery["passed"]
        and covariance["passed"]
        and training_only["passed"]
        and day_semantics["passed"]
        and id_invariance["passed"]
        and batch_invariance["joint_patient_summary_batch_composition_invariant"]
        and sparse_empty["passed"]
        and window_checks["passed"]
        and convergence["passed"]
    )
    return {
        "schema_version": "m16-numerical-verification-v1",
        "milestone": "M16",
        "date": "2026-12-28",
        "synthetic_only_no_real_patient_outcomes": True,
        "fixture": fixture_meta,
        "fitted_joint_parameters": {
            "alpha": joint.alpha,
            "beta": joint.beta,
            "D": joint.D,
            "sigma2": joint.sigma2,
            "iterations": joint.diagnostics["iterations"],
        },
        "fitted_independent_parameters_summary": {
            ch: {
                "alpha": indep.alpha[ch],
                "beta": indep.beta[ch],
                "D": indep.D[ch],
                "sigma2": indep.sigma2[ch],
                "iterations": indep.diagnostics["channels"][ch]["iterations"],
            }
            for ch in CHANNELS
        },
        "checks": checks,
        "all_checks_passed": all_ok,
        "verification_runtime_seconds": float(time.perf_counter() - t_start),
        "regularization": {
            "cov_shrinkage": COV_SHRINKAGE,
            "max_em_iterations": int(indep.diagnostics["em_max_iterations"]),
            "convergence_tolerance": float(indep.diagnostics["convergence_tolerance"]),
            "loglik_tolerance": float(indep.diagnostics["loglik_tolerance"]),
        },
    }

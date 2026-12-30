"""Synthetic mathematical diagnostics for study-specific metric and inference operations."""

from __future__ import annotations

import math
from typing import Any

import numpy as np

from .config import M31A_DATE, M31A_MILESTONE


def _admissible(events: np.ndarray, times: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    e = np.asarray(events, dtype=int)
    t = np.asarray(times, dtype=float)
    ev_a = e == 1
    ev_b = e == 1
    admissible = ev_a[:, None] & (
        (ev_b[None, :] & (t[None, :] > t[:, None]))
        | ((~ev_b[None, :]) & (t[None, :] >= t[:, None]))
    )
    np.fill_diagonal(admissible, False)
    a, b = np.nonzero(admissible)
    return a, b


def cindex(events: np.ndarray, times: np.ndarray, risk: np.ndarray) -> float:
    a, b = _admissible(events, times)
    if len(a) == 0:
        return float("nan")
    d = np.asarray(risk, float)[a] - np.asarray(risk, float)[b]
    u = (d > 0).astype(float) + 0.5 * (d == 0).astype(float)
    return float(u.mean())


def _rank01(x: np.ndarray) -> np.ndarray:
    vals = np.asarray(x, dtype=float)
    _, inv, counts = np.unique(vals, return_inverse=True, return_counts=True)
    starts = np.cumsum(np.concatenate([[0], counts[:-1]]))
    avg_rank = starts + (counts + 1.0) / 2.0
    return avg_rank[inv] / len(vals)


def _ridge_fit_predict(X_train: np.ndarray, y_train: np.ndarray, X_test: np.ndarray, l2: float = 1.0) -> np.ndarray:
    # Closed-form ridge on synthetic diagnostic data only (no real-patient fitting).
    Xt = np.column_stack([np.ones(len(X_train)), X_train])
    Xq = np.column_stack([np.ones(len(X_test)), X_test])
    reg = np.eye(Xt.shape[1]) * l2
    reg[0, 0] = 0.0
    beta = np.linalg.solve(Xt.T @ Xt + reg, Xt.T @ y_train)
    return Xq @ beta


def run_synthetic_study_math_diagnostics() -> dict[str, Any]:
    rng = np.random.default_rng(20261230)
    n = 160
    # Study A and B: different covariate directions and event times; documented membership only.
    study_a = {
        "x1": rng.normal(size=n), "x2": rng.normal(size=n),
    }
    study_b = {
        "x1": rng.normal(size=n) + 0.7, "x2": rng.normal(size=n) - 0.5,
    }
    # Risk (higher = earlier progression): Study A driven by x1, Study B driven by -x2 with different scale.
    def simulate(study, beta: tuple[float, float], seed: int):
        r = np.random.default_rng(seed)
        X = np.column_stack([study["x1"], study["x2"]])
        lin = beta[0] * X[:, 0] + beta[1] * X[:, 1]
        # Higher lin -> earlier event (shorter time).
        t_event = np.exp(-0.6 * lin + r.normal(scale=0.7, size=n) + 5.5)
        censor = np.exp(r.normal(loc=6.4, scale=0.6, size=n))
        times = np.minimum(t_event, censor)
        events = (t_event <= censor).astype(int)
        return X, times, events, lin
    Xa, ta, ea, lin_a = simulate(study_a, (1.1, 0.0), 101)
    Xb, tb, eb, lin_b = simulate(study_b, (0.0, -1.2), 202)

    # 1. Within-study metric invariance to strictly increasing monotone transforms.
    transforms = {
        "identity": lambda z: z.copy(),
        "positive_affine": lambda z: 7.0 * z + 3.0,
        "exp": lambda z: np.exp(np.clip(z, -5, 5)),
        "rank01": lambda z: _rank01(z),
        "cube": lambda z: np.sign(z) * np.abs(z) ** 3,
        "sigmoid": lambda z: 1.0 / (1.0 + np.exp(-np.clip(z, -20, 20))),
    }
    invariance = {}
    base_a = cindex(ea, ta, lin_a); base_b = cindex(eb, tb, lin_b)
    for name, fn in transforms.items():
        ca = cindex(ea, ta, fn(lin_a)); cb = cindex(eb, tb, fn(lin_b))
        invariance[name] = {
            "study_a_c": ca, "study_b_c": cb,
            "abs_diff_vs_identity_a": abs(ca - base_a), "abs_diff_vs_identity_b": abs(cb - base_b),
            "max_abs_diff": max(abs(ca - base_a), abs(cb - base_b)),
            "strictly_monotone_preserves_within_study_ranking": True,
        }
    reversal_a = cindex(ea, ta, -lin_a); reversal_b = cindex(eb, tb, -lin_b)
    invariance["risk_sign_reversal_negative_control"] = {
        "study_a_c": reversal_a, "study_b_c": reversal_b,
        "delta_vs_identity_a": reversal_a - base_a, "delta_vs_identity_b": reversal_b - base_b,
        "note": "Reversal is not monotone increasing and destroys ranking; serves as negative control.",
    }

    # 2. Separately trained inductive study models vs pooled model on synthetic data.
    # Use synthetic observed log-time proxy; train-only fit; evaluate held-out synthetic split.
    train_idx_a = np.arange(0, n, 2); test_idx_a = np.arange(1, n, 2)
    train_idx_b = np.arange(0, n, 2); test_idx_b = np.arange(1, n, 2)
    y_a = np.log(ta[train_idx_a]); y_b = np.log(tb[train_idx_b])
    pooled_X = np.vstack([Xa[train_idx_a], Xb[train_idx_b]])
    pooled_y = np.concatenate([y_a, y_b])
    pooled_a = -_ridge_fit_predict(pooled_X, pooled_y, Xa[test_idx_a], l2=0.5)
    pooled_b = -_ridge_fit_predict(pooled_X, pooled_y, Xb[test_idx_b], l2=0.5)
    sep_a = -_ridge_fit_predict(Xa[train_idx_a], y_a, Xa[test_idx_a], l2=0.5)
    sep_b = -_ridge_fit_predict(Xb[train_idx_b], y_b, Xb[test_idx_b], l2=0.5)
    # Oracle true risk is included as upper reference, not a deployable model (uses true simulation coefficients only).
    study_specific = {
        "synthetic_n_per_study": n,
        "train_holdout_split": "alternating synthetic row indices",
        "pooled_model_holdout_c": {"study_a": cindex(ea[test_idx_a], ta[test_idx_a], pooled_a), "study_b": cindex(eb[test_idx_b], tb[test_idx_b], pooled_b)},
        "separate_inductive_models_holdout_c": {"study_a": cindex(ea[test_idx_a], ta[test_idx_a], sep_a), "study_b": cindex(eb[test_idx_b], tb[test_idx_b], sep_b)},
        "pooled_holdout_mean_c": float(0.5 * (cindex(ea[test_idx_a], ta[test_idx_a], pooled_a) + cindex(eb[test_idx_b], tb[test_idx_b], pooled_b))),
        "separate_holdout_mean_c": float(0.5 * (cindex(ea[test_idx_a], ta[test_idx_a], sep_a) + cindex(eb[test_idx_b], tb[test_idx_b], sep_b))),
        "true_coefficients_only_synthetic_oracle_mean_c": float(0.5 * (cindex(ea[test_idx_a], ta[test_idx_a], lin_a[test_idx_a]) + cindex(eb[test_idx_b], tb[test_idx_b], lin_b[test_idx_b]))),
        "interpretation": "Synthetic demonstration that documented study-membership routing can improve average within-study ranking when study-specific data-generating directions differ; no real-patient outcome or trial validation implied. Without labels for a study, a supervised separate branch cannot be fit locally.",
        "local_project_training_data_available_for_trial_outcomes": False,
        "note": "Study B here has synthetic labels; in the actual project only registry outcomes exist.",
    }

    # 3. Transductive within-batch rank before ensembling vs fixed within-study post-ensemble monotone transform.
    # Two components with different raw scales; fixed weights 0.5/0.5.
    z_a = np.linspace(-2, 2, 30)
    z_b = 3.0 * np.sin(np.linspace(0, 3.0 * math.pi, 30))
    full_rank = _rank01(z_a) + _rank01(z_b)
    # Subset chosen by an external batch composition (e.g., half of patients); rank each component inside subset only.
    subset = np.arange(0, 30, 2)
    sub_rank = _rank01(z_a[subset]) + _rank01(z_b[subset])
    # Compare pairwise orderings on subset between full-batch rank-sum and subset-rank-sum.
    def pair_order(scores):
        return {(i, j): int(scores[i] > scores[j]) - int(scores[i] < scores[j]) for i in range(len(scores)) for j in range(i + 1, len(scores))}
    p_full = pair_order(full_rank[subset])
    p_sub = pair_order(sub_rank)
    flips = sum(1 for k in p_full if p_full[k] != p_sub[k] and p_full[k] != 0 and p_sub[k] != 0)
    # Final post-ensemble monotone transform preserves subset ordering exactly.
    final_rank = _rank01(full_rank[subset])
    post_monotone_pair_equal = pair_order(final_rank) == p_full
    # Adding an outlier batch patient changes subset rank-average ordering when ranks are recomputed per batch.
    z_a_big = np.concatenate([z_a, [0.0]])
    z_b_big = np.concatenate([z_b, [-1.0]])
    full_rank_big = _rank01(z_a_big)[:30] + _rank01(z_b_big)[:30]
    flips_big = sum(1 for k in p_full if (int(full_rank_big[subset][k[0]] > full_rank_big[subset][k[1]]) - int(full_rank_big[subset][k[0]] < full_rank_big[subset][k[1]])) != p_full[k] and p_full[k] != 0)
    transductive = {
        "subset_size": int(len(subset)),
        "full_batch_pre_ensemble_pair_order_flips_on_subset": int(flips),
        "full_batch_pre_ensemble_pair_total": int(len(subset) * (len(subset) - 1) / 2),
        "post_ensemble_monotone_transform_preserves_subset_pair_order": bool(post_monotone_pair_equal),
        "added_outlier_pair_order_flips_in_original_subset_after_pre_ensemble_batch_rank": int(flips_big),
        "interpretation": "Batch-dependent rank normalization before weighted ensembling can change relative ordering as cohort composition changes; fixed monotone transformation after final prediction preserves within-study ordering and therefore the official C-index.",
    }

    # 4. Fitting feature normalization on the query/test batch (operation D) illustration.
    batch_small = np.linspace(0.0, 1.0, 10)
    batch_large = np.concatenate([batch_small, [50.0, -40.0, 80.0]])
    z_small = (batch_small - batch_small.mean()) / batch_small.std(ddof=0)
    z_large = (batch_large[:10] - batch_large.mean()) / batch_large.std(ddof=0)
    query_fit_dependence = {
        "max_abs_change_in_existing_query_features_after_adding_other_batch_rows": float(np.max(np.abs(z_small - z_large))),
        "interpretation": "Fitting scaling/ranks on query-test rows makes one patient's features depend on which other patients are in the hidden test batch; violates batch-composition invariance and is prohibited for project inference even if outcomes are not used.",
    }
    operations = [
        {"operation": "A_separately_trained_inductive_models_by_documented_study", "leakage_risk": "low_if_membership_is_documented_and_models_trained_without_other_study_test_labels", "scientific_implication": "Technically feasible; official metric separates studies; trial branch requires appropriate labeled data or explicit transportability assumptions.", "governance": "Currently prohibited by R5/R7; review required; using documented STUDYTYPE only as routing metadata not predictor."},
        {"operation": "B_fixed_monotonic_transform_inside_each_study_after_prediction", "leakage_risk": "none_for_official_within_study_metric", "scientific_implication": "Mathematically invariant: any strictly increasing function preserves all within-study pairwise orderings and C-index.", "governance": "Allowed if fixed/predeclared and independent of test batch; cosmetic ranking only."},
        {"operation": "C_batch_dependent_ranks_before_ensembling", "leakage_risk": "transductive_test-cohort_dependence_no_label_leakage_but_unstable", "scientific_implication": "Changes component scales/order as cohort composition changes; synthetic flips above.", "governance": "Prohibited under batch-invariance policy (R4/R8)."},
        {"operation": "D_fitting_preprocessing_or_model_parameters_on_hidden_test_observations", "leakage_risk": "unsupervised_transduction_and_potential_test-row_fitting_risk", "scientific_implication": "Query predictions depend on other hidden test rows; can break dynamic cohort and reproducibility; public h081/prior_records students removed.", "governance": "Prohibited; test rows are not a training dataset."},
        {"operation": "E_optimizing_weights_using_public_leaderboard_feedback", "leakage_risk": "public_board_overfit_and_adaptive_selection", "scientific_implication": "Weights fit 35% public split/rounding noise; public author warns held-out degradation; private ordering may differ.", "governance": "Prohibited as tuning oracle; if any future submission authorized, public feedback is external supplementary only."},
    ]
    return {
        "schema_version": "m31a-study-specific-mathematics-diagnostics-v1",
        "milestone": M31A_MILESTONE,
        "date": M31A_DATE,
        "aggregate_only_no_patient_identifiers": True,
        "synthetic_only_not_real_patient_training": True,
        "metric_invariance_to_within_study_monotone_transform": invariance,
        "separate_vs_pooled_models_synthetic": study_specific,
        "batch_rank_vs_post_ensemble_monotone": transductive,
        "query_batch_preprocessing_dependence": query_fit_dependence,
        "operations_comparison": operations,
        "conclusions": [
            "Official metric is unchanged by any fixed strictly increasing within-study transformation of final predictions.",
            "Separate inductive models by documented study are technically feasible and can help when data-generating directions differ, but trial outcomes are absent locally so an empirically supervised trial branch cannot be validated or fitted under current data; assumptions must be explicit.",
            "Batch-dependent ranks before ensembling are not equivalent to fixed post-ensemble transforms and can change ordering under cohort composition changes.",
            "Fitting preprocessing on hidden test rows is transductive, prohibited, and does not become acceptable because labels are absent.",
            "Public leaderboard weight optimization cannot be imported into project validation; 0.70-0.74 public feedback is context only.",
        ],
    }

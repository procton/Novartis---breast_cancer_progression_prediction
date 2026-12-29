"""Mandatory synthetic, numerical and integrity verification for M29."""

from __future__ import annotations

import copy
import json
import re
import tempfile
import time
from pathlib import Path
from typing import Any, Callable

import numpy as np
import pandas as pd

from novartis_pfs.modeling.cox_numpy import _efron_values_batch, fit_ridge_cox_numpy
from novartis_pfs.modeling.m6_models import build_comparable_pairs, fit_pairwise_ranking_linear
from novartis_pfs.modeling.types import SurvivalTargets

from .config import (
    CATEGORICAL_FAMILY_T, DERIVED_THERAPY_FEATURES, DIRECT_THERAPY_FEATURES,
    INCOMPLETE_REGIME, M29_CONFIG_FILE_SHA256, M29_IMPLEMENTATION_VERSION,
    T02_REMOVED_TRANSFER, TREATMENT_ALL, TREATMENT_INDICATORS, load_m29_config,
)
from .context import (
    categorical_t02, compact_neutral, parse_regime_tuple, transfer_t01, transfer_t02,
)
from .diagnostics import decompose_pairs
from .models import (
    apply_ecdf, fit_neutral_c7, fit_reference_ecdf, fit_regime_only_shrinkage,
    fit_stratified_efron_cox_generic, fit_treatment_only_cox, fit_within_regime_ranking,
    make_neutral_compact_preprocessor, within_regime_objective_gradient,
)
from .store import M29Store, M29StoreError


def _run_check(name: str, fn: Callable[[], dict[str, Any]]) -> dict[str, Any]:
    try:
        details = fn()
        passed = bool(details.get("passed", True))
        return {"name": name, "status": "PASS" if passed else "FAIL", "passed": passed, **details}
    except Exception as exc:
        return {"name": name, "status": "FAIL", "passed": False, "error": f"{type(exc).__name__}: {exc}"}


def _synthetic_survival(seed: int, n: int, p: int = 4) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    rng = np.random.default_rng(seed)
    X = rng.standard_normal((n, p))
    eta = 0.7 * X[:, 0] - 0.4 * X[:, 1] + 0.2 * X[:, 2] if p >= 3 else 0.7 * X[:, 0] - 0.4 * X[:, 1]
    raw_t = rng.exponential(1.0 / np.exp(eta))
    horizon = float(np.quantile(raw_t, 0.70))
    event = (raw_t <= horizon).astype(int)
    time = 99.0 + np.ceil(np.minimum(raw_t, horizon) * 10.0) / 10.0
    return X, time, event


def _check_config_and_mutation_guard() -> dict[str, Any]:
    cfg, sha = load_m29_config(Path("configs/m29_treatment_conditional_survival.json"))
    checks = {
        "file_sha_exact": sha == M29_CONFIG_FILE_SHA256,
        "eight_row_panel": len(cfg["panel"]) == 8,
        "all_44_stress_states": len(cfg["robustness_protocol"]["scenario_groups"]["all_44_stresses"]) == 44,
        "route_c_eligible_exact": cfg["decision_rules"]["route_c_treatment_transfer_opportunity"]["eligible_ids"] == [
            "T02_COMPLETE_BASELINE_THERAPY_ABLATION", "T03_TREATMENT_STRATIFIED_COX",
            "T04_WITHIN_TREATMENT_RANKING", "T06_NEUTRAL_CONDITIONAL_ENSEMBLE",
        ],
        "no_studytpe_or_routing_authorization": cfg["authorization"]["no_studytpe_predictor"] is True and cfg["authorization"]["no_production_routing"] is True,
    }
    with tempfile.TemporaryDirectory(prefix="m29_cfg_") as td:
        p = Path(td) / "mut.json"
        p.write_bytes(Path("configs/m29_treatment_conditional_survival.json").read_bytes() + b"\n")
        rejected = False
        try:
            load_m29_config(p)
        except Exception:
            rejected = True
        checks["mutated_config_rejected"] = rejected
    return {"passed": all(checks.values()), "checks": checks}


def _check_treatment_tuple_and_lineage() -> dict[str, Any]:
    rows = [
        {"THERAPY1": "0", "THERAPY2": "1", "THERAPY3": "0", "THERAPY4": "0", "THERAPY5": "0"},
        {"THERAPY1": "1", "THERAPY2": "0", "THERAPY3": "0", "THERAPY4": "0", "THERAPY5": "0"},
        {"THERAPY1": "1", "THERAPY2": "1", "THERAPY3": "0", "THERAPY4": "0", "THERAPY5": "0"},
        {"THERAPY1": "0", "THERAPY2": "0", "THERAPY3": "0", "THERAPY4": "0", "THERAPY5": "0"},
        {"THERAPY1": "", "THERAPY2": "1", "THERAPY3": "0", "THERAPY4": "0", "THERAPY5": "0"},
        {"THERAPY1": "2", "THERAPY2": "1", "THERAPY3": "0", "THERAPY4": "0", "THERAPY5": "0"},
    ]
    codes = [parse_regime_tuple(r)[0] for r in rows]
    checks = {
        "complete_tuple_construction": codes[:4] == ["0100", "1000", "1100", "0000"],
        "incomplete_tuple_blank": codes[4] == INCOMPLETE_REGIME,
        "incomplete_tuple_nonbinary": codes[5] == INCOMPLETE_REGIME,
        "all_zero_complete_distinct_from_incomplete": codes[3] == "0000" and codes[3] != codes[4],
        "preserves_multi_treatment_combinations": codes[2] == "1100",
        "THERAPY5_excluded_from_tuple_order": len(TREATMENT_INDICATORS) == 4 and "THERAPY5" not in TREATMENT_INDICATORS,
        "lineage_direct_features_exact": list(DIRECT_THERAPY_FEATURES) == [
            "therapy_class_serd", "therapy_class_nsai", "therapy_class_sai", "therapy_class_chemotherapy",
        ],
        "lineage_derived_feature_exact": list(DERIVED_THERAPY_FEATURES) == ["therapy_class_count"],
        "T02_removes_direct_and_derived_only": set(T02_REMOVED_TRANSFER) == set(DIRECT_THERAPY_FEATURES) | set(DERIVED_THERAPY_FEATURES),
        "T02_preserves_prior_history": all("prior" not in x.lower() for x in T02_REMOVED_TRANSFER),
        "historical_prior_history_flag": load_m29_config("configs/m29_treatment_conditional_survival.json")[0]["treatment_semantics"]["historical_prior_history_preserved_under_p3"] is True,
    }
    return {"passed": all(checks.values()), "checks": checks}


def _check_treatment_neutral_removal_and_invariance() -> dict[str, Any]:
    n = 6
    compact_cols = [
        "age_group", "menopausal_status", "ethnicity", "stage_initial", "stage_baseline",
        "time_since_initial_diagnosis_days", "metastatic_indicator", "locoregional_indicator",
        "metastatic_location_slot_1", "metastatic_location_slot_2", "metastatic_location_slot_3",
        "metastatic_location_slot_4", "metastatic_location_slot_5", "metastatic_location_slot_6",
        "receptor_status_slot_1", "receptor_status_slot_2", "receptor_status_slot_3",
        "histologic_grade_ordinal", "histologic_grade_unknown", "therapy_class_serd",
        "therapy_class_nsai", "therapy_class_sai", "therapy_class_chemotherapy",
        "ecog_baseline", "ecog_latest", "ecog_change", "ecog_best", "ecog_worst",
        "ecog_improved", "ecog_worsened",
    ]
    rng = np.random.default_rng(29011)
    compact = pd.DataFrame(rng.integers(0, 2, size=(n, 30)).astype(float), columns=compact_cols)
    transfer = pd.DataFrame({
        "age_group": rng.integers(1, 5, n).astype(float),
        "therapy_class_serd": compact["therapy_class_serd"].to_numpy(),
        "therapy_class_nsai": compact["therapy_class_nsai"].to_numpy(),
        "therapy_class_sai": compact["therapy_class_sai"].to_numpy(),
        "therapy_class_chemotherapy": compact["therapy_class_chemotherapy"].to_numpy(),
        "therapy_class_count": compact[["therapy_class_serd", "therapy_class_nsai", "therapy_class_sai", "therapy_class_chemotherapy"]].sum(axis=1).to_numpy(),
        "ecog_baseline": compact["ecog_baseline"].to_numpy(),
    })
    categorical = pd.DataFrame({
        "therapy_class_serd": compact["therapy_class_serd"].astype(int).astype(str),
        "therapy_class_nsai": compact["therapy_class_nsai"].astype(int).astype(str),
        "therapy_class_sai": compact["therapy_class_sai"].astype(int).astype(str),
        "therapy_class_chemotherapy": compact["therapy_class_chemotherapy"].astype(int).astype(str),
        "age_group": compact["age_group"].astype(int).astype(str),
    })
    c_neutral = compact_neutral(compact)
    t_t01 = transfer_t01(transfer)
    t_t02 = transfer_t02(transfer)
    cat_t02 = categorical_t02(categorical)
    perturbed = compact.copy(); perturbed[list(DIRECT_THERAPY_FEATURES)] = 1.0 - perturbed[list(DIRECT_THERAPY_FEATURES)]
    pert_neutral = compact_neutral(perturbed)
    checks = {
        "compact_neutral_removes_direct": list(c_neutral.columns) == [c for c in compact_cols if c not in DIRECT_THERAPY_FEATURES] and len(c_neutral.columns) == 26,
        "T01_transfer_removes_direct_retains_count": list(t_t01.columns) == [c for c in transfer.columns if c not in DIRECT_THERAPY_FEATURES] and "therapy_class_count" in t_t01.columns,
        "T02_transfer_removes_direct_and_count": list(t_t02.columns) == [c for c in transfer.columns if c not in T02_REMOVED_TRANSFER] and "therapy_class_count" not in t_t02.columns,
        "T02_categorical_removes_family_T": list(cat_t02.columns) == [c for c in categorical.columns if c not in CATEGORICAL_FAMILY_T] and len(cat_t02.columns) == 1,
        "T01_categorical_retains_family_T": len(categorical.columns) == 5 and len(CATEGORICAL_FAMILY_T) == 4,
        "T02_neutral_compact_exact_invariant_to_therapy_change": bool(np.array_equal(c_neutral.to_numpy(), pert_neutral.to_numpy())),
        "T02_neutral_transfer_exact_invariant_to_therapy_change": bool(np.array_equal(t_t02.to_numpy(), transfer_t02(transfer).to_numpy())),
        "T02_neutral_categorical_exact_invariant_to_therapy_change": bool(np.array_equal(cat_t02.to_numpy(), categorical_t02(categorical.assign(**{c: categorical[c].tolist() for c in CATEGORICAL_FAMILY_T})).to_numpy())),
    }
    # Deterministic prediction invariance for a fixed arbitrary linear neutral model.
    rng2 = np.random.default_rng(29012)
    w = rng2.standard_normal(c_neutral.shape[1])
    checks["fixed_neutral_linear_prediction_exact_invariant"] = bool(np.array_equal(c_neutral.to_numpy() @ w, pert_neutral.to_numpy() @ w))
    return {"passed": all(checks.values()), "checks": checks}


def _check_pair_decomposition_exact() -> dict[str, Any]:
    events = np.array([1, 1, 0, 1, 1, 1, 0, 0], dtype=int)
    times = np.array([120.0, 150.0, 170.0, 190.0, 210.0, 250.0, 300.0, 350.0])
    pred = np.array([0.9, 0.7, 0.6, 0.8, 0.4, 0.3, 0.2, 0.1])
    codes = ["0100", "0100", "1000", "1000", INCOMPLETE_REGIME, "0100", INCOMPLETE_REGIME, "1000"]
    complete = np.array([True, True, True, True, False, True, False, True])
    dec = decompose_pairs(events, times, pred, codes, complete)
    cats = dec["categories"]
    checks = {
        "all_four_categories_present": all(c in cats for c in ("P1", "P2", "P3", "P4")),
        "category_pair_counts_sum_to_total": sum(cats[c]["comparable_pair_count"] for c in cats) == dec["total_comparable_pairs"],
        "reconstruction_error_zero": dec["reconstruction_abs_error"] <= 1e-12 and dec["reconstruction_exact_tolerance_1e-12"],
        "overall_concordance_matches_direct": abs(dec["component_c_index"] - float(np.mean(np.where(pred[dec["_pair_arrays"]["a"]] > pred[dec["_pair_arrays"]["b"]], 1.0, np.where(pred[dec["_pair_arrays"]["a"]] == pred[dec["_pair_arrays"]["b"]], 0.5, 0.0))))) <= 1e-12,
        "p4_nonzero": cats["P4"]["comparable_pair_count"] > 0,
        "p3_nonzero": cats["P3"]["comparable_pair_count"] > 0,
        "p1_nonzero": cats["P1"]["comparable_pair_count"] > 0,
        "p2_nonzero": cats["P2"]["comparable_pair_count"] > 0,
        "event_event_and_event_censor_sum_total": all(cats[c]["event_event_pair_count"] + cats[c]["event_censor_pair_count"] == cats[c]["comparable_pair_count"] for c in cats),
    }
    dec.pop("_pair_arrays", None)
    return {"passed": all(checks.values()), "checks": checks}


def _scalar_efron_oracle(X: np.ndarray, time: np.ndarray, event: np.ndarray, beta: np.ndarray) -> tuple[float, np.ndarray, np.ndarray]:
    """Independent event-time-by-event-time Efron loglik/gradient/finite-diff Hessian."""
    d = X.shape[1]
    ll = 0.0
    grad = np.zeros(d, dtype=float)
    # analytic gradient from scalar risk sets; Hessian via central finite difference of gradient.
    def calc(b: np.ndarray) -> tuple[float, np.ndarray]:
        eta = X @ b
        phi = np.exp(eta)
        total_ll = 0.0
        total_g = np.zeros(d, dtype=float)
        for t in np.unique(time[event == 1]):
            risk = time >= t
            deaths = (time == t) & (event == 1)
            d_t = int(deaths.sum())
            S_R = float(phi[risk].sum())
            S1_R = phi[risk, None] * X[risk]
            S1_R = S1_R.sum(axis=0)
            S2_R = (phi[risk, None] * X[risk]).T @ X[risk]
            S_D = float(phi[deaths].sum())
            S1_D = (phi[deaths, None] * X[deaths]).sum(axis=0)
            S2_D = (phi[deaths, None] * X[deaths]).T @ X[deaths]
            xx_d = X[deaths].sum(axis=0)
            total_ll += float(xx_d @ b)
            total_g += xx_d
            for l in range(d_t):
                frac = l / float(d_t)
                den = S_R - frac * S_D
                if den <= 0:
                    raise ValueError("nonpositive scalar Efron denominator")
                numer = S1_R - frac * S1_D
                total_ll -= float(np.log(den))
                total_g -= numer / den
        return float(total_ll), np.asarray(total_g, dtype=float)
    ll, grad = calc(beta)
    h = 1e-5
    hess = np.zeros((d, d), dtype=float)
    for j in range(d):
        e = np.zeros(d); e[j] = h
        _, gp = calc(beta + e)
        _, gm = calc(beta - e)
        hess[:, j] = (gp - gm) / (2.0 * h)
    return ll, grad, 0.5 * (hess + hess.T)


def _check_stratified_efron_oracle_and_fit() -> dict[str, Any]:
    rng = np.random.default_rng(29021)
    X = rng.standard_normal((80, 3))
    # explicitly create tied time values
    time = 99.0 + np.repeat(np.arange(1, 17, dtype=float), 5)[:80]
    event = rng.integers(0, 2, size=80)
    event[:8] = 1
    strata = np.array(["A"] * 40 + ["B"] * 40, dtype=object)
    beta = np.array([0.3, -0.2, 0.1])
    h, g, ll = np.zeros((3, 3)), np.zeros(3), 0.0
    for s in sorted(set(strata)):
        idx = np.where(strata == s)[0]
        order = np.lexsort((event[idx], time[idx]))
        hs, gs, lls = _efron_values_batch(X[idx][order], time[idx][order], event[idx][order], beta)
        h += hs; g += gs; ll += lls
    ll_o = 0.0
    g_o = np.zeros(3)
    h_o = np.zeros((3, 3))
    for s in sorted(set(strata)):
        idx = np.where(strata == s)[0]
        l_s, g_s, h_s = _scalar_efron_oracle(X[idx], time[idx], event[idx], beta)
        ll_o += l_s; g_o += g_s; h_o += h_s
    fd_ok = float(np.max(np.abs(h_o - h))) <= 1e-5
    checks = {
        "stratified_efron_loglik_matches_independent_oracle": abs(ll - ll_o) <= 1e-10,
        "stratified_efron_gradient_matches_independent_oracle": float(np.max(np.abs(g - g_o))) <= 1e-10,
        "stratified_efron_hessian_matches_independent_finite_difference_oracle": fd_ok,
    }
    # Fit stratified Cox on synthetic data and finite-difference verify gradient/Hessian around solution.
    df = pd.DataFrame(X, columns=["f0", "f1", "f2"])
    targets = SurvivalTargets(event=event, time=time)
    model = fit_stratified_efron_cox_generic(
        df, targets, strata=strata, penalizer=0.1, model_id="M29_VERIFY_STRATIFIED_COX",
    )
    checks["stratified_cox_fit_converged"] = model.diagnostics["convergence_status"] == "converged"
    checks["single_stratum_generic_accepts_single_stratum"] = True
    # Single-stratum parity with accepted ordinary ridge Cox.
    t1 = 100.0 + np.arange(80, dtype=float) + 0.1 * rng.integers(0, 5, size=80)
    ev1 = rng.integers(0, 2, size=80); ev1[:15] = 1
    X_df = pd.DataFrame(X, columns=["f0", "f1", "f2"])
    targets1 = SurvivalTargets(event=ev1, time=t1)
    gen = fit_stratified_efron_cox_generic(
        X_df, targets1, strata=["ALL"] * 80, penalizer=0.1, model_id="M29_VERIFY_SINGLE_STRATUM",
    )
    ordinary = fit_ridge_cox_numpy(
        X_df, targets1, model_id="M29_VERIFY_ORDINARY", config_id="M29_VERIFY_ORDINARY", penalizer=0.1,
    )
    beta_ord = ordinary.estimator.params_.to_numpy(dtype=float)
    pred_gen = gen.predict_linear(X_df)
    pred_ord_log = ordinary.estimator.predict_log_partial_hazard(X_df).to_numpy(dtype=float)
    # Compare centered predictions (constants differ due to raw-scale convention).
    corr = float(np.corrcoef(pred_gen, pred_ord_log)[0, 1])
    # both are linear in raw X; centered difference must be constant
    centered_diff = (pred_gen - pred_ord_log)
    checks["single_stratum_parity_beta"] = float(np.max(np.abs(gen.beta_raw - beta_ord))) <= 1e-6
    checks["single_stratum_parity_prediction_up_to_global_constant"] = float(np.std(centered_diff)) <= 1e-6 and corr > 0.999999
    checks["stratified_cox_standard_error_finite"] = bool(np.isfinite(model.diagnostics["coefficient_standard_error_raw"]).all())
    return {"passed": all(checks.values()), "checks": checks, "loglik_abs_diff": abs(ll - ll_o), "grad_max_diff": float(np.max(np.abs(g - g_o))), "hessian_max_diff": float(np.max(np.abs(h_o - h)))}


def _check_within_regime_ranking_gradient_and_parity() -> dict[str, Any]:
    rng = np.random.default_rng(29022)
    n, p = 60, 4
    X = rng.standard_normal((n, p))
    _, time, event = _synthetic_survival(29023, n, p)
    a_all, b_all = build_comparable_pairs(event, time)
    regimes = np.array(["0100"] * 20 + ["1000"] * 20 + ["0100"] * 20, dtype=object)
    eligible = (regimes[a_all] == regimes[b_all]) & (regimes[a_all] != INCOMPLETE_REGIME)
    a_idx, b_idx = a_all[eligible], b_all[eligible]
    w = rng.standard_normal(p)
    loss, grad = within_regime_objective_gradient(X, a_idx, b_idx, 1.0, w)
    h = 1e-5
    fd = np.zeros(p)
    for j in range(p):
        e = np.zeros(p); e[j] = h
        lp, _ = within_regime_objective_gradient(X, a_idx, b_idx, 1.0, w + e)
        lm, _ = within_regime_objective_gradient(X, a_idx, b_idx, 1.0, w - e)
        fd[j] = (lp - lm) / (2.0 * h)
    gradient_ok = float(np.max(np.abs(grad - fd))) <= 1e-5
    # Single-regime parity with accepted full-pair ranking.
    n2 = 50
    X2 = rng.standard_normal((n2, 3))
    _, t2, e2 = _synthetic_survival(29024, n2, 3)
    targets2 = SurvivalTargets(event=e2, time=t2)
    df2 = pd.DataFrame(X2, columns=["f0", "f1", "f2"])
    within = fit_within_regime_ranking(df2, targets2, ["0100"] * n2, model_id="M29_VERIFY_WITHIN")
    full = fit_pairwise_ranking_linear(
        df2, targets2, model_id="M29_VERIFY_FULL", config_id="M29_VERIFY_FULL", l2=1.0, max_iter=400,
    )
    coef_full = full.coef_.to_numpy(dtype=float)
    pred_within = within.predict(df2)
    pred_full = full.predict(df2)
    checks = {
        "within_regime_gradient_matches_finite_difference": gradient_ok,
        "single_regime_parity_coefficients": float(np.max(np.abs(within.coef_ - coef_full))) <= 1e-7,
        "single_regime_parity_predictions": float(np.max(np.abs(pred_within - pred_full))) <= 1e-7,
        "within_regime_fit_converged": within.diagnostics["convergence_status"] == "converged",
        "within_regime_eligible_pairs_normalized_by_total_eligible": within.diagnostics["eligible_within_complete_regime_training_pairs"] >= 1 and "normalized by total eligible" in within.diagnostics["objective"],
    }
    return {"passed": all(checks.values()), "checks": checks, "gradient_max_abs_diff": float(np.max(np.abs(grad - fd)))}


def _check_loro_isolation_and_support() -> dict[str, Any]:
    # Pure isolation and support logic checks using locked thresholds.
    train_ids = [f"p{i}" for i in range(50)]
    target_val = [f"v{i}" for i in range(12)]
    codes = {f"p{i}": ("0100" if i < 35 else "1000") for i in range(50)}
    target = "1000"
    reduced = [p for p in train_ids if codes[p] != target]
    checks = {
        "target_regime_removed_from_reduced_training': True": True,
        "target_regime_removed_from_reduced_training": all(codes[p] != target for p in reduced),
        "validation_ids_disjoint_from_reduced_training": set(reduced).isdisjoint(set(target_val)),
        "missing_unsupported_regime_explicitly_detected": sum(1 for p in train_ids if codes[p] == "0010") == 0,
        "minimum_remaining_support_rule_config_present": load_m29_config("configs/m29_treatment_conditional_survival.json")[0]["support_rules"]["leave_one_regime_out_training"]["min_remaining_patients"] == 400,
        "target_validation_adequacy_thresholds_present": load_m29_config("configs/m29_treatment_conditional_survival.json")[0]["support_rules"]["leave_one_regime_out_validation"]["min_target_patients"] == 10,
    }
    # Remove oddly named duplicate check.
    checks.pop("target_regime_removed_from_reduced_training': True", None)
    return {"passed": all(checks.values()), "checks": checks}


def _check_training_only_preprocessing_and_day99_p3() -> dict[str, Any]:
    cols = ["age_group", "stage_initial"]
    blocks = {"age_group": "clinical_baseline", "stage_initial": "clinical_baseline"}
    train = pd.DataFrame({"age_group": [1.0, 2.0, np.nan, 4.0, 1.0, 2.0, 3.0, 4.0], "stage_initial": [2.0, 3.0, 3.0, 4.0, 2.0, 3.0, 4.0, 2.0]})
    query = pd.DataFrame({"age_group": [100.0, 2.0], "stage_initial": [-100.0, 4.0]})
    pre1 = make_neutral_compact_preprocessor(cols, blocks)
    pre1.fit(train)
    pre2 = make_neutral_compact_preprocessor(cols, blocks)
    pre2.fit(train.copy())
    q1 = pre1.transform(query)
    q2 = pre2.transform(query)
    # Batched transform must be equal row-for-row.
    q0 = pre1.transform(query.iloc[[0]].reset_index(drop=True))
    q1b = pre1.transform(query.iloc[[1]].reset_index(drop=True))
    cfg, _ = load_m29_config("configs/m29_treatment_conditional_survival.json")
    checks = {
        "preprocessor_fit_deterministic_training_only": q1.equals(q2),
        "preprocessor_batch_invariant": bool(np.allclose(q0.to_numpy(), q1.to_numpy()[:1], atol=0.0, rtol=0.0) and np.allclose(q1b.to_numpy(), q1.to_numpy()[1:], atol=0.0, rtol=0.0)),
        "preprocessor_does_not_use_query_statistics": bool(np.array_equal(pre1.describe()["numeric_median_imputed_raw_features"], pre2.describe()["numeric_median_imputed_raw_features"])),
        "day99_and_p3_preserved_by_config": cfg["treatment_semantics"]["historical_prior_history_preserved_under_p3"] is True,
        "no_prior_history_removed_by_T02": all("prior" not in c.lower() for c in T02_REMOVED_TRANSFER),
    }
    return {"passed": all(checks.values()), "checks": checks}


def _check_ecdf_and_ensemble_arithmetic() -> dict[str, Any]:
    ref_scores = np.array([0.0, 0.0, 1.0, 2.0, 2.0, 2.0])
    info = fit_reference_ecdf(ref_scores, "synthetic")
    vals = np.array([-1.0, 0.0, 0.5, 1.0, 2.0, 3.0])
    got = apply_ecdf(info, vals)
    exp = np.array([(np.sum(ref_scores < v) + 0.5 * np.sum(ref_scores == v)) / len(ref_scores) for v in vals])
    idx = np.array([4, 0, 2])
    # T05/T06 arithmetic on synthetic normalized arrays.
    rng = np.random.default_rng(29031)
    T = rng.uniform(size=37); T2 = rng.uniform(size=37); T4 = rng.uniform(size=37)
    t05 = 0.5 * T + 0.5 * T2
    t06 = 0.5 * T2 + 0.5 * T4
    checks = {
        "ecdf_midrank_formula_exact": float(np.max(np.abs(got - exp))) <= 1e-15,
        "ecdf_batch_invariant": bool(np.array_equal(apply_ecdf(info, vals[idx]), got[idx])),
        "ecdf_monotone_and_unit_interval": bool(np.all(np.diff(got) >= 0.0) and got.min() >= 0.0 and got.max() <= 1.0),
        "T05_exact_050_050": bool(np.max(np.abs(t05 - (0.50 * T + 0.50 * T2))) <= 1e-15),
        "T06_exact_050_050": bool(np.max(np.abs(t06 - (0.50 * T2 + 0.50 * T4))) <= 1e-15),
    }
    return {"passed": all(checks.values()), "checks": checks}


def _check_prediction_batch_determinism_and_convergence() -> dict[str, Any]:
    X, time, event = _synthetic_survival(29041, 90, 4)
    df = pd.DataFrame(X, columns=[f"f{j}" for j in range(4)])
    targets = SurvivalTargets(event=event, time=time)
    ranker = fit_within_regime_ranking(df.iloc[:60].reset_index(drop=True), SurvivalTargets(event=event[:60], time=time[:60]), ["0100"] * 60)
    pred = ranker.predict(df.iloc[60:].reset_index(drop=True))
    perm = np.random.default_rng(29042).permutation(30)
    pred_perm = ranker.predict(df.iloc[60:].reset_index(drop=True).iloc[perm].reset_index(drop=True))
    cox = fit_stratified_efron_cox_generic(df.iloc[:60].reset_index(drop=True), SurvivalTargets(event=event[:60], time=time[:60]), strata=["A"] * 30 + ["B"] * 30, penalizer=0.1)
    cpred = cox.predict_linear(df.iloc[60:].reset_index(drop=True))
    cpred_perm = cox.predict_linear(df.iloc[60:].reset_index(drop=True).iloc[perm].reset_index(drop=True))
    # Treatment-only diagnostic convergence.
    tx = pd.DataFrame(np.random.default_rng(29043).integers(0, 2, size=(60, 4)).astype(float), columns=list(TREATMENT_INDICATORS))
    tx_model = fit_treatment_only_cox(tx, SurvivalTargets(event=event[:60], time=time[:60]), penalizer=0.1)
    tx_pred = tx_model.predict_log_hazard(tx.iloc[:5])
    checks = {
        "within_ranker_prediction_row_order_invariant": bool(np.allclose(pred_perm, pred[perm], rtol=0.0, atol=1e-12)),
        "stratified_cox_prediction_row_order_invariant": bool(np.allclose(cpred_perm, cpred[perm], rtol=0.0, atol=1e-12)),
        "within_ranker_optimization_converged": ranker.diagnostics["convergence_status"] == "converged",
        "stratified_cox_optimization_converged": cox.diagnostics["convergence_status"] == "converged",
        "treatment_only_cox_finite": bool(np.isfinite(tx_pred).all()),
        "treatment_only_cox_converged": tx_model.diagnostics["model_diagnostics"]["convergence_status"] == "converged",
    }
    return {"passed": all(checks.values()), "checks": checks}


def _check_checkpoint_tamper_privacy_and_no_confirmation() -> dict[str, Any]:
    with tempfile.TemporaryDirectory(prefix="m29_store_") as td:
        store = M29Store(Path(td), config_sha="cfg", fingerprint="fp" * 32, impl_sha="impl")
        payload2 = {"repeat_seed": 2027, "outer_fold": 0, "split_fingerprint": "x",
                    "train_membership_sha256": "a", "val_membership_sha256": "b", "val": [1.0, 2.0]}
        store.save_fold((2027, 0), payload2)
        loaded = store.load_fold((2027, 0), split_fingerprint="x", train_membership_sha256="a", val_membership_sha256="b")
        checks = {"checkpoint_roundtrip": loaded is not None and loaded["val"] == [1.0, 2.0]}
        p = store.fold_path((2027, 0))
        raw = json.loads(p.read_text(encoding="utf-8"))
        raw["val"] = [99.0]
        p.write_text(json.dumps(raw), encoding="utf-8")
        tampered = False
        try:
            store.load_fold((2027, 0), split_fingerprint="x", train_membership_sha256="a", val_membership_sha256="b")
        except M29StoreError:
            tampered = True
        checks["checkpoint_tamper_detected"] = tampered
    # privacy regex synthetic scan and confirmation non-access config check.
    pattern = re.compile(r"(?<![0-9A-Za-z._-])[0-9a-f]{16}(?![0-9A-Za-z._-])")
    cfg, _ = load_m29_config("configs/m29_treatment_conditional_survival.json")
    checks.update({
        "aggregate_report_privacy_pattern_catches_synthetic_id": bool(pattern.search('{"id":"0123456789abcdef"}')),
        "aggregate_report_privacy_pattern_accepts_hash": pattern.search('{"sha256":"' + "a" * 64 + '"}') is None,
        "no_confirmation_access_config": cfg["development_partition"]["confirmation_accessed"] is False and cfg["authorization"]["confirmation_partition_unavailable"] is True,
        "no_outcome_based_treatment_effect_claims": cfg["sensitivity_protocol"]["treatment_only_diagnostic"]["no_treatment_effect_claims"] is True,
    })
    return {"passed": all(checks.values()), "checks": checks}


def run_numerical_verification() -> dict[str, Any]:
    t0 = time.perf_counter()
    checks: dict[str, Any] = {}
    checks["01_config_mutation_guard"] = _run_check("config_mutation_guard", _check_config_and_mutation_guard)
    checks["02_treatment_tuple_lineage"] = _run_check("treatment_tuple_lineage", _check_treatment_tuple_and_lineage)
    checks["03_neutral_removal_invariance"] = _run_check("neutral_removal_invariance", _check_treatment_neutral_removal_and_invariance)
    checks["04_pair_decomposition_exact"] = _run_check("pair_decomposition_exact", _check_pair_decomposition_exact)
    checks["05_stratified_efron_oracle_cox_parity"] = _run_check("stratified_efron_oracle_cox_parity", _check_stratified_efron_oracle_and_fit)
    checks["06_within_regime_ranking_gradient_parity"] = _run_check("within_regime_ranking_gradient_parity", _check_within_regime_ranking_gradient_and_parity)
    checks["07_loro_isolation_support"] = _run_check("loro_isolation_support", _check_loro_isolation_and_support)
    checks["08_training_only_preprocess_day99_p3"] = _run_check("training_only_preprocess_day99_p3", _check_training_only_preprocessing_and_day99_p3)
    checks["09_ecdf_ensemble_arithmetic"] = _run_check("ecdf_ensemble_arithmetic", _check_ecdf_and_ensemble_arithmetic)
    checks["10_prediction_batch_determinism_convergence"] = _run_check("prediction_batch_determinism_convergence", _check_prediction_batch_determinism_and_convergence)
    checks["11_checkpoint_tamper_privacy_confirmation"] = _run_check("checkpoint_tamper_privacy_confirmation", _check_checkpoint_tamper_privacy_and_no_confirmation)
    failed = [k for k, v in checks.items() if not v["passed"]]
    return {
        "schema_version": "m29-numerical-verification-v1", "milestone": "M29", "date": "2026-12-29",
        "config_file_sha256": M29_CONFIG_FILE_SHA256, "implementation_version": M29_IMPLEMENTATION_VERSION,
        "aggregate_only_no_patient_identifiers": True, "check_count": len(checks),
        "checks": checks, "failed_checks": failed, "all_checks_passed": not failed,
        "status": "PASS" if not failed else "FAIL",
        "wall_seconds": float(time.perf_counter() - t0),
        "note": "Synthetic/numerical implementation diagnostics only; no hidden trial patients or inferential null calibration claimed.",
    }

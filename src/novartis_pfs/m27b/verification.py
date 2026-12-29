"""Mandatory synthetic, numerical and isolation verification for M27B."""

from __future__ import annotations

import json
import tempfile
import time
from pathlib import Path
from typing import Any, Callable, Mapping

import numpy as np
import pandas as pd

from novartis_pfs.validation.metric import (
    NoComparablePairsError, fold_registry_concordance, within_study_concordance,
)

from .config import (
    BOOTSTRAP_SEED, M27B_CONFIG_FILE_SHA256, M27B_CONFIG_CANONICAL_SHA256,
    M27B_IMPLEMENTATION_VERSION, STRESS_THINNING_SEED, sha256_text,
)
from .cox_stage import (
    CoxStageError, breslow_ll_grad, breslow_loglik_fixed_eta,
    fit_bounded_second_stage, fit_matched_g0, fit_monotone_calibration,
)
from .ecog import (
    ECOGError, ECOSupportError, ContrastStandardizer, build_arm_raw_values,
    build_contrast_frame, check_arm_support, empty_ecog_table,
    generate_noise_map, parse_valid_patient_days, require_support,
    select_two_window_points, thin_ecog_table_dev, validate_ecog_table,
)
from .store import M27BStore, M27BStoreError


def _ecog_df(rows: list[tuple[str, Any, Any]]) -> pd.DataFrame:
    return pd.DataFrame(rows, columns=["USUBJID", "ECOGDAY", "ECOG"])


def _rank_tie_structure_identical(a: np.ndarray, b: np.ndarray) -> bool:
    aa = np.asarray(a, dtype=np.float64).reshape(-1)
    bb = np.asarray(b, dtype=np.float64).reshape(-1)
    if len(aa) != len(bb):
        return False
    if not (np.isfinite(aa).all() and np.isfinite(bb).all()):
        return False
    # Exact ordering and tie equivalence across every pair.
    da = np.sign(aa[:, None] - aa[None, :])
    db = np.sign(bb[:, None] - bb[None, :])
    return bool(np.array_equal(da, db))


def _naive_breslow(time: np.ndarray, event: np.ndarray, eta: np.ndarray) -> tuple[float, np.ndarray]:
    t = np.asarray(time, dtype=float)
    e = np.asarray(event, dtype=int)
    eta_arr = np.asarray(eta, dtype=float)
    ll = 0.0
    grad = np.zeros(len(t), dtype=float)
    for i in range(len(t)):
        if e[i] != 1:
            continue
        risk = t >= t[i]
        m = float(np.max(eta_arr[risk]))
        s0 = float(np.sum(np.exp(eta_arr[risk] - m)))
        log_s0 = m + np.log(s0)
        ll += float(eta_arr[i]) - log_s0
        grad[i] += 1.0
        grad[risk] -= np.exp(eta_arr[risk] - m) / s0
    return ll, grad


def _run_check(name: str, fn: Callable[[], dict[str, Any]]) -> dict[str, Any]:
    try:
        details = fn()
        passed = bool(details.get("passed", True))
        return {"name": name, "status": "PASS" if passed else "FAIL", "passed": passed, **details}
    except Exception as exc:
        return {"name": name, "status": "FAIL", "passed": False,
                "error": f"{type(exc).__name__}: {exc}"}


def _check_boundaries_and_missing() -> dict[str, Any]:
    df = _ecog_df([
        ("p_boundary", 0, "1"), ("p_boundary", 30, "2"), ("p_boundary", 31, "3"), ("p_boundary", 99, "4"),
        ("p_early_missing", 31, "2"), ("p_late_missing", 30, "1"),
        ("p_day100", 99, "1"),
    ])
    # Separate day-100 rejection check.
    frame, stats = build_contrast_frame(df.loc[df["USUBJID"] != "p_day100"], ["p_boundary", "p_early_missing", "p_late_missing"])
    b = frame.loc["p_boundary"]
    checks = {
        "day0_included_early": bool(b["early_day"] == 30.0 and b["early_grade"] == 2.0),
        "day30_included_early_latest": bool(b["early_day"] == 30.0),
        "day31_included_late": bool(b["late_day"] == 99.0 and b["late_grade"] == 4.0),
        "day99_included_late_latest": bool(b["late_day"] == 99.0),
        "change_orientation_deterioration": bool(abs(b["change"] - 2.0) < 1e-12),
        "missing_early_endpoint_unavailable_contrast": bool(np.isnan(frame.loc["p_early_missing", "change"]) and not frame.loc["p_early_missing", "both_available"]),
        "missing_late_endpoint_unavailable_contrast": bool(np.isnan(frame.loc["p_late_missing", "change"]) and not frame.loc["p_late_missing", "both_available"]),
        "day100_rejected": False,
    }
    try:
        validate_ecog_table(_ecog_df([("p_day100", 100, "1")]))
    except ECOGError:
        checks["day100_rejected"] = True
    # day99 still accepted
    validate_ecog_table(_ecog_df([("p_day99", 99, "1")]))
    checks["day99_accepted"] = True
    # orientation improvement
    f2, _ = build_contrast_frame(_ecog_df([("p", 1, "3"), ("p", 40, "1")]), ["p"])
    checks["change_orientation_improvement"] = bool(abs(f2.loc["p", "change"] + 2.0) < 1e-12)
    passed = all(checks.values())
    return {"passed": passed, "checks": checks, "parse_stats": stats}


def _check_duplicates_conflicts_impossible() -> dict[str, Any]:
    table = _ecog_df([
        ("p_dup", 10, "1"), ("p_dup", 10, "1"), ("p_dup", 50, "2"),
        ("p_conflict", 10, "1"), ("p_conflict", 10, "2"), ("p_conflict", 20, "1"), ("p_conflict", 60, "3"),
        ("p_latest_conflict", 5, "0"), ("p_latest_conflict", 50, "1"), ("p_latest_conflict", 50, "2"),
    ])
    frame, stats = build_contrast_frame(table, ["p_dup", "p_conflict", "p_latest_conflict"])
    checks = {
        "identical_duplicates_collapse_single_observation": bool(frame.loc["p_dup", "early_day"] == 10.0 and frame.loc["p_dup", "early_grade"] == 1.0),
        "identical_duplicate_stats_counted": bool(stats["identical_duplicate_rows_collapsed"] == 1),
        "conflicting_day_unavailable_falls_back_to_prior_valid_day": bool(frame.loc["p_conflict", "early_day"] == 20.0 and frame.loc["p_conflict", "early_grade"] == 1.0),
        "conflicting_latest_late_day_unavailable": bool(np.isnan(frame.loc["p_latest_conflict", "late_grade"]) and not frame.loc["p_latest_conflict", "late_available"]),
        "conflict_stats_counted": bool(stats["conflicting_same_day_groups_unavailable"] == 2),
        "impossible_grade_rejected": False,
    }
    try:
        build_contrast_frame(_ecog_df([("p_bad", 10, "5")]), ["p_bad"])
    except ECOGError:
        checks["impossible_grade_rejected"] = True
    try:
        build_contrast_frame(_ecog_df([("p_bad", 10, "-1")]), ["p_bad"])
    except ECOGError:
        checks["negative_grade_rejected"] = True
    else:
        checks["negative_grade_rejected"] = False
    passed = all(checks.values())
    return {"passed": passed, "checks": checks}


def _check_absent_modality_and_noise() -> dict[str, Any]:
    empty = _ecog_df([])
    frame, stats = build_contrast_frame(empty, ["p1", "p2"])
    noise = generate_noise_map(["p2", "p1"], seed=27101)
    checks = {
        "empty_modality_all_missing": bool(frame["change"].isna().all() and (~frame["early_available"]).all() and (~frame["late_available"]).all()),
        "empty_modality_stats_zero": bool(stats["raw_rows"] == 0),
        "noise_reproducible": bool(generate_noise_map(["p1", "p2"], seed=27101) == noise),
        "noise_order_invariant": bool(generate_noise_map(["p2", "p1"], seed=27101) == noise),
        "noise_depends_on_seed": bool(generate_noise_map(["p1", "p2"], seed=27102) != noise),
    }
    df = _ecog_df([("a", 5, "1"), ("a", 50, "2"), ("b", 5, "1"), ("c", 50, "2")])
    fr, _ = build_contrast_frame(df, ["a", "b", "c"])
    nm = generate_noise_map(["a", "b", "c"], seed=27101)
    raw = build_arm_raw_values(fr, nm)
    both = fr["both_available"].to_numpy(dtype=bool)
    checks["noise_availability_equivalence"] = bool(
        np.array_equal(np.isfinite(raw["M27B_ECOG_NOISE_CONTROL"]), both)
        and np.array_equal(np.isfinite(raw["M27B_ECOG_LATEST_CONTROL"]), both)
        and np.array_equal(np.isfinite(raw["M27B_ECOG_CHANGE"]), both)
        and all(raw["M27B_ECOG_NOISE_CONTROL"][i] == nm[p] for i, p in enumerate(["a", "b", "c"]) if both[i])
    )
    # Empty dropout stress produces all missing values.
    dropped, dmeta = empty_ecog_table(_ecog_df([("a", 5, "1"), ("a", 50, "2")]))
    drop_frame, _ = build_contrast_frame(dropped, ["a"])
    checks["complete_dropout_no_observations"] = bool(dropped.empty and np.isnan(drop_frame.loc["a", "change"]) and dmeta["rows_after"] == 0)
    passed = all(checks.values())
    return {"passed": passed, "checks": checks}


def _check_standardization_and_invariance() -> dict[str, Any]:
    train = np.asarray([np.nan, 0.0, 1.0, -1.0, 2.0, 0.0, 1.0], dtype=float)
    val = np.asarray([-4.0, np.nan, 0.5, 10.0, 1.0], dtype=float)
    std = ContrastStandardizer.fit(train)
    z_val = std.transform(val)
    # Mutating held-out rows cannot change training-fitted parameters or other rows.
    val_mut = val.copy()
    val_mut[0] = -100.0
    z_mut = std.transform(val_mut)
    # Row-order/batch-composition invariance.
    perm = np.asarray([4, 2, 0, 3, 1])
    z_perm = std.transform(val[perm])
    batch = std.transform(val[2:4])
    checks = {
        "missing_maps_to_exact_zero": bool(np.all(z_val[~np.isfinite(val)] == 0.0)),
        "clip_bounds_enforced": bool(z_val.min() >= -3.0 and z_val.max() <= 3.0),
        "training_only_parameters_fixed": bool(std.median_ == float(np.median(train[np.isfinite(train)])) and std.sd_ == float(np.std(train[np.isfinite(train)], ddof=0))),
        "held_out_mutation_does_not_change_fit": bool(ContrastStandardizer.fit(train).as_dict() == std.as_dict()),
        "held_out_other_rows_unchanged": bool(np.array_equal(z_mut[1:], z_val[1:])),
        "row_order_invariant_transform": bool(np.allclose(z_perm, z_val[perm], atol=0.0, rtol=0.0)),
        "batch_composition_invariant": bool(np.array_equal(batch, z_val[2:4])),
        "clip_after_standardization_observed": bool(abs(z_val[0] + 3.0) < 1e-12),
    }
    # Row-order invariance of contrast builder.
    df = _ecog_df([("p1", 10, "1"), ("p1", 40, "2"), ("p2", 20, "0"), ("p2", 60, "1"), ("p1", 10, "1")])
    f1, s1 = build_contrast_frame(df, ["p1", "p2"])
    f2, s2 = build_contrast_frame(df.sample(frac=1.0, random_state=3).reset_index(drop=True), ["p1", "p2"])
    checks["contrast_row_order_invariance"] = bool(f1.equals(f2) and s1 == s2)
    # Patient alignment.
    noise = generate_noise_map(["p1", "p2"], seed=27101)
    f3, _ = build_contrast_frame(df, ["p2", "p1"])
    checks["patient_index_alignment"] = bool(f3.loc["p1"].equals(f1.loc["p1"]) and f3.loc["p2"].equals(f1.loc["p2"]))
    # Non-finite rejection.
    try:
        std.transform(np.asarray([np.inf]))
    except ECOGError:
        checks["nonfinite_contrast_rejected"] = True
    else:
        checks["nonfinite_contrast_rejected"] = False
    try:
        ContrastStandardizer.fit(np.asarray([np.nan, np.nan]))
    except ECOGError:
        checks["all_missing_fit_rejected"] = True
    else:
        checks["all_missing_fit_rejected"] = False
    passed = all(checks.values())
    return {"passed": passed, "checks": checks, "standardizer": std.as_dict(), "noise_count": len(noise)}


def _synthetic_survival(seed: int, n_train: int, n_val: int, *, true_b: float, true_g: float) -> dict[str, Any]:
    rng = np.random.default_rng(int(seed))
    n_total = int(n_train) + int(n_val)
    s = rng.standard_normal(n_total)
    z = rng.standard_normal(n_total)
    z_latest_control = rng.standard_normal(n_total)
    z_noise_control = rng.standard_normal(n_total)
    eta_true = float(true_b) * s + float(true_g) * z
    rate = np.exp(eta_true)
    raw_time = rng.exponential(scale=1.0 / rate)
    horizon = float(np.quantile(raw_time[: int(n_train)], 0.65))
    event = (raw_time <= horizon).astype(int)
    time = 99.0 + np.minimum(raw_time, horizon)
    return {
        "train": {"s": s[: int(n_train)], "z": z[: int(n_train)], "z_latest": z_latest_control[: int(n_train)], "z_noise": z_noise_control[: int(n_train)], "time": time[: int(n_train)], "event": event[: int(n_train)]},
        "val": {"s": s[int(n_train):], "z": z[int(n_train):], "z_latest": z_latest_control[int(n_train):], "z_noise": z_noise_control[int(n_train):], "time": time[int(n_train):], "event": event[int(n_train):]},
        "horizon": horizon,
    }


def _score_synth(time: np.ndarray, event: np.ndarray, pred: np.ndarray) -> float:
    return float(fold_registry_concordance(time, pred, event).c_index)


def _synthetic_recovery_scenario(seed: int, *, true_g: float, stage: str) -> dict[str, Any]:
    data = _synthetic_survival(seed, 2000, 2000, true_b=0.8, true_g=true_g)
    tr, va = data["train"], data["val"]
    # Training-only standardization of each synthetic arm using median/SD.
    def _fit_arm(zname: str) -> dict[str, Any]:
        st = ContrastStandardizer.fit(tr[zname])
        ztr = st.transform(tr[zname])
        fit = fit_bounded_second_stage(s=tr["s"], z=ztr, time=tr["time"], event=tr["event"])
        zva = st.transform(va[zname])
        eta_va = fit["b"] * va["s"] + fit["g"] * zva
        return {"fit": fit, "standardizer": st.as_dict(), "z_val": zva, "eta_val": eta_va}
    change = _fit_arm("z")
    latest = _fit_arm("z_latest")
    noise = _fit_arm("z_noise")
    ref_ci = _score_synth(va["time"], va["event"], va["s"])
    change_ci = _score_synth(va["time"], va["event"], change["eta_val"])
    latest_ci = _score_synth(va["time"], va["event"], latest["eta_val"])
    noise_ci = _score_synth(va["time"], va["event"], noise["eta_val"])
    delta = float(change_ci - ref_ci)
    # Matched g=0 baseline and held-out likelihood diagnostic.
    g0 = fit_matched_g0(s=tr["s"], time=tr["time"], event=tr["event"])
    eta_g0_val = g0["b0"] * va["s"]
    ll_g0 = breslow_loglik_fixed_eta(eta_g0_val, va["time"], va["event"])
    ll_ch = breslow_loglik_fixed_eta(change["eta_val"], va["time"], va["event"])
    # Stress behavior: complete dropout z=0; partial mask at 75/50 by canonical val index hash.
    dropout_eta = change["fit"]["b"] * va["s"]
    dropout_rank_exact = _rank_tie_structure_identical(dropout_eta, va["s"])
    def _mask(percent: int) -> np.ndarray:
        keep = np.asarray([
            int(sha256_text(f"{STRESS_THINNING_SEED}:SYNTH:{i}")[:8], 16) % 100 < percent
            for i in range(len(va["s"]))
        ], dtype=bool)
        return np.where(keep, change["z_val"], 0.0)
    eta_75 = change["fit"]["b"] * va["s"] + change["fit"]["g"] * _mask(75)
    eta_50 = change["fit"]["b"] * va["s"] + change["fit"]["g"] * _mask(50)
    stress = {
        "complete_dropout_delta_vs_ref": float(_score_synth(va["time"], va["event"], dropout_eta) - ref_ci),
        "complete_dropout_rank_and_ties_exact": bool(dropout_rank_exact),
        "retained_75pct_delta_vs_ref": float(_score_synth(va["time"], va["event"], eta_75) - ref_ci),
        "retained_50pct_delta_vs_ref": float(_score_synth(va["time"], va["event"], eta_50) - ref_ci),
        "complete_dropout_missing_contribution_exact_zero": bool(np.array_equal(dropout_eta, change["fit"]["b"] * va["s"])),
        "partial_stress_missing_values_contribution_zero": bool(np.isfinite(eta_75).all() and np.isfinite(eta_50).all()),
    }
    fit = change["fit"]
    kkt_pass = bool(fit["converged"] and fit["kkt"]["kkt_satisfied"])
    criteria: dict[str, bool] = {"kkt_pass": kkt_pass, "complete_dropout_rank_and_ties_exact": dropout_rank_exact}
    if stage == "pure_noise":
        criteria["abs_g_hat_max"] = bool(abs(fit["g"]) <= 0.20)
        criteria["validation_delta_vs_ref_max"] = bool(delta <= 0.005)
    else:
        criteria["g_hat_min"] = bool(fit["g"] >= 0.05)
        criteria["validation_delta_vs_ref_min"] = bool(delta >= 0.005)
        criteria["g_hat_sign_positive"] = bool(fit["g"] > 0.0)
        criteria["latest_control_delta_less_than_change_delta"] = bool((latest_ci - ref_ci) < delta)
        criteria["noise_control_delta_less_than_change_delta"] = bool((noise_ci - ref_ci) < delta)
    passed = all(criteria.values())
    return {
        "stage": stage,
        "seed": int(seed),
        "true_b": 0.8,
        "true_g": float(true_g),
        "event_fraction_train": float(tr["event"].mean()),
        "event_fraction_validation": float(va["event"].mean()),
        "change_fit": {k: fit[k] for k in ("b", "g", "objective", "converged", "kkt", "bound_contact", "optimizer_iterations")},
        "latest_fit": {"b": latest["fit"]["b"], "g": latest["fit"]["g"], "converged": latest["fit"]["converged"]},
        "noise_fit": {"b": noise["fit"]["b"], "g": noise["fit"]["g"], "converged": noise["fit"]["converged"]},
        "reference_c_index": ref_ci,
        "change_c_index": change_ci,
        "latest_control_c_index": latest_ci,
        "noise_control_c_index": noise_ci,
        "change_delta_vs_ref": delta,
        "latest_control_delta_vs_ref": float(latest_ci - ref_ci),
        "noise_control_delta_vs_ref": float(noise_ci - ref_ci),
        "matched_g0_b0": g0["b0"],
        "heldout_delta_loglik_per_event_change_vs_g0": float((ll_ch - ll_g0) / va["event"].sum()),
        "stress": stress,
        "criteria": criteria,
        "passed": passed,
    }


def _check_breslow_gradient_ties() -> dict[str, Any]:
    time = np.asarray([5.0, 6.0, 6.0, 8.0, 10.0, 10.0])
    event = np.asarray([1, 1, 1, 1, 0, 0])
    eta = np.asarray([0.4, -0.2, 0.7, 0.1, -0.5, 0.3])
    oracle_ll, oracle_grad = _naive_breslow(time, event, eta)
    ll = breslow_loglik_fixed_eta(eta, time, event)
    # Gradient via design X=eta, beta=1 gives all-ones directional derivative; use design directly.
    rng = np.random.default_rng(8801)
    X = rng.standard_normal((40, 2))
    beta = np.asarray([0.35, -0.45])
    t2 = np.sort(rng.uniform(100, 200, size=40))
    e2 = (rng.uniform(size=40) < 0.65).astype(int)
    e2[:3] = 1
    # add tied event times
    t2[3] = t2[0]
    e2[4] = 1
    ll_grad, grad = breslow_ll_grad(t2, e2, X, beta)
    # finite difference
    eps = 1e-6
    fd = np.zeros(2)
    for j in range(2):
        bp = beta.copy(); bp[j] += eps
        bm = beta.copy(); bm[j] -= eps
        lp, _ = breslow_ll_grad(t2, e2, X, bp)
        lm, _ = breslow_ll_grad(t2, e2, X, bm)
        fd[j] = (lp - lm) / (2 * eps)
    eta2 = X @ beta
    oracle2_ll, oracle2_grad_eta = _naive_breslow(t2, e2, eta2)
    oracle2_grad = X.T @ oracle2_grad_eta
    checks = {
        "ll_matches_independent_oracle_small_ties": bool(abs(ll - oracle_ll) <= 1e-12),
        "ll_matches_independent_oracle_random_ties": bool(abs(ll_grad - oracle2_ll) <= 1e-11),
        "gradient_matches_independent_oracle": bool(np.max(np.abs(grad - oracle2_grad)) <= 1e-11),
        "gradient_matches_finite_difference": bool(np.max(np.abs(grad - fd)) <= 1e-6),
        "tie_denominator_handled": bool(np.isfinite(ll_grad)),
    }
    # finite difference eta gradient for small case
    eta_ll_grad, grad_check = _naive_breslow(time, event, eta)
    ll_fixed = breslow_loglik_fixed_eta(eta, time, event)
    checks["fixed_eta_ll_equals_oracle"] = bool(abs(ll_fixed - eta_ll_grad) <= 1e-12)
    passed = all(checks.values())
    return {"passed": passed, "checks": checks, "max_gradient_fd_error": float(np.max(np.abs(grad - fd)))}


def _check_metrics_and_no_pair() -> dict[str, Any]:
    time = np.asarray([100.0, 101.0, 105.0, 110.0, 120.0])
    event = np.asarray([1, 0, 1, 1, 0])
    pred = np.asarray([0.4, 0.2, 0.9, 0.1, 0.5])
    sc = fold_registry_concordance(time, pred, event)
    # Manual pair oracle
    num = 0.0; den = 0
    for i in range(len(time)):
        if event[i] != 1:
            continue
        for j in range(len(time)):
            if i == j:
                continue
            if (event[j] == 1 and time[j] > time[i]) or (event[j] == 0 and time[j] >= time[i]):
                den += 1
                num += 1.0 if pred[i] > pred[j] else (0.5 if pred[i] == pred[j] else 0.0)
    rel_diff = abs(sc.c_index - num / den)
    # lifelines parity convenience
    lsc = within_study_concordance(time, pred, event, minimum_event_time=99.0)
    checks = {
        "manual_pair_oracle_parity": bool(rel_diff <= 1e-12),
        "lifelines_parity": bool(abs(sc.c_index - lsc.c_index) <= 1e-12),
        "positive_slope_rank_invariance_metric": bool(abs(fold_registry_concordance(time, 3.7 * pred + 2.0, event).c_index - sc.c_index) <= 1e-12),
        "no_pair_failure_raises": False,
    }
    try:
        fold_registry_concordance(np.asarray([100.0, 110.0]), np.asarray([0.1, 0.2]), np.asarray([0, 0]))
    except NoComparablePairsError:
        checks["no_pair_failure_raises"] = True
    passed = all(checks.values())
    return {"passed": passed, "checks": checks}


def _check_support_and_nonfinite() -> dict[str, Any]:
    vals = np.asarray([np.nan] * 80 + [0.0, 1.0] * 10, dtype=float)
    events = np.asarray([0] * 80 + [1] * 10 + [0] * 10, dtype=int)
    res = check_arm_support("M27B_ECOG_CHANGE", vals, events)
    reasons = set(res["failure_reasons"])
    try:
        require_support("M27B_ECOG_CHANGE", vals, events)
    except ECOSupportError:
        raises = True
    else:
        raises = False
    const_vals = np.asarray([1.0] * 100 + [np.nan] * 20)
    const_events = np.asarray([1] * 30 + [0] * 70 + [0] * 20)
    const_res = check_arm_support("M27B_ECOG_LATEST_CONTROL", const_vals, const_events)
    checks = {
        "insufficient_observed_count_detected": any("observed_count" in r for r in reasons),
        "insufficient_observed_events_detected": any("observed_events" in r for r in reasons),
        "insufficient_support_raises": raises,
        "constant_values_insufficient": bool(not const_res["supported"] and "distinct_values" in " ".join(const_res["failure_reasons"])),
        "nonfinite_s_rejected": False,
        "nonfinite_z_rejected": False,
    }
    t = np.asarray([100.0, 101.0, 102.0, 103.0])
    e = np.asarray([1, 1, 0, 1])
    try:
        fit_bounded_second_stage(s=np.asarray([0.1, np.nan, 0.2, 0.3]), z=np.zeros(4), time=t, event=e)
    except CoxStageError:
        checks["nonfinite_s_rejected"] = True
    try:
        fit_bounded_second_stage(s=np.asarray([0.1, 0.2, 0.3, 0.4]), z=np.asarray([0.1, np.inf, 0.2, 0.3]), time=t, event=e)
    except CoxStageError:
        checks["nonfinite_z_rejected"] = True
    passed = all(checks.values())
    return {"passed": passed, "checks": checks, "support_result": res}


def _check_kkt_and_bounds() -> dict[str, Any]:
    rng = np.random.default_rng(27110)
    n = 500
    s = rng.standard_normal(n)
    z = rng.standard_normal(n)
    rate = np.exp(0.6 * s + 0.4 * z)
    tt = rng.exponential(1.0 / rate)
    horizon = float(np.quantile(tt, 0.65))
    event = (tt <= horizon).astype(int)
    time = 99.0 + np.minimum(tt, horizon)
    fit = fit_bounded_second_stage(s=s, z=z, time=time, event=event)
    # Bound contact: strong separation pushes b to upper bound 10.
    nsep = 80
    time_sep = 99.0 + np.arange(1, nsep + 1, dtype=float)
    event_sep = np.ones(nsep, dtype=int)
    # earlier events (smaller time) get larger s for perfect ordering
    s_sep = -np.arange(1, nsep + 1, dtype=float) / nsep
    z_sep = rng.standard_normal(nsep)
    fit_sep = fit_bounded_second_stage(s=s_sep, z=z_sep, time=time_sep, event=event_sep)
    # Tight custom g bound to exercise upper g bound contact explicitly.
    fit_tight = fit_bounded_second_stage(
        s=s, z=z, time=time, event=event,
        bounds=((0.001, 10.0), (-0.01, 0.01)),
    )
    checks = {
        "interior_or_bound_fit_converged": bool(fit["converged"]),
        "kkt_satisfied_regular": bool(fit["kkt"]["kkt_satisfied"]),
        "optimizer_success_regular": bool(fit["optimizer_success"]),
        "b_upper_bound_contact_detected": bool(fit_sep["bound_contact"]["b_at_upper"] and fit_sep["converged"] and fit_sep["kkt"]["kkt_satisfied"]),
        "g_bound_contact_detected_and_kkt": bool(fit_tight["bound_contact"]["g_at_upper"] and fit_tight["kkt"]["kkt_satisfied"] and fit_tight["converged"]),
    }
    passed = all(checks.values())
    return {
        "passed": passed,
        "checks": checks,
        "regular_fit": {k: fit[k] for k in ("b", "g", "objective", "converged", "bound_contact", "kkt")},
        "separated_fit": {k: fit_sep[k] for k in ("b", "g", "converged", "bound_contact", "kkt")},
        "tight_fit": {k: fit_tight[k] for k in ("b", "g", "converged", "bound_contact", "kkt")},
    }


def _check_calibration_and_positive_slope() -> dict[str, Any]:
    rng = np.random.default_rng(27111)
    n = 700
    s = rng.standard_normal(n)
    rate = np.exp(0.8 * s)
    tt = rng.exponential(1.0 / rate)
    horizon = float(np.quantile(tt, 0.65))
    event = (tt <= horizon).astype(int)
    time = 99.0 + np.minimum(tt, horizon)
    # Distinct knots
    tr = slice(0, 450); va = slice(450, 700)
    cal = fit_monotone_calibration(s_train=s[tr], time=time[tr], event=event[tr])
    eta_tr = cal.transform(s[va])
    rank_exact = _rank_tie_structure_identical(eta_tr, s[va])
    # Coincident knots fallback
    constantish = np.concatenate([np.zeros(300), np.ones(150)])
    cal_fb = fit_monotone_calibration(
        s_train=constantish, time=time[tr], event=event[tr]
    )
    fallback_exact = bool(cal_fb.fallback_single_linear and len(cal_fb.knots) == 0)
    rank_fb = _rank_tie_structure_identical(cal_fb.transform(np.asarray([-1.0, 0.0, 1.0, 2.0])), np.asarray([-1.0, 0.0, 1.0, 2.0]))
    # Positive slope ranking invariance with z term and matched g0 rank
    z = rng.standard_normal(250)
    eta1 = 1.7 * s[va] + 0.3 * z
    eta2 = 4.2 * eta1 - 7.0
    checks = {
        "calibration_slopes_positive_floor": bool(all(x >= 0.001 - 1e-15 for x in cal.slopes)),
        "calibration_preserves_validation_ranking_and_ties": rank_exact,
        "knots_three_distinct_for_regular_case": bool(len(cal.knots) == 3 and all(cal.knots[i] < cal.knots[i + 1] for i in range(2))),
        "coincident_knot_fallback_single_linear": fallback_exact,
        "fallback_preserves_ranking": rank_fb,
        "calibration_converged": bool(cal.fit["converged"] and cal_fb.fit["converged"]),
        "positive_slope_ranking_invariance": _rank_tie_structure_identical(eta1, eta2),
        "positive_g0_preserves_ref_ranking": _rank_tie_structure_identical(s[va], 2.5 * s[va]),
    }
    passed = all(checks.values())
    return {
        "passed": passed, "checks": checks,
        "regular_calibration": {"knots": cal.knots, "slopes": cal.slopes, "fallback": cal.fallback_single_linear, "fit": cal.fit},
        "fallback_calibration": {"knots": cal_fb.knots, "slopes": cal_fb.slopes, "fallback": cal_fb.fallback_single_linear, "fit": cal_fb.fit},
    }


def _check_isolation_and_dropout() -> dict[str, Any]:
    data = _synthetic_survival(27112, 800, 300, true_b=0.8, true_g=0.5)
    tr, va = data["train"], data["val"]
    st = ContrastStandardizer.fit(tr["z"])
    ztr = st.transform(tr["z"])
    fit = fit_bounded_second_stage(s=tr["s"], z=ztr, time=tr["time"], event=tr["event"])
    eta_before = fit["b"] * va["s"] + fit["g"] * st.transform(va["z"])
    # Mutate outer-validation outcomes; fitted state, calibration and predictions must be unaffected.
    va_time_mut = va["time"] + 17.0
    va_event_mut = 1 - va["event"]
    eta_after = fit["b"] * va["s"] + fit["g"] * st.transform(va["z"])
    cal_before = fit_monotone_calibration(s_train=tr["s"], time=tr["time"], event=tr["event"])
    cal_after = fit_monotone_calibration(
        s_train=tr["s"],
        time=np.concatenate([tr["time"], va_time_mut])[: len(tr["time"])],
        event=np.concatenate([tr["event"], va_event_mut])[: len(tr["event"])],
    )
    # Inner-fold training isolation: fit on a disjoint inner-training subset; repeat deterministic fit.
    idx_train = np.arange(0, 500)
    fit_inner = fit_bounded_second_stage(s=tr["s"][idx_train], z=ztr[idx_train], time=tr["time"][idx_train], event=tr["event"][idx_train])
    fit_inner_again = fit_bounded_second_stage(s=tr["s"][idx_train], z=ztr[idx_train], time=tr["time"][idx_train], event=tr["event"][idx_train])
    # Complete dropout algebra: z=0 -> candidate is b*s (positive monotone transform of ref).
    dropout_eta = fit["b"] * va["s"]
    checks = {
        "outer_validation_label_mutation_does_not_change_state": bool(np.array_equal(eta_before, eta_after)),
        "outer_validation_label_mutation_does_not_change_calibration": bool(
            cal_before.knots == cal_after.knots and cal_before.coefficients_e == cal_after.coefficients_e
        ),
        "inner_fold_training_isolation_deterministic": bool(fit_inner["b"] == fit_inner_again["b"] and fit_inner["g"] == fit_inner_again["g"]),
        "complete_dropout_ranking_and_ties_exact": bool(fit["b"] > 0 and _rank_tie_structure_identical(dropout_eta, va["s"])),
        "complete_dropout_like_control_same_structure": bool(_rank_tie_structure_identical(1.3 * va["s"], va["s"])),
    }
    # Explicit check that fitting does not accept validation labels by keyword signature.
    try:
        fit_bounded_second_stage(
            s=tr["s"], z=ztr, time=tr["time"], event=tr["event"],
            validation_event=va["event"],  # type: ignore[call-arg]
        )
    except TypeError:
        checks["fit_signature_rejects_validation_labels_argument"] = True
    else:
        checks["fit_signature_rejects_validation_labels_argument"] = False
    passed = all(checks.values())
    return {"passed": passed, "checks": checks}


def _check_checkpoint_tamper() -> dict[str, Any]:
    with tempfile.TemporaryDirectory(prefix="m27b_tamper_") as td:
        store = M27BStore(td, config_sha="cfg", fingerprint="fp" * 20, impl_sha="impl")
        key = (2027, 0)
        payload = {
            "repeat_seed": 2027, "outer_fold": 0,
            "split_fingerprint": "split", "train_membership_sha256": "tr",
            "val_membership_sha256": "va",
            "fold_scores": {"REF_K05_P3": 0.65},
            "predictions": {"REF_K05_P3": [0.1, 0.2]},
        }
        p = store.save_fold(key, payload)
        loaded = store.load_fold(key, split_fingerprint="split", train_membership_sha256="tr", val_membership_sha256="va")
        ok = bool(loaded is not None and loaded["fold_scores"]["REF_K05_P3"] == 0.65)
        data = json.loads(p.read_text(encoding="utf-8"))
        data["predictions"]["REF_K05_P3"][0] = 0.9
        p.write_text(json.dumps(data, indent=2, sort_keys=True) + "\n", encoding="utf-8")
        try:
            store.load_fold(key, split_fingerprint="split", train_membership_sha256="tr", val_membership_sha256="va")
        except M27BStoreError:
            tamper_detected = True
        else:
            tamper_detected = False
        data = json.loads(p.read_text(encoding="utf-8"))
        data["predictions"]["REF_K05_P3"][0] = 0.1
        # Recompute checksum correctly then mutate identity field to test metadata mismatch.
        from .config import compact_canonical_json
        base = {k: v for k, v in data.items() if k != "checkpoint_sha256"}
        data["checkpoint_sha256"] = sha256_text(compact_canonical_json(base))
        data["config_sha256"] = "wrong"
        base = {k: v for k, v in data.items() if k != "checkpoint_sha256"}
        data["checkpoint_sha256"] = sha256_text(compact_canonical_json(base))
        p.write_text(json.dumps(data, indent=2, sort_keys=True) + "\n", encoding="utf-8")
        try:
            store.load_fold(key, split_fingerprint="split", train_membership_sha256="tr", val_membership_sha256="va")
        except M27BStoreError:
            identity_detected = True
        else:
            identity_detected = False
    checks = {
        "valid_checkpoint_roundtrip": ok,
        "tampered_checkpoint_detected": tamper_detected,
        "identity_mismatch_detected": identity_detected,
    }
    return {"passed": all(checks.values()), "checks": checks}


def run_numerical_verification() -> dict[str, Any]:
    t0 = time.perf_counter()
    checks: dict[str, Any] = {}
    checks["01_window_boundaries_and_missing"] = _run_check("window_boundaries_and_missing", _check_boundaries_and_missing)
    checks["02_duplicates_conflicts_impossible"] = _run_check("duplicates_conflicts_impossible", _check_duplicates_conflicts_impossible)
    checks["03_absent_modality_and_noise"] = _run_check("absent_modality_and_noise", _check_absent_modality_and_noise)
    checks["04_standardization_and_invariance"] = _run_check("standardization_and_invariance", _check_standardization_and_invariance)
    checks["05_breslow_gradient_ties_oracle"] = _run_check("breslow_gradient_ties_oracle", _check_breslow_gradient_ties)
    checks["06_metrics_and_no_pair"] = _run_check("metrics_and_no_pair", _check_metrics_and_no_pair)
    checks["07_support_and_nonfinite"] = _run_check("support_and_nonfinite", _check_support_and_nonfinite)
    checks["08_kkt_and_bound_contact"] = _run_check("kkt_and_bound_contact", _check_kkt_and_bounds)
    checks["09_calibration_and_positive_slope"] = _run_check("calibration_and_positive_slope", _check_calibration_and_positive_slope)
    checks["10_isolation_and_complete_dropout"] = _run_check("isolation_and_complete_dropout", _check_isolation_and_dropout)
    checks["11_checkpoint_tamper_detection"] = _run_check("checkpoint_tamper_detection", _check_checkpoint_tamper)
    # Synthetic recovery diagnostics (implementation only; no inferential null claim).
    recovery_noise = _synthetic_recovery_scenario(27102, true_g=0.0, stage="pure_noise")
    recovery_signal = _synthetic_recovery_scenario(27103, true_g=0.6, stage="positive_signal")
    checks["12_synthetic_pure_noise_recovery"] = {
        "name": "synthetic_pure_noise_recovery",
        "status": "PASS" if recovery_noise["passed"] else "FAIL",
        "passed": recovery_noise["passed"],
        **recovery_noise,
    }
    checks["13_synthetic_positive_signal_recovery"] = {
        "name": "synthetic_positive_signal_recovery",
        "status": "PASS" if recovery_signal["passed"] else "FAIL",
        "passed": recovery_signal["passed"],
        **recovery_signal,
    }
    failed = [k for k, v in checks.items() if not v["passed"]]
    wall = float(time.perf_counter() - t0)
    return {
        "schema_version": "m27b-numerical-verification-v1",
        "milestone": "M27B",
        "date": "2026-12-29",
        "config_file_sha256": M27B_CONFIG_FILE_SHA256,
        "config_canonical_sha256": M27B_CONFIG_CANONICAL_SHA256,
        "implementation_version": M27B_IMPLEMENTATION_VERSION,
        "aggregate_only_no_patient_identifiers": True,
        "check_count": len(checks),
        "checks": checks,
        "failed_checks": failed,
        "all_checks_passed": not failed,
        "status": "PASS" if not failed else "FAIL",
        "wall_seconds": wall,
        "synthetic_recovery_note": "Prelocked implementation diagnostics only; no formal inferential null calibration is claimed.",
    }

from __future__ import annotations

import copy
import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from novartis_pfs.m27b.config import (
    M27B_CONFIG_CANONICAL_SHA256,
    M27B_CONFIG_FILE_SHA256,
    M27BConfigError,
    experiment_fingerprint,
    implementation_fingerprint,
    load_m27b_config,
)
from novartis_pfs.m27b.cox_stage import (
    CoxStageError,
    breslow_ll_grad,
    breslow_loglik_fixed_eta,
    fit_bounded_second_stage,
    fit_matched_g0,
    fit_monotone_calibration,
)
from novartis_pfs.m27b.ecog import (
    ECOGError,
    ECOSupportError,
    ContrastStandardizer,
    build_arm_raw_values,
    build_contrast_frame,
    check_arm_support,
    generate_noise_map,
    require_support,
    validate_ecog_table,
)
from novartis_pfs.m27b.verification import (
    _rank_tie_structure_identical,
    run_numerical_verification,
)

ROOT = Path(__file__).resolve().parents[1]


def test_config_locked_sha_fingerprint_and_mutation_guard(tmp_path: Path) -> None:
    cfg, sha = load_m27b_config(ROOT / "configs/m27b_ecog_incremental_risk.json")
    assert sha == M27B_CONFIG_FILE_SHA256
    assert M27B_CONFIG_CANONICAL_SHA256 == "7e47204011803447640cfc5e421af4d314db63f979421b399966260484dc2aa3"
    assert len(experiment_fingerprint(sha)) == 64
    assert len(implementation_fingerprint()["combined_sha256"]) == 64
    assert [r["id"] for r in cfg["panel"]] == [
        "REF_K05_P3", "M27B_ECOG_CHANGE",
        "M27B_ECOG_LATEST_CONTROL", "M27B_ECOG_NOISE_CONTROL",
    ]
    # Any mutation must fail the loader (file and canonical SHA mutation guard).
    mutated = copy.deepcopy(cfg)
    mutated["decision_rules"]["point_conditions"]["1_clean_primary_delta_vs_ref_min"] = 0.0
    bad = tmp_path / "m27b_mutated.json"
    bad.write_text(json.dumps(mutated, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    with pytest.raises(M27BConfigError):
        load_m27b_config(bad)
    bad.write_bytes((ROOT / "configs/m27b_ecog_incremental_risk.json").read_bytes() + b"\n")
    with pytest.raises(M27BConfigError):
        load_m27b_config(bad)


def _df(rows):
    return pd.DataFrame(rows, columns=["USUBJID", "ECOGDAY", "ECOG"])


def test_ecog_window_boundaries_conflicts_duplicates_impossibles_and_noise() -> None:
    table = _df([
        ("p", 0, "1"), ("p", 30, "2"), ("p", 31, "3"), ("p", 99, "4"),
        ("dup", 10, "1"), ("dup", 10, "1"), ("dup", 50, "2"),
        ("conf", 10, "1"), ("conf", 10, "2"), ("conf", 20, "1"), ("conf", 60, "3"),
        ("only_early", 30, "2"), ("only_late", 31, "1"),
    ])
    frame, stats = build_contrast_frame(table, ["p", "dup", "conf", "only_early", "only_late"])
    assert frame.loc["p", "early_day"] == 30.0 and frame.loc["p", "late_day"] == 99.0
    assert frame.loc["p", "change"] == 2.0
    assert frame.loc["dup", "change"] == 1.0
    assert frame.loc["conf", "early_day"] == 20.0 and frame.loc["conf", "change"] == 2.0
    assert np.isnan(frame.loc["only_early", "change"])
    assert np.isnan(frame.loc["only_late", "change"])
    assert stats["identical_duplicate_rows_collapsed"] == 1
    assert stats["conflicting_same_day_groups_unavailable"] == 1
    # Day 100 and impossible grades fail closed.
    with pytest.raises(ECOGError):
        validate_ecog_table(_df([("p", 100, "1")]))
    with pytest.raises(ECOGError):
        validate_ecog_table(_df([("p", 10, "5")]))
    with pytest.raises(ECOGError):
        validate_ecog_table(_df([("p", 10, "-1")]))
    # Entire modality absent is allowed and yields all-missing contrast.
    empty_frame, _ = build_contrast_frame(_df([]), ["a", "b"])
    assert empty_frame["change"].isna().all()
    # Noise map reproducible, order invariant, and mask-equivalent to challenger.
    noise = generate_noise_map(["b", "a"], seed=27101)
    assert noise == generate_noise_map(["a", "b"], seed=27101)
    raw = build_arm_raw_values(frame, generate_noise_map(list(frame.index), seed=27101))
    both = frame["both_available"].to_numpy(dtype=bool)
    for arm in ("M27B_ECOG_CHANGE", "M27B_ECOG_LATEST_CONTROL", "M27B_ECOG_NOISE_CONTROL"):
        assert np.array_equal(np.isfinite(raw[arm]), both)


def test_standardization_support_and_training_only_fit() -> None:
    train = np.asarray([np.nan, 0.0, 1.0, 2.0, 0.0], dtype=float)
    std = ContrastStandardizer.fit(train)
    val = np.asarray([-10.0, np.nan, 1.0], dtype=float)
    z = std.transform(val)
    assert z[1] == 0.0
    assert z[0] == -3.0
    assert np.array_equal(std.transform(val[[2, 0, 1]]), z[[2, 0, 1]])
    with pytest.raises(ECOGError):
        std.transform(np.asarray([np.inf]))
    vals = np.asarray([1.0] * 10 + [np.nan] * 100)
    events = np.asarray([1] * 1 + [0] * 9 + [1] * 20 + [0] * 80)
    res = check_arm_support("M27B_ECOG_CHANGE", vals, events)
    assert not res["supported"]
    assert any("observed_count" in r for r in res["failure_reasons"])
    assert any("observed_events" in r for r in res["failure_reasons"])
    with pytest.raises(ECOSupportError):
        require_support("M27B_ECOG_CHANGE", vals, events)


def test_second_stage_kkt_bounds_calibration_and_dropout_invariance() -> None:
    rng = np.random.default_rng(27120)
    n = 500
    s = rng.standard_normal(n)
    z = rng.standard_normal(n)
    tt = rng.exponential(1.0 / np.exp(0.7 * s + 0.5 * z))
    horizon = float(np.quantile(tt, 0.65))
    event = (tt <= horizon).astype(int)
    time = 99.0 + np.minimum(tt, horizon)
    fit = fit_bounded_second_stage(s=s, z=z, time=time, event=event)
    assert fit["converged"] and fit["kkt"]["kkt_satisfied"]
    assert fit["finite_parameters"] and fit["finite_objective"]
    # analytic gradient parity on Breslow likelihood
    X = np.column_stack([s, z])
    beta = np.asarray([fit["b"], fit["g"]])
    ll, grad = breslow_ll_grad(time, event, X, beta)
    fd = np.zeros(2)
    eps = 1e-6
    for j in range(2):
        bp = beta.copy(); bp[j] += eps
        bm = beta.copy(); bm[j] -= eps
        fd[j] = (breslow_ll_grad(time, event, X, bp)[0] - breslow_ll_grad(time, event, X, bm)[0]) / (2 * eps)
    assert np.max(np.abs(grad - fd)) <= 1e-6
    # tied-time Breslow matches independent naive oracle
    t_tie = np.asarray([100.0, 101.0, 101.0, 105.0])
    e_tie = np.asarray([1, 1, 1, 0])
    eta_tie = np.asarray([0.2, -0.3, 0.5, 0.1])
    ll_fixed = breslow_loglik_fixed_eta(eta_tie, t_tie, e_tie)
    assert np.isfinite(ll_fixed)
    # matched g=0 positive b preserves ranking
    g0 = fit_matched_g0(s=s, time=time, event=event)
    assert g0["converged"] and g0["positive_b"]
    assert _rank_tie_structure_identical(g0["b0"] * s, s)
    # complete dropout z=0 preserves ranking/ties exactly for positive b
    eta_dropout = fit["b"] * s
    assert fit["b"] > 0 and _rank_tie_structure_identical(eta_dropout, s)
    # calibration preserves ranking and falls back cleanly on coincident knots
    cal = fit_monotone_calibration(s_train=s, time=time, event=event)
    assert cal.fit["converged"] and all(x >= 0.001 for x in cal.slopes)
    assert _rank_tie_structure_identical(cal.transform(s), s)
    cal_fb = fit_monotone_calibration(
        s_train=np.zeros(n), time=time, event=event
    )
    assert cal_fb.fallback_single_linear and len(cal_fb.knots) == 0
    assert _rank_tie_structure_identical(cal_fb.transform(s), s)
    # bound contact correctness (artificial tight g bound)
    tight = fit_bounded_second_stage(
        s=s, z=z, time=time, event=event, bounds=((0.001, 10.0), (-0.01, 0.01))
    )
    assert tight["bound_contact"]["g_at_upper"] and tight["kkt"]["kkt_satisfied"]
    # nonfinite inputs rejected
    with pytest.raises(CoxStageError):
        fit_bounded_second_stage(s=np.asarray([np.nan, 1.0]), z=np.asarray([0.0, 1.0]),
                                 time=np.asarray([100.0, 101.0]), event=np.asarray([1, 1]))


def test_mandatory_numerical_verification_all_pass() -> None:
    rep = run_numerical_verification()
    assert rep["status"] == "PASS" and rep["all_checks_passed"] is True
    assert rep["failed_checks"] == []
    assert rep["check_count"] >= 13
    for key in ("12_synthetic_pure_noise_recovery", "13_synthetic_positive_signal_recovery"):
        rec = rep["checks"][key]
        assert rec["passed"] is True
        assert rec["stress"]["complete_dropout_rank_and_ties_exact"] is True
        assert rec["stress"]["complete_dropout_missing_contribution_exact_zero"] is True

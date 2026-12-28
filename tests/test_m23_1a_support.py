from __future__ import annotations

import json
import math
from pathlib import Path

import numpy as np
import pytest

from novartis_pfs.m23_1a.algebra import build_corrected_algebra_matrix, corrected_interval_trial
from novartis_pfs.m23_1a.config import load_config, sha256_file
from novartis_pfs.m23_1a.joint_sim import calibrate_beta, observed_population_c, simulate_joint_cell
from novartis_pfs.m23_1a.selection_sim import calibrate_candidate_signal, simulate_selection_setting
from novartis_pfs.m23_1a.temporal import (
    TemporalPolicyError,
    apply_policy_sources,
    classify_prior_timing,
    run_temporal_adversarial_tests,
    validate_prior_future_start,
    validate_stageinitday,
    _synthetic_sources_with_prior,
)

REPO = Path(__file__).resolve().parents[1]
REPORTS = REPO / "reports"


def _cfg():
    return load_config(REPO / "configs/m23_1a_statistical_temporal_corrections.json")


def test_corrected_algebra_intervals_examples_and_feasibility() -> None:
    cfg, _ = _cfg()
    res = build_corrected_algebra_matrix(cfg)
    assert res["status"] == "PASS" and all(res["checks"].values())
    assert res["grid_counts"]["combinations"] == 81
    assert res["grid_counts"]["point_feasible"] == 79
    assert res["grid_counts"]["point_impossible"] == 2
    ex = res["mandatory_examples"]["S_0.82_R_0.66"]
    assert ex["point_trial_c_index"] == pytest.approx(0.98, abs=1e-12)
    assert ex["trial_interval_from_registry_uncertainty_only"]["unclipped_lower"] == pytest.approx(0.97, abs=1e-12)
    assert ex["trial_interval_from_registry_uncertainty_only"]["unclipped_upper"] == pytest.approx(0.99, abs=1e-12)
    assert ex["trial_interval_from_combined_rounding_only"]["unclipped_lower"] == pytest.approx(0.97, abs=1e-12)
    assert ex["trial_interval_from_combined_rounding_only"]["unclipped_upper"] == pytest.approx(0.99, abs=1e-12)
    assert ex["trial_interval_both_independent_worst_case"]["unclipped_lower"] == pytest.approx(0.96, abs=1e-12)
    assert ex["trial_interval_both_independent_worst_case"]["unclipped_upper"] == pytest.approx(1.00, abs=1e-12)
    # Slope -1 in registry and +2 in combined
    t_lo = corrected_interval_trial(0.82, 0.67, rounding_half_width=0.005, registry_half_width=0.01)["point_trial_c_index"]
    t_hi = corrected_interval_trial(0.82, 0.65, rounding_half_width=0.005, registry_half_width=0.01)["point_trial_c_index"]
    assert (t_lo - t_hi) / 0.02 == pytest.approx(-1.0, abs=1e-12)
    # Boundary crossing intervals explicit and feasible intersections clipped
    high_cross = corrected_interval_trial(0.82, 0.64, rounding_half_width=0.005, registry_half_width=0.01)
    bh = high_cross["trial_interval_both_independent_worst_case"]
    assert bh["unclipped_upper"] > 1.0 and bh["crosses_above_one"]
    assert bh["feasible_intersection_upper"] == 1.0
    high_empty = corrected_interval_trial(0.82, 0.60, rounding_half_width=0.005, registry_half_width=0.01)
    be = high_empty["trial_interval_both_independent_worst_case"]
    assert be["unclipped_lower"] > 1.0 and be["feasible_intersection_nonempty"] is False and be["feasible_intersection_upper"] is None
    low = corrected_interval_trial(0.40, 0.80, rounding_half_width=0.005, registry_half_width=0.01)
    bl = low["trial_interval_both_independent_worst_case"]
    assert bl["unclipped_lower"] < 0.0 and bl["crosses_below_zero"]
    assert bl["feasible_intersection_lower"] == 0.0


def test_joint_two_study_simulation_reproducible_and_calibrated() -> None:
    # Combined = 0.5*R + 0.5*T computed from independent synthetic cohorts.
    br = calibrate_beta(0.66); bt = calibrate_beta(0.82)
    a = simulate_joint_cell(target_r=0.66, target_t=0.82, n_r=60, n_t=40, censor_r=0.4, censor_t=0.4,
                            mechanism="independent_random_exponential", phi=None, n_replicates=8, seed=123,
                            batch_size=4, thresholds=[0.70, 0.80, 0.82], beta_r=br, beta_t=bt)
    b = simulate_joint_cell(target_r=0.66, target_t=0.82, n_r=60, n_t=40, censor_r=0.4, censor_t=0.4,
                            mechanism="independent_random_exponential", phi=None, n_replicates=8, seed=123,
                            batch_size=4, thresholds=[0.70, 0.80, 0.82], beta_r=br, beta_t=bt)
    assert a == b
    assert a["valid_replicates"] + a["invalid_replicates"] == 8
    # Achieved mean combined should be approximately 0.5*(achieved mean R + achieved mean T)
    assert a["combined_score"]["mean"] == pytest.approx(0.5 * (a["achieved_mean_registry_c"] + a["achieved_mean_trial_c"]), abs=1e-12)
    # Zero-exceedance bound formula if zero
    for th, ev in a["threshold_exceedance_raw_strict_greater"].items():
        if ev["count"] == 0:
            assert ev["zero_exceedance_one_sided_95_upper_bound"] == pytest.approx(1 - 0.05 ** (1 / a["valid_replicates"]), abs=1e-12)
    # Censoring calibration / observed population pair check
    obs = observed_population_c(br, 0.4, "independent_random_exponential", phi=None, n_pairs=20000, seed=44)
    assert obs["observed_population_c"] is not None and 0.5 < obs["observed_population_c"] < 1.0
    assert abs(obs["comparability_fraction"] - 0.6) < 0.08


def test_selection_controlled_signal_marginal_quality_and_reproducibility() -> None:
    cal_r = calibrate_candidate_signal(0.66, beta=3.0, censor_fraction=0.4, n_pairs=30000, seed=10)
    cal_t = calibrate_candidate_signal(0.74, beta=3.0, censor_fraction=0.4, n_pairs=30000, seed=11)
    assert cal_r["calibrated_large_pair_c_index"] == pytest.approx(0.66, abs=1e-6)
    assert cal_t["calibrated_large_pair_c_index"] == pytest.approx(0.74, abs=1e-6)
    assert 0.0 < cal_r["w_signal_variance_fraction"] < 0.6
    assert cal_r["a"] > 0 and cal_r["b"] == 1.0
    r = simulate_selection_setting(
        scenario_id="test", target_r=0.66, target_t=0.74, a_r=cal_r["a"], a_t=cal_t["a"],
        w_r=cal_r["w_signal_variance_fraction"], w_t=cal_t["w_signal_variance_fraction"],
        rho_total=0.90, candidate_counts=[1, 3], n_public_r=80, n_public_t=60,
        n_eval_r=80, n_eval_t=60, censor_fraction=0.4, beta_outcome=3.0,
        n_replicates=4, seed=77, thresholds=[0.70, 0.72, 0.74],
    )
    r2 = simulate_selection_setting(
        scenario_id="test", target_r=0.66, target_t=0.74, a_r=cal_r["a"], a_t=cal_t["a"],
        w_r=cal_r["w_signal_variance_fraction"], w_t=cal_t["w_signal_variance_fraction"],
        rho_total=0.90, candidate_counts=[1, 3], n_public_r=80, n_public_t=60,
        n_eval_r=80, n_eval_t=60, censor_fraction=0.4, beta_outcome=3.0,
        n_replicates=4, seed=77, thresholds=[0.70, 0.72, 0.74],
    )
    assert r == r2
    assert r["valid_replicates"] == 4
    assert r["feasibility"] == "FEASIBLE"
    # Achieved correlation near requested target due controlled construction
    assert abs(r["achieved_total_prediction_correlations"]["registry_public_mean"] - 0.90) < 0.06
    assert abs(r["achieved_total_prediction_correlations"]["trial_public_mean"] - 0.90) < 0.06
    # Marginal quality preserved across correlation settings (call rho=0.70 with same calibration)
    r3 = simulate_selection_setting(
        scenario_id="test2", target_r=0.66, target_t=0.74, a_r=cal_r["a"], a_t=cal_t["a"],
        w_r=cal_r["w_signal_variance_fraction"], w_t=cal_t["w_signal_variance_fraction"],
        rho_total=0.70, candidate_counts=[1, 3], n_public_r=80, n_public_t=60,
        n_eval_r=80, n_eval_t=60, censor_fraction=0.4, beta_outcome=3.0,
        n_replicates=4, seed=78, thresholds=[0.70, 0.72, 0.74],
    )
    assert r3["feasibility"] == "FEASIBLE"
    assert abs(r["achieved_marginal_candidate_quality_public"]["combined_c_mean"] - r3["achieved_marginal_candidate_quality_public"]["combined_c_mean"]) < 0.08
    # Infeasible requested correlation recorded without simulation
    infeas = simulate_selection_setting(
        scenario_id="infeas", target_r=0.66, target_t=0.74, a_r=cal_r["a"], a_t=cal_t["a"],
        w_r=cal_r["w_signal_variance_fraction"], w_t=cal_t["w_signal_variance_fraction"],
        rho_total=0.01, candidate_counts=[1], n_public_r=80, n_public_t=60,
        n_eval_r=80, n_eval_t=60, censor_fraction=0.4, beta_outcome=3.0,
        n_replicates=2, seed=79, thresholds=[0.70],
    )
    assert infeas["feasibility"] == "INFEASIBLE_AT_FIXED_MARGINAL_SIGNAL"
    assert infeas["simulation_executed"] is False


def test_temporal_policy_functions_adversarial() -> None:
    adv = run_temporal_adversarial_tests()
    assert adv["status"] == "PASS"
    assert all(v["passed"] for v in adv["tests"].values())
    # STAGEINITDAY bound rules
    assert validate_stageinitday(__import__("pandas").Series(["-30", "0", "50", "99"]))["justified_bound"] == "<=99"
    for bad in ("100", "150"):
        with pytest.raises(TemporalPolicyError):
            validate_stageinitday(__import__("pandas").Series([bad]))
    # Future prior start rejection on all three prior tables
    pid = "0000000000000001"
    for kw in (
        {"prior_med_rows": [{"USUBJID": pid, "PTMEDNAM": "1", "PTMEDSTARTDAY": "150", "PTMEDENDDAY": "", "PTMEDSET": "1", "PTMEDBRESP": "", "PTMEDREAS": ""}]},
        {"prior_rad_rows": [{"USUBJID": pid, "RADIOSTARTDAY": "150", "RADIOENDDAY": "", "RADIOSET": "1", "RADIOLOC": "2"}]},
        {"prior_sur_rows": [{"USUBJID": pid, "SURGERYDAY": "150", "SURGERYRESIDIS": "0"}]},
    ):
        src = _synthetic_sources_with_prior(**kw)
        with pytest.raises(TemporalPolicyError):
            validate_prior_future_start(src)
    # Unknown timing classification counts and conservative policy sources build
    src = _synthetic_sources_with_prior(prior_med_rows=[{"USUBJID": pid, "PTMEDNAM": "1", "PTMEDSTARTDAY": "", "PTMEDENDDAY": "", "PTMEDSET": "1", "PTMEDBRESP": "1", "PTMEDREAS": "1"}])
    c = classify_prior_timing(src)["PriorMED"]
    assert c["unknown_start"] == 1 and c["known_eligible"] == 0
    ps, meta = apply_policy_sources(src, "C_response_reason_exclusion")
    assert ps.supplementary_sources["PriorMED"]["PTMEDBRESP"].iloc[0] == ""
    assert ps.supplementary_sources["PriorMED"]["PTMEDREAS"].iloc[0] == ""

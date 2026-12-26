from __future__ import annotations

import copy
import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from novartis_pfs.m16.config import (
    ALLOWED_STOP_CONDITIONS,
    CHANNELS,
    EXPECTED_DELIVERABLES,
    INDEPENDENT_BASIS,
    JOINT_BASIS,
    PANEL_ORDER,
    M16ConfigError,
    load_m16_config,
    validate_m16_config,
)
from novartis_pfs.m16.eb import EBModelError, IndependentEBModel, JointEBModel
from novartis_pfs.m16.longitudinal import (
    LongitudinalDataError,
    build_measurement_observations,
    orient_score,
)
from novartis_pfs.m16.reconstruction import (
    fit_population_trend,
    forecast_fold,
)
from novartis_pfs.m16.verify import _synthetic_observations, run_numerical_verification

REPO_ROOT = Path(__file__).resolve().parents[1]
CONFIG_PATH = REPO_ROOT / "configs" / "m16_joint_longitudinal_modeling.json"


def test_m16_config_locked_contract_and_sha() -> None:
    config, sha = load_m16_config(CONFIG_PATH)
    assert sha == "f6ff1fb6e4e6b71fafa0153913d4e31824ad95143947263909c7799010760a50"
    assert config["milestone"] == "M16"
    assert config["starting_checkpoint"] == "52a93d873d431906fd984bf7f8c963898be373c7"
    assert tuple(config["measurement_contract"]["channels"]) == CHANNELS
    assert tuple(c["candidate_id"] for c in config["candidate_panel"]) == PANEL_ORDER
    assert config["eb_models"]["independent_downstream_basis"] == list(INDEPENDENT_BASIS)
    assert config["eb_models"]["joint_downstream_basis"] == list(JOINT_BASIS)
    assert config["eb_models"]["regularization"]["cov_shrinkage"] == 0.30
    assert config["eb_models"]["regularization"]["max_em_iterations"] == 300
    assert config["eb_models"]["regularization"]["convergence_tolerance"] == 1e-3
    assert config["eb_models"]["regularization"]["loglik_tolerance"] == 1e-5
    assert config["stage_c_measurement_gate"]["min_total_eligible_forecasts"] == 100
    assert config["stage_c_measurement_gate"]["joint_improvement_vs_best_fixed_simple_min_relative"] == 0.02
    assert config["stage_c_measurement_gate"]["min_folds_joint_better_than_best_fixed_simple"] == 3
    assert config["evaluation"]["stage_e1_rules"]["clean_route"]["clean_delta_vs_k03_min"] == 0.001
    assert config["evaluation"]["stage_e2_rules"]["route_a"]["clean_delta_vs_k03_min"] == 0.003
    assert config["evaluation"]["stage_e2_rules"]["route_b"]["worst_frozen_robustness_delta_vs_k03_min"] == 0.005
    assert config["evaluation"]["bootstrap"]["n_resamples"] == 2000
    assert config["evaluation"]["bootstrap"]["seed"] == 3201
    assert config["resource_policy"]["max_total_compute_threads"] == 4
    assert config["resource_policy"]["max_workers"] == 1
    assert config["resource_policy"]["process_tree_memory_target_gib"] == 2.0
    assert config["resource_policy"]["hard_process_tree_ceiling_gib"] == 10.0
    assert config["resource_policy"]["initial_campaign_wall_budget_seconds"] == 3600
    assert tuple(config["expected_deliverables"]) == EXPECTED_DELIVERABLES
    assert tuple(config["decision_contract"]["allowed_stop_conditions"]) == ALLOWED_STOP_CONDITIONS
    integ = config["integrity_requirements"]
    assert len(integ["preserved_tracked_files_sha256"]) == 632
    assert len(integ["raw_csv_files_sha256"]) == 19
    assert len(integ["m15_reports_sha256"]) == 13
    assert len(integ["private_reference_artifacts_sha256"]) == 4
    assert config["measurement_contract"]["ECOG_ordinal_approximation_explicit"] is True
    assert config["stage_c_measurement_gate"]["outcomes_used_for_audit_or_gate"] is False
    raw = CONFIG_PATH.read_text(encoding="utf-8")
    canonical = json.dumps(json.loads(raw), indent=2, sort_keys=True, allow_nan=False) + "\n"
    assert raw == canonical


@pytest.mark.parametrize(
    "mutator",
    [
        lambda c: c["scope_and_constraints"].__setitem__("cpu_only", False),
        lambda c: c["scope_and_constraints"].__setitem__("no_confirmation_partition_access", False),
        lambda c: c["measurement_contract"].__setitem__("day_max", 100.0),
        lambda c: c["measurement_contract"]["orientation_map"].__setitem__("SCORE1", "original_0_to_100_higher_worse"),
        lambda c: c["measurement_contract"].__setitem__("ECOG_ordinal_approximation_explicit", False),
        lambda c: c["eb_models"]["regularization"].__setitem__("cov_shrinkage", 0.1),
        lambda c: c["eb_models"]["regularization"].__setitem__("max_em_iterations", 200),
        lambda c: c["eb_models"].__setitem__("fixed_unit_loadings", False),
        lambda c: c["eb_models"].__setitem__("joint_shared_dimensions", 3),
        lambda c: c["stage_c_measurement_gate"].__setitem__("joint_improvement_vs_best_fixed_simple_min_relative", 0.01),
        lambda c: c["stage_c_measurement_gate"].__setitem__("min_total_eligible_forecasts", 50),
        lambda c: c["stage_c_measurement_gate"].__setitem__("outcomes_used_for_audit_or_gate", True),
        lambda c: c["candidate_panel"][1].__setitem__("candidate_id", "BAD"),
        lambda c: c["candidate_panel"][2].__setitem__("matched_control", "REF_K03"),
        lambda c: c["survival_modeling"].__setitem__("component_a_params", {**c["survival_modeling"]["component_a_params"], "eta": 0.1}),
        lambda c: c["survival_modeling"].__setitem__("equal_component_weights", [0.5, 0.5, 0.0]),
        lambda c: c["evaluation"]["stage_e1_rules"]["clean_route"].__setitem__("clean_delta_vs_k03_min", 0.0005),
        lambda c: c["evaluation"]["stage_e2_rules"]["route_a"].__setitem__("clean_delta_vs_k03_min", 0.001),
        lambda c: c["evaluation"]["bootstrap"].__setitem__("seed", 1),
        lambda c: c["evaluation"].__setitem__("disclose_accumulated_development_selection_uncertainty", False),
        lambda c: c["scenarios"].__setitem__("outcomes_unchanged", False),
        lambda c: c["decision_contract"]["allowed_stop_conditions"].pop(),
        lambda c: c["expected_deliverables"].pop(),
        lambda c: c["resource_policy"].__setitem__("initial_campaign_wall_budget_seconds", 7200),
    ],
)
def test_m16_config_rejects_tampering(mutator) -> None:
    config, _ = load_m16_config(CONFIG_PATH)
    tampered = copy.deepcopy(config)
    mutator(tampered)
    with pytest.raises(M16ConfigError):
        validate_m16_config(tampered)


def test_measurement_loading_conflicts_orientation_and_window() -> None:
    # Orientation conventions.
    assert orient_score(3.0, "ECOG") == 3.0
    assert orient_score(70.0, "SCORE1") == 30.0
    assert orient_score(70.0, "SCORE2") == 30.0
    assert orient_score(70.0, "SCORE3") == 70.0
    assert orient_score(70.0, "SCORE4") == 70.0
    assert orient_score(70.0, "SCORE5") == 30.0
    with pytest.raises(LongitudinalDataError):
        orient_score(1.0, "SCORE9")

    raw = {
        "ECOG": pd.DataFrame(
            [
                ("p1", "0", "1"),
                ("p1", "0", "1"),      # identical duplicate collapsed
                ("p1", "10", "2"),
                ("p1", "10", "3"),     # same-day conflict excluded
                ("p1", "100", "4"),    # outside authorized window
                ("p1", "20", ""),      # raw missing ignored
                ("p2", "-5", "0"),
                ("p2", "20", "1"),
            ],
            columns=["USUBJID", "ECOGDAY", "ECOG"],
        ),
        "QS1": pd.DataFrame(
            [
                ("p1", "0", "50", "60", "10"),
                ("p1", "0", "70", "", "20"),
                ("p2", "5", "40", "80", "30"),
            ],
            columns=["USUBJID", "QSDAY", "SCORE1", "SCORE2", "SCORE3"],
        ),
        "QS2": pd.DataFrame(
            [
                ("p1", "-35", "10", "20"),  # outside window (<-28)
                ("p1", "5", "30", "40"),
                ("p2", "5", "15", "25"),
            ],
            columns=["USUBJID", "QSDAY", "SCORE4", "SCORE5"],
        ),
    }
    obs, meta = build_measurement_observations(raw, ["p1", "p2"])
    assert meta["duplicate_identical_ecog_rows_collapsed"] == 1
    assert meta["conflicting_ecog_patient_days_excluded"] == 1
    assert meta["qsv_same_day_median_applied_groups"] == 2
    assert meta["raw_missing_values_ignored"]["ECOG"] == 1
    assert meta["raw_missing_values_ignored"]["SCORE2"] == 1
    assert meta["records_outside_window_excluded"]["ECOG"] == 1
    assert meta["records_outside_window_excluded"]["SCORE4"] == 1
    assert meta["records_outside_window_excluded"]["SCORE5"] == 1
    # Canonical uniqueness and actual days/conflict exclusion.
    assert not bool(obs.duplicated(["USUBJID", "channel", "day"]).any())
    p1_ecog = obs[(obs.USUBJID == "p1") & (obs.channel == "ECOG")]
    assert sorted(p1_ecog.day.tolist()) == [0.0]
    assert p1_ecog.oriented_value.tolist() == [1.0]
    # QoL same-day median then orientation.
    p1_s1 = obs[(obs.USUBJID == "p1") & (obs.channel == "SCORE1")].iloc[0]
    assert p1_s1.raw_value == 60.0 and p1_s1.oriented_value == 40.0 and p1_s1.day == 0.0
    p1_s2 = obs[(obs.USUBJID == "p1") & (obs.channel == "SCORE2")].iloc[0]
    assert p1_s2.raw_value == 60.0 and p1_s2.oriented_value == 40.0
    p1_s3 = obs[(obs.USUBJID == "p1") & (obs.channel == "SCORE3")].iloc[0]
    assert p1_s3.raw_value == 15.0 and p1_s3.oriented_value == 15.0
    p2_s5 = obs[(obs.USUBJID == "p2") & (obs.channel == "SCORE5")].iloc[0]
    assert p2_s5.raw_value == 25.0 and p2_s5.oriented_value == 75.0
    assert bool(((obs.day >= -28.0) & (obs.day <= 99.0)).all())
    # Row-order invariance of canonical observations.
    raw_rev = {k: v.iloc[::-1].reset_index(drop=True) for k, v in raw.items()}
    obs_rev, meta_rev = build_measurement_observations(raw_rev, ["p1", "p2"])
    assert obs_rev.equals(obs)
    assert meta_rev == meta
    out_of_window, meta_out = build_measurement_observations(
        {**raw, "ECOG": pd.DataFrame([("p1", "100", "1")], columns=["USUBJID", "ECOGDAY", "ECOG"])},
        ["p1"],
    )
    assert not bool(out_of_window.channel.eq("ECOG").any())
    assert meta_out["records_outside_window_excluded"]["ECOG"] == 1
    with pytest.raises(LongitudinalDataError):
        build_measurement_observations(
            {**raw, "ECOG": pd.DataFrame([("p1", "not-a-day", "1")], columns=["USUBJID", "ECOGDAY", "ECOG"])},
            ["p1"],
        )


def test_eb_models_synthetic_recovery_basis_and_window_guards() -> None:
    obs, true_b, _meta = _synthetic_observations(seed=101, n_patients=60)
    ids = [f"p{i:03d}" for i in range(len(true_b))]
    indep = IndependentEBModel.fit(obs, ids)
    joint = JointEBModel.fit(obs, ids)
    assert indep.diagnostics["converged"] is True
    assert joint.diagnostics["converged"] is True
    assert joint.diagnostics["iterations"] <= joint.diagnostics["em_max_iterations"]
    for ch in CHANNELS:
        dmat = np.asarray(indep.D[ch], dtype=float)
        assert np.linalg.eigvalsh(dmat).min() > 0.0
        assert indep.sigma2[ch] > 0.0
        assert np.isfinite(indep.alpha[ch]) and np.isfinite(indep.beta[ch])
    assert np.linalg.eigvalsh(np.asarray(joint.D, dtype=float)).min() > 0.0
    assert all(np.isfinite(v) and v > 0 for v in joint.sigma2.values())
    # Downstream independent basis length 2 and three summaries recorded.
    sample = list(obs.loc[obs.USUBJID.eq("p000"), ["channel", "day", "oriented_value"]].itertuples(index=False, name=None))
    js = joint.patient_summaries_from_raw_rows(sample)
    ins = indep.patient_summaries_from_raw_rows(sample)
    assert js["basis_names"] == list(JOINT_BASIS) and len(js["basis"]) == 2
    assert ins["basis_names"] == list(INDEPENDENT_BASIS) and len(ins["basis"]) == 2
    assert set(js["summaries"]) == {"joint_day0_level", "joint_change_through_day99", "joint_day99_level"}
    assert set(ins["summaries"]) == {"indep_day0_level", "indep_change_through_day99", "indep_day99_level"}
    assert abs(js["summaries"]["joint_day0_level"] + js["summaries"]["joint_change_through_day99"] - js["summaries"]["joint_day99_level"]) < 1e-12
    assert abs(ins["summaries"]["indep_day0_level"] + ins["summaries"]["indep_change_through_day99"] - ins["summaries"]["indep_day99_level"]) < 1e-12
    # Sparse/empty history equals training population expectation, deterministic and finite.
    empty_j = joint.patient_summaries_from_raw_rows([])
    empty_i = indep.patient_summaries_from_raw_rows([])
    assert abs(empty_j["summaries"]["joint_day0_level"] - float(np.mean(list(joint.alpha.values())))) < 1e-12
    assert abs(empty_i["summaries"]["indep_day0_level"] - float(np.mean(list(indep.alpha.values())))) < 1e-12
    assert empty_j == joint.patient_summaries_from_raw_rows([])
    assert empty_i == indep.patient_summaries_from_raw_rows([])
    # Window guards.
    with pytest.raises(LongitudinalDataError):
        joint.patient_summaries_from_raw_rows([("ECOG", 99.5, 1.0)])
    with pytest.raises(LongitudinalDataError):
        indep.patient_summaries_from_raw_rows([("ECOG", -29.0, 1.0)])
    # Actual-day semantics change trajectory summary.
    early = joint.patient_summaries_from_raw_rows([("ECOG", 0.0, 1.0)])["summaries"]
    late = joint.patient_summaries_from_raw_rows([("ECOG", 99.0, 1.0)])["summaries"]
    assert early != late
    # Row-order invariance at fit level.
    obs_shuf = obs.sample(frac=1.0, random_state=13).reset_index(drop=True)
    joint_shuf = JointEBModel.fit(obs_shuf, ids)
    assert joint_shuf.alpha == joint.alpha and joint_shuf.beta == joint.beta
    assert joint_shuf.D == joint.D and joint_shuf.sigma2 == joint.sigma2
    # No-validation/extra rows influence fit.
    extra = pd.DataFrame(
        [{"USUBJID": "EXTRA", "channel": "ECOG", "day": 0.0, "oriented_value": 4.0}]
    )
    joint_extra = JointEBModel.fit(pd.concat([obs, extra], ignore_index=True), ids)
    assert joint_extra.alpha == joint.alpha and joint_extra.D == joint.D
    with pytest.raises(EBModelError):
        JointEBModel.fit(pd.DataFrame(columns=["USUBJID", "channel", "day", "oriented_value"]), ids)


def test_numerical_verification_all_checks_pass() -> None:
    verification = run_numerical_verification()
    assert verification["all_checks_passed"] is True
    assert verification["checks"]["synthetic_random_effect_recovery"]["passed"] is True
    assert verification["checks"]["synthetic_random_effect_recovery"]["joint_posterior_b0_correlation_with_truth"] > 0.7
    assert verification["checks"]["synthetic_random_effect_recovery"]["joint_posterior_b1_correlation_with_truth"] > 0.5
    assert verification["checks"]["determinism_and_row_order"]["independent_row_order_invariant"] is True
    assert verification["checks"]["determinism_and_row_order"]["joint_row_order_invariant"] is True
    assert verification["checks"]["training_only_target_independent"]["passed"] is True
    assert verification["checks"]["no_observations_after_day99_window"]["passed"] is True
    assert verification["checks"]["numerical_convergence"]["passed"] is True


def test_stage_c_forecast_holdout_strictly_earlier_and_finite() -> None:
    # Small deterministic synthetic fixture: each patient has ECOG at days 0 and 56,
    # SCORE1 at days 0 and 28, and SCORE4 only at day 0 (not eligible).
    rows = []
    rng = np.random.default_rng(7)
    for i in range(24):
        pid = f"q{i:03d}"
        base_ecog = float(i % 3)
        rows.append({"USUBJID": pid, "channel": "ECOG", "day": 0.0, "oriented_value": base_ecog, "raw_value": base_ecog})
        rows.append({"USUBJID": pid, "channel": "ECOG", "day": 56.0, "oriented_value": float(np.clip(base_ecog + rng.normal(0.2, 0.3), 0, 4)), "raw_value": float(np.clip(base_ecog + rng.normal(0.2, 0.3), 0, 4))})
        s1 = float(40 + (i % 5) * 5)
        rows.append({"USUBJID": pid, "channel": "SCORE1", "day": 0.0, "oriented_value": s1, "raw_value": s1})
        rows.append({"USUBJID": pid, "channel": "SCORE1", "day": 28.0, "oriented_value": float(np.clip(s1 + rng.normal(0.0, 4.0), 0, 100)), "raw_value": float(np.clip(s1 + rng.normal(0.0, 4.0), 0, 100))})
        s4 = float(20 + (i % 4) * 5)
        rows.append({"USUBJID": pid, "channel": "SCORE4", "day": 0.0, "oriented_value": s4, "raw_value": s4})
    obs = pd.DataFrame(rows)
    # Align duplicated raw/oriented for EC0G/SCORE1 (ECOG orientation original, SCORE1 already oriented).
    # Build raw values consistent with orientation for QoL: raw = 100 - oriented for SCORE1.
    obs.loc[obs.channel.eq("SCORE1"), "raw_value"] = 100.0 - obs.loc[obs.channel.eq("SCORE1"), "oriented_value"]
    train_ids = [f"q{i:03d}" for i in range(16)]
    val_ids = [f"q{i:03d}" for i in range(16, 24)]
    train_obs = obs.loc[obs.USUBJID.isin(train_ids)].reset_index(drop=True)
    indep = IndependentEBModel.fit(train_obs, train_ids)
    joint = JointEBModel.fit(train_obs, train_ids)
    pop = fit_population_trend(train_obs, train_ids, joint.standardization)
    forecast_rows, iso = forecast_fold(
        observations=obs,
        train_ids=train_ids,
        val_ids=val_ids,
        model_indep=indep,
        model_joint=joint,
        population_trend=pop,
        standardization=joint.standardization,
    )
    assert iso["isolation_checks_passed"] is True
    # Every validation patient has ECOG and SCORE1 eligible -> 8*2 forecasts; SCORE4 not eligible.
    assert len(forecast_rows) == 16
    assert sorted({r["channel"] for r in forecast_rows}) == ["ECOG", "SCORE1"]
    for r in forecast_rows:
        assert r["target_day"] in (56.0, 28.0)
        assert np.isfinite(r["actual_standardized"])
        for m in ("population_trend", "last_available_earlier_measurement", "independent_eb", "joint_eb"):
            assert np.isfinite(r["metrics"][m]["pred"])
            assert np.isfinite(r["metrics"][m]["error"])
        # Later same-day observations across channels are excluded: earlier count must
        # equal rows strictly before target day across all channels.
        pid = r["USUBJID"]
        expected_earlier = int((obs.loc[obs.USUBJID.eq(pid), "day"] < r["target_day"]).sum())
        assert r["n_earlier_observations"] == expected_earlier
        if r["channel"] == "ECOG":
            assert 0 <= r["metrics"]["joint_eb"]["ecog_ordinal_pred"] <= 4
    # Strictly no future rows: earlier count excludes same-day observations at target day.
    assert any(r["target_day"] == 56.0 and r["n_earlier_observations"] == 4 for r in forecast_rows)
    assert any(r["target_day"] == 28.0 and r["n_earlier_observations"] == 3 for r in forecast_rows)

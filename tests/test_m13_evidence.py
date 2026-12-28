from __future__ import annotations

import csv
import json
import re
from pathlib import Path

import pytest

from novartis_pfs.m13.config import (
    ALL_ROBUSTNESS_SCENARIOS,
    ALL_SCENARIOS,
    EXPECTED_DELIVERABLES,
    FROZEN_ROBUSTNESS_SCENARIOS,
    FROZEN_SCHEDULE_SCENARIOS,
    PANEL_ORDER,
    REFERENCE_ID,
    STANDALONE_CANDIDATES,
    ENSEMBLE_CANDIDATES,
    load_m13_config,
    sha256_file,
)

REPO_ROOT = Path(__file__).resolve().parents[1]
CONFIG_PATH = REPO_ROOT / "configs" / "m13_multihorizon_survival.json"

EXPECTED_HASHES = {
    "configs/m13_multihorizon_survival.json": "fb65e981828d7e875e9f918e3722961a8a641d357e3cb97570822461194097d8",
    "reports/m13_novelty_audit.json": "eab9aa9102c0cce837d29930df8ff9132b76116eb75b8ea525c8f8c0992fdec8",
    "reports/m13_objective_verification.json": "4d9f32652d400af4313ef60b425748702951175badc57bc830c9a6205ef55a14",
    "reports/m13_horizon_support.json": "e9f2608329427b8579fba4adc558a332048426c36bdb8431a34091bdbca04e85",
    "reports/m13_stage_b_screening.json": "d37c63e1c97317ab8c07e2dbd41374c41a528d1f0e87aa87ccbce836d61bd44b",
    "reports/m13_cv_results.json": "ab3902134b47f1d9dda6684e9cbe4b4df115f907d01fe680af93623a86203f94",
    "reports/m13_robustness_results.json": "e7e133ce5fa99d519fbc9b7e02ba4df1d9c86c65dae1477209b9df8e80fdd214",
    "reports/m13_survival_curve_diagnostics.json": "f592b406eb2668740f3e5f3b9d6caf084aa59fbef833c4c13e66a0b6900dd241",
    "reports/m13_complementarity.json": "f136979662f8d982af1b378d6f2fb13fc4ff1d6a288e33069c60349e1622710a",
    "reports/m13_candidate_comparison.csv": "ea657e06d0427fb6c7437047d954d56f0cb0482aa686f68d0e61509f0f0362e7",
    "reports/m13_runtime_resources.json": "9a5e561f0d81c46f47e98039923ffad256859b883f01a2138cff9a927668cb0b",
    "reports/M13_multihorizon_survival_learning.md": "c2d7c8cbf982f2f6ce021ea5c8c803704f87d89973dead62bedb5a4d355da028",
    "reports/m13_domain_specialization_assessment.json": "9ab63509ea017571958a7e0e4c0a724e0a197ef5954523c1cc7f3a365d4d0b39",
}
JSON_REPORTS = (
    "reports/m13_novelty_audit.json",
    "reports/m13_objective_verification.json",
    "reports/m13_horizon_support.json",
    "reports/m13_stage_b_screening.json",
    "reports/m13_cv_results.json",
    "reports/m13_robustness_results.json",
    "reports/m13_survival_curve_diagnostics.json",
    "reports/m13_complementarity.json",
    "reports/m13_runtime_resources.json",
    "reports/m13_domain_specialization_assessment.json",
)


def _load(rel: str) -> dict:
    return json.loads((REPO_ROOT / rel).read_text(encoding="utf-8"))


def test_m13_deliverables_hashes_canonical_json_and_csv() -> None:
    assert set(EXPECTED_DELIVERABLES).issubset(EXPECTED_HASHES)
    assert set(EXPECTED_HASHES) == set(EXPECTED_DELIVERABLES) | {"reports/m13_domain_specialization_assessment.json"}
    for rel, expected in EXPECTED_HASHES.items():
        assert (REPO_ROOT / rel).is_file(), rel
        assert sha256_file(REPO_ROOT / rel) == expected, rel
    config, sha = load_m13_config(CONFIG_PATH)
    assert sha == EXPECTED_HASHES["configs/m13_multihorizon_survival.json"]
    assert config["milestone"] == "M13"
    for rel in JSON_REPORTS:
        raw = (REPO_ROOT / rel).read_text(encoding="utf-8")
        payload = json.loads(raw)
        canonical = json.dumps(payload, indent=2, sort_keys=True, allow_nan=False) + "\n"
        assert raw == canonical, rel
    raw_csv = (REPO_ROOT / "reports/m13_candidate_comparison.csv").read_bytes()
    assert b"\r\n" not in raw_csv
    reader = csv.DictReader(raw_csv.decode("utf-8").splitlines())
    rows = list(reader)
    assert len(rows) == 11
    assert [r["candidate_id"] for r in rows] == list(PANEL_ORDER)
    assert list(rows[0]) == [
        "candidate_id", "role", "family", "representation", "new_component_candidate",
        "stage_b_clean_primary", "stage_b_clean_delta_vs_k03", "stage_b_nonnegative_folds",
        "stage_b_worst_robustness_delta", "stage_b_mean_robustness_delta",
        "stage_b_worst_frozen13_delta", "stage_b_worst_feature_block_delta",
        "stage_b_worst_schedule_delta", "stage_b_mean_schedule_delta",
        "stage_b_clean_route_pass", "stage_b_robustness_route_pass", "stage_b_passed",
        "stage_c_activated", "stage_c_clean_primary", "stage_c_clean_delta_vs_k03",
        "stage_c_worst_robustness_delta", "stage_c_mean_robustness_delta",
        "stage_c_worst_schedule_delta", "stage_c_mean_schedule_delta",
        "stage_c_route_a_pass", "stage_c_route_b_pass", "stage_c_recommended_exploratory_improvement",
    ]
    row_map = {r["candidate_id"]: r for r in rows}
    assert row_map[REFERENCE_ID]["role"] == "reference"
    assert row_map[REFERENCE_ID]["stage_b_clean_primary"] == "0.656512461210"
    assert row_map[REFERENCE_ID]["stage_b_clean_delta_vs_k03"] == "+0.000000000000"
    assert row_map[REFERENCE_ID]["stage_b_passed"] == "False"
    for cid in STANDALONE_CANDIDATES + ENSEMBLE_CANDIDATES:
        row = row_map[cid]
        assert row["stage_b_passed"] == "False"
        assert row["stage_b_clean_route_pass"] == "False"
        assert row["stage_b_robustness_route_pass"] == "False"
        assert row["stage_c_activated"] == "False"
        assert row["stage_c_clean_primary"] == ""
        assert row["stage_c_clean_delta_vs_k03"] == ""
        assert row["stage_c_recommended_exploratory_improvement"] == ""
    assert not (REPO_ROOT / "submission.csv").exists()
    assert sorted(p.name for p in (REPO_ROOT / "notebooks").glob("*.ipynb")) == [
        "k01_ecog_calibration.ipynb", "k02_xgb_aft_ecog.ipynb", "k03_three_family_ensemble.ipynb",
        "k04_1_native_runtime_ensemble.ipynb", "k04_1a_native_runtime_ensemble.ipynb",
        "k04_full_data_three_family_ensemble.ipynb",
        "k05_enhanced_three_family_ensemble.ipynb",
    ]
    assert sorted(p.name for p in (REPO_ROOT / "notebooks/research").glob("*.ipynb")) == [
        "m8b_gpu_foundation_screening.ipynb", "m8b_gpu_preflight.ipynb",
        "m8b_gpu_stage_c_validation.ipynb", "m8b_gpu_stage_d_robustness.ipynb",
    ]


def test_m13_reports_are_aggregate_only_without_patient_ids() -> None:
    train_ids = set()
    with (REPO_ROOT / "data/train.csv").open(encoding="utf-8", newline="") as handle:
        for row in csv.DictReader(handle):
            train_ids.add(str(row["USUBJID"]))
    assert len(train_ids) == 1146
    for rel in EXPECTED_HASHES:
        if rel == "configs/m13_multihorizon_survival.json":
            continue
        text = (REPO_ROOT / rel).read_text(encoding="utf-8")
        assert '"USUBJID":' not in text, rel
        assert '"PROGRESSDAY":' not in text, rel
        toks = set(re.findall(r"(?<![0-9a-fA-F])[0-9a-f]{16}(?![0-9a-fA-F])", text))
        assert sorted(toks & train_ids) == [], rel
        assert not re.search(r"\bCDK\d{2,}\b", text), rel


def test_m13_stage_a_novelty_objective_and_reference() -> None:
    novelty = _load("reports/m13_novelty_audit.json")
    assert novelty["milestone"] == "M13"
    assert novelty["frozen_methods"]["horizons_days"] == [90.0, 180.0, 365.0, 540.0, 730.0, 1095.0]
    assert novelty["frozen_methods"]["interval_boundaries_days"] == [0.0, 90.0, 180.0, 365.0, 540.0, 730.0, 1095.0]
    assert novelty["frozen_methods"]["no_new_raw_features"] is True
    assert novelty["frozen_methods"]["ensemble_weights"] == {"k03_reference": 2.0 / 3.0, "new_component": 1.0 / 3.0}
    assert len(novelty["predeclared_panel"]) == 11
    assert novelty["predeclared_panel"][0]["candidate_id"] == REFERENCE_ID
    refs = novelty["references"]
    assert refs["k03_exact_reference_reproduced"] is True
    assert refs["k03_reconstructed_clean_primary"] == pytest.approx(0.649927529242, abs=1e-9)
    assert refs["k03_reconstructed_repeat_2027_primary"] == pytest.approx(0.656512461210, abs=1e-9)
    assert refs["k03_reconstructed_worst_frozen_primary"] == pytest.approx(0.642222758886, abs=1e-9)
    assert refs["k03_reconstructed_mean_frozen_primary"] == pytest.approx(0.647185483631, abs=1e-9)
    for component in ("family_A_ipcw_multi_horizon_xgb", "family_B_piecewise_exponential_xgb", "family_C_pseudo_rmst_xgb"):
        assert novelty["proposed_novel_components"][component]["novelty"]

    obj = _load("reports/m13_objective_verification.json")
    checks = obj["checks"]
    assert checks["all_checks_passed"] is True
    assert checks["horizon_edge_cases"]["observed_event_before_H_positive"] is True
    assert checks["horizon_edge_cases"]["observed_event_on_H_positive"] is True
    assert checks["horizon_edge_cases"]["observed_event_after_H_negative"] is True
    assert checks["horizon_edge_cases"]["right_censoring_before_H_excluded"] is True
    assert checks["horizon_edge_cases"]["right_censoring_on_H_excluded"] is True
    assert checks["horizon_edge_cases"]["right_censoring_after_H_negative"] is True
    assert checks["horizon_edge_cases"]["ipcw_weight_correctness_verified"] is True
    assert checks["zero_exposure_rejection"] == {"zero_time_rejected": True, "duplicate_boundary_rejected": True}
    assert checks["person_period_exposure_accounting"]["no_zero_exposure"] is True
    assert checks["person_period_exposure_accounting"]["event_at_100_exposure_and_events"] == [[90.0, 10.0], [0, 1]]
    assert checks["ipcw_weight_correctness"]["supports_tie_rule"] is True
    assert checks["explicit_horizon_support_failures"]["small_count_support_failed"] is True
    assert checks["explicit_horizon_support_failures"]["weight_support_failed"] is True
    assert checks["explicit_horizon_support_failures"]["fail_closed_raises"] is True
    assert checks["pwe_objective_and_hazards"]["likelihood_equivalence_verified"] is True
    assert checks["pwe_objective_and_hazards"]["absolute_equivalence_error"] < 1e-9
    assert checks["pwe_objective_and_hazards"]["hazards_finite_nonnegative"] is True
    assert checks["pwe_objective_and_hazards"]["survival_finite_bounded_nonincreasing"] is True
    assert checks["monotone_survival_projection"]["verified"] is True
    assert checks["rmst_integration_accuracy"]["linear_survival_exact_rmst"] == pytest.approx(547.5, abs=1e-9)
    assert checks["rmst_integration_accuracy"]["constant_survival_rmst"] == pytest.approx(1095.0, abs=1e-9)
    assert checks["rmst_integration_accuracy"]["exact_pwe_constant_hazard_abs_error"] < 1e-9
    assert checks["risk_direction_and_ecdf"]["higher_hazard_has_larger_risk"] is True
    assert checks["risk_direction_and_ecdf"]["deterministic_ecdf_equal"] is True
    assert checks["prediction_row_order_and_batch_invariance"]["all_exact_or_tiny_tolerance"] is True
    assert checks["local_cpu_compatibility"]["objective_fits_completed_on_cpu"] is True
    assert checks["local_cpu_compatibility"]["no_gpu_used"] is True
    ref = obj["k03_reference"]
    assert ref["status"] == "PASS" and ref["all_reference_checks_passed"] is True
    assert ref["m7_component_checkpoints_verified"] == 45
    assert ref["k03_schedule_caches_verified"] == 15
    assert ref["reconstructed_clean_primary"] == pytest.approx(0.649927529242, abs=1e-9)
    assert ref["reconstructed_repeat_means"]["2027"] == pytest.approx(0.656512461210, abs=1e-9)
    assert ref["reconstructed_worst_frozen_scenario"] == "S05d_longitudinal_absent"
    assert ref["reconstructed_worst_frozen_primary"] == pytest.approx(0.642222758886, abs=1e-9)
    assert ref["reconstructed_mean_frozen_primary"] == pytest.approx(0.647185483631, abs=1e-9)
    assert ref["reconstructed_worst_schedule_scenario"] == "SCHED_EARLY_FOLLOWUP_RETAINED"
    assert ref["reconstructed_worst_schedule_primary"] == pytest.approx(0.645894920163, abs=1e-8)
    assert ref["reconstructed_mean_schedule_primary"] == pytest.approx(0.6481294850005804, abs=1e-8)

    hs = _load("reports/m13_horizon_support.json")
    assert hs["training_outcomes_only"] is True
    assert hs["validation_or_confirmation_outcomes_used"] is False
    assert hs["folds_checked"] == 15
    assert hs["all_horizons_and_targets_supported"] is True
    assert hs["pwe_all_folds_supported"] is True
    assert hs["pseudo_rmst730_all_folds_supported"] is True
    assert hs["pseudo_rmst730_min_at_risk"] == 361
    assert hs["pseudo_rmst730_min_observed_events_by_horizon"] == 288
    assert len(hs["ipcw_horizon_summary"]) == 6
    horizon_map = {int(r["horizon_days"]): r for r in hs["ipcw_horizon_summary"]}
    assert horizon_map[1095]["all_folds_supported"] is True
    assert horizon_map[1095]["at_risk_ge_horizon_min"] == 265
    assert horizon_map[1095]["positive_count_min"] == 355
    assert horizon_map[1095]["negative_count_min"] == 265
    assert horizon_map[1095]["min_censoring_survival_used_min"] == pytest.approx(0.7247697641797355, abs=1e-12)
    assert horizon_map[1095]["max_ipcw_weight_max"] == pytest.approx(1.379748506936901, abs=1e-12)
    assert horizon_map[1095]["effective_sample_size_total_min"] == pytest.approx(615.0022084252206, abs=1e-9)
    assert horizon_map[1095]["effective_sample_size_fraction_min"] == pytest.approx(0.9882961745060689, abs=1e-12)
    assert all(r["all_folds_supported"] for r in hs["ipcw_horizon_summary"])
    assert len(hs["pwe_interval_summary"]) == 6
    interval_map = {r["interval_index"]: r for r in hs["pwe_interval_summary"]}
    assert interval_map[1]["at_risk_min"] == 774 and interval_map[1]["progression_events_min"] == 46
    assert interval_map[6]["at_risk_min"] == 361 and interval_map[6]["progression_events_min"] == 63
    assert all(r["all_folds_supported"] for r in hs["pwe_interval_summary"])
    assert len(hs["per_fold"]) == 15
    assert all(f["pwe_person_period_support"]["zero_exposure_records"] == 0 for f in hs["per_fold"])
    assert all(f["pwe_person_period_support"]["supported"] is True for f in hs["per_fold"])
    assert all(f["pseudo_rmst730_support"]["supported"] is True for f in hs["per_fold"])


def test_m13_stage_b_negative_screening_results_and_bootstrap() -> None:
    sb = _load("reports/m13_stage_b_screening.json")
    assert sb["stage_c_activated"] is False
    assert sb["passed_candidates"] == []
    assert sb["hard_diagnostics_passed"] is True
    assert sb["reference_k03_same_folds_primary_c_index"] == pytest.approx(0.656512461210, abs=1e-9)
    assert sb["reference_k03_expected_same_fold_primary"] == pytest.approx(0.656512461210, abs=1e-9)
    assert len(sb["folds"]) == 5
    for fold in sb["folds"]:
        assert isinstance(fold["split_fingerprint"], str) and len(fold["split_fingerprint"]) == 64
        int(fold["split_fingerprint"], 16)
    assert [(f["repeat_seed"], f["outer_fold"]) for f in sb["folds"]] == [(2027, i) for i in range(5)]
    assert set(sb["candidates"]) == set(PANEL_ORDER)
    expected_clean = {
        "REF_K03_CLEAN": 0.656512461210,
        "M13_IPCW_XGB_COMPACT": 0.646222675139,
        "M13_IPCW_XGB_TRANSFER": 0.640063734031,
        "M13_PWE_XGB_COMPACT": 0.648894444194,
        "M13_PWE_XGB_TRANSFER": 0.628078497333,
        "M13_PSEUDO_RMST730_XGB_COMPACT": 0.647820556999,
        "M13_ENS_K03_IPCW_XGB_COMPACT": 0.654716827085,
        "M13_ENS_K03_IPCW_XGB_TRANSFER": 0.656994705964,
        "M13_ENS_K03_PWE_XGB_COMPACT": 0.656111142717,
        "M13_ENS_K03_PWE_XGB_TRANSFER": 0.653803445622,
        "M13_ENS_K03_PSEUDO_RMST730_XGB_COMPACT": 0.655824312880,
    }
    expected_delta = {
        "M13_IPCW_XGB_COMPACT": -0.010289786071,
        "M13_IPCW_XGB_TRANSFER": -0.016448727179,
        "M13_PWE_XGB_COMPACT": -0.007618017016,
        "M13_PWE_XGB_TRANSFER": -0.028433963877,
        "M13_PSEUDO_RMST730_XGB_COMPACT": -0.008691904211,
        "M13_ENS_K03_IPCW_XGB_COMPACT": -0.001795634125,
        "M13_ENS_K03_IPCW_XGB_TRANSFER": 0.000482244754,
        "M13_ENS_K03_PWE_XGB_COMPACT": -0.000401318493,
        "M13_ENS_K03_PWE_XGB_TRANSFER": -0.002709015588,
        "M13_ENS_K03_PSEUDO_RMST730_XGB_COMPACT": -0.000688148330,
    }
    for cid in PANEL_ORDER:
        c = sb["candidates"][cid]
        assert c["clean_primary_c_index"] == pytest.approx(expected_clean[cid], abs=1e-9), cid
        assert c["hard_diagnostics_passed"] is True
        assert c["passed_stage_b"] is False
        assert "worst_robustness_improvement_below_+0.005" in c["robustness_route_reasons"]
        if cid != REFERENCE_ID:
            assert c["delta_vs_k03_clean"] == pytest.approx(expected_delta[cid], abs=1e-9), cid
            assert "clean_delta_below_+0.001" in c["clean_route_reasons"]
            assert c["clean_route_pass"] is False and c["robustness_route_pass"] is False
            assert c["eligible_panel_candidate"] is True
        else:
            assert c["delta_vs_k03_clean"] == 0.0
            assert c["eligible_panel_candidate"] is False
            assert "not_eligible_panel_candidate" in c["clean_route_reasons"]
            assert "not_eligible_panel_candidate" in c["robustness_route_reasons"]
    trans_ens = sb["candidates"]["M13_ENS_K03_IPCW_XGB_TRANSFER"]
    assert trans_ens["nonnegative_fold_count_vs_k03"] == 2
    assert trans_ens["worst_robustness_scenario"] == "M12C_S_PRIOR_MODALITIES_UNAVAILABLE"
    assert trans_ens["worst_robustness_delta"] == pytest.approx(-0.005045787946, abs=1e-9)
    assert trans_ens["mean_robustness_delta"] == pytest.approx(-0.000349458016, abs=1e-9)
    assert trans_ens["worst_schedule_scenario"] == "SCHED_EARLY_FOLLOWUP_RETAINED"
    assert trans_ens["worst_schedule_delta"] == pytest.approx(-0.001379266737, abs=1e-9)
    assert trans_ens["mean_schedule_delta"] == pytest.approx(0.000796378686, abs=1e-9)
    pwe_comp = sb["candidates"]["M13_ENS_K03_PWE_XGB_COMPACT"]
    assert pwe_comp["nonnegative_fold_count_vs_k03"] == 3
    assert pwe_comp["worst_feature_block_dropout_delta"] == pytest.approx(-0.000655872448, abs=1e-9)
    assert pwe_comp["mean_robustness_delta"] == pytest.approx(0.000103260735, abs=1e-9)
    assert pwe_comp["worst_schedule_delta"] == pytest.approx(-0.000719585181, abs=1e-9)
    # Robustness/schedule/feature-block summaries cover every panel row and all locked scenarios.
    assert set(sb["robustness_summary"]) == set(PANEL_ORDER)
    assert set(sb["schedule_summary"]) == set(PANEL_ORDER)
    assert set(sb["feature_block_stress_summary"]) == set(PANEL_ORDER)
    for cid in PANEL_ORDER:
        assert set(sb["robustness_summary"][cid]["scenarios"]) == set(ALL_ROBUSTNESS_SCENARIOS)
        assert set(sb["schedule_summary"][cid]["scenarios"]) == set(FROZEN_SCHEDULE_SCENARIOS)
        assert len(sb["feature_block_stress_summary"][cid]["scenarios"]) == 6
    # Paired bootstrap protocol and representative exact intervals.
    boot = sb["paired_bootstrap"]
    assert boot["bootstrap_protocol"]["bootstrap_replicates"] == 2000
    assert boot["bootstrap_protocol"]["valid_replicates"] == 2000
    assert boot["bootstrap_protocol"]["skipped_degenerate_replicates"] == 0
    assert boot["bootstrap_protocol"]["seed"] == 3201
    assert boot["bootstrap_protocol"]["common_weights_across_models_and_repeats"] is True
    assert boot["bootstrap_protocol"]["fixed_oof_resampling_not_refitting_or_selection"] is True
    assert len(boot["comparisons"]) == 10
    assert set(boot["models"]) == set(PANEL_ORDER)
    comp_map = {c["candidate"]: c for c in boot["comparisons"]}
    expected_ci = {
        "M13_IPCW_XGB_COMPACT": (-0.019990561369, -0.000267435899),
        "M13_IPCW_XGB_TRANSFER": (-0.033315150018, -0.000596184189),
        "M13_PWE_XGB_COMPACT": (-0.018861969230, 0.003088382320),
        "M13_PWE_XGB_TRANSFER": (-0.044982427095, -0.011525454200),
        "M13_PSEUDO_RMST730_XGB_COMPACT": (-0.021026798375, 0.003209074647),
        "M13_ENS_K03_IPCW_XGB_COMPACT": (-0.005821644432, 0.002118782775),
        "M13_ENS_K03_IPCW_XGB_TRANSFER": (-0.006004941651, 0.006916960703),
        "M13_ENS_K03_PWE_XGB_COMPACT": (-0.004821965526, 0.003834029246),
        "M13_ENS_K03_PWE_XGB_TRANSFER": (-0.009187769331, 0.003759823391),
        "M13_ENS_K03_PSEUDO_RMST730_XGB_COMPACT": (-0.005627685031, 0.004169989655),
    }
    for cid, (lo, hi) in expected_ci.items():
        c = comp_map[cid]
        assert c["champion"] == REFERENCE_ID
        assert c["observed_primary_delta"] == pytest.approx(expected_delta[cid], abs=1e-9)
        assert c["bootstrap_delta_ci_95_low"] == pytest.approx(lo, abs=1e-9)
        assert c["bootstrap_delta_ci_95_high"] == pytest.approx(hi, abs=1e-9)
    assert comp_map["M13_ENS_K03_IPCW_XGB_TRANSFER"]["bootstrap_probability_delta_gt_zero"] == pytest.approx(0.5590, abs=5e-4)
    assert comp_map["M13_PWE_XGB_TRANSFER"]["bootstrap_probability_delta_gt_zero"] == 0.0
    assert "No non-reference panel row passed" in sb["conclusion"]


def test_m13_stage_c_inactivation_cv_and_robustness_evidence() -> None:
    cv = _load("reports/m13_cv_results.json")
    assert cv["stage_c_activated"] is False
    assert cv["stage_b_passed_candidates"] == []
    assert cv["stop_condition"] == "M13_NEGATIVE_SCREENING_RESULT"
    assert cv["candidate_assessments"] == {}
    assert cv["route_assessment"] == {}
    assert "No non-reference panel row passed Stage B" in cv["stage_c_inactivation_reason"]
    assert "campaign closed after Stage B" in cv["stage_c_inactivation_reason"]
    assert set(cv["stage_b_clean_summary"]) == set(PANEL_ORDER)
    assert len(cv["stage_b_clean_summary"]) == 11
    assert cv["stage_b_paired_bootstrap"]["bootstrap_protocol"]["valid_replicates"] == 2000
    assert len(cv["stage_b_paired_bootstrap"]["comparisons"]) == 10
    assert cv["pseudo_domain_diagnostics"]["activated"] is False
    assert cv["component_importance_and_contribution"]["activated"] is False
    assert cv["stage_b_clean_summary"]["M13_ENS_K03_IPCW_XGB_TRANSFER"]["clean_primary_c_index"] == pytest.approx(0.656994705964, abs=1e-9)
    assert cv["stage_b_clean_summary"]["M13_ENS_K03_IPCW_XGB_TRANSFER"]["passed_stage_b"] is False
    assert cv["domain_specialization_assessment"]["status"] == "PROSPECTIVE_ASSESSMENT_ONLY_NO_ROUTING_IMPLEMENTED"
    assert cv["domain_specialization_assessment"]["studietype_used_as_predictor"] is False
    assert cv["domain_specialization_assessment"]["no_deployment_routing_implemented"] is True

    rob = _load("reports/m13_robustness_results.json")
    assert rob["stage_c_activated"] is False
    assert rob["stage_b_passed_candidates"] == []
    assert "Stage C full robustness/schedule not activated" in rob["stage_c_inactivation_reason"]
    assert set(rob["stage_b_robustness"]) == set(PANEL_ORDER)
    assert set(rob["stage_b_schedule"]) == set(PANEL_ORDER)
    assert set(rob["stage_b_feature_block_stress"]) == set(PANEL_ORDER)
    assert len(ALL_ROBUSTNESS_SCENARIOS) == 19
    assert len(FROZEN_ROBUSTNESS_SCENARIOS) == 13
    assert len(FROZEN_SCHEDULE_SCENARIOS) == 7
    assert len(ALL_SCENARIOS) == 26
    assert len(rob["stage_b_robustness"]["M13_IPCW_XGB_COMPACT"]["scenarios"]) == 19
    assert len(rob["stage_b_schedule"]["M13_IPCW_XGB_COMPACT"]["scenarios"]) == 7
    assert len(rob["stage_b_feature_block_stress"]["M13_IPCW_XGB_COMPACT"]["scenarios"]) == 6
    assert rob["stage_b_robustness"]["M13_ENS_K03_IPCW_XGB_TRANSFER"]["worst_robustness_delta"] == pytest.approx(-0.005045787946, abs=1e-9)
    assert rob["stage_b_schedule"]["M13_ENS_K03_IPCW_XGB_TRANSFER"]["worst_schedule_delta"] == pytest.approx(-0.001379266737, abs=1e-9)
    # No Stage C scenario values are present after explicit inactivation.
    assert "stage_c_candidates" not in rob
    assert cv["stage_b_clean_summary"]["REF_K03_CLEAN"]["clean_primary_c_index"] == pytest.approx(0.656512461210, abs=1e-9)


def test_m13_survival_curve_diagnostics_and_complementarity() -> None:
    diag = _load("reports/m13_survival_curve_diagnostics.json")
    assert diag["stage_c_activated"] is False
    assert "stage_c_full_15_folds" not in diag
    assert diag["training_censoring_weight_and_horizon_support"]["all_horizons_and_targets_supported"] is True
    assert diag["training_censoring_weight_and_horizon_support"]["pseudo_rmst730_all_folds_supported"] is True
    sb = diag["stage_b_repeat_2027"]
    assert set(sb["horizon_discrimination"]["models"]) == set(STANDALONE_CANDIDATES)
    hd = sb["horizon_discrimination"]["models"]
    assert hd["M13_PSEUDO_RMST730_XGB_COMPACT"]["status"] == "not_applicable_scalar_risk_only"
    for cid in ("M13_IPCW_XGB_COMPACT", "M13_IPCW_XGB_TRANSFER", "M13_PWE_XGB_COMPACT", "M13_PWE_XGB_TRANSFER"):
        assert hd[cid]["status"] == "descriptive_horizon_discrimination_from_stored_survival_curves"
        assert len(hd[cid]["horizons"]) == 6
        for hkey, h in hd[cid]["horizons"].items():
            assert h["fold_count_available"] == 5, (cid, hkey)
            assert 0.0 <= h["mean_ipcw_weighted_auc"] <= 1.0
    assert hd["M13_IPCW_XGB_COMPACT"]["horizons"]["H90"]["mean_ipcw_weighted_auc"] == pytest.approx(0.705926, abs=1e-6)
    assert hd["M13_PWE_XGB_COMPACT"]["horizons"]["H180"]["mean_ipcw_weighted_auc"] == pytest.approx(0.731432, abs=1e-6)
    assert "validation-only" in hd["M13_IPCW_XGB_COMPACT"]["censoring_handling"]
    cr = sb["survival_curve_crossing_frequency"]
    assert cr["M13_PSEUDO_RMST730_XGB_COMPACT"]["status"] == "not_applicable_no_curve_model"
    assert cr["M13_IPCW_XGB_COMPACT"]["fold_mean_crossing_fraction"] == pytest.approx(0.41639522583926425, abs=1e-12)
    assert cr["M13_IPCW_XGB_TRANSFER"]["pooled_crossing_fraction"] == pytest.approx(0.5214171271621489, abs=1e-12)
    assert cr["M13_PWE_XGB_COMPACT"]["pooled_crossing_fraction"] == pytest.approx(0.040349213615407255, abs=1e-12)
    assert cr["M13_PWE_XGB_TRANSFER"]["fold_mean_crossing_fraction"] == pytest.approx(0.009018876257020239, abs=1e-12)
    rs = sb["risk_separation_between_comparable_pairs"]
    assert set(rs) == set(PANEL_ORDER)
    assert rs[REFERENCE_ID]["pooled_mean_signed_risk_difference_earlier_minus_later"] == pytest.approx(0.13892408, abs=1e-8)
    assert rs[REFERENCE_ID]["pooled_fraction_positive_outcome_correct"] == pytest.approx(0.65623059, abs=1e-8)
    assert rs["M13_ENS_K03_IPCW_XGB_TRANSFER"]["pooled_mean_signed_risk_difference_earlier_minus_later"] == pytest.approx(0.13598478, abs=1e-8)
    assert rs["M13_IPCW_XGB_TRANSFER"]["pooled_fraction_positive_outcome_correct"] == pytest.approx(0.63872086, abs=1e-8)
    ts = sb["training_support_from_checkpoints"]
    assert set(ts) == set(STANDALONE_CANDIDATES)
    assert ts["M13_IPCW_XGB_COMPACT"]["family"] == "A_ipcw_multi_horizon_xgb"
    assert all(h["all_folds_supported"] for h in ts["M13_IPCW_XGB_COMPACT"]["horizon_support_summary"])
    assert ts["M13_PWE_XGB_COMPACT"]["family"] == "B_piecewise_exponential_xgb"
    assert ts["M13_PWE_XGB_COMPACT"]["poisson_likelihood_equivalence_verified_all_folds"] is True
    assert ts["M13_PWE_XGB_COMPACT"]["hazards_finite_nonnegative_all_folds"] is True
    assert ts["M13_PWE_XGB_COMPACT"]["survival_finite_bounded_nonincreasing_all_folds"] is True
    assert ts["M13_PSEUDO_RMST730_XGB_COMPACT"]["family"] == "C_pseudo_rmst_xgb"
    assert ts["M13_PSEUDO_RMST730_XGB_COMPACT"]["all_folds_supported"] is True
    assert ts["M13_PSEUDO_RMST730_XGB_COMPACT"]["pseudo_values_never_clipped"] is True
    assert ts["M13_PSEUDO_RMST730_XGB_COMPACT"]["min_at_risk_at_horizon"] == 361
    assert ts["M13_PSEUDO_RMST730_XGB_COMPACT"]["min_observed_events_at_or_before_horizon"] == 289

    comp = _load("reports/m13_complementarity.json")
    assert comp["stage_c_activated"] is False
    assert comp["stage_b_passed_candidates"] == []
    assert "Stage C not activated" in comp["stage_c_full_validation"]["reason"]
    by = comp["stage_b_repeat_2027_exploratory"]["by_candidate"]
    assert set(by) == set(PANEL_ORDER)
    assert by[REFERENCE_ID]["mean_within_fold_spearman_vs_reference"] == 1.0
    assert by[REFERENCE_ID]["total_disagreement_pairs"] == 0
    trans_ens = by["M13_ENS_K03_IPCW_XGB_TRANSFER"]
    assert trans_ens["mean_within_fold_spearman_vs_reference"] == pytest.approx(0.97723875, abs=1e-8)
    assert trans_ens["fraction_comparable_pairs_with_rank_disagreement"] == pytest.approx(0.057777196481705526, abs=1e-12)
    assert trans_ens["net_concordance_change_equivalent_pairs_total"] == pytest.approx(32.5, abs=1e-9)
    assert trans_ens["candidate_concordance_on_reference_disagreement_pairs_pooled"] == pytest.approx(0.5048104131295982, abs=1e-12)
    assert trans_ens["reference_concordance_on_disagreement_pairs_pooled"] == pytest.approx(0.4956140350877193, abs=1e-12)
    # Standalone candidates lose net concordance relative to K03; no candidate was promoted.
    for cid in STANDALONE_CANDIDATES:
        assert by[cid]["net_concordance_change_equivalent_pairs_total"] < 0.0
    for cid in ENSEMBLE_CANDIDATES:
        assert by[cid]["fraction_comparable_pairs_with_rank_disagreement"] > 0.0
    assert comp["stage_b_repeat_2027_exploratory"]["scope"]["no_ensemble_weight_optimization"] is True


def test_m13_runtime_resources_and_markdown_evidence() -> None:
    rt = _load("reports/m13_runtime_resources.json")
    assert rt["cpu_only"] is True and rt["no_cuda_or_gpu"] is True
    assert rt["budget_exceeded"] is False
    assert rt["initial_campaign_wall_budget_seconds"] == 2700.0
    assert rt["total_campaign_wall_seconds"] == pytest.approx(72.14692056301283, abs=1e-6)
    assert rt["total_campaign_wall_seconds"] < 2700.0
    assert rt["preparation_wall_seconds"] == pytest.approx(41.906756041018525, abs=1e-6)
    assert rt["stage_b_wall_seconds"] == pytest.approx(28.754841167014092, abs=1e-6)
    assert rt["stage_c_wall_seconds"] < 1e-5
    assert rt["peak_rss_kib"] == 382160
    assert rt["peak_rss_gib"] == pytest.approx(0.3644561767578125, abs=1e-12)
    assert rt["target_2gib_exceeded"] is False
    assert rt["hard_ceiling_exceeded"] is False
    assert rt["peak_rss_kib"] < 2 * 1024 * 1024
    probe = rt["first_fold_probe"]
    assert probe["fold_key"] == [2027, 0]
    assert probe["wall_seconds_complete_fold"] == pytest.approx(4.942385678004939, abs=1e-6)
    assert probe["peak_rss_kib_after_fold"] == 336516
    assert probe["target_2gib_exceeded"] is False
    assert probe["hard_ceiling_exceeded"] is False
    assert set(probe["per_candidate_runtime_seconds"]) == set(STANDALONE_CANDIDATES)
    assert rt["preprocessor_fit_count"] == 10
    assert rt["library_versions"] == {
        "numpy": "2.5.5", "pandas": "2.3.3", "python": "3.13.7",
        "scipy": "1.18.1", "xgboost": "3.5.0",
    }
    assert rt["checkpoint_root_relative_ignored"].startswith("artifacts/m13/m13-")
    assert rt["resource_policy"]["max_total_compute_threads"] == 4
    assert rt["resource_policy"]["max_workers"] == 1
    md = (REPO_ROOT / "reports/M13_multihorizon_survival_learning.md").read_text(encoding="utf-8")
    assert "M13_NEGATIVE_SCREENING_RESULT" in md
    assert "Stage C was NOT activated" in md
    assert "fb65e981828d7e875e9f918e3722961a8a641d357e3cb97570822461194097d8" in md
    assert "0:01:12.15" in md
    assert "IPCW" in md and "piecewise-exponential" in md and "pseudo-RMST" in md
    assert "confirmation" in md.lower() and "limitation" in md.lower()
    # Only allowed final stop condition for this observed outcome.
    cv = _load("reports/m13_cv_results.json")
    assert cv["stop_condition"] == "M13_NEGATIVE_SCREENING_RESULT"

from __future__ import annotations

import csv
import json
import re
from pathlib import Path

import pytest

from novartis_pfs.m14b.config import (
    ALL_ROBUSTNESS_SCENARIOS,
    XGBOOST_COX_PARAMS,
    ALL_SCENARIOS,
    EXPECTED_DELIVERABLES,
    FROZEN_ROBUSTNESS_SCENARIOS,
    FROZEN_SCHEDULE_SCENARIOS,
    FEATURE_BLOCK_DROPOUT_STRESSES,
    PANEL_ORDER,
    TRANSFER_CANDIDATES,
    TRANSFER_TO_CONTROL,
    load_m14b_config,
    sha256_file,
)
from novartis_pfs.m14b.runner import verify_protected_evidence

REPO_ROOT = Path(__file__).resolve().parents[1]
CONFIG_PATH = REPO_ROOT / "configs" / "m14b_external_survival_transfer.json"

EXPECTED_HASHES = {
    "configs/m14b_external_survival_transfer.json": "d495b7557f5c293c5981e3ad6f39b8c672b3ba2ff0efbb650e3563e313d1ec7f",
    "reports/M14A_1_semantic_temporal_erratum.md": "af890ec7f8056aaec91ef45f40ed9da741a41e653d5cfec18c8ab53ad49770f6",
    "reports/m14b_shared_feature_manifest.json": "9cec905426e286b95da3197f60d460e0525b607d8b8b62f9480fd3ffcf66565a",
    "reports/m14b_external_endpoint_verification.json": "ebe70203f6215495b68d5fc21ea05b502b7bde9ef3cd8964b5a6617d8f09aa5a",
    "reports/m14b_external_model_validation.json": "ecc8e9727cede905e38f74ae848ebd3f053e08f48c7cb3968fb56651a05eb0df",
    "reports/m14b_common_support_diagnostics.json": "67fe3133102ea8a0b15601e0850758ac064671336674828fb41c604b8240488c",
    "reports/m14b_stage_c1_screening.json": "753a18300c9f6a13ad046d86f6ca09094a4fe0ca441587bd2e5f1871a2b41bf2",
    "reports/m14b_cv_results.json": "0303ccc3b0152560717e9152a63e99972df6eedadded8bf2130fb5197838bc05",
    "reports/m14b_paired_comparisons.json": "10e200354863d74205aa7a6ea2221bbcdaad1c2b762cfe3581d71d40042d38cc",
    "reports/m14b_robustness_results.json": "d2e86d899cf3fb42d6a0d3e4759e7cd0d2004bb395db6bbf11c53801273ea8fb",
    "reports/m14b_complementarity.json": "0dd8b31d3e2795f9d6d4519c626cd2f96ec2ab5bdd4d0fad212e0af162e585f7",
    "reports/m14b_candidate_comparison.csv": "537cdbb491e5732032a82647f932e2128522f6898af250be740e885e19cf7209",
    "reports/m14b_runtime_resources.json": "9b041664ec311c533cea73f06d439601cfeb29ea6337bba8d991020954132745",
    "reports/M14B_external_supervised_survival_transfer.md": "ba194f47b48f451d3cf35b951e80234d5a4fa074dee3f27ff76ee4f3677574d1",
}
JSON_REPORTS = (
    "reports/m14b_shared_feature_manifest.json",
    "reports/m14b_external_endpoint_verification.json",
    "reports/m14b_external_model_validation.json",
    "reports/m14b_common_support_diagnostics.json",
    "reports/m14b_stage_c1_screening.json",
    "reports/m14b_cv_results.json",
    "reports/m14b_paired_comparisons.json",
    "reports/m14b_robustness_results.json",
    "reports/m14b_complementarity.json",
    "reports/m14b_runtime_resources.json",
)


def _load(rel: str) -> dict:
    return json.loads((REPO_ROOT / rel).read_text(encoding="utf-8"))


def test_m14b_deliverables_hashes_canonical_json_and_csv() -> None:
    assert set(EXPECTED_HASHES) == set(EXPECTED_DELIVERABLES)
    for rel, expected in EXPECTED_HASHES.items():
        p = REPO_ROOT / rel
        assert p.is_file(), rel
        assert sha256_file(p) == expected, rel
    config, sha = load_m14b_config(CONFIG_PATH)
    assert sha == EXPECTED_HASHES["configs/m14b_external_survival_transfer.json"]
    assert config["milestone"] == "M14B"
    for rel in JSON_REPORTS + ("configs/m14b_external_survival_transfer.json",):
        raw = (REPO_ROOT / rel).read_text(encoding="utf-8")
        payload = json.loads(raw)
        canonical = json.dumps(payload, indent=2, sort_keys=True, allow_nan=False) + "\n"
        assert raw == canonical, rel
    raw_csv = (REPO_ROOT / "reports/m14b_candidate_comparison.csv").read_bytes()
    assert b"\r\n" not in raw_csv
    rows = list(csv.DictReader(raw_csv.decode("utf-8").splitlines()))
    assert len(rows) == 13
    assert [r["candidate_id"] for r in rows] == list(PANEL_ORDER)
    assert list(rows[0]) == [
        "candidate_id", "role", "matched_control", "family", "representation",
        "stage_c1_clean_primary", "stage_c1_delta_vs_k03",
        "stage_c1_delta_vs_matched_control", "stage_c1_nonnegative_folds_vs_k03",
        "stage_c1_nonnegative_folds_vs_matched_control",
        "stage_c1_worst_robustness_delta_vs_k03",
        "stage_c1_worst_robustness_delta_vs_matched_control",
        "stage_c1_mean_robustness_delta_vs_k03", "stage_c1_worst_frozen_delta_vs_k03",
        "stage_c1_worst_schedule_delta_vs_k03", "stage_c1_mean_schedule_delta_vs_k03",
        "stage_c1_clean_route_pass", "stage_c1_robustness_route_pass", "stage_c1_passed",
        "stage_c2_activated", "stage_c2_clean_primary", "stage_c2_delta_vs_k03",
        "stage_c2_delta_vs_matched_control", "stage_c2_worst_robustness_delta_vs_k03",
        "stage_c2_worst_robustness_delta_vs_matched_control",
        "stage_c2_mean_robustness_delta_vs_k03", "stage_c2_worst_frozen_delta_vs_k03",
        "stage_c2_worst_frozen_delta_vs_matched_control",
        "stage_c2_worst_schedule_delta_vs_k03", "stage_c2_mean_schedule_delta_vs_k03",
        "stage_c2_route_a_pass", "stage_c2_route_b_pass", "stage_c2_meets_route",
    ]
    row_map = {r["candidate_id"]: r for r in rows}
    assert row_map["REF_K03"]["stage_c1_clean_primary"] == "0.656512461210"
    for cid in TRANSFER_CANDIDATES:
        assert row_map[cid]["matched_control"] == TRANSFER_TO_CONTROL[cid]
        assert row_map[cid]["stage_c1_passed"] == "False"
        assert row_map[cid]["stage_c1_clean_route_pass"] == "False"
        assert row_map[cid]["stage_c1_robustness_route_pass"] == "False"
        assert row_map[cid]["stage_c2_clean_primary"] == ""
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
    assert not (REPO_ROOT / "submission.csv").exists()


def test_m14b_reports_aggregate_only_no_patient_ids() -> None:
    train_ids = set()
    with (REPO_ROOT / "data/train.csv").open(encoding="utf-8", newline="") as handle:
        for row in csv.DictReader(handle):
            train_ids.add(str(row["USUBJID"]))
    assert len(train_ids) == 1146
    for rel in EXPECTED_HASHES:
        if rel == "configs/m14b_external_survival_transfer.json":
            continue
        text = (REPO_ROOT / rel).read_text(encoding="utf-8")
        assert '"USUBJID":' not in text, rel
        assert '"PROGRESSDAY":' not in text, rel
        toks = set(re.findall(r"(?<![0-9a-fA-F])[0-9a-f]{16}(?![0-9a-fA-F])", text))
        assert sorted(toks & train_ids) == [], rel
        assert not re.search(r"\bCDK\d{2,}\b", text), rel


def test_m14b_stage_a_corrections_and_shared_support() -> None:
    ep = _load("reports/m14b_external_endpoint_verification.json")
    assert ep["primary_cutoff"] == "20250530"
    assert ep["sensitivity_cutoff"] == "20240330"
    assert ep["origin_convention"].startswith("treatment_start")
    ov = ep["origin_verification"]
    assert ov["AVAL_vs_randomization_origin_max_abs_days"] < 1e-9
    assert ov["AVAL_vs_treatment_start_origin_max_abs_days"] == pytest.approx(7.0, abs=1e-9)
    assert ov["T0_le_0_count"] == 13
    assert ov["T0_le_99_count"] == 59
    assert ov["T0_gt_99_landmark_n_primary"] == 531
    assert ov["landmark_membership_identical_treatment_start_vs_randomization_origin"] is True
    assert ov["treatment_start_minus_randomization_origin_shift_days_range"] == [1.0, 7.0]
    pp = ep["primary_documented_progression_20250530"]
    assert (pp["landmark_n"], pp["documented_progression_events"], pp["death_without_progression"], pp["other_censored"]) == (531, 399, 3, 129)
    assert pp["by_arm"]["arm_0"]["n"] == 270 and pp["by_arm"]["arm_0"]["documented_progression_events"] == 173
    assert pp["by_arm"]["arm_1"]["n"] == 261 and pp["by_arm"]["arm_1"]["documented_progression_events"] == 226
    ps = ep["sensitivity_documented_progression_20240330"]
    assert (ps["landmark_n"], ps["documented_progression_events"], ps["death_without_progression"], ps["other_censored"]) == (531, 375, 2, 154)
    la = ep["last_documented_progression_free_assessment_sensitivity"]
    assert (la["retained_n"], la["documented_progression_events"], la["censored"], la["excluded_non_progression_due_to_missing_or_pre_day99_assessment"]) == (490, 399, 91, 41)
    aux = ep["separate_auxiliary_endpoints_not_used_as_primary_target"]
    assert aux["composite_PFS_including_death_20250530"]["composite_pfs_events_including_death"] == 402
    assert aux["composite_PFS_including_death_20250530"]["composite_pfs_censored"] == 129
    assert aux["composite_PFS_including_death_20240330"]["composite_pfs_events_including_death"] == 377
    assert aux["overall_survival_20250530"]["landmark_n"] == 582
    assert aux["overall_survival_20250530"]["death_events"] == 182
    assert aux["overall_survival_20240330"]["death_events"] == 142

    manifest = _load("reports/m14b_shared_feature_manifest.json")
    assert manifest["strict_common_representation"]["name"] == "M14B_STRICT_COMMON_V1"
    assert manifest["strict_common_representation"]["feature_order"] == [
        "age_group_common", "ecog_impaired_common", "grade_ordinal_common",
        "grade_unknown_common", "bmi_common",
    ]
    assert manifest["strict_common_representation"]["extended_representation"]["admitted"] is False
    classes = {r["concept"]: r["classification"] for r in manifest["corrected_m14a_proposed_mapping_assessment"]}
    assert classes["therapy_class_chemotherapy (THERAPY4)"] == "rejected"
    assert classes["prior_treatment_free_interval / prior recency (TFIM)"] == "rejected"
    assert classes["metastatic_indicator / recurrent equals metastatic"] == "rejected"
    assert classes["stage_baseline / stage_initial"] == "rejected"
    assert classes["metastatic_site_count"] == "rejected"
    assert all(c in {"verified", "conditional", "rejected"} for c in classes.values())

    sup = _load("reports/m14b_common_support_diagnostics.json")
    comb = sup["combined_registry_development_support_summary"]
    assert comb["n_patients"] == 974
    assert comb["patients_with_any_unsupported_or_extrapolated_category"] == 175
    assert comb["patients_with_any_common_feature_missing_value"] == 235
    assert comb["fully_supported_complete_common_representation"] == 608
    flags = comb["flags"]
    assert (flags["age_group_5_unsupported"], flags["ecog_grade_2_3_4_unsupported"], flags["grade_4_unsupported"]) == (108, 70, 4)
    assert (flags["bmi_below_external_lower_bound"], flags["bmi_above_external_upper_bound"], flags["bmi_missing"]) == (0, 9, 80)
    assert flags["age_missing"] == 0 and flags["ecog_missing"] == 119 and flags["grade_missing_or_unknown"] == 85
    assert sup["deterministic_unsupported_handling_predeclared"]["no_extrapolation_beyond_external_support"] is True


def test_m14b_external_models_and_source_validation_evidence() -> None:
    ev = _load("reports/m14b_external_model_validation.json")
    final = ev["final_frozen_external_models"]
    ts = final["training_summary"]
    assert ts["n_rows"] == 531 and ts["n_events"] == 399 and ts["n_censored"] == 132
    assert ts["e_cox"]["penalizer"] == 0.1
    assert len(ts["e_cox"]["strata"]) == 2 and len(set(ts["e_cox"]["strata"])) == 2
    assert len(ts["e_cox"]["diagnostics"]["stratum_counts"]) == 2
    assert ts["e_cox"]["feature_columns"] == [
        "age_group_common", "ecog_impaired_common", "grade_ordinal_common",
        "grade_unknown_common", "bmi_common",
    ]
    assert len(ts["e_cox"]["beta_raw_scale"]) == 5
    assert ts["e_xgb"]["diagnostics"]["model_params"] == XGBOOST_COX_PARAMS
    assert ts["e_xgb"]["arm_training_sizes"] == {"arm_0": 270, "arm_1": 261}
    assert ts["e_xgb"]["arm_training_events"] == {"arm_0": 173, "arm_1": 226}
    assert ts["e_xgb"]["weights"] == [0.5, 0.5]
    assert ts["weights_for_e10_primary_score"] == {"e_cox_norm": 0.5, "e_xgb_norm": 0.5}
    cv = ev["patient_level_stratified_cv"]
    assert cv["n_splits"] == 5 and cv["seed"] == 4201
    assert len(cv["per_fold"]) == 5
    means = cv["mean_over_folds"]
    assert means["E_COX"]["overall"]["mean_fold_c_index"] == pytest.approx(0.502109, abs=1e-5)
    assert means["E_XGB"]["overall"]["mean_fold_c_index"] == pytest.approx(0.480451, abs=1e-5)
    assert means["E10_PRIMARY_SCORE"]["overall"]["mean_fold_c_index"] == pytest.approx(0.495489, abs=1e-5)
    assert 0.0 < means["E_COX"]["overall"]["mean_fold_c_index"] < 0.7
    site = ev["site_grouped_holdout"]
    assert site["split_metadata"]["heldout_patient_count"] == 107
    assert site["split_metadata"]["heldout_site_count"] == 9
    assert site["split_metadata"]["site_id_used_as_predictor"] is False
    assert site["E_COX"]["c_index"] == pytest.approx(0.501403, abs=1e-5)
    assert site["E_XGB"]["c_index"] == pytest.approx(0.502705, abs=1e-5)
    assert set(ev["treatment_arm_prognostic_consistency"]["site_holdout_by_arm"]) == {"arm_0", "arm_1"}
    sens = ev["earlier_cutoff_sensitivity_source_cv"]
    assert sens["population_n"] == 531 and sens["events"] == 375
    assert sens["mean_fold_c_index"]["E_COX"] == pytest.approx(0.523178, abs=1e-5)


def test_m14b_stage_c1_negative_screening_and_bootstrap() -> None:
    sc = _load("reports/m14b_stage_c1_screening.json")
    assert sc["reference_k03_same_folds_primary_c_index"] == pytest.approx(0.656512461210, abs=1e-9)
    assert len(sc["folds"]) == 5
    assert [(f["repeat_seed"], f["outer_fold"]) for f in sc["folds"]] == [(2027, i) for i in range(5)]
    assert set(sc["candidates"]) == set(PANEL_ORDER)
    assert sc["passed_transfer_candidates"] == []
    assert sc["stage_c2_activated"] is False
    cands = sc["candidates"]
    assert cands["REF_K03"]["clean_primary_c_index"] == pytest.approx(0.656512461210, abs=1e-9)
    assert cands["R_CTRL_COX"]["clean_primary_c_index"] == pytest.approx(0.571664, abs=1e-5)
    assert cands["E_COX_ONLY"]["clean_primary_c_index"] == pytest.approx(0.562282, abs=1e-5)
    assert cands["E_XGB_ONLY"]["clean_primary_c_index"] == pytest.approx(0.507263, abs=1e-5)
    assert cands["ENS_E_COX20"]["delta_vs_k03_clean"] == pytest.approx(-0.003564, abs=1e-5)
    assert cands["K03_AUX_E10"]["delta_vs_matched_control_clean"] == pytest.approx(0.002606, abs=1e-5)
    assert cands["K03_AUX_E10"]["delta_vs_k03_clean"] == pytest.approx(-0.003710, abs=1e-5)
    assert cands["R_PRIOR_COX"]["delta_vs_matched_control_clean"] == pytest.approx(0.000304, abs=1e-5)
    for cid in TRANSFER_CANDIDATES:
        agg = cands[cid]
        assert agg["eligible_transfer_candidate"] is True
        assert agg["clean_route_pass"] is False
        assert agg["robustness_route_pass"] is False
        assert agg["passed_stage_c1"] is False
        assert agg["delta_vs_k03_clean"] < 0.001
        assert agg["bootstrap_comparison_vs_k03"] is not None
        assert agg["bootstrap_comparison_vs_matched_control"] is not None
    boot = sc["paired_bootstrap"]
    assert boot["bootstrap_protocol"]["bootstrap_replicates"] == 2000
    assert boot["bootstrap_protocol"]["valid_replicates"] == 2000
    assert boot["bootstrap_protocol"]["seed"] == 3201
    assert boot["bootstrap_protocol"]["frequencies_not_posterior_probabilities"] is True
    assert len(boot["comparisons"]) == 2 * len(TRANSFER_CANDIDATES)
    for comp in boot["comparisons"]:
        assert comp["candidate"] in TRANSFER_CANDIDATES
        assert comp["champion"] in {"REF_K03"} | set(TRANSFER_TO_CONTROL.values())
        assert comp["bootstrap_delta_ci_95_low"] <= comp["bootstrap_delta_ci_95_high"]
        assert 0.0 <= comp["bootstrap_probability_delta_gt_zero"] <= 1.0
    paired = _load("reports/m14b_paired_comparisons.json")
    assert paired["stage_c2_activated"] is False
    assert paired["stage_c2"]["status"] == "NOT_ACTIVATED_NO_STAGE_C1_QUALIFIED_TRANSFER_CANDIDATE"
    assert len(paired["all_comparisons"]) == 14
    cv = _load("reports/m14b_cv_results.json")
    assert cv["final_stop_condition"] == "M14B_NEGATIVE_SCREENING_RESULT"
    assert cv["stage_c2_activated"] is False
    assert cv["stage_c1"]["reference_k03"]["clean_primary_c_index"] == pytest.approx(0.656512461210, abs=1e-9)
    assert cv["reference_k03_full_15_fold"]["clean_primary_c_index"] == pytest.approx(0.649927529242, abs=1e-9)
    assert cv["reference_k03_full_15_fold"]["clean_repeat_means"]["2027"] == pytest.approx(0.656512461210, abs=1e-9)
    assert cv["reference_k03_full_15_fold"]["worst_frozen_scenario"] == "S05d_longitudinal_absent"
    assert cv["reference_k03_full_15_fold"]["worst_frozen_primary"] == pytest.approx(0.642222758886, abs=1e-9)
    assert cv["reference_k03_full_15_fold"]["worst_schedule_scenario"] == "SCHED_EARLY_FOLLOWUP_RETAINED"
    assert cv["reference_k03_full_15_fold"]["worst_schedule_primary"] == pytest.approx(0.645894920163, abs=1e-8)
    assert cv["stage_c2"]["status"] == "NOT_ACTIVATED_NO_STAGE_C1_QUALIFIED_TRANSFER_CANDIDATE"


def test_m14b_robustness_complementarity_and_runtime_evidence() -> None:
    rb = _load("reports/m14b_robustness_results.json")
    sd = rb["scenario_definitions"]
    assert tuple(sd["frozen_robustness_13"]) == FROZEN_ROBUSTNESS_SCENARIOS
    assert tuple(sd["feature_block_dropout_6"]) == FEATURE_BLOCK_DROPOUT_STRESSES
    assert tuple(sd["robustness_guardrail_pool_19"]) == ALL_ROBUSTNESS_SCENARIOS
    assert tuple(sd["schedule_7"]) == FROZEN_SCHEDULE_SCENARIOS
    assert tuple(sd["all_evaluation_scenarios"]) == ALL_SCENARIOS
    assert len(sd["frozen_robustness_13"]) == 13 and len(sd["schedule_7"]) == 7 and len(sd["feature_block_dropout_6"]) == 6
    c1 = rb["stage_c1"]
    assert set(c1["candidates"]) == set(PANEL_ORDER)
    assert rb["stage_c2"]["status"] == "NOT_ACTIVATED_NO_STAGE_C1_QUALIFIED_TRANSFER_CANDIDATE"
    assert rb["source_transfer_diagnostics"]["earlier_cutoff_sensitivity"]["status"] == "NOT_APPLICABLE_NO_STAGE_C2_SURVIVOR"
    assert rb["source_transfer_diagnostics"]["earlier_cutoff_sensitivity"]["candidates"] == {}
    assert "patient_level_cv_mean_by_arm" in rb["source_transfer_diagnostics"]["treatment_arm_prognostic_consistency"]
    for cid in PANEL_ORDER:
        entry = c1["candidates"][cid]
        assert set(entry["scenarios"]) == set(ALL_SCENARIOS)
        assert "TRANSFER_DIAG_UNSUPPORTED_AS_MISSING" in entry["transfer_diagnostic_scenarios"]
    assert c1["candidates"]["REF_K03"]["transfer_diagnostic_scenarios"]["TRANSFER_DIAG_UNSUPPORTED_AS_MISSING"]["delta_vs_candidate_clean"] == 0.0
    assert c1["candidates"]["K03_AUX_E10"]["transfer_diagnostic_scenarios"]["TRANSFER_DIAG_UNSUPPORTED_AS_MISSING"]["delta_vs_candidate_clean"] != 0.0
    comp = _load("reports/m14b_complementarity.json")
    assert comp["stage_c2_activated"] is False
    assert set(comp["stage_c1"]) == set(PANEL_ORDER) - {"REF_K03"}
    assert comp["stage_c2"]["status"] == "NOT_ACTIVATED_NO_STAGE_C1_QUALIFIED_TRANSFER_CANDIDATE"
    for cid, rec in comp["stage_c1"].items():
        assert rec["folds_evaluated"] == 5
        assert rec["total_comparable_pairs"] > 0
        assert rec["total_net_concordance_change_equivalent_pairs"] == pytest.approx(
            rec["total_concordant_pairs_recovered_equivalent"] - rec["total_concordant_pairs_lost_equivalent"]
        )
    rt = _load("reports/m14b_runtime_resources.json")
    assert rt["final_stop_condition"] == "M14B_NEGATIVE_SCREENING_RESULT"
    assert rt["stage_c2_activated"] is False
    assert rt["cpu_only"] is True and rt["gpu_used"] is False
    assert rt["peak_rss_below_target_2gib"] is True and rt["peak_rss_below_hard_ceiling_10gib"] is True
    assert 0 < rt["first_fold_probe"]["wall_seconds_complete_fold"] < 120.0
    assert len(rt["stage_c1_fold_runtimes_seconds"]) == 5
    assert rt["budget_remaining_seconds"] > 0
    assert rt["checkpointing"]["resumable"] is True
    assert rt["checkpointing"]["candidate_fold_checkpoints"] >= 65
    assert rt["protected_evidence_integrity"]["status"] == "PASS"
    assert rt["protected_evidence_integrity"]["protected_files_verified"] >= 500
    assert rt["protected_evidence_integrity"]["raw_csvs_verified"] == 19
    md = (REPO_ROOT / "reports/M14B_external_supervised_survival_transfer.md").read_text(encoding="utf-8")
    assert "M14B_NEGATIVE_SCREENING_RESULT" in md
    assert "No locked transfer candidate met" in md
    assert "no Kaggle notebook, no submission" in md


def test_m14b_protected_evidence_integrity() -> None:
    config, _ = load_m14b_config(CONFIG_PATH)
    summary = verify_protected_evidence(REPO_ROOT, config)
    assert summary["protected_files_verified"] == len(config["integrity_requirements"]["preserved_tracked_files_sha256"])
    assert summary["raw_csvs_verified"] == 19
    assert summary["m14a_reports_verified"] == 9
    assert summary["private_reference_artifacts_verified"] == 4

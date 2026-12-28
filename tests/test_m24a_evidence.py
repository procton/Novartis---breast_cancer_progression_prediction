from __future__ import annotations

import csv
import io
import json
import re
from pathlib import Path

import pytest

from novartis_pfs.m24a.config import load_config, sha256_file

REPO = Path(__file__).resolve().parents[1]
REPORTS = REPO / "reports"


def _load(name: str):
    return json.loads((REPORTS / name).read_text(encoding="utf-8"))


def test_m24a_required_reports_and_identities() -> None:
    cfg, sha = load_config(REPO / "configs/m24a_registry_ecg_recovery.json")
    for rel in cfg["expected_deliverables"]:
        assert (REPO / rel).is_file(), rel
    # Identity consistency in core reports
    for name in ("m24a_reference_reconstruction.json", "m24a_ecg_coverage_audit.json", "m24a_ecg_feature_manifest.json", "m24a_feature_qualification.json", "m24a_matched_control_assessment.json", "m24a_temporal_verification.json", "m24a_projection_integrity.json", "m24a_negative_controls.json", "m24a_cv_results.json", "m24a_paired_comparisons.json", "m24a_robustness_results.json", "m24a_schedule_results.json", "m24a_component_analysis.json", "m24a_complementarity.json", "m24a_pair_margin_analysis.json", "m24a_decision_assessment.json", "m24a_protected_evidence_audit.json"):
        d = _load(name)
        assert d["config_sha256"] == sha, name
        assert d["experiment_fingerprint"] == "b04657b40a23dc29b9128929b340bb284ac94c0be2f958220418fa82a61b5667", name
        assert d["aggregate_only_no_patient_identifiers"] is True, name


def test_stage_a_qualification_and_temporal_verification_evidence() -> None:
    audit = _load("m24a_ecg_coverage_audit.json")
    qual = _load("m24a_feature_qualification.json")
    man = _load("m24a_ecg_feature_manifest.json")
    mc = _load("m24a_matched_control_assessment.json")
    temp = _load("m24a_temporal_verification.json")
    assert audit["status"] == "PASS" and qual["status"] == "PASS" and man["status"] == "PASS"
    assert audit["development_patients"] == 974
    assert audit["family_definitions"]["qrs"]["baseline_coverage_patients"] == 560
    assert audit["family_definitions"]["qrs"]["followup_latest_coverage_patients"] == 746
    assert audit["family_definitions"]["qrs"]["paired_baseline_followup_change_coverage_patients"] == 451
    assert audit["family_definitions"]["pr"]["baseline_coverage_patients"] == 512
    assert audit["family_definitions"]["pr"]["followup_latest_coverage_patients"] == 695
    assert audit["family_definitions"]["pr"]["paired_baseline_followup_change_coverage_patients"] == 409
    assert qual["QRS"]["qualifies"] is True and qual["PR"]["qualifies"] is True
    assert qual["active_qrs_pr_features"] == ["qrs_baseline_ms", "qrs_latest_ms", "qrs_change_ms", "pr_baseline_ms", "pr_latest_ms", "pr_change_ms"]
    assert qual["n_active_qrs_pr"] == 6 and qual["n_active_control"] == 6
    assert qual["both_families_failed_insufficient_ecg_support"] is False
    for fam in ("QRS", "PR"):
        for f, rec in qual[fam]["features"].items():
            assert rec["min_valid_every_outer_fold"] >= 50
            assert rec["min_distinct_every_outer_fold"] >= 2
            assert rec["passes_support_and_variance"] is True
    # Matched control non-duplication limitation explicitly documented; fallback selected due duplicate preferred
    assert audit["control_assessment"]["preferred_has_exact_active_m5_duplicate"] is True
    assert audit["control_assessment"]["selected_control_source_set"] == "FALLBACK_QTCFTIME_EGHEARTRAT"
    assert mc["matched_count_equal"] is True
    assert "COLLINEAR_DUPLICATION" in mc["control_comparability_status"]
    assert mc["control_assessment"]["fallback_has_exact_active_m5_duplicate"] is True
    # Temporal verification actual dev and synthetic boundaries
    assert temp["status"] == "PASS"
    act = temp["actual_development_temporal_audit"]
    assert act["actual_future_information_contamination_found"] is False
    assert act["gt99_ECGDAY_rows"] == 0 and act["blank_ECGDAY_rows"] == 0 and act["nonnumeric_ECGDAY_rows"] == 0
    tests = temp["synthetic_boundary_formula_tests"]
    for key in ("day99_inclusion_and_baseline_latest_change", "day100_rejected", "blank_day_rejected", "nonnumeric_day_rejected", "same_day_duplicate_median", "baseline_day0_negative_latest_change_distinct_days", "missing_day_and_missing_patient_preservation" if False else "blank_measurement_ignored_missing_patient_preserved", "future_day_blank_measurement_still_rejected", "new_ecg_stress_feature_semantics"):
        assert tests[key]["passed"] is True, key


def test_m24a_reference_projection_and_normalization_parity() -> None:
    ref = _load("m24a_reference_reconstruction.json")
    proj = _load("m24a_projection_integrity.json")
    assert ref["status"] == "PASS"
    for cid, expected in {"R00_K03": 0.6499275292421289, "R01_V4_N08": 0.6522793713904805, "R02_V0_N08": 0.6512091611449796, "R03_V4_N07": 0.6524739556571552}.items():
        assert ref["clean_primaries"][cid] == pytest.approx(expected, abs=1e-12)
        assert ref["reference_checks"][cid]["within_1e-12"] is True
    for k, rec in ref["V4_N08_delta_checks"].items():
        assert rec["within_1e-9"] is True
    for cid, rec in ref["all_15_fold_reference_parity_max"].items():
        assert rec["all_folds_parity_pass"] is True
        assert rec["clean_array_max_abs_diff"] == 0.0
        assert rec["all_36_scenario_score_max_abs_diff"] == 0.0
    assert proj["status"] == "PASS" and proj["all_folds_parity_pass"] is True
    assert proj["folds_verified"] == 15
    assert proj["original_c7_training_prediction_parity_max_abs_diff_all_folds"] <= 1e-9
    assert proj["original_c7_clean_validation_prediction_parity_max_abs_diff_all_folds"] <= 1e-9
    assert proj["projection_stats_max_abs_diff_all_folds"] <= 1e-9
    assert len(proj["folds"]) == 15
    # Candidate clean N08 normalization exact refs verified via V02? V02 differs; reference R01 N08 exact checked above.
    assert "no validation-derived scaling" in json.dumps(proj["design"]).lower()


def test_m24a_criteria_negative_result_negative_controls_and_margin_reproduction() -> None:
    dec = _load("m24a_decision_assessment.json")
    assert dec["principal_status"] == "M24A_NEGATIVE_SCREENING_RESULT"
    assert dec["automatic_promotion"] is False and dec["production_routing_authorized"] is False and dec["trial_performance_claimed"] is False
    assert dec["criteria_evaluation"]["registry_specialist_route"]["V02_C_QRS_PR"]["passes_route_numeric_plus_recovery"] is False
    assert dec["criteria_evaluation"]["registry_specialist_route"]["K02_C_QRS_PR"]["passes_route_numeric_plus_recovery"] is False
    assert dec["criteria_evaluation"]["clinical_recovery_qualification"]["V02_C_QRS_PR"]["passed_full_with_training_permutation_control"] is False
    assert dec["criteria_evaluation"]["clinical_recovery_qualification"]["K02_C_QRS_PR"]["passed_full_with_training_permutation_control"] is False
    assert dec["criteria_evaluation"]["clinical_recovery_qualification"]["T02_AB_QRS_PR"]["lacks_dedicated_training_permutation_control"] is True
    # Key primary/contrast values exact from saved reports
    p = _load("m24a_paired_comparisons.json")
    assert p["status"] == "PASS"
    r = p["by_pair"]["V02_C_QRS_PR__vs__R01_V4_N08"]
    assert r["observed_clean_primary_delta"] == pytest.approx(-0.00019288602728206872, abs=1e-12)
    assert r["bootstrap"]["valid_replicates"] == 2000 and r["bootstrap"]["invalid_or_skipped_replicates"] == 0
    assert p["by_pair"]["V02_C_QRS_PR__vs__R00_K03"]["observed_clean_primary_delta"] == pytest.approx(0.002158956121069533, abs=1e-12)
    assert p["by_pair"]["V02_C_QRS_PR__vs__V01_C_ECG_CONTROL"]["observed_clean_primary_delta"] == pytest.approx(-0.0002511034428088754, abs=1e-12)
    # Negative controls: 15 fold training permutations; 20 validation permutations per fold per genuine candidate
    nc = _load("m24a_negative_controls.json")
    assert len(nc["training_permutation_fingerprints_by_fold"]) == 15
    for fold in nc["training_permutation_fingerprints_by_fold"].values():
        assert fold["training_permutation_seed"] == 24101
        assert len(fold["training_permutation_index_sha256"]) == 64
        assert len(fold["training_permuted_block_sha256"]) == 64
    vp = nc["fixed_model_validation_permutation_analysis"]["summary"]
    for cid in ("K02_C_QRS_PR", "V02_C_QRS_PR", "T02_AB_QRS_PR"):
        assert vp[cid]["total_permutations_all_folds"] == 300
        assert len(vp[cid]["per_fold"]) == 15
        assert all(x["n"] == 20 for x in vp[cid]["per_fold"])
        assert vp[cid]["descriptive_not_definitive_randomization_test"] is True
    # Historical A/B margin bins reproduction
    pm = _load("m24a_pair_margin_analysis.json")
    assert pm["status"] == "PASS"
    assert all(pm["historical_reproduction"].values())
    hist = pm["comparisons"]["R01_V4_N08__vs__R00_K03"]
    assert hist["total_pair_instances"] == 183536
    assert hist["net_equivalent_pairs"] == pytest.approx(425.0)
    assert hist["low_AB_margin_lt_0_10_pair_instances"] == 35111
    assert hist["low_AB_margin_lt_0_10_net_equivalent_pairs"] == pytest.approx(331.5)
    assert hist["low_AB_margin_positive_fold_count"] == 14
    # Robustness, schedule, invariance, components, complementarity
    rob = _load("m24a_robustness_results.json")
    sched = _load("m24a_schedule_results.json")
    comp = _load("m24a_component_analysis.json")
    compl = _load("m24a_complementarity.json")
    assert rob["status"] == "PASS" and sched["status"] == "PASS" and comp["status"] == "PASS" and compl["status"] == "PASS"
    assert len(rob["scenario_primaries_all_candidates"]["R00_K03"]) == 42
    for cid in dec["candidate_clean_primaries"]:
        assert rob["scenario_primaries_all_candidates"][cid]["E06_ALL_ECG_UNAVAILABLE"] == pytest.approx(rob["scenario_primaries_all_candidates"][cid]["S05a_ecg_absent"], abs=1e-15)
        assert rob["scenario_primaries_all_candidates"][cid]["T01_CTC_DETAIL_ABSENT"] == pytest.approx(dec["candidate_clean_primaries"][cid], abs=1e-15)
        cov = comp["effective_covariance_influence"][cid]
        assert cov["all_fold_shares_finite_sum_to_one"] is True
        assert cov["mean_share_sum"] == pytest.approx(1.0, abs=1e-9)
    assert "V02_C_QRS_PR" in compl["comparisons_vs_K03"]


def test_m24a_privacy_runtime_protected_and_csv() -> None:
    rt = _load("m24a_runtime_resources.json")
    assert rt["execution_status"] == "COMPLETE" and rt["principal_status"] == "M24A_NEGATIVE_SCREENING_RESULT"
    assert rt["cpu_only"] is True and rt["gpu_or_cuda_used"] is False and rt["torch_or_tensorflow_used"] is False
    assert rt["new_dependencies_installed"] is False and rt["kaggle_install_dependencies"] == []
    assert rt["fresh_folds_completed"] == 15 and rt["cached_folds_reused"] == 0
    assert rt["peak_rss_gib"] < 2.0 and rt["peak_rss_gib"] < 10.0
    assert rt["wall_seconds_total"] < rt["budget_seconds"] and rt["budget_utilized_fraction"] < 1.0
    assert len(rt["report_hashes_sha256"]) == rt["n_reports_hashed"]
    for rel, h in rt["report_hashes_sha256"].items():
        assert sha256_file(REPO / rel) == h, rel
    prot = _load("m24a_protected_evidence_audit.json")
    assert prot["status"] == "PASS" and prot["all_checks_passed"] is True
    assert prot["raw_csv_count"] == 19 and prot["raw_csv_verified"] is True
    assert prot["changed_protected_tracked_files"] == [] and prot["missing_protected_tracked_files"] == []
    assert all(v["match"] for v in prot["m23_1a_protected_hashes_verified"].values())
    assert all(v["match"] for v in prot["m3_frozen_files_verified"].values())
    assert all(v["match"] for v in prot["private_m9_4b_artifacts_verified_hash_only"].values())
    assert prot["aggregate_only_no_patient_identifiers"] is True
    assert not (REPO / "submission.csv").exists()
    raw_ids = set()
    with (REPO / "data/train.csv").open("r", encoding="utf-8") as f:
        header = f.readline().rstrip("\n").split(","); idx = header.index("USUBJID")
        for line in f:
            cols = line.rstrip("\n").split(",")
            if len(cols) > idx: raw_ids.add(cols[idx].strip('"'))
    for p in list(REPORTS.glob("m24a_*")) + [REPORTS / "M24A_registry_ecg_information_recovery.md"]:
        txt = p.read_text(encoding="utf-8")
        assert not (set(re.findall(r"(?<![0-9a-f])[0-9a-f]{16}(?![0-9a-f])", txt)) & raw_ids), p.name
    rows = list(csv.DictReader(io.StringIO((REPORTS / "m24a_candidate_comparison.csv").read_text())))
    assert len(rows) == 12
    assert {r["candidate"] for r in rows} == {e["id"] for e in load_config(REPO / "configs/m24a_registry_ecg_recovery.json")[0]["candidate_panel"]}

from __future__ import annotations

import csv
import json
import re
from pathlib import Path

import pytest

from novartis_pfs.m14a.config import ALLOWED_CLASSIFICATIONS, EXPECTED_DELIVERABLES, load_m14a_config, sha256_file

REPO_ROOT = Path(__file__).resolve().parents[1]
CONFIG_PATH = REPO_ROOT / "configs/m14a_external_transfer_feasibility.json"

EXPECTED_HASHES = {
    "configs/m14a_external_transfer_feasibility.json": "b6be53caf263ea25b6acfd8c68f279d2d494c282a9a00d9af17d22c56046aecf",
    "reports/m14a_external_dataset_registry.json": "e48f78f64c63521bcaa4ba8da3639eb5c028fefd2597fee92d21a8f8206e240b",
    "reports/m14a_license_and_independence_assessment.json": "5a39e97e180fd608d59015cfa55b9e3c0d1c860d07c8d23888d13ca06f850d07",
    "reports/m14a_asset_manifest.json": "060048b0e90f010f66e01f0c593740074e7674fdde44d1ec1b742ad55070d211",
    "reports/m14a_schema_compatibility.json": "6152bd1b032d640e0b1a8308ff1c28abe2b726c3baaf30bd98537b52c4cb412f",
    "reports/m14a_endpoint_qualification.json": "f746af511864c5da886d9206cc9295b2ef7846ad4919bd658a738919da797b2e",
    "reports/m14a_shared_feature_matrix.csv": "13176790553fb63de9f5c6b6d335edb2293874b595cc3f3bb2aa572dabd05534",
    "reports/m14b_proposed_transfer_protocol.json": "28fe5d3548559e8cc0c51572535ca1b17a0c6c2a0e29f41919fade73d992aab0",
    "reports/M14A_external_cohort_transfer_feasibility.md": "68fb7196a4be76d55925344ac770df66f78c0ea8f8afa7bca3c193938f2edcd3",
}
JSON_REPORTS = (
    "reports/m14a_external_dataset_registry.json",
    "reports/m14a_license_and_independence_assessment.json",
    "reports/m14a_asset_manifest.json",
    "reports/m14a_schema_compatibility.json",
    "reports/m14a_endpoint_qualification.json",
    "reports/m14b_proposed_transfer_protocol.json",
)


def _load(rel: str) -> dict:
    return json.loads((REPO_ROOT / rel).read_text(encoding="utf-8"))


def test_m14a_deliverables_hashes_and_canonical_json() -> None:
    assert set(EXPECTED_HASHES) == set(EXPECTED_DELIVERABLES)
    for rel, expected in EXPECTED_HASHES.items():
        p = REPO_ROOT / rel
        assert p.is_file(), rel
        assert sha256_file(p) == expected, rel
    config, sha = load_m14a_config(CONFIG_PATH)
    assert sha == EXPECTED_HASHES["configs/m14a_external_transfer_feasibility.json"]
    for rel in JSON_REPORTS:
        raw = (REPO_ROOT / rel).read_text(encoding="utf-8")
        payload = json.loads(raw)
        canonical = json.dumps(payload, indent=2, sort_keys=True, allow_nan=False) + "\n"
        assert raw == canonical, rel
        assert payload["config_sha256"] == config["integrity_requirements"]["m13_config_sha256"] or payload["milestone"] == "M14A"
    # Matrix CSV is LF-only and deterministic header.
    raw_csv = (REPO_ROOT / "reports/m14a_shared_feature_matrix.csv").read_bytes()
    assert b"\r\n" not in raw_csv
    rows = list(csv.DictReader(raw_csv.decode("utf-8").splitlines()))
    assert len(rows) == 486
    assert list(rows[0]) == [
        "dataset_id", "source_short_id", "manifest_source", "competition_feature",
        "competition_source_columns", "source_variable", "source_semantics",
        "classification", "pre_landmark_available", "temporal_scope", "notes",
    ]
    assert all(r["classification"] in ALLOWED_CLASSIFICATIONS for r in rows)
    by_ds = {}
    for r in rows:
        by_ds.setdefault(r["dataset_id"], []).append(r)
    assert len(by_ds["E10_PHILA_PYROTINIB_HER2_MBC"]) == 162
    assert len(by_ds["E11_TDXd_REAL_WORLD_HER2_MBC"]) == 162
    assert len(by_ds["E12_MARIBOR_EHR_RECURRENCE"]) == 162


def test_m14a_reports_are_aggregate_only_without_patient_identifiers() -> None:
    train_ids = set()
    with (REPO_ROOT / "data/train.csv").open(encoding="utf-8", newline="") as handle:
        for row in csv.DictReader(handle):
            train_ids.add(str(row["USUBJID"]))
    assert len(train_ids) == 1146
    for rel in EXPECTED_HASHES:
        text = (REPO_ROOT / rel).read_text(encoding="utf-8")
        assert '"USUBJID":' not in text, rel
        assert '"PROGRESSDAY":' not in text, rel
        assert '"record_id":' not in text, rel
        assert not re.search(r"\bCDK\d{2,}\b", text), rel
        if rel.startswith("reports/"):
            assert not re.search(r"[0-9a-fA-F]{8}-[0-9a-fA-F]{4}-[0-9a-fA-F]{4}-[0-9a-fA-F]{4}-[0-9a-fA-F]{12}", text), rel
        toks = set(re.findall(r"(?<![0-9a-fA-F])[0-9a-f]{16}(?![0-9a-fA-F])", text))
        assert sorted(toks & train_ids) == [], rel


def test_m14a_registry_license_and_asset_manifest_evidence() -> None:
    reg = _load("reports/m14a_external_dataset_registry.json")
    assert reg["registry_status"] == "THREE_AUTHORIZED_SOURCES_VERIFIED_PUBLIC_CC_BY_4"
    assert reg["authorized_sources_inspected"] == ["E10", "E11", "E12"]
    assert reg["acquisition_summary"]["files_downloaded_total"] == 12
    assert reg["acquisition_summary"]["bytes_downloaded_total"] == 296954815
    assert reg["acquisition_summary"]["all_sources_metadata_and_files_verified"] is True
    assert reg["acquisition_summary"]["downloads_into_ignored_private_storage_only"] is True
    assert reg["acquisition_summary"]["no_provider_or_organizer_contact"] is True
    assert reg["acquisition_summary"]["no_public_forum_or_channel_disclosure"] is True
    assert reg["acquisition_summary"]["no_additional_agreement_accepted"] is True
    assert reg["overall_recommendation"]["primary_direct_transfer_source"] == "E10_PHILA_PYROTINIB_HER2_MBC"
    assert reg["overall_recommendation"]["auxiliary_representation_sources"] == [
        "E11_TDXd_REAL_WORLD_HER2_MBC", "E12_MARIBOR_EHR_RECURRENCE",
    ]
    assert reg["overall_recommendation"]["stop_condition"] == "M14A_DIRECT_TRANSFER_FEASIBLE"
    by_short = {s["short_id"]: s for s in reg["sources"]}
    assert set(by_short) == {"E10", "E11", "E12"}
    for sid, s in by_short.items():
        assert s["license_name"] == "CC BY 4.0"
        assert s["license_and_metadata_gate"] == "PASS"
        assert s["metadata_checks_passed"] is True
        assert s["access_status"] == "open" and s["agreement_required"] is False and s["account_required"] is False
        assert s["source_independence"].startswith("Independent")
        assert s["qualified_primary_category"] in {
            "A_direct_landmark_survival_candidate",
            "C_auxiliary_representation_or_prognostic_candidate",
        }
        assert s["raw_files_committed"] is False
    assert by_short["E10"]["verified_file_count"] == 10 and by_short["E10"]["verified_total_bytes"] == 296058880
    assert by_short["E10"]["verified_table_observations"]["adsl_rows"] == 798
    assert by_short["E10"]["verified_table_observations"]["randomized_full_analysis_set"] == 590
    assert by_short["E10"]["verified_table_observations"]["landmark_n_primary"] == 531
    assert by_short["E10"]["verified_table_observations"]["landmark_documented_progression_events_primary"] == 399
    assert by_short["E11"]["verified_file_count"] == 1 and by_short["E11"]["verified_total_bytes"] == 37156
    assert by_short["E11"]["verified_table_observations"]["all_patients_rows"] == 118
    assert by_short["E11"]["verified_table_observations"]["documented_progression_yes"] == 68
    assert by_short["E11"]["verified_table_observations"]["missing_progression_status"] == 48
    assert by_short["E12"]["verified_file_count"] == 1 and by_short["E12"]["verified_total_bytes"] == 858779
    assert by_short["E12"]["verified_table_observations"]["patients"] == 2064
    assert by_short["E12"]["verified_table_observations"]["cohort_counts"] == {"non_recurrent": 1949, "recurrent": 115}

    lic = _load("reports/m14a_license_and_independence_assessment.json")
    assert lic["assessment_status"] == "PASS_LICENSE_ACCESS_INDEPENDENCE_GATES"
    assert lic["observation_date"] == "2026-12-26"
    for k, v in lic["global_gates"].items():
        assert v is True, k
    assert "CC BY 4.0" in lic["competition_rule_review"]["assessment"]
    assert lic["competition_rule_review"]["rules_barrier_identified"] is False
    assert set(lic["sources"]) == {"E10", "E11", "E12"}
    for sid, s in lic["sources"].items():
        assert s["license_gate_result"] == "PASS_CC_BY_4_OPEN_PUBLIC"
        assert s["additional_agreement_required"] is False
        assert s["account_or_login_required_for_public_api_or_download"] is False
        assert s["provider_contact_performed"] is False
        assert s["attribution"]["license"] == "CC BY 4.0"
        assert s["attribution"]["creators"]
        assert s["license"]["short_name"] == "CC BY 4.0"

    assets = _load("reports/m14a_asset_manifest.json")
    assert assets["manifest_status"] == "ALL_FILES_VERIFIED_PRIVATE_IGNORED"
    assert assets["totals"] == {"files": 12, "bytes": 296954815}
    assert assets["git_tracking"]["raw_external_patient_level_files_committed"] is False
    assert assets["git_tracking"]["only_aggregate_metadata_and_hashes_committed"] is True
    assert assets["sources"]["E10"]["file_count"] == 10
    assert assets["sources"]["E10"]["total_bytes"] == 296058880
    assert assets["sources"]["E11"]["file_count"] == 1
    assert assets["sources"]["E12"]["file_count"] == 1
    for sid, src in assets["sources"].items():
        assert src["all_publisher_and_local_checksums_verified"] is True
        for f in src["files"]:
            assert f["local_ignored_path"].startswith("experiments/local/m14a/")
            assert f["local_sha256_verified"] is True
            assert f["publisher_checksum_verified"] is True


def test_m14a_schema_and_harmonization_evidence() -> None:
    s = _load("reports/m14a_schema_compatibility.json")
    assert s["schema_status"] == "ALL_SOURCES_INSPECTED_AGGREGATE_ONLY"
    e10 = s["E10_PHILA_PYROTINIB_HER2_MBC"]
    assert e10["all_files_parsed_successfully_with_existing_environment"] is True
    assert e10["randomized_count"] == 590 and e10["screen_failure_count"] == 208
    assert e10["tables"]["adsl20240330.sas7bdat"]["rows"] == 798
    assert e10["tables"]["adsl20240330.sas7bdat"]["columns"] == 300
    assert e10["tables"]["adtte20240330.sas7bdat"]["rows"] == 3410
    assert e10["tables"]["adtte20250530.sas7bdat"]["rows"] == 3410
    assert e10["tables"]["adae20250530.sas7bdat"]["rows"] == 54539
    assert e10["tables"]["adcm20250530.sas7bdat"]["rows"] == 94003
    assert e10["tables"]["adex20240330.sas7bdat"]["rows"] == 37971
    origin = e10["treatment_origin_verification"]
    assert origin["randomized_count"] == 590
    assert origin["randomization_startdt_equals_randdt_all"] is True
    assert origin["trtsdt_equals_randdt_count"] == 325
    assert origin["trtsdt_after_randdt_days_distribution"] == {"0": 325, "1": 246, "2": 14, "3": 4, "6": 1}
    assert origin["treatment_start_origin_minus_randomization_max_delay_days"] == 6.0
    assert origin["adt_minus_startdt_plus1_vs_aval_days_max_abs_error"] < 1e-12
    cut = e10["cutoff_comparison"]
    assert cut["same_subjects"] is True
    assert cut["pfs_investigator_aval_changed_count"] == 119
    assert cut["pfs_investigator_cnsr_changed_count"] == 29
    assert cut["pfs_investigator_event_description_changed_count"] == 32
    assert cut["max_abs_pfs_aval_change_days"] == pytest.approx(509.0, abs=1e-6)
    assert cut["os_events_20240330"] == 146 and cut["os_events_20250530"] == 186
    base = e10["baseline_characteristics_landmark"]
    assert base["age_years_summary"] == {"min": 20.0, "median": 52.0, "max": 75.0, "nonmissing": 531}
    assert base["ecog_baseline_counts"] == {"0": 286, "1": 245}
    assert base["grade_counts"]["不详"] == 230 and base["grade_counts"]["Ⅱ"] == 183 and base["grade_counts"]["Ⅲ"] == 117
    assert base["metastatic_site_count_summary"]["nonmissing"] == 531
    assert base["treatment_free_interval_months_summary"]["nonmissing"] == 238
    assert e10["prior_treatment_summary_landmark"]["prior_chemotherapy_subjects"] == 256
    assert e10["prior_treatment_summary_landmark"]["any_structured_prior_antineoplastic_record_subjects"] == 268
    tox = e10["early_toxicity_summary_landmark_20250530"]
    assert tox["early_grade_ge3_subjects"] == 429 and tox["early_grade_ge3_rows"] == 1501
    assert tox["early_sae_subjects"] == 59
    assert e10["response_table_summary"]["F_PDDT"]["nonmissing_subject_count"] == 432
    assert e10["response_table_summary"]["F_PDDT"]["count_by_day99"] == 84
    assert "post-baseline" in e10["response_table_summary"]["role"]

    e11 = s["E11_TDXd_REAL_WORLD_HER2_MBC"]
    assert e11["all_patients_rows"] == 118 and e11["all_patients_columns"] == 30
    assert e11["unique_patient_ids"] == 118
    assert e11["sheets"]["All patients"]["row_count"] == 118
    assert e11["sheets"]["Brain metastases"]["row_count"] == 43
    assert e11["sheets"]["Liver metastases"]["row_count"] == 50
    assert e11["subgroup_sheets"]["Brain metastases"]["all_ids_overlap_with_main"] is True
    assert e11["subgroup_sheets"]["Liver metastases"]["all_ids_overlap_with_main"] is True
    om = e11["outcome_missingness"]
    assert om["recorded_status_count"] == 70
    assert om["documented_progression_yes_count"] == 68
    assert om["explicit_no_progression_count"] == 2
    assert om["missing_progression_status_count"] == 48
    assert om["pfs_date_consistency_anomalies_among_yes"] == 1
    assert om["max_abs_pfs_vs_date_start_diff_months"] == pytest.approx(2.6333333333333346, abs=1e-9)
    lm = e11["treatment_origin_and_landmark"]
    assert lm["start_date_available_count"] == 118
    assert lm["followup_days_summary"]["count_gt_99_days"] == 98
    assert lm["complete_recorded_status_landmark_gt99"] == {
        "n": 63, "documented_progression_events": 61, "censored_or_nonprogressed": 2,
    }
    assert lm["illustrative_if_blank_status_assumed_censored_at_followup"]["status"] == "UNVERIFIED_ASSUMPTION_NOT_USED_FOR_QUALIFICATION"
    assert lm["illustrative_if_blank_status_assumed_censored_at_followup"]["landmark_n"] == 94
    assert e11["baseline_value_counts"]["ECOG_PS_counts"] == {"1": 80, "2": 38}

    e12 = s["E12_MARIBOR_EHR_RECURRENCE"]
    assert e12["dataset_rows"] == 2064 and e12["dataset_columns"] == 39
    assert e12["cohort_counts"] == {"non_recurrent": 1949, "recurrent": 115}
    assert e12["archive_inventory_file_count"] == 25
    assert e12["outcome_and_time_limitations"]["verified_survival_time_available_count"] == 0
    assert e12["outcome_and_time_limitations"]["has_recurrence_time"] is False
    assert e12["outcome_and_time_limitations"]["has_censoring_or_last_followup_time"] is False
    assert e12["outcome_and_time_limitations"]["has_treatment_start_date"] is False
    assert e12["outcome_and_time_limitations"]["recurrence_free_patients_are_not_confirmed_lifetime_recurrence_free"] is True
    assert e12["readme_summary"]["contains_no_reidentification_statement"] is True
    assert e12["readme_summary"]["contains_non_recurrent_caveat"] is True
    # Summary counts in schema match matrix summary.
    ms = s["shared_feature_matrix_summary"]
    assert ms["total_rows"] == 486
    assert ms["by_dataset"]["E10_PHILA_PYROTINIB_HER2_MBC"]["by_classification"] == {
        "AMBIGUOUS_SEMANTICS": 2, "DOCUMENTED_COARSENED_MATCH": 18, "EXACT_SEMANTIC_MATCH": 4,
        "SOURCE_SPECIFIC_ONLY": 6, "TEMPORALLY_INCOMPATIBLE": 1, "UNSUPPORTED": 131,
    }
    assert ms["by_dataset"]["E11_TDXd_REAL_WORLD_HER2_MBC"]["by_classification"] == {
        "AMBIGUOUS_SEMANTICS": 3, "DOCUMENTED_COARSENED_MATCH": 3, "EXACT_SEMANTIC_MATCH": 1,
        "SOURCE_SPECIFIC_ONLY": 13, "UNSUPPORTED": 142,
    }
    assert ms["by_dataset"]["E12_MARIBOR_EHR_RECURRENCE"]["by_classification"] == {
        "AMBIGUOUS_SEMANTICS": 3, "DOCUMENTED_COARSENED_MATCH": 3, "SOURCE_SPECIFIC_ONLY": 7,
        "TEMPORALLY_INCOMPATIBLE": 12, "UNSUPPORTED": 137,
    }


def test_m14a_endpoint_qualification_and_protocol_evidence() -> None:
    ep = _load("reports/m14a_endpoint_qualification.json")
    assert ep["overall_stop_condition"] == "M14A_DIRECT_TRANSFER_FEASIBLE"
    assert ep["no_training_or_performance_claim"] is True
    e10 = ep["sources"]["E10_PHILA_PYROTINIB_HER2_MBC"]
    assert e10["primary_category"] == "A_direct_landmark_survival_candidate"
    assert e10["secondary_categories"] == ["B_auxiliary_survival_candidate"]
    assert e10["predeclared_primary_cutoff"] == "20250530"
    assert e10["predeclared_sensitivity_cutoff"] == "20240330"
    assert e10["category_A_pass"] is True and e10["category_B_pass"] is True
    assert e10["landmark_counts_primary_20250530"]["landmark_n"] == 531
    assert e10["landmark_counts_primary_20250530"]["landmark_documented_progression_events"] == 399
    assert e10["landmark_counts_primary_20250530"]["landmark_death_without_progression_separate"] == 3
    assert e10["landmark_counts_primary_20250530"]["landmark_other_censored"] == 129
    assert e10["landmark_counts_primary_20250530"]["landmark_documented_progression_censored_total"] == 132
    assert e10["landmark_counts_primary_20250530"]["landmark_composite_pfs_including_death_events"] == 402
    assert e10["landmark_counts_primary_20250530"]["landmark_composite_pfs_censored"] == 129
    assert e10["landmark_counts_primary_20250530"]["early_excluded_total"] == 59
    assert e10["landmark_counts_primary_20250530"]["early_documented_progression_count"] == 28
    assert e10["landmark_counts_primary_20250530"]["early_death_without_progression_count"] == 3
    assert e10["landmark_counts_primary_20250530"]["early_censored_count"] == 28
    assert e10["landmark_counts_primary_20250530"]["landmark_min_time_days"] == 101.0
    assert e10["landmark_counts_sensitivity_20240330"]["landmark_n"] == 531
    assert e10["landmark_counts_sensitivity_20240330"]["landmark_documented_progression_events"] == 375
    assert e10["landmark_counts_sensitivity_20240330"]["landmark_death_without_progression_separate"] == 2
    assert e10["landmark_counts_sensitivity_20240330"]["landmark_other_censored"] == 154
    assert e10["landmark_counts_sensitivity_20240330"]["landmark_composite_pfs_including_death_events"] == 377
    assert e10["requirements_assessment"]["verified_treatment_start_origin"] is True
    assert e10["requirements_assessment"]["documented_progression_separable_from_death"] is True
    assert e10["requirements_assessment"]["valid_progression_censoring_times"] is True
    wf = {x["step"]: x for x in e10["landmark_waterfall_primary_20250530"]}
    assert wf["ADSL total rows"]["n"] == 798 and wf["ADSL total rows"]["excluded"] == 0
    assert wf["randomized full analysis set"]["n"] == 590 and wf["randomized full analysis set"]["excluded"] == 208
    assert wf["treatment-start Day-99 landmark (>99 days)"]["n"] == 531
    assert wf["treatment-start Day-99 landmark (>99 days)"]["excluded"] == 59
    assert wf["documented progression endpoint events"]["n"] == 399
    assert "never recoded as progression" in ep["sources"]["E10_PHILA_PYROTINIB_HER2_MBC"]["primary_endpoint_definition"]

    e11 = ep["sources"]["E11_TDXd_REAL_WORLD_HER2_MBC"]
    assert e11["primary_category"] == "C_auxiliary_representation_or_prognostic_candidate"
    assert e11["category_C_pass"] is True
    assert e11["complete_recorded_status_landmark"]["n"] == 63
    assert e11["complete_recorded_status_landmark"]["documented_progression_events"] == 61
    assert e11["complete_recorded_status_landmark"]["censored_or_nonprogressed"] == 2
    assert e11["illustrative_if_blank_status_assumed_censored"]["landmark_n"] == 94
    assert e11["illustrative_if_blank_status_assumed_censored"]["status"] == "UNVERIFIED_ASSUMPTION_NOT_USED_FOR_QUALIFICATION"
    assert e11["requirements_assessment"]["valid_progression_censoring_times"] is False

    e12 = ep["sources"]["E12_MARIBOR_EHR_RECURRENCE"]
    assert e12["primary_category"] == "C_auxiliary_representation_or_prognostic_candidate"
    assert e12["category_C_pass"] is True
    wf12 = {x["step"]: x for x in e12["eligibility_waterfall"]}
    assert wf12["public dataset rows"]["n"] == 2064
    assert wf12["recurrent cohort"]["n"] == 115
    assert wf12["non-recurrent cohort (no observed recurrence)"]["n"] == 1949
    assert wf12["patients with verified survival/progression/censoring time"]["n"] == 0
    assert e12["requirements_assessment"]["valid_progression_censoring_times"] is False

    proto = _load("reports/m14b_proposed_transfer_protocol.json")
    assert proto["proposal_status"] == "PROPOSED_NOT_AUTHORIZED_NOT_EXECUTED"
    assert "no training" in proto["proposal_scope"].lower()
    assert proto["primary_external_source"]["dataset_id"] == "E10_PHILA_PYROTINIB_HER2_MBC"
    assert proto["primary_external_source"]["predeclared_primary_cutoff"] == "20250530"
    assert proto["primary_external_source"]["predeclared_sensitivity_cutoff"] == "20240330"
    assert proto["primary_external_source"]["landmark_origin"].startswith("TRTSDT")
    assert len(proto["proposed_experiments"]) == 5
    assert [e["option"] for e in proto["proposed_experiments"]] == [1, 2, 3, 4, 5]
    for e in proto["proposed_experiments"]:
        assert e["registry_evaluation"]
        assert "REGISTRY_ONLY_REDUCED_LINEAR_SURVIVAL_CONTROL" in e["required_controls"]
    assert proto["matched_registry_controls"]["frozen_reference"] == "K03 unchanged reference on full accepted representation reported alongside but not substituted for matched reduced-feature controls."
    assert "All 15 frozen M3 folds" in proto["predeclared_evaluation_and_routes"]["stage_c"]
    assert "974" in proto["matched_registry_controls"]["registry_data"]
    assert "confirmation 172" in proto["matched_registry_controls"]["registry_data"].lower()
    assert proto["resource_plan"]["cpu_only"] is True
    assert proto["resource_plan"]["no_gpu"] is True
    assert proto["resource_plan"]["no_new_dependencies"] is True
    assert proto["safety_and_compliance_gates"]["no_model_training_in_m14a"] is True
    assert proto["safety_and_compliance_gates"]["no_confirmation_partition_reopening"] is True
    assert proto["safety_and_compliance_gates"]["external_performance_never_claimed_as_competition_trial_performance"] is True
    assert len(proto["shared_reduced_representation_v1"]["features"]) >= 10

    md = (REPO_ROOT / "reports/M14A_external_cohort_transfer_feasibility.md").read_text(encoding="utf-8")
    assert "M14A_DIRECT_TRANSFER_FEASIBLE" in md
    assert "COMPLETE locally" in md
    assert "CC BY 4.0" in md
    assert "E10" in md and "E11" in md and "E12" in md
    assert "399 documented PD events" in md
    assert "63 complete-status landmark" in md or "63 (61 events" in md or "63 complete-status" in md
    assert "2,064" in md
    assert "No model training" in md or "no predictive model training" in md.lower()
    assert "PROPOSED_NOT_AUTHORIZED_NOT_EXECUTED" in md
    assert "no patient identifiers" in md.lower()

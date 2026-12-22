from __future__ import annotations

import csv
import json
from pathlib import Path

import pytest

from novartis_pfs.audit.runner import run_m2_audits

REQUIRED_ARTIFACTS = (
    "M2_data_intelligence.md",
    "m2_feature_audit.csv",
    "m2_missingness_audit.json",
    "m2_longitudinal_audit.json",
    "m2_duplicate_key_audit.json",
    "m2_survival_audit.json",
    "m2_feature_space_manifest.json",
)

REPO_ROOT = Path(__file__).resolve().parents[1]
DATA_ROOT = REPO_ROOT / "data"


@pytest.fixture(scope="module")
def audit_dir(tmp_path_factory: pytest.TempPathFactory) -> Path:
    if not (DATA_ROOT / "train.csv").is_file():
        pytest.skip("local authorized competition data not present")
    out_dir = tmp_path_factory.mktemp("m2_audit")
    run_m2_audits(DATA_ROOT, out_dir)
    return out_dir


def test_required_m2_artifacts_generated(audit_dir: Path) -> None:
    for name in (*REQUIRED_ARTIFACTS, "m2_prior_history_audit.json", "m2_inventory.json"):
        path = audit_dir / name
        assert path.is_file()
        assert path.stat().st_size > 0
    report = (audit_dir / "M2_data_intelligence.md").read_text(encoding="utf-8")
    for heading in (
        "Computational governance update",
        "Comprehensive patient-level feature audit",
        "Semantic missingness analysis",
        "Longitudinal data intelligence",
        "Duplicate-candidate-key investigation",
        "Prior-treatment history analysis",
        "Survival outcome audit",
        "Cross-domain feature governance",
    ):
        assert heading in report


def test_feature_audit_csv_covers_all_293_columns(audit_dir: Path) -> None:
    with (audit_dir / "m2_feature_audit.csv").open(newline="", encoding="utf-8") as handle:
        rows = list(csv.DictReader(handle))
    assert len(rows) == 293
    names = [row["column_name"] for row in rows]
    assert len(set(names)) == 293
    assert "USUBJID" in names
    assert "STUDYTYPE" in names
    assert "PROGRESS" not in names and "PROGRESSDAY" not in names
    required_fields = {
        "documented_semantics",
        "data_type",
        "valid_category_encoding",
        "missing_count",
        "nonmissing_count",
        "distinct_nonmissing",
        "constant_status",
        "zero_status",
        "missingness_pattern",
        "structural_missingness_considerations",
        "support_status",
        "zero_count",
        "nonzero_count",
        "min",
        "max",
        "out_of_documented_range_count",
        "cross_domain_compatibility",
        "preliminary_eligibility",
        "preliminary_feature_spaces",
        "acquisition_pattern_proxy",
    }
    assert required_fields.issubset(rows[0].keys())
    for row in rows:
        assert row["documented_semantics"].strip()
        assert row["valid_category_encoding"].strip()
        assert row["structural_missingness_considerations"].strip()
        assert row["preliminary_feature_spaces"].strip()
        assert row["preliminary_eligibility"].strip()
    by_name = {row["column_name"]: row for row in rows}
    assert by_name["USUBJID"]["preliminary_eligibility"] == "excluded_identifier"
    assert by_name["STUDYTYPE"]["preliminary_eligibility"] == "excluded_routing_metadata"
    assert by_name["THERAPY5"]["missingness_pattern"] == "constant_zero_complete"
    assert by_name["THERAPY5"]["nonzero_count"] == "0"
    assert by_name["SAEHLG_10"]["missingness_pattern"] == "zero_or_missing"
    assert by_name["SAEHLG_29"]["missingness_pattern"] == "zero_or_missing"
    assert by_name["SAEHLG_37"]["missingness_pattern"] == "zero_or_missing"
    assert by_name["CMATC_2"]["missingness_pattern"] == "constant_zero_complete"
    assert by_name["THERAPY1"]["nonzero_count"] != "0"


def test_audit_aggregate_invariants(audit_dir: Path) -> None:
    missingness = json.loads(
        (audit_dir / "m2_missingness_audit.json").read_text(encoding="utf-8")
    )
    longitudinal = json.loads(
        (audit_dir / "m2_longitudinal_audit.json").read_text(encoding="utf-8")
    )
    duplicates = json.loads(
        (audit_dir / "m2_duplicate_key_audit.json").read_text(encoding="utf-8")
    )
    survival = json.loads(
        (audit_dir / "m2_survival_audit.json").read_text(encoding="utf-8")
    )
    manifest = json.loads(
        (audit_dir / "m2_feature_space_manifest.json").read_text(encoding="utf-8")
    )
    prior = json.loads(
        (audit_dir / "m2_prior_history_audit.json").read_text(encoding="utf-8")
    )
    inventory = json.loads(
        (audit_dir / "m2_inventory.json").read_text(encoding="utf-8")
    )

    assert inventory["ok"]
    assert inventory["observed_file_count"] == 19
    assert inventory["cross_split_id_overlap_count"] == 0
    assert inventory["splits"]["train"]["invalid_id_format_rows"] == 0
    assert inventory["splits"]["train"]["progressday"]["blank"] == 0
    assert len(missingness["column_missingness_summary"]) == 293
    assert missingness["structural_absence"]["zero_only_columns_count"] == 60
    assert missingness["structural_absence"]["all_missing_columns"] == []
    assert len(missingness["structural_absence"]["constant_zero_complete_columns"]) == 57
    assert missingness["structural_absence"]["zero_or_missing_columns"] == [
        "SAEHLG_10",
        "SAEHLG_29",
        "SAEHLG_37",
    ]
    assert missingness["structural_absence"]["verified_absent_in_train_main"] == [
        "SAEHLG_13",
        "SAEHLG_22",
        "CMATC_65",
    ]

    sae = missingness["pruned_or_unavailable_medical_codes"]["SAECOUNT"]
    assert sae["count_positive_patients"] == 172
    assert sae["positive_count_with_no_nonzero_detail"] == 18
    assert sae["positive_count_with_all_details_blank"] == 15
    assert missingness["pruned_or_unavailable_medical_codes"]["CMCOUNT"][
        "zero_count_with_any_nonblank_detail"
    ] == 93
    assert missingness["pruned_or_unavailable_medical_codes"]["CMCOUNT"][
        "zero_count_with_any_nonzero_detail"
    ] == 0

    assert longitudinal["scope"]["test_placeholders_excluded_from_distribution_estimates"]
    assert set(longitudinal["tables"]) == {"VS", "ECOG", "ECG", "QS1", "QS2"}
    assert (
        longitudinal["tables"]["ECG"]["measurements"]["QRSINTERV"]["domain_support"]
        == "registry_training_only_documented_trial_absent"
    )
    assert (
        longitudinal["tables"]["ECG"]["measurements"]["PRINTERV"]["domain_support"]
        == "registry_training_only_documented_trial_absent"
    )
    assert longitudinal["tables"]["ECG"]["measurements"]["QTINTERCAT"][
        "qtintercat_threshold_alignment"
    ]["mismatch_vs_QTCFTIME"] == 66
    assert longitudinal["tables"]["ECG"]["measurements"]["QTINTERCAT"][
        "qtintercat_threshold_alignment"
    ]["mismatch_vs_QTINTERV"] == 0
    for table in longitudinal["tables"].values():
        assert table["rows_day_gt_99"] == 0

    assert duplicates["summary"]["extra_candidate_key_rows_total"] == 107
    assert duplicates["summary"]["duplicate_key_groups_total"] == 102
    assert duplicates["summary"]["exact_full_row_duplicate_extra_rows_total"] == 0
    assert duplicates["tables"]["ECG"]["extra_candidate_key_rows"] == 13
    assert duplicates["tables"]["ECOG"]["extra_candidate_key_rows"] == 1
    assert duplicates["tables"]["PriorMED"]["extra_candidate_key_rows"] == 2
    assert duplicates["tables"]["PriorRAD"]["extra_candidate_key_rows"] == 83
    assert duplicates["tables"]["PriorSUR"]["extra_candidate_key_rows"] == 8
    assert duplicates["tables"]["PriorRAD"]["classification"][
        "groups_with_multiple_locations"
    ] == 77

    assert survival["counts"]["events"] == 606
    assert survival["counts"]["censored"] == 540
    assert survival["follow_up_coverage"]["all_subjects_above_landmark_day_99"] is True
    assert survival["ties"]["shared_event_censor_day_values"] == 118
    assert survival["ties"]["patients_at_shared_event_censor_days"] == 286
    assert survival["time_strata"]["recommended_five_strata_for_m3"][
        "minimum_joint_cell"
    ] == 33
    assert survival["time_strata"]["descriptive_six_strata"][
        "minimum_joint_cell"
    ] == 7
    assert survival["m3_validation_feasibility"]["proposed_scheme"]["outer_folds"] == 5
    assert survival["m3_validation_feasibility"]["proposed_scheme"]["repeat_seeds"] == [
        2027,
        2028,
        2029,
    ]

    assert prior["PriorMED"]["patients_with_records"] == 622
    assert prior["PriorMED"]["chronology"]["duration_negative_rows"] == 6
    assert prior["PriorRAD"]["patients_with_records"] == 600
    assert prior["PriorRAD"]["chronology"]["end_lt_start_rows"] == 2
    assert prior["PriorSUR"]["patients_with_records"] == 725
    assert prior["PriorSUR"]["SURGERYRESIDIS"]["rows_by_value_including_blank"]["99"] == 183

    assert len(manifest["raw_column_registry"]) == 293
    assert manifest["scope"]["outcome_based_selection_performed"] is False
    assert manifest["scope"]["trial_labels_available"] is False
    assert manifest["candidate_counts"]["F_SHARED"] > 0
    assert manifest["candidate_counts"]["F_REGISTRY"] > 0
    assert manifest["candidate_counts"]["F_HARMONIZED"] > 0
    for space_features in manifest["candidate_feature_spaces"].values():
        for feature in space_features:
            for field in (
                "name",
                "source_tables",
                "source_columns",
                "aggregation",
                "temporal_rule",
                "units_semantics",
                "missingness_policy",
                "transformation",
                "learned_or_fixed",
                "training_support",
                "domain_support",
                "acquisition_proxy_risk",
                "status",
                "version",
            ):
                assert feature.get(field) not in (None, "", [])
    structural_issues = {
        item["issue"]: item
        for item in manifest["structural_incompatibilities_and_warnings"]
    }
    assert "documented_trial_structural_absence" in structural_issues
    assert structural_issues["zero_only_training_support"]["count"] == 60


def test_audit_outputs_contain_no_patient_ids(audit_dir: Path) -> None:
    ids: set[str] = set()
    for filename in ("train.csv", "test.csv"):
        with (DATA_ROOT / filename).open(newline="", encoding="utf-8") as handle:
            reader = csv.reader(handle)
            next(reader)
            for row in reader:
                ids.add(row[0])
    assert len(ids) == 1152
    for path in sorted(audit_dir.iterdir()):
        text = path.read_text(encoding="utf-8")
        assert not any(patient_id in text for patient_id in ids), path.name


def test_m2_audit_rerun_is_deterministic(audit_dir: Path, tmp_path: Path) -> None:
    second_dir = tmp_path / "rerun"
    run_m2_audits(DATA_ROOT, second_dir)
    for name in (
        "M2_data_intelligence.md",
        "m2_feature_audit.csv",
        "m2_missingness_audit.json",
        "m2_longitudinal_audit.json",
        "m2_duplicate_key_audit.json",
        "m2_survival_audit.json",
        "m2_feature_space_manifest.json",
        "m2_prior_history_audit.json",
        "m2_inventory.json",
    ):
        assert (audit_dir / name).read_bytes() == (second_dir / name).read_bytes(), name

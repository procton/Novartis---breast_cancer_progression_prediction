from __future__ import annotations

import csv
import json
import re
from pathlib import Path

import pytest

from novartis_pfs.m17a.config import EXPECTED_DELIVERABLES, load_m17a_config, sha256_file
from novartis_pfs.m17a.mapping import MATRIX_FIELDS
from novartis_pfs.m17a.runner import verify_protected_evidence

REPO_ROOT = Path(__file__).resolve().parents[1]
CONFIG_PATH = REPO_ROOT / "configs/m17a_targeted_cdk46_external_qualification.json"

EXPECTED_HASHES = {
    "configs/m17a_targeted_cdk46_external_qualification.json": "9f35a193854e7349a8b8b99884094d51a4f2a7b0b3cca6ce7b08bce77a398466",
    "reports/m17a_public_asset_manifest.json": "07b998157f84c514b5fe17bf72b54b8646e2b1df6109005e55096cad6242f4cd",
    "reports/m17a_external_dataset_registry.json": "409166a024a0b55dd80b77b1b413385067528beec8af5acb7a97c46247dc4eb8",
    "reports/m17a_license_and_independence_assessment.json": "7a40add8ed355852c677086454b15f6960e0e64c19641bfc65c3377eec187a42",
    "reports/m17a_endpoint_and_landmark_assessment.json": "11aacaf624d806b8017a78d2d54161ad99ba97f4ebfb37167c9a1129aa631121",
    "reports/m17a_pretrained_model_assessment.json": "9bdebedd3079dca1a711956aa74019403d4c7a34cdca611f49c6f6670665bf94",
    "reports/m17a_shared_feature_matrix.csv": "855c5dee5f372b65aab12e49624e17a2030c179e53855e9cfde65a2c85a92c76",
    "reports/m17a_qualification_decision.json": "0de44bc4ff5c696aa277d5782889ebd263f04d4265a63f98e21a8b0b2131fa4d",
    "reports/M17A_targeted_cdk46_external_qualification.md": "eed95e028bf579ccfb3b045dc472d1cfeb6c37dc9914a2a528d93eff616cbdb3",
}
JSON_REPORTS = tuple(k for k in EXPECTED_HASHES if k.endswith(".json"))


def _load(rel: str) -> dict:
    return json.loads((REPO_ROOT / rel).read_text(encoding="utf-8"))


def test_m17a_deliverables_hashes_canonical_and_preservation() -> None:
    assert set(EXPECTED_HASHES) == set(EXPECTED_DELIVERABLES)
    for rel, expected in EXPECTED_HASHES.items():
        p = REPO_ROOT / rel
        assert p.is_file(), rel
        assert sha256_file(p) == expected, rel
    config, sha = load_m17a_config(CONFIG_PATH)
    assert sha == EXPECTED_HASHES["configs/m17a_targeted_cdk46_external_qualification.json"]
    for rel in JSON_REPORTS:
        raw = (REPO_ROOT / rel).read_text(encoding="utf-8")
        canonical = json.dumps(json.loads(raw), indent=2, sort_keys=True, allow_nan=False) + "\n"
        assert raw == canonical, rel
    assert not (REPO_ROOT / "submission.csv").exists()
    assert not (REPO_ROOT / "experiments/local/m17a").exists()
    # No raw external patient-level asset or generated notebook is tracked by Git.
    import subprocess

    tracked = subprocess.check_output(["git", "ls-files"], cwd=str(REPO_ROOT), text=True).splitlines()
    assert [p for p in tracked if p.endswith((".xlsx", ".joblib", ".pkl"))] == []
    counts = verify_protected_evidence(REPO_ROOT, config)
    assert counts == {
        "protected_tracked_files_verified": 701,
        "raw_csv_files_verified": 19,
        "m16_2_deliverables_verified": 14,
        "private_reference_artifacts_verified": 4,
        "m16_2_config_and_markdown_verified": True,
        "no_raw_external_patient_files_tracked": True,
        "submission_csv_absent": True,
    }
    assert _load("reports/m16_2_cv_results.json")["final_stop_condition"] == "M16_2_NEGATIVE_SCREENING_RESULT"


def test_m17a_reports_aggregate_only_no_patient_identifiers() -> None:
    train_ids: set[str] = set()
    with (REPO_ROOT / "data/train.csv").open(encoding="utf-8", newline="") as handle:
        for row in csv.DictReader(handle):
            train_ids.add(str(row["USUBJID"]))
    assert len(train_ids) == 1146
    for rel in EXPECTED_HASHES:
        text = (REPO_ROOT / rel).read_text(encoding="utf-8")
        if rel != "configs/m17a_targeted_cdk46_external_qualification.json":
            assert '"USUBJID":' not in text, rel
            assert '"PROGRESSDAY":' not in text, rel
            assert '"record_id":' not in text, rel
            assert not re.search(r"\bCDK\d{2,}\b", text), rel
        toks = set(re.findall(r"(?<![0-9a-fA-F])[0-9a-f]{16}(?![0-9a-fA-F])", text))
        assert sorted(toks & train_ids) == [], rel
        if rel.startswith("reports/"):
            assert not re.search(r"[0-9a-fA-F]{8}-[0-9a-fA-F]{4}-[0-9a-fA-F]{4}-[0-9a-fA-F]{4}-[0-9a-fA-F]{12}", text), rel


def test_m17a_asset_manifest_and_workbook_evidence() -> None:
    m = _load("reports/m17a_public_asset_manifest.json")
    assert m["status"] == "ALL_PINNED_PUBLIC_ASSETS_VERIFIED_IN_MEMORY_STATIC_ONLY"
    assert m["milestone"] == "M17A"
    assert m["totals"]["files_verified"] == 14
    assert m["totals"]["bytes_verified"] == 876823
    assert m["totals"]["validation_workbook_public_rows"] == 138
    assert m["totals"]["model_artifacts_hash_only"] == 3
    assert m["repository"]["raw_external_patient_files_saved_to_disk"] is False
    assert m["repository"]["raw_external_files_committed"] is False
    assert m["repository"]["third_party_code_executed"] is False
    assert m["repository"]["serialized_models_unpickled"] is False
    assert m["repository_tree_audit"]["training_dataset_file_present_in_repository"] is False
    assert m["repository_tree_audit"]["full_459_patient_cohort_file_present_in_repository"] is False
    assert m["repository_tree_audit"]["validation_rows"] == 138
    assert m["repository_tree_audit"]["public_fraction_of_reported_459_cohort"] == pytest.approx(138 / 459)
    for f in m["files"]:
        assert f["verified"] is True and f["saved_to_disk"] is False and f["committed"] is False
        assert len(f["sha256"]) == 64 and len(f["git_blob_sha1"]) == 40
    by_path = {f["path"]: f for f in m["files"]}
    assert by_path["Datasets/validation_dataset.xlsx"]["size_bytes"] == 12611
    assert by_path["Datasets/validation_dataset.xlsx"]["sha256"] == "9eb9385a91395fd073836fc79fb8b67520cfa53cc628b53cf97051355ade4b6d"
    assert by_path["Models/coxnet_model.joblib"]["sha256"] == "5d73ba9d727de0b95ddac6fa87453f10e14fc0f6f0645ade2b8f5998603df85a"
    assert by_path["Models/gbm_model.joblib"]["sha256"] == "a438af4f866980e96e119a8fe47c503e1371037b5c1d267eff69acb6c356e830"
    assert by_path["App/shap_background_gbm.pkl"]["sha256"] == "75b488bf787375b1cd2d690016773fa81cca3dc99de0b64b68d2313586d27ed3"
    v = m["validation_workbook_aggregate"]
    assert v["row_count"] == 138 and v["column_count"] == 17
    assert v["headers"] == [
        "Age", "Menopausal", "Hormone_Resistance_Primary", "Hormone_Resistance_Secondary",
        "ER", "PgR", "HER2", "Ki67", "Histotype", "M_Brain", "M_Liver", "M_Bone",
        "M_Peritoneal", "Bone_Only", "Sinc", "PD", "PFS",
    ]
    out = v["outcome_summary"]
    assert out["events_pd_1"] == 78 and out["censored_pd_0"] == 60
    assert out["pfs_months"]["min"] == pytest.approx(0.9)
    assert out["pfs_months"]["max"] == pytest.approx(92.6)
    assert out["pfs_months"]["mean"] == pytest.approx(22.13695652173913, abs=1e-9)
    assert out["pfs_months"]["median"] == pytest.approx(14.35)
    assert v["missing_counts"]["ER"] == 7 and v["missing_counts"]["PgR"] == 8
    assert v["missing_counts"]["Ki67"] == 9 and v["missing_counts"]["Histotype"] == 3
    assert v["missing_counts"]["Menopausal"] == 1 and v["missing_counts"]["Sinc"] == 2
    assert v["binary_value_counts"]["PD"] == {"0": 60, "1": 78}
    approx = v["approximate_landmark_from_pfs_months"]
    assert approx["n_pfs_gt_threshold"] == 124
    assert approx["events_pd1_among_gt_threshold"] == 67
    assert approx["censored_pd0_among_gt_threshold"] == 57
    assert approx["n_pfs_le_threshold"] == 14
    assert approx["events_pd1_among_le_threshold"] == 11
    assert approx["censored_pd0_among_le_threshold"] == 3
    assert approx["descriptive_only_not_a_verified_day99_risk_set"] is True
    af = v["absent_fields_audit"]
    assert af["patient_id_column_present"] is False and af["treatment_start_date_column_present"] is False
    assert af["separate_death_field_present"] is False and af["separate_progression_field_present"] is False
    assert af["ecog_column_present"] is False and af["longitudinal_lab_vital_ecg_qol_columns_present"] is False
    assert m["inference_template_workbook"]["row_count"] == 5
    assert m["inference_with_predictions_template_workbook"]["row_count"] == 5
    assert "column_summaries" not in m["inference_template_workbook"]
    assert m["notebook_static_audits"]["Notebooks/Validation.ipynb"]["executed"] is False
    assert any("Concordance Index: 0.74" in x for x in m["publication_metrics_from_static_notebook_outputs"]["static_saved_output_concordance_lines"])
    assert len(m["serialized_model_artifact_inventory"]) == 3
    assert all(x["unpickled_or_deserialized"] is False for x in m["serialized_model_artifact_inventory"])


def test_m17a_registry_license_endpoint_model_evidence() -> None:
    r = _load("reports/m17a_external_dataset_registry.json")
    assert r["registry_status"] == "E13_TARGETED_PUBLIC_ASSET_STATIC_QUALIFICATION_COMPLETE"
    assert r["source"]["doi"] == "10.1016/j.breast.2026.104715"
    assert r["source"]["pmid"] == "41637793" and r["source"]["pmcid"] == "PMC12890713"
    assert r["reported_study"]["reported_total_cohort_size"] == 459
    assert r["reported_study"]["reported_training_size"] == 321
    assert r["reported_study"]["reported_validation_size"] == 138
    assert r["reported_study"]["reported_validation_events"] == 78
    av = r["actual_public_data_availability"]
    assert av["public_validation_rows"] == 138 and av["public_training_rows"] == 0
    assert av["public_training_dataset_present"] is False
    assert av["public_full_459_cohort_present"] is False
    assert av["public_fraction_of_reported_cohort"] == pytest.approx(138 / 459)
    assert av["availability_gate"] == "FAIL"
    sc = r["public_workbook_schema"]
    assert sc["row_count"] == 138 and sc["column_count"] == 17
    assert sc["predictor_count"] == 15 and sc["outcome_columns"] == ["PD", "PFS"]
    assert sc["baseline_only_clinicopathological_schema"] is True
    assert sc["no_ecog_no_longitudinal_no_dates_no_separate_death_field"] is True
    ms = r["shared_feature_mapping_summary"]
    assert ms["total_rows"] == 162 and ms["informative_shared_feature_count"] == 2
    assert ms["informative_shared_features"] == ["age_group", "menopausal_status"]
    assert ms["compact_informative_coverage_count"] == 2
    assert ms["base_transfer_informative_coverage_count"] == 2
    assert ms["by_classification"]["UNSUPPORTED"] == 157
    assert ms["by_classification"]["DOCUMENTED_COARSENED_MATCH"] == 4
    assert ms["by_classification"]["AMBIGUOUS_SEMANTICS"] == 1
    assert ms["masked_slots_all_unsupported"] is True
    assert r["pretrained_model_summary"]["model_gate"] == "FAIL"
    assert r["pretrained_model_summary"]["unpickled_or_deserialized"] is False

    lic = _load("reports/m17a_license_and_independence_assessment.json")
    assert lic["status"] == "LICENSE_AND_INDEPENDENCE_GATES_FAILED_OR_UNRESOLVED"
    assert lic["publication_license"]["license"] == "CC BY-NC-ND 4.0"
    assert lic["publication_license"]["gate_result"] == "FAIL"
    assert lic["repository_license"]["license"] == "MIT"
    assert lic["repository_license"]["dataset_scope_unresolved"] is True
    assert lic["repository_license"]["model_artifact_scope_unresolved"] is True
    assert lic["model_specific_license"]["explicit_license_found"] is False
    assert lic["overall_license_gate"]["result"] == "FAIL"
    assert lic["overall_license_gate"]["allows_competition_training"] is False
    assert lic["overall_license_gate"]["allows_external_validation"] is False
    assert lic["overall_license_gate"]["allows_model_reuse_or_deployment"] is False
    ci = lic["cohort_independence"]
    assert ci["patient_linkage_attempted"] is False
    assert ci["empirical_overlap_check_performed"] is False
    assert ci["independence_classification"] == "PLAUSIBLE_ACADEMIC_INDEPENDENCE_NOT_CERTIFIED_OVERLAP_UNRESOLVED_NOVARTIS_CONFLICTS_DISCLOSED"
    assert ci["gate_result"] == "UNRESOLVED"
    assert lic["summary"]["dataset_license_gate"] == "FAIL"

    e = _load("reports/m17a_endpoint_and_landmark_assessment.json")
    assert e["status"] == "ENDPOINT_AND_LANDMARK_GATES_FAILED"
    assert e["publication_endpoint"]["includes_death"] is True
    assert e["publication_endpoint"]["separate_death_and_progression_available_in_public_workbook"] is False
    pw = e["public_workbook_endpoint"]
    assert pw["columns"] == ["PD", "PFS"]
    assert pw["event_count"] == 78 and pw["censored_count"] == 60
    assert pw["separate_death_field_present"] is False and pw["separate_progression_field_present"] is False
    assert pw["event_or_censor_date_present"] is False and pw["treatment_start_or_calendar_date_present"] is False
    ep = e["documented_progression_endpoint_compatibility"]
    assert ep["gate_result"] == "FAIL" and ep["compatible"] is False
    assert ep["recoding_attempted"] is False and ep["combined_endpoint_may_be_used_as_competition_proxy"] is False
    lm = e["day99_landmark_assessment"]
    assert lm["gate_result"] == "FAIL" and lm["verified"] is False
    assert lm["approximate_pfs_gt_99_days_descriptive_only"]["n_pfs_gt_threshold"] == 124
    assert lm["approximate_pfs_gt_99_days_descriptive_only"]["descriptive_only_not_a_verified_day99_risk_set"] is True
    assert e["repository_reported_validation_metrics"]["reported_c_index"] == 0.74
    assert e["repository_reported_validation_metrics"]["used_for_selection_or_tuning"] is False

    mod = _load("reports/m17a_pretrained_model_assessment.json")
    assert mod["status"] == "PRETRAINED_MODEL_REUSE_NOT_FEASIBLE_OR_BLOCKED"
    assert len(mod["model_inventory"]) == 3
    for item in mod["model_inventory"]:
        assert item["unpickled_or_deserialized"] is False and item["static_hash_only"] is True
        assert "joblib_pickle" in item["artifact_format"]
    assert mod["static_repository_facts"]["model_loader_seen_in_static_code"] == "joblib.load"
    assert mod["input_schema"]["expected_predictor_count"] == 15
    assert mod["input_schema"]["competition_compact_raw_feature_count"] == 30
    assert mod["input_schema"]["competition_transfer_raw_feature_count"] == 146
    assert mod["input_schema"]["feature_schema_gate"] == "FAIL"
    assert mod["environment_and_compatibility"]["native_runtime_compatible_without_new_dependencies"] is False
    assert mod["artifact_safety_and_licensing"]["unpickling_arbitrary_code_execution_risk"] is True
    assert mod["artifact_safety_and_licensing"]["unpickled_or_deserialized"] is False
    assert mod["overall_pretrained_model_gate"]["result"] == "FAIL"
    assert mod["overall_pretrained_model_gate"]["reuse_permitted"] is False


def test_m17a_decision_matrix_and_markdown_evidence() -> None:
    d = _load("reports/m17a_qualification_decision.json")
    assert d["selected_feasibility_status"] == "M17A_NOT_FEASIBLE_OR_BLOCKED"
    assert d["predeclared_feasibility_statuses"] == [
        "M17A_FEASIBLE_FOR_FULL_RESEARCH_USE",
        "M17A_FEASIBLE_FOR_AUXILIARY_OR_RESTRICTED_USE_ONLY",
        "M17A_NOT_FEASIBLE_OR_BLOCKED",
    ]
    assert d["all_gates_passed"] is False
    assert d["full_use_feasible"] is False
    assert d["auxiliary_or_restricted_use_feasible"] is False
    assert d["not_feasible_or_blocked"] is True
    assert d["gate_result_counts"] == {"PASS": 0, "FAIL": 6, "UNRESOLVED": 1}
    expected_results = {
        "G1_actual_public_data_availability": "FAIL",
        "G2_dataset_and_model_licensing": "FAIL",
        "G3_cohort_independence": "UNRESOLVED",
        "G4_documented_progression_endpoint_compatibility": "FAIL",
        "G5_day99_landmark_verifiability": "FAIL",
        "G6_legitimate_shared_feature_availability": "FAIL",
        "G7_pretrained_model_artifact_safety_and_compatibility": "FAIL",
    }
    assert {k: v["result"] for k, v in d["gate_results"].items()} == expected_results
    assert d["recommended_action"]["retain_k03_and_k04_1a_immutable"] is True
    assert d["recommended_action"]["do_not_unpickle_or_load_pretrained_models"] is True
    assert d["raw_external_patient_files_committed"] is False
    assert d["raw_external_patient_files_saved_to_disk"] is False
    assert d["third_party_code_executed"] is False
    assert d["serialized_models_unpickled"] is False
    assert d["cpu_only"] is True and d["gpu_or_cuda_used"] is False
    assert d["runtime_resources"]["wall_budget_satisfied"] is True
    assert d["runtime_resources"]["peak_rss_gib"] < 2.0
    assert d["runtime_resources"]["memory_target_satisfied"] is True
    assert d["protected_evidence_verification"]["protected_tracked_files_verified"] == 701
    for rel, expected in d["evidence_file_sha256"].items():
        assert sha256_file(REPO_ROOT / rel) == expected, rel
    csv_text = (REPO_ROOT / "reports/m17a_shared_feature_matrix.csv").read_text(encoding="utf-8")
    assert "\r\n" not in csv_text and csv_text.endswith("\n")
    rows = list(csv.DictReader(csv_text.splitlines()))
    assert len(rows) == 162
    assert list(rows[0]) == list(MATRIX_FIELDS)
    assert all(r["dataset_id"] == "E13_PANNUNZIO_CDK46_MBC" for r in rows)
    md = (REPO_ROOT / "reports/M17A_targeted_cdk46_external_qualification.md").read_text(encoding="utf-8")
    assert "M17A_NOT_FEASIBLE_OR_BLOCKED" in md
    assert "CC BY-NC-ND 4.0" in md and "CC BY 4.0" not in md
    assert "138 rows × 17 columns" in md
    assert "124/138" in md
    assert "never unpickled/loaded" in md
    assert "G2_dataset_and_model_licensing" in md

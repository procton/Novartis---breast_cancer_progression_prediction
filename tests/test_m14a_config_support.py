from __future__ import annotations

import copy
import json
from pathlib import Path

import pytest

from novartis_pfs.m14a.config import (
    ALLOWED_CLASSIFICATIONS,
    ALLOWED_ENDPOINT_CATEGORIES,
    ALLOWED_STOP_CONDITIONS,
    EXPECTED_DELIVERABLES,
    M14A_CONFIG_SCHEMA,
    M14A_MILESTONE,
    M14A_STARTING_CHECKPOINT,
    M14AConfigError,
    load_m14a_config,
    sha256_file,
)
from novartis_pfs.m14a.runner import verify_protected_evidence

REPO_ROOT = Path(__file__).resolve().parents[1]
CONFIG_PATH = REPO_ROOT / "configs" / "m14a_external_transfer_feasibility.json"


@pytest.fixture(scope="module")
def m14a_bundle():
    return load_m14a_config(CONFIG_PATH)


def test_m14a_config_contract_and_sha(m14a_bundle) -> None:
    config, sha = m14a_bundle
    assert sha == sha256_file(CONFIG_PATH)
    assert sha == "b6be53caf263ea25b6acfd8c68f279d2d494c282a9a00d9af17d22c56046aecf"
    assert config["schema_version"] == M14A_CONFIG_SCHEMA
    assert config["milestone"] == M14A_MILESTONE
    assert config["starting_checkpoint"] == M14A_STARTING_CHECKPOINT
    assert config["starting_checkpoint"] == "9d50c54144dda27fb528782b7bc2b97dc3fcbec6"
    assert config["decision_contract"]["allowed_stop_conditions"] == list(ALLOWED_STOP_CONDITIONS)
    assert config["decision_contract"]["precedence"] == [
        "M14A_BLOCKED_BY_LICENSE_ACCESS_OR_DATA_INTEGRITY",
        "M14A_DIRECT_TRANSFER_FEASIBLE",
        "M14A_AUXILIARY_TRANSFER_FEASIBLE",
        "M14A_NO_COMPATIBLE_EXTERNAL_COHORT",
    ]
    assert config["feature_mapping_contract"]["allowed_classifications"] == list(ALLOWED_CLASSIFICATIONS)
    assert config["endpoint_qualification_contract"]["allowed_categories"] == list(ALLOWED_ENDPOINT_CATEGORIES)
    assert config["expected_deliverables"] == list(EXPECTED_DELIVERABLES)
    assert len(config["sources"]) == 3
    by_id = {s["short_id"]: s for s in config["sources"]}
    assert set(by_id) == {"E10", "E11", "E12"}
    assert by_id["E10"]["qualified_primary_category"] == "A_direct_landmark_survival_candidate"
    assert by_id["E11"]["qualified_primary_category"] == "C_auxiliary_representation_or_prognostic_candidate"
    assert by_id["E12"]["qualified_primary_category"] == "C_auxiliary_representation_or_prognostic_candidate"
    assert by_id["E10"]["doi"] == "10.17632/62224ppy2z.1"
    assert by_id["E10"]["expected_file_count"] == 10 and by_id["E10"]["expected_total_bytes"] == 296058880
    assert by_id["E11"]["doi"] == "10.17632/njtcwdd5px.1"
    assert by_id["E11"]["expected_file_count"] == 1 and by_id["E11"]["expected_total_bytes"] == 37156
    assert by_id["E12"]["doi"] == "10.5281/zenodo.20392055"
    assert by_id["E12"]["expected_file_count"] == 1 and by_id["E12"]["expected_total_bytes"] == 858779
    for src in config["sources"]:
        assert src["license_name"] == "CC BY 4.0"
        assert src["access_status"] == "open" and src["is_confidential"] is False
        assert src["agreement_required"] is False and src["account_required"] is False
        assert src["source_independence"].startswith("Independent")
    assert config["resource_policy"]["feasibility_wall_budget_seconds"] == 7200
    assert config["m14b_protocol_contract"]["prepare_only_not_execute"] is True
    assert config["m14b_protocol_contract"]["registry_development_partition_size"] == 974
    assert config["m14b_protocol_contract"]["registry_confirmation_partition_size"] == 172
    assert config["m14b_protocol_contract"]["registry_confirmation_partition_consumed"] is True
    assert config["m14b_protocol_contract"]["registry_reopen_or_rescore_confirmation_allowed"] is False
    assert len(config["integrity_requirements"]["preserved_tracked_files_sha256"]) >= 562
    assert len(config["integrity_requirements"]["raw_csv_files_sha256"]) == 19
    assert config["integrity_requirements"]["m13_config_sha256"] == sha256_file(REPO_ROOT / "configs/m13_multihorizon_survival.json")
    assert config["integrity_requirements"]["m12c_config_sha256"] == sha256_file(REPO_ROOT / "configs/m12c_clinical_information_recovery.json")
    assert config["scope_and_constraints"]["kaggle_install_dependencies"] == []
    assert config["runtime_policy"]["new_dependencies_prohibited"] is True
    assert config["scope_and_constraints"]["no_model_training"] is True
    assert config["scope_and_constraints"]["no_new_dependencies"] is True


def test_m14a_config_mutations_fail_loudly(m14a_bundle, tmp_path: Path) -> None:
    config, _ = m14a_bundle
    mutators = [
        lambda c: c.__setitem__("schema_version", "bad"),
        lambda c: c.__setitem__("config_version", "2"),
        lambda c: c.__setitem__("milestone", "M14B"),
        lambda c: c.__setitem__("starting_checkpoint", "0" * 40),
        lambda c: c.__setitem__("objective", ""),
        lambda c: c["scope_and_constraints"].__setitem__("cpu_only", False),
        lambda c: c["scope_and_constraints"].__setitem__("no_gpu_or_cuda", False),
        lambda c: c["scope_and_constraints"].__setitem__("no_new_dependencies", False),
        lambda c: c["scope_and_constraints"].__setitem__("no_model_training", False),
        lambda c: c["scope_and_constraints"].__setitem__("no_confirmation_partition_inference_scoring_or_selection", False),
        lambda c: c["scope_and_constraints"].__setitem__("no_hidden_test_access", False),
        lambda c: c["scope_and_constraints"].__setitem__("no_provider_or_organizer_contact", False),
        lambda c: c["scope_and_constraints"].__setitem__("no_public_forum_disclosure", False),
        lambda c: c["scope_and_constraints"].__setitem__("no_additional_agreement_acceptance", False),
        lambda c: c["scope_and_constraints"].__setitem__("no_patient_identification_or_linkage_or_reidentification", False),
        lambda c: c["scope_and_constraints"].__setitem__("no_masked_code_identity_inference", False),
        lambda c: c["scope_and_constraints"].__setitem__("no_revisit_of_previously_blocked_m12a_sources", False),
        lambda c: c["scope_and_constraints"].__setitem__("kaggle_install_dependencies", ["openpyxl"]),
        lambda c: c["scope_and_constraints"].__setitem__("allowed_packages", ["numpy", "torch"]),
        lambda c: c["runtime_policy"].__setitem__("new_dependencies_prohibited", False),
        lambda c: c["runtime_policy"]["verified_native_kaggle_cpu_runtime"].__setitem__("scipy", "1.18.1"),
        lambda c: c["runtime_policy"].__setitem__("sas_reader", "new sas dependency"),
        lambda c: c["runtime_policy"].__setitem__("xlsx_reader", "openpyxl"),
        lambda c: c["resource_policy"].__setitem__("cpu_only", False),
        lambda c: c["resource_policy"].__setitem__("no_gpu", False),
        lambda c: c["resource_policy"].__setitem__("feasibility_wall_budget_seconds", 9000),
        lambda c: c["resource_policy"].__setitem__("max_total_compute_threads", 8),
        lambda c: c["resource_policy"].__setitem__("process_tree_memory_target_gib", 4.0),
        lambda c: c["resource_policy"].__setitem__("external_raw_data_private_root", "data/external"),
        lambda c: c["resource_policy"].__setitem__("external_raw_data_gitignored", False),
        lambda c: c["competition_and_governance"]["governing_documents"].remove("docs/SECURITY.md"),
        lambda c: c["competition_and_governance"]["policy_ids"].remove("ADR-060"),
        lambda c: c["competition_and_governance"]["license_gate_requirements"].pop(),
        lambda c: c["license_policy"].__setitem__("required_open_license", "CC BY-NC-ND 4.0"),
        lambda c: c["license_policy"]["accepted_source_licenses"].__setitem__("E10", "CC BY-NC 4.0"),
        lambda c: c["license_policy"].__setitem__("no_additional_restrictions_imposed_by_license", False),
        lambda c: c["license_policy"]["attribution_obligations"].pop(),
        lambda c: c["source_qualification_gates"].__setitem__("require_authoritative_metadata_snapshot", False),
        lambda c: c["source_qualification_gates"].__setitem__("require_exact_license_match", False),
        lambda c: c["source_qualification_gates"].__setitem__("require_no_account_or_agreement_for_download", False),
        lambda c: c["source_qualification_gates"].__setitem__("require_source_independence_assessment", False),
        lambda c: c["source_qualification_gates"].__setitem__("require_private_ignored_storage", False),
        lambda c: c["sources"].pop(),
        lambda c: c["sources"][0].__setitem__("dataset_id", "E10_BAD"),
        lambda c: c["sources"][0].__setitem__("doi", "10.17632/bad"),
        lambda c: c["sources"][0].__setitem__("version", 2),
        lambda c: c["sources"][0].__setitem__("license_name", "CC BY-NC 4.0"),
        lambda c: c["sources"][0].__setitem__("license_url", "https://example.com/bad"),
        lambda c: c["sources"][0].__setitem__("access_status", "restricted"),
        lambda c: c["sources"][0].__setitem__("is_confidential", True),
        lambda c: c["sources"][0].__setitem__("agreement_required", True),
        lambda c: c["sources"][0].__setitem__("account_required", True),
        lambda c: c["sources"][0].__setitem__("expected_file_count", 9),
        lambda c: c["sources"][0].__setitem__("expected_total_bytes", 1),
        lambda c: c["sources"][0].__setitem__("reported_cohort_size", 591),
        lambda c: c["sources"][0].__setitem__("qualified_primary_category", "D_not_suitable"),
        lambda c: c["sources"][0].__setitem__("source_independence", "Unknown overlap"),
        lambda c: c["sources"][0]["expected_files"][0].__setitem__("size_bytes", 1),
        lambda c: c["sources"][0]["expected_files"][0].__setitem__("publisher_sha256", "0" * 64),
        lambda c: c["sources"][0]["expected_files"].pop(),
        lambda c: c["sources"][1]["expected_files"][0].__setitem__("publisher_sha256", "0" * 64),
        lambda c: c["sources"][2]["expected_files"][0].__setitem__("local_sha256", "0" * 64),
        lambda c: c["endpoint_qualification_contract"].__setitem__("allowed_categories", ["A"]),
        lambda c: c["endpoint_qualification_contract"].__setitem__("day99_landmark_day", 90),
        lambda c: c["endpoint_qualification_contract"]["primary_cutoff_predeclaration"].__setitem__("E10", "20240330"),
        lambda c: c["endpoint_qualification_contract"].__setitem__("e10_secondary_sensitivity_cutoff", "20250530"),
        lambda c: c["endpoint_qualification_contract"].__setitem__("death_policy", "recode death as progression"),
        lambda c: c["endpoint_qualification_contract"].__setitem__("endpoint_semantics_never_relabeled", False),
        lambda c: c["feature_mapping_contract"].__setitem__("allowed_classifications", ["EXACT_SEMANTIC_MATCH"]),
        lambda c: c["feature_mapping_contract"]["accepted_manifests"].__setitem__("base_feature_count", 20),
        lambda c: c["feature_mapping_contract"]["accepted_manifests"].__setitem__("m12c_selected_features", []),
        lambda c: c["feature_mapping_contract"].__setitem__("masked_code_policy", "map named sites to METALOC slots"),
        lambda c: c["feature_mapping_contract"].__setitem__("source_specific_mapping_matrix_csv", "reports/bad.csv"),
        lambda c: c["m14b_protocol_contract"].__setitem__("prepare_only_not_execute", False),
        lambda c: c["m14b_protocol_contract"].__setitem__("proposal_status", "EXECUTED"),
        lambda c: c["m14b_protocol_contract"]["required_protocol_elements"].pop(),
        lambda c: c["m14b_protocol_contract"].__setitem__("registry_development_partition_size", 900),
        lambda c: c["m14b_protocol_contract"].__setitem__("registry_confirmation_partition_size", 100),
        lambda c: c["m14b_protocol_contract"].__setitem__("registry_folds", 5),
        lambda c: c["m14b_protocol_contract"].__setitem__("registry_confirmation_partition_consumed", False),
        lambda c: c["m14b_protocol_contract"].__setitem__("registry_reopen_or_rescore_confirmation_allowed", True),
        lambda c: c["m14b_protocol_contract"].__setitem__("no_automatic_promotion_or_deployment", False),
        lambda c: c["reporting_contract"].__setitem__("aggregate_only", False),
        lambda c: c["reporting_contract"].__setitem__("no_patient_identifiers", False),
        lambda c: c["reporting_contract"].__setitem__("daily_notebooks_or_submissions", True),
        lambda c: c["reporting_contract"].__setitem__("private_external_storage", "data"),
        lambda c: c["decision_contract"]["allowed_stop_conditions"].pop(),
        lambda c: c["decision_contract"]["precedence"].reverse(),
        lambda c: c["decision_contract"].__setitem__("no_automatic_promotion_training_notebook_submission_confirmation_refit_or_next_milestone", False),
        lambda c: c["integrity_requirements"]["preserved_tracked_files_sha256"].popitem(),
        lambda c: c["integrity_requirements"]["raw_csv_files_sha256"].__setitem__("data/train.csv", "0" * 64),
        lambda c: c["integrity_requirements"].__setitem__("m13_config_sha256", "0" * 64),
        lambda c: c["integrity_requirements"].__setitem__("submission_csv_must_be_absent", False),
        lambda c: c["expected_deliverables"].pop(),
    ]
    for i, mutate in enumerate(mutators):
        mutated = copy.deepcopy(config)
        mutate(mutated)
        p = tmp_path / f"mut_{i}.json"
        p.write_text(json.dumps(mutated, indent=2, sort_keys=True) + "\n", encoding="utf-8")
        try:
            load_m14a_config(p)
        except M14AConfigError:
            continue
        raise AssertionError(f"mutation index {i} did not raise M14AConfigError")
    p = tmp_path / "noncanonical.json"
    p.write_text(json.dumps(config, sort_keys=True), encoding="utf-8")
    with pytest.raises(M14AConfigError):
        load_m14a_config(p)


def test_m14a_protected_evidence_and_no_new_notebooks_or_submission(m14a_bundle) -> None:
    config, _ = m14a_bundle
    counts = verify_protected_evidence(REPO_ROOT, config)
    assert counts["protected_files_verified"] == len(config["integrity_requirements"]["preserved_tracked_files_sha256"]) >= 562
    assert counts["raw_csvs_verified"] == 19
    assert counts["reference_hashes_verified"] == 4
    assert sha256_file(REPO_ROOT / "configs/k03_calibration.json") == "70aac62b4a7507f532947a57d4e9ef21f437fa6961eee663ba447368ba091ff4"
    assert sha256_file(REPO_ROOT / "configs/k04_1a_kaggle_native_runtime.json") == "552d618fe21d568776cade2e12de92ff4638ec5fa9be5777a0fe67fc7395b6bb"
    assert sha256_file(REPO_ROOT / "configs/m13_multihorizon_survival.json") == "fb65e981828d7e875e9f918e3722961a8a641d357e3cb97570822461194097d8"
    assert sha256_file(REPO_ROOT / "reports/M13_multihorizon_survival_learning.md") == "c2d7c8cbf982f2f6ce021ea5c8c803704f87d89973dead62bedb5a4d355da028"
    assert not (REPO_ROOT / "submission.csv").exists()
    assert sorted(p.name for p in (REPO_ROOT / "notebooks").glob("*.ipynb")) == [
        "k01_ecog_calibration.ipynb", "k02_xgb_aft_ecog.ipynb", "k03_three_family_ensemble.ipynb",
        "k04_1_native_runtime_ensemble.ipynb", "k04_1a_native_runtime_ensemble.ipynb", "k04_full_data_three_family_ensemble.ipynb",
        "k05_enhanced_three_family_ensemble.ipynb",
    ]
    assert sorted(p.name for p in (REPO_ROOT / "notebooks/research").glob("*.ipynb")) == [
        "m8b_gpu_foundation_screening.ipynb", "m8b_gpu_preflight.ipynb",
        "m8b_gpu_stage_c_validation.ipynb", "m8b_gpu_stage_d_robustness.ipynb",
    ]
    # No external raw patient-level files tracked by Git.
    assert not (REPO_ROOT / "experiments/local/m14a/e10").is_symlink()
    assert sorted(p.name for p in (REPO_ROOT / "reports").glob("m14a_*")) == [
        "m14a_asset_manifest.json", "m14a_endpoint_qualification.json",
        "m14a_external_dataset_registry.json", "m14a_license_and_independence_assessment.json",
        "m14a_schema_compatibility.json", "m14a_shared_feature_matrix.csv",
    ]


def test_m14a_config_has_no_patient_identifiers(m14a_bundle) -> None:
    config, _ = m14a_bundle
    import csv
    import re

    train_ids = set()
    with (REPO_ROOT / "data/train.csv").open(encoding="utf-8", newline="") as handle:
        for row in csv.DictReader(handle):
            train_ids.add(str(row["USUBJID"]))
    text = CONFIG_PATH.read_text(encoding="utf-8")
    assert '"USUBJID":' not in text
    toks = set(re.findall(r"(?<![0-9a-fA-F])[0-9a-f]{16}(?![0-9a-fA-F])", text))
    assert sorted(toks & train_ids) == []

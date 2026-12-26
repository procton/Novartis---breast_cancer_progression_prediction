from __future__ import annotations

import copy
import json
from pathlib import Path

import pytest

from novartis_pfs.m17a.config import (
    ALLOWED_CLASSIFICATIONS,
    EXPECTED_DELIVERABLES,
    EXPECTED_INFERENCE_HEADERS,
    EXPECTED_INFERENCE_PREDICTION_HEADERS,
    EXPECTED_VALIDATION_HEADERS,
    FEASIBILITY_STATUSES,
    GATE_ENDPOINT,
    GATE_IDS,
    GATE_LICENSE,
    M17A_CONFIG_SCHEMA,
    M17A_FEASIBLE_AUXILIARY,
    M17A_FEASIBLE_FULL,
    M17A_MILESTONE,
    M17A_NOT_FEASIBLE,
    M17A_STARTING_CHECKPOINT,
    M17AConfigError,
    STATUS_PRECEDENCE,
    load_m17a_config,
    sha256_file,
    validate_m17a_config,
)
from novartis_pfs.m17a.runner import (
    M17AProtectedEvidenceError,
    _parse_env_yml_packages,
    _parse_requirements,
    decide_feasibility,
    verify_protected_evidence,
)

REPO_ROOT = Path(__file__).resolve().parents[1]
CONFIG_PATH = REPO_ROOT / "configs" / "m17a_targeted_cdk46_external_qualification.json"


def test_m17a_config_contract_locked_values() -> None:
    config, sha = load_m17a_config(CONFIG_PATH)
    assert sha == "9f35a193854e7349a8b8b99884094d51a4f2a7b0b3cca6ce7b08bce77a398466"
    assert sha == sha256_file(CONFIG_PATH)
    assert config["schema_version"] == M17A_CONFIG_SCHEMA
    assert config["milestone"] == M17A_MILESTONE
    assert config["starting_checkpoint"] == M17A_STARTING_CHECKPOINT
    assert config["accepted_previous_status"] == "M16_2_NEGATIVE_SCREENING_RESULT"
    assert config["feasibility_statuses"] == list(FEASIBILITY_STATUSES)
    assert config["status_precedence"] == list(STATUS_PRECEDENCE)
    assert len(config["feasibility_statuses"]) == 3
    assert config["status_precedence"][-1] == M17A_FEASIBLE_FULL
    assert config["status_precedence"][0] == M17A_NOT_FEASIBLE
    assert M17A_FEASIBLE_AUXILIARY in config["feasibility_statuses"]
    assert [g["gate_id"] for g in config["qualification_gates"]] == list(GATE_IDS)
    assert len(GATE_IDS) == 7
    assert config["decision_contract"]["full_use_required_gates"] == list(GATE_IDS[:6])
    assert config["decision_contract"]["auxiliary_use_required_gate"] == GATE_LICENSE
    assert config["expected_deliverables"] == list(EXPECTED_DELIVERABLES)
    assert config["feature_mapping_contract"]["allowed_classifications"] == list(ALLOWED_CLASSIFICATIONS)
    assert config["feature_mapping_contract"]["minimum_informative_shared_features"] == 10
    assert config["feature_mapping_contract"]["masked_competition_variables_never_mapped_to_named_external_fields"] is True
    assert config["endpoint_and_landmark_contract"]["death_to_progression_recoding_prohibited"] is True
    assert config["endpoint_and_landmark_contract"]["combined_pfs_with_death_is_not_documented_progression"] is True
    assert config["scope_and_constraints"]["kaggle_install_dependencies"] == []
    assert config["scope_and_constraints"]["no_model_training"] is True
    assert config["scope_and_constraints"]["no_model_inference"] is True
    assert config["scope_and_constraints"]["no_untrusted_third_party_code_execution"] is True
    assert config["scope_and_constraints"]["no_model_unpickling_or_deserialization"] is True
    assert config["scope_and_constraints"]["static_public_asset_inspection_in_memory_only"] is True
    assert config["scope_and_constraints"]["no_patient_level_external_file_committed_or_saved"] is True
    assert config["scope_and_constraints"]["preserve_m16_2_and_all_historical_evidence"] is True
    assert config["resource_policy"]["qualification_wall_budget_seconds"] == 3600
    assert config["target_source"]["doi"] == "10.1016/j.breast.2026.104715"
    assert config["target_source"]["pmid"] == "41637793"
    assert config["target_source"]["pmcid"] == "PMC12890713"
    assert config["target_source"]["repository_pinned_commit"] == "5be448c1f4f6d4d2220cae2367487dc6b7705a25"
    assert config["target_source"]["publication_license"] == "CC BY-NC-ND 4.0"
    assert config["target_source"]["repository_license"] == "MIT"
    assert config["target_source"]["reported_total_cohort_size"] == 459
    assert config["target_source"]["reported_training_size"] == 321
    assert config["target_source"]["reported_validation_size"] == 138
    assert config["target_source"]["reported_validation_events"] == 78
    assert config["target_source"]["public_full_cohort_available"] is False
    assert config["target_source"]["public_training_dataset_in_repository"] is False
    assets = {a["path"]: a for a in config["public_assets"]}
    assert len(assets) == 14
    assert tuple(assets["Datasets/validation_dataset.xlsx"]["expected_headers"]) == EXPECTED_VALIDATION_HEADERS
    assert tuple(assets["Datasets/Inference_dataset.xlsx"]["expected_headers"]) == EXPECTED_INFERENCE_HEADERS
    assert tuple(assets["Datasets/Inference_with_predictions.xlsx"]["expected_headers"]) == EXPECTED_INFERENCE_PREDICTION_HEADERS
    assert assets["Datasets/validation_dataset.xlsx"]["size_bytes"] == 12611
    assert assets["Datasets/validation_dataset.xlsx"]["raw_sha256"] == "9eb9385a91395fd073836fc79fb8b67520cfa53cc628b53cf97051355ade4b6d"
    assert assets["Models/coxnet_model.joblib"]["raw_sha256"] == "5d73ba9d727de0b95ddac6fa87453f10e14fc0f6f0645ade2b8f5998603df85a"
    assert assets["Models/gbm_model.joblib"]["raw_sha256"] == "a438af4f866980e96e119a8fe47c503e1371037b5c1d267eff69acb6c356e830"
    assert assets["App/shap_background_gbm.pkl"]["raw_sha256"] == "75b488bf787375b1cd2d690016773fa81cca3dc99de0b64b68d2313586d27ed3"
    integ = config["integrity_requirements"]
    assert len(integ["preserved_tracked_files_sha256"]) == 701
    assert len(integ["raw_csv_files_sha256"]) == 19
    assert len(integ["m16_2_deliverables_sha256"]) == 14
    assert len(integ["private_reference_artifacts_sha256"]) == 4
    assert integ["submission_csv_must_be_absent"] is True
    raw = CONFIG_PATH.read_text(encoding="utf-8")
    canonical = json.dumps(json.loads(raw), indent=2, sort_keys=True, allow_nan=False) + "\n"
    assert raw == canonical


def test_m17a_config_mutations_rejected() -> None:
    config, _ = load_m17a_config(CONFIG_PATH)
    mutators = [
        lambda c: c.__setitem__("schema_version", "bad"),
        lambda c: c.__setitem__("config_version", "2"),
        lambda c: c.__setitem__("milestone", "M17B"),
        lambda c: c.__setitem__("starting_checkpoint", "0" * 40),
        lambda c: c.__setitem__("objective", ""),
        lambda c: c["scope_and_constraints"].__setitem__("cpu_only", False),
        lambda c: c["scope_and_constraints"].__setitem__("no_model_training", False),
        lambda c: c["scope_and_constraints"].__setitem__("no_model_inference", False),
        lambda c: c["scope_and_constraints"].__setitem__("no_model_unpickling_or_deserialization", False),
        lambda c: c["scope_and_constraints"].__setitem__("static_public_asset_inspection_in_memory_only", False),
        lambda c: c["scope_and_constraints"].__setitem__("no_confirmation_partition_access", False),
        lambda c: c["scope_and_constraints"].__setitem__("no_hidden_test_access", False),
        lambda c: c["scope_and_constraints"].__setitem__("no_provider_or_organizer_contact", False),
        lambda c: c["scope_and_constraints"].__setitem__("kaggle_install_dependencies", ["openpyxl"]),
        lambda c: c["scope_and_constraints"].__setitem__("allowed_packages", ["numpy", "torch"]),
        lambda c: c["runtime_policy"].__setitem__("new_dependencies_prohibited", False),
        lambda c: c["resource_policy"].__setitem__("qualification_wall_budget_seconds", 7200),
        lambda c: c["resource_policy"].__setitem__("max_workers", 4),
        lambda c: c["target_source"].__setitem__("doi", "10.0000/bad"),
        lambda c: c["target_source"].__setitem__("publication_license", "CC0"),
        lambda c: c["target_source"].__setitem__("repository_pinned_commit", "0" * 40),
        lambda c: c["target_source"].__setitem__("reported_total_cohort_size", 500),
        lambda c: c["target_source"].__setitem__("public_full_cohort_available", True),
        lambda c: c["public_assets"].pop(),
        lambda c: next(a for a in c["public_assets"] if a["path"] == "Datasets/validation_dataset.xlsx").__setitem__("raw_sha256", "g" * 64),
        lambda c: next(a for a in c["public_assets"] if a["path"] == "Datasets/validation_dataset.xlsx").__setitem__("expected_headers", []),
        lambda c: c["feasibility_statuses"].reverse(),
        lambda c: c["status_precedence"].reverse(),
        lambda c: c["qualification_gates"].pop(),
        lambda c: c["qualification_gates"][0].__setitem__("required_for_full_use", False),
        lambda c: c["qualification_gates"][1].__setitem__("required_for_auxiliary_use", False),
        lambda c: c["decision_contract"]["allowed_feasibility_statuses"].pop(),
        lambda c: c["decision_contract"]["full_use_required_gates"].pop(),
        lambda c: c["decision_contract"].__setitem__("no_external_acquisition_or_integration_authorized", False),
        lambda c: c["endpoint_and_landmark_contract"].__setitem__("death_to_progression_recoding_prohibited", False),
        lambda c: c["endpoint_and_landmark_contract"].__setitem__("combined_pfs_with_death_is_not_documented_progression", False),
        lambda c: c["feature_mapping_contract"]["allowed_classifications"].pop(),
        lambda c: c["feature_mapping_contract"]["accepted_manifests"].__setitem__("base_feature_count", 145),
        lambda c: c["feature_mapping_contract"]["accepted_manifests"]["m12c_selected_features"].pop(),
        lambda c: c["feature_mapping_contract"].__setitem__("masked_competition_variables_never_mapped_to_named_external_fields", False),
        lambda c: c["feature_mapping_contract"].__setitem__("matrix_path", "reports/bad.csv"),
        lambda c: c["reporting_contract"].__setitem__("aggregate_only_no_patient_identifiers", False),
        lambda c: c["reporting_contract"].__setitem__("raw_external_patient_level_files_never_committed", False),
        lambda c: c["expected_deliverables"].pop(),
        lambda c: c["integrity_requirements"]["preserved_tracked_files_sha256"].popitem(),
        lambda c: c["integrity_requirements"]["raw_csv_files_sha256"].popitem(),
        lambda c: c["integrity_requirements"]["m16_2_deliverables_sha256"].popitem(),
        lambda c: c["integrity_requirements"]["private_reference_artifacts_sha256"].popitem(),
        lambda c: c["integrity_requirements"].__setitem__("submission_csv_must_be_absent", False),
    ]
    for i, mutate in enumerate(mutators):
        tampered = copy.deepcopy(config)
        mutate(tampered)
        try:
            validate_m17a_config(tampered)
        except M17AConfigError:
            continue
        raise AssertionError(f"mutation index {i} did not raise M17AConfigError")


def test_m17a_status_decision_logic_exactly_three_statuses() -> None:
    config, _ = load_m17a_config(CONFIG_PATH)
    all_pass = {gid: "PASS" for gid in GATE_IDS}
    # Pretrained model gate is not required for data-only full use.
    assert decide_feasibility(config, all_pass, auxiliary_evidence_available=False) == M17A_FEASIBLE_FULL
    partial = dict(all_pass)
    partial[GATE_ENDPOINT] = "FAIL"
    assert decide_feasibility(config, partial, auxiliary_evidence_available=True) == M17A_FEASIBLE_AUXILIARY
    # License passes but no legitimate public evidence stream -> blocked.
    assert decide_feasibility(config, partial, auxiliary_evidence_available=False) == M17A_NOT_FEASIBLE
    blocked = dict(all_pass)
    blocked[GATE_LICENSE] = "FAIL"
    assert decide_feasibility(config, blocked, auxiliary_evidence_available=True) == M17A_NOT_FEASIBLE
    unresolved = dict(all_pass)
    unresolved[GATE_ENDPOINT] = "UNRESOLVED"
    assert decide_feasibility(config, unresolved, auxiliary_evidence_available=True) == M17A_FEASIBLE_AUXILIARY
    assert set(FEASIBILITY_STATUSES) == {M17A_FEASIBLE_FULL, M17A_FEASIBLE_AUXILIARY, M17A_NOT_FEASIBLE}


def test_m17a_protected_evidence_and_helper_parsing() -> None:
    config, _ = load_m17a_config(CONFIG_PATH)
    counts = verify_protected_evidence(REPO_ROOT, config)
    assert counts["protected_tracked_files_verified"] == 701
    assert counts["raw_csv_files_verified"] == 19
    assert counts["m16_2_deliverables_verified"] == 14
    assert counts["private_reference_artifacts_verified"] == 4
    assert counts["no_raw_external_patient_files_tracked"] is True
    assert counts["submission_csv_absent"] is True
    assert not (REPO_ROOT / "submission.csv").exists()
    # A tampered protected hash must fail loudly.
    tampered = copy.deepcopy(config)
    first_key = next(iter(tampered["integrity_requirements"]["preserved_tracked_files_sha256"]))
    tampered["integrity_requirements"]["preserved_tracked_files_sha256"][first_key] = "0" * 64
    with pytest.raises(M17AProtectedEvidenceError):
        verify_protected_evidence(REPO_ROOT, tampered)
    reqs = _parse_requirements("# comment\nnumpy==2.1.3\npandas==2.3.3\n")
    assert reqs == ["numpy==2.1.3", "pandas==2.3.3"]
    env = _parse_env_yml_packages("dependencies:\n  - python=3.13.7\n  - numpy=2.5.5\n  - pip:\n      - lifelines==0.30.3\n")
    assert env["python"] == "3.13.7"
    assert env["conda_or_pip_packages"]["numpy"] == "2.5.5"

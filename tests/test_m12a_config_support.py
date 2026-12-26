from __future__ import annotations

import copy
import csv
import hashlib
import json
from pathlib import Path

import pytest

from novartis_pfs.m12a.config import (
    M12A_ALLOWED_CLASSIFICATIONS,
    M12A_ALLOWED_STOP_CONDITIONS,
    M12A_CONFIG_SCHEMA,
    M12A_EXPECTED_DELIVERABLES,
    M12A_MILESTONE,
    M12A_REPORT_SCHEMA,
    M12A_STARTING_CHECKPOINT,
    M12AConfigError,
    canonical_json,
    load_m12a_config,
    sha256_file,
)
from novartis_pfs.m12a.runner import run_m12a_audit, verify_protected_evidence
from novartis_pfs.m12a.support import (
    ELIGIBILITY_COLUMNS,
    HARMONIZATION_COLUMNS,
    M12ASupportError,
    build_augmentation_feasibility,
    build_external_registry,
    build_harmonization_matrix,
    build_stage_a_audit,
    build_validation_protocol,
    eligibility_rows,
    raw_modality_counts,
    write_csv,
)

REPO_ROOT = Path(__file__).resolve().parents[1]
CONFIG_PATH = REPO_ROOT / "configs" / "m12a_data_centric_research.json"


@pytest.fixture(scope="module")
def m12a_bundle():
    config, sha = load_m12a_config(CONFIG_PATH)
    return config, sha


def test_m12a_config_lock_and_contract(m12a_bundle) -> None:
    config, sha = m12a_bundle
    assert sha == sha256_file(CONFIG_PATH)
    assert sha == "ed9d5a5992616251aa9d31f0cc1f860598d6ce3014a038bce1d1a030877c02f4"
    assert config["schema_version"] == M12A_CONFIG_SCHEMA
    assert config["milestone"] == M12A_MILESTONE
    assert config["starting_checkpoint"] == M12A_STARTING_CHECKPOINT
    assert tuple(config["expected_deliverables"]) == M12A_EXPECTED_DELIVERABLES
    scope = config["scope_and_constraints"]
    for flag, val in scope.items():
        if flag.startswith("no_"):
            assert val is True, flag
        if flag.startswith("preserve_"):
            assert val is True, flag
    assert scope["cpu_only"] is True
    assert scope["kaggle_install_dependencies"] == []
    assert config["owner_reported_leaderboard_context"]["scores"] == {
        "K01": 0.66,
        "K02": 0.66,
        "K03": 0.70,
        "K04.1a": 0.70,
    }
    assert config["owner_reported_leaderboard_context"]["best_observed_public_score"] == 0.82
    assert config["owner_reported_leaderboard_context"]["public_leaderboard_used_for_tuning"] is False
    assert config["owner_reported_leaderboard_context"]["nominal_gap_to_best_observed"] == 0.12
    runtime = config["runtime_policy"]
    assert runtime["policy_ids"] == ["ADR-057", "ADR-058"]
    assert runtime["verified_native_kaggle_cpu_runtime"] == {
        "python": "3.13.18",
        "numpy": "2.1.3",
        "pandas": "2.3.3",
        "scipy": "1.16.3",
        "xgboost": "3.4.1",
    }
    assert runtime["additional_runtime_dependencies_allowed_without_architect_approval"] is False
    frozen = config["frozen_partition_contract"]
    assert frozen["development_patients"] == 974
    assert frozen["development_events"] == 515
    assert frozen["development_censored"] == 459
    assert frozen["confirmation_patients"] == 172
    assert frozen["confirmation_events"] == 91
    assert frozen["confirmation_censored"] == 81
    assert frozen["confirmation_partition_consumed"] is True
    assert frozen["reopen_or_rescore_confirmation_allowed"] is False
    assert frozen["development_folds"] == 15
    assert frozen["repeat_seeds"] == [2027, 2028, 2029]
    assert frozen["m3_config_sha256"] == sha256_file(REPO_ROOT / "configs/m3_validation.json")
    assert frozen["m3_fold_manifest_sha256"] == sha256_file(REPO_ROOT / "reports/m3_fold_manifest.json")
    assert frozen["private_confirmation_artifacts_sha256"]
    assert len(config["integrity_requirements"]["preserved_tracked_files_sha256"]) == 476
    assert len(config["integrity_requirements"]["raw_csv_files_sha256"]) == 19
    for rel, digest in config["integrity_requirements"]["raw_csv_files_sha256"].items():
        assert len(digest) == 64
        assert rel.startswith("data/") and rel.endswith(".csv")
        assert config["integrity_requirements"]["preserved_tracked_files_sha256"][rel] == digest


def test_m12a_config_mutations_fail_loudly(m12a_bundle, tmp_path: Path) -> None:
    config, _ = m12a_bundle
    mutations = []
    c = copy.deepcopy(config); c["schema_version"] = "bad"; mutations.append(c)
    c = copy.deepcopy(config); c["milestone"] = "M12B"; mutations.append(c)
    c = copy.deepcopy(config); c["starting_checkpoint"] = "0" * 40; mutations.append(c)
    c = copy.deepcopy(config); c["scope_and_constraints"]["cpu_only"] = False; mutations.append(c)
    c = copy.deepcopy(config); c["scope_and_constraints"]["no_model_training"] = False; mutations.append(c)
    c = copy.deepcopy(config); c["scope_and_constraints"]["no_external_patient_data_download"] = False; mutations.append(c)
    c = copy.deepcopy(config); c["scope_and_constraints"]["kaggle_install_dependencies"] = ["torch"]; mutations.append(c)
    c = copy.deepcopy(config); c["runtime_policy"]["policy_ids"] = ["ADR-057"]; mutations.append(c)
    c = copy.deepcopy(config); c["runtime_policy"]["verified_native_kaggle_cpu_runtime"]["scipy"] = "1.18.1"; mutations.append(c)
    c = copy.deepcopy(config); c["runtime_policy"]["additional_runtime_dependencies_allowed_without_architect_approval"] = True; mutations.append(c)
    c = copy.deepcopy(config); c["prohibited_actions"]["external_patient_level_download"] = False; mutations.append(c)
    c = copy.deepcopy(config); c["frozen_partition_contract"]["confirmation_patients"] = 0; mutations.append(c)
    c = copy.deepcopy(config); c["frozen_partition_contract"]["confirmation_partition_consumed"] = False; mutations.append(c)
    c = copy.deepcopy(config); c["frozen_partition_contract"]["reopen_or_rescore_confirmation_allowed"] = True; mutations.append(c)
    c = copy.deepcopy(config); c["frozen_partition_contract"]["development_folds"] = 5; mutations.append(c)
    c = copy.deepcopy(config); c["frozen_partition_contract"]["repeat_seeds"] = [2027]; mutations.append(c)
    c = copy.deepcopy(config); c["integrity_requirements"]["raw_csv_files_sha256"].pop("data/train.csv"); mutations.append(c)
    c = copy.deepcopy(config); c["integrity_requirements"]["preserved_tracked_files_sha256"]["data/train.csv"] = "0" * 64; mutations.append(c)
    c = copy.deepcopy(config); c["integrity_requirements"]["preserved_tracked_files_sha256"] = {}; mutations.append(c)
    c = copy.deepcopy(config); c["external_discovery"]["sources"][0]["classification"] = "UNKNOWN"; mutations.append(c)
    c = copy.deepcopy(config); c["external_discovery"]["sources"][0]["source_links"] = ["not-a-url"]; mutations.append(c)
    c = copy.deepcopy(config); c["external_discovery"]["sources"][0]["recommended_use"] = []; mutations.append(c)
    c = copy.deepcopy(config); c["external_discovery"]["sources"][1]["dataset_id"] = c["external_discovery"]["sources"][0]["dataset_id"]; mutations.append(c)
    c = copy.deepcopy(config); c["external_discovery"]["search_queries_log"] = []; mutations.append(c)
    c = copy.deepcopy(config); c["external_discovery"]["search_date"] = "2026-12-25"; mutations.append(c)
    c = copy.deepcopy(config); c["harmonization_matrix"] = c["harmonization_matrix"][:2]; mutations.append(c)
    c = copy.deepcopy(config); c["augmentation_feasibility"]["methods"] = c["augmentation_feasibility"]["methods"][:4]; mutations.append(c)
    c = copy.deepcopy(config); c["augmentation_feasibility"]["bounded_ratio_panel"] = [0, 1, 5]; mutations.append(c)
    c = copy.deepcopy(config); c["augmentation_feasibility"]["experiments_executed_in_m12a"] = True; mutations.append(c)
    c = copy.deepcopy(config); c["augmentation_feasibility"]["bounded_m12b_candidate_panel"] = c["augmentation_feasibility"]["bounded_m12b_candidate_panel"][:2]; mutations.append(c)
    c = copy.deepcopy(config); c["validation_protocol"]["executed_in_m12a"] = True; mutations.append(c)
    c = copy.deepcopy(config); c["validation_protocol"]["confirmation_outcomes_reopened"] = True; mutations.append(c)
    c = copy.deepcopy(config); c["validation_protocol"]["exploratory_status"] = False; mutations.append(c)
    c = copy.deepcopy(config); c["validation_protocol"]["candidate_panel_predeclared_before_execution"] = False; mutations.append(c)
    c = copy.deepcopy(config); c["decision"]["stop_condition"] = "UNKNOWN"; mutations.append(c)
    c = copy.deepcopy(config); c["decision"]["external_acquisition_authorized_in_m12a"] = True; mutations.append(c)
    c = copy.deepcopy(config); c["decision"]["ranked_external_dataset_shortlist"] = ["UNKNOWN_ID"]; mutations.append(c)
    c = copy.deepcopy(config); c["expected_deliverables"] = c["expected_deliverables"][:-1]; mutations.append(c)
    for i, mutated in enumerate(mutations):
        p = tmp_path / f"mutated_{i}.json"
        p.write_text(json.dumps(mutated, sort_keys=True), encoding="utf-8")
        with pytest.raises(M12AConfigError):
            load_m12a_config(p)
    # Non-canonical JSON must be rejected even if content valid.
    p = tmp_path / "noncanonical.json"
    p.write_text(json.dumps(config, sort_keys=True), encoding="utf-8")
    with pytest.raises(M12AConfigError):
        load_m12a_config(p)


def test_m12a_protected_integrity_and_fail_closed(m12a_bundle) -> None:
    config, _ = m12a_bundle
    counts = verify_protected_evidence(REPO_ROOT, config)
    assert counts == {
        "protected_files_verified": 476,
        "raw_csvs_verified": 19,
        "private_artifacts_verified": 4,
    }
    mutated = copy.deepcopy(config)
    rel = next(iter(mutated["integrity_requirements"]["preserved_tracked_files_sha256"]))
    mutated["integrity_requirements"]["preserved_tracked_files_sha256"][rel] = "0" * 64
    with pytest.raises(M12ASupportError):
        verify_protected_evidence(REPO_ROOT, mutated)
    mutated2 = copy.deepcopy(config)
    raw_rel = next(iter(mutated2["integrity_requirements"]["raw_csv_files_sha256"]))
    mutated2["integrity_requirements"]["raw_csv_files_sha256"][raw_rel] = "0" * 64
    with pytest.raises(M12ASupportError):
        verify_protected_evidence(REPO_ROOT, mutated2)


def test_m12a_support_builders_and_deterministic_csv(m12a_bundle, tmp_path: Path) -> None:
    config, _ = m12a_bundle
    modalities = raw_modality_counts(REPO_ROOT)
    assert modalities["main_table"]["rows"] == 1146
    assert modalities["main_table"]["unique_patients"] == 1146
    assert modalities["main_table"]["columns"] == 295
    assert len(modalities["supplementary_tables"]) == 8
    by_name = {t["table"]: t for t in modalities["supplementary_tables"]}
    assert by_name["VS.csv"]["rows_train"] == 4632
    assert by_name["VS.csv"]["unique_patients_train"] == 1120
    assert by_name["ECOG.csv"]["rows_train"] == 4311
    assert by_name["ECOG.csv"]["unique_patients_train"] == 1041
    assert by_name["ECG.csv"]["rows_train"] == 2324
    assert by_name["QS1.csv"]["rows_train"] == 1336
    assert by_name["QS2.csv"]["rows_train"] == 1335
    assert by_name["PriorMED.csv"]["rows_train"] == 1180
    assert by_name["PriorRAD.csv"]["rows_train"] == 738
    assert by_name["PriorSUR.csv"]["rows_train"] == 909

    stage_a = build_stage_a_audit(REPO_ROOT, config)
    assert stage_a["schema_version"] == M12A_REPORT_SCHEMA
    assert stage_a["scope"]["confirmation_outcomes_accessed"] is False
    assert stage_a["scope"]["new_models_trained"] is False
    inv = stage_a["feature_inventory_and_exclusions"]
    assert inv["m5_documented_unique_features"] == 211
    assert inv["acquisition_proxy_class_counts"] == {
        "explicit_acquisition_proxy": 65,
        "none": 106,
        "partial_record_dependent": 40,
    }
    assert inv["zero_support_raw_columns_excluded_count"] == 60
    comp = stage_a["deployed_architecture_inventory"]["components"]
    assert comp["component_a_aft_ecog"]["raw_feature_count"] == 30
    assert comp["component_a_aft_ecog"]["production_encoded_feature_count"] == 39
    assert comp["component_b_xgbcox_ecog"]["raw_feature_count"] == 30
    assert comp["component_c_rank_transfer"]["raw_feature_count"] == 146
    assert comp["component_c_rank_transfer"]["production_encoded_feature_count"] == 151
    assert set(stage_a["deployed_architecture_inventory"]["components"]) == {
        "component_a_aft_ecog",
        "component_b_xgbcox_ecog",
        "component_c_rank_transfer",
    }
    perm = stage_a["deployed_architecture_inventory"]["interpretation_evidence"]["permutation_importance"]
    assert perm["clinical_baseline"]["mean_clean_minus_permuted_c_index"] == pytest.approx(0.11499056248526449)
    assert perm["ecog"]["mean_clean_minus_permuted_c_index"] == pytest.approx(0.013750450500166244)
    assert stage_a["available_modalities"]["main_table"]["non_target_columns_audited_in_m2"] == 293
    assert len(stage_a["hypothesis_evidence_register"]) == 12
    # no patient IDs in any serialized builder output
    train_ids = {r["USUBJID"] for r in csv.DictReader((REPO_ROOT / "data/train.csv").open(encoding="utf-8"))}
    assert len(train_ids) == 1146
    text = canonical_json(stage_a)
    assert '"USUBJID":' not in text
    assert not any(t in text for t in train_ids)

    registry = build_external_registry(config)
    assert registry["schema_version"] == M12A_REPORT_SCHEMA
    assert len(registry["sources"]) == 9
    assert set(registry["classification_counts"]) <= set(M12A_ALLOWED_CLASSIFICATIONS)
    ids = [s["dataset_id"] for s in registry["sources"]]
    assert len(ids) == len(set(ids)) == 9
    for required in ("E01_MSK_CHORD_2024", "E02_GENIE_BPC_BRCA_V1", "E03_FIGSHARE_CDK46_CTDNA", "E04_PROJECT_DATA_SPHERE"):
        assert required in ids
    assert len(registry["search_queries_log"]) >= 10
    assert registry["unsuccessful_searches"]
    assert registry["ranking"] == config["decision"]["ranked_external_dataset_shortlist"]

    rows = eligibility_rows(config)
    assert len(rows) == 9
    assert len({r["dataset_id"] for r in rows}) == 9
    tmp_csv = tmp_path / "elig.csv"
    write_csv(tmp_csv, rows, ELIGIBILITY_COLUMNS)
    raw_bytes = tmp_csv.read_bytes()
    assert b"\r\n" not in raw_bytes
    assert raw_bytes.decode("utf-8").splitlines()[0] == ",".join(ELIGIBILITY_COLUMNS)
    write_csv(tmp_csv, rows, ELIGIBILITY_COLUMNS)
    assert tmp_csv.read_bytes() == raw_bytes

    harm = build_harmonization_matrix(config)
    assert harm["schema_version"] == M12A_REPORT_SCHEMA
    assert len(harm["matrix_rows"]) == 9
    assert {r["dataset_id"] for r in harm["matrix_rows"]} == set(ids)
    for row in harm["matrix_rows"]:
        assert row["classification"] in M12A_ALLOWED_CLASSIFICATIONS
    assert harm["prospective_canonical_representation"]["required_fields"]
    assert len(harm["endpoint_harmonization_rules"]) >= 5

    aug = build_augmentation_feasibility(REPO_ROOT, config)
    assert aug["schema_version"] == M12A_REPORT_SCHEMA
    assert aug["experiments_executed_in_m12a"] is False
    assert aug["bounded_ratio_panel"] == [0, 1, 3]
    assert [m["method_id"] for m in aug["methods"]] == ["A", "B", "C", "D", "E"]
    assert len(aug["bounded_m12b_candidate_panel"]) == 7
    assert aug["prior_augmentation_measured_outcomes_extracted"]["M7_AFT_ECOG_MOD"]["primary"] == pytest.approx(0.643278084956)
    assert aug["methods"][4]["cpu_compatible"] != True  # deep generative deferred

    val = build_validation_protocol(REPO_ROOT, config)
    assert val["schema_version"] == M12A_REPORT_SCHEMA
    assert val["executed_in_m12a"] is False
    assert val["confirmation_outcomes_reopened"] is False
    assert val["exploratory_status"] is True
    assert val["frozen_research_population"]["development_patients"] == 974
    assert val["frozen_research_population"]["confirmation_patients"] == 172
    assert val["references"]["development_reference"]["clean_primary"] == pytest.approx(0.649927529242)
    assert val["references"]["historical_confirmation_context"]["inconclusive"] is True
    assert val["proposed_m12b_m12c_scope_after_review"]["no_automatic_promotion"] is True


def test_m12a_runner_deterministic_regeneration(m12a_bundle) -> None:
    config, sha = m12a_bundle
    before = {
        rel: sha256_file(REPO_ROOT / rel) for rel in M12A_EXPECTED_DELIVERABLES
    }
    assert before["configs/m12a_data_centric_research.json"] == sha
    result = run_m12a_audit(REPO_ROOT, REPO_ROOT / "configs/m12a_data_centric_research.json")
    assert result.config_sha256 == sha
    assert result.stop_condition == "PARTIAL_EXTERNAL_DATA_ELIGIBILITY_UNRESOLVED"
    assert result.stop_condition in M12A_ALLOWED_STOP_CONDITIONS
    assert result.protected_files_verified == 476
    assert result.raw_csvs_verified == 19
    assert result.private_artifacts_verified == 4
    assert set(result.deliverables) == set(M12A_EXPECTED_DELIVERABLES)
    after = {rel: sha256_file(REPO_ROOT / rel) for rel in M12A_EXPECTED_DELIVERABLES}
    assert before == after
    assert result.deliverables == after
    assert not (REPO_ROOT / "submission.csv").exists()


def test_m12a_csv_helpers_handle_nested_values() -> None:
    rows = [{"id": "x", "nested": {"b": 2, "a": 1}, "flag": True, "none": None}]
    tmp = Path("/tmp") / "m12a_helper_test.csv"
    write_csv(tmp, rows, ["id", "nested", "flag", "none"])
    text = tmp.read_text(encoding="utf-8")
    assert '"{""a"": 1, ""b"": 2}"' in text
    assert "true" in text
    tmp.unlink()

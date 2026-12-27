"""Focused M22 configuration, semantic, synthetic verification and protected-evidence tests."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from novartis_pfs.m22.config import (
    ALL_MODEL_IDS,
    ALL_SCENARIOS,
    B00, B01, B02, B09, B10, D01,
    EXPECTED_DELIVERABLES,
    M22_CONFIG_PATH,
    TOXICITY_SPECIFIC_SCENARIOS,
    config_fingerprint,
    load_m22_config,
    sha256_file,
)
from novartis_pfs.m22.protected import verify_protected_evidence
from novartis_pfs.m22.verification import run_synthetic_verification

ROOT = Path(__file__).resolve().parents[1]
EXPECTED_CONFIG_SHA = "79dbd844286daab185febd9c28bd19fb8a173069696a12205c4d0edaecc6d2a4"
EXPECTED_FINGERPRINT = "8a8d245c069c39cc44e57ffb5903f66d8607155108ab7a9fa3d3e7baa2389fe8"


def test_m22_locked_config_identity_and_contract() -> None:
    cfg, sha = load_m22_config(ROOT / M22_CONFIG_PATH)
    assert sha == EXPECTED_CONFIG_SHA
    assert sha256_file(ROOT / M22_CONFIG_PATH) == EXPECTED_CONFIG_SHA
    assert config_fingerprint(sha, cfg["starting_checkpoint"]) == EXPECTED_FINGERPRINT
    assert cfg["starting_checkpoint"] == "0e8e0b6a6162a49aaf0daed06894dbfcac8bf681"
    assert cfg["scope_and_constraints"]["cpu_only"] is True
    assert cfg["scope_and_constraints"]["no_automatic_promotion"] is True
    assert cfg["scope_and_constraints"]["no_m21_1_generalized_ridge_combination"] is True
    assert cfg["scope_and_constraints"]["no_m21_2_complementarity_objective"] is True
    assert cfg["scope_and_constraints"]["no_changes_to_k03_or_k04_1a"] is True
    assert cfg["panel"]["dependency_activation"]["D01_DOCUMENTATION_ONLY_activated"] is True
    assert cfg["panel"]["total_evaluation_rows"] == 24
    assert tuple(cfg["panel"]["standalone_component_b_ids"])[0] == B00
    assert tuple(cfg["panel"]["standalone_component_b_ids"])[1] == B01
    assert tuple(cfg["panel"]["standalone_component_b_ids"])[-1] == D01
    assert B02 in cfg["panel"]["eligible_standalone_mechanism_candidates"]
    assert B09 in cfg["panel"]["eligible_standalone_mechanism_candidates"]
    assert B10 in cfg["panel"]["eligible_standalone_mechanism_candidates"]
    assert len(cfg["panel"]["ensemble_ids"]) == 12
    assert len(ALL_MODEL_IDS) == 24
    assert len(ALL_SCENARIOS) == 36
    assert tuple(cfg["stress_protocol"]["toxicity_specific_6"]) == TOXICITY_SPECIFIC_SCENARIOS
    assert cfg["representation_spec"]["support_pooling"]["fixed_positive_patient_support_threshold"] == 10
    assert cfg["representation_spec"]["empirical_shrinkage"]["alpha"] == 2.0
    assert cfg["representation_spec"]["svd"]["rank"] == 2
    assert cfg["diagnostics_and_decision_rules"]["h3_original_m19r_assessment"]["standalone_improve_B00_min"] == 0.001
    assert cfg["diagnostics_and_decision_rules"]["route_a"]["clean_primary_delta_vs_E00_min"] == 0.003
    assert cfg["diagnostics_and_decision_rules"]["route_b"]["worst_frozen_score_improvement_vs_E00_min"] == 0.005
    assert len(cfg["expected_deliverables"]) == len(EXPECTED_DELIVERABLES) == 30


def test_m22_semantic_schema_and_zero_support_contract() -> None:
    cfg, _ = load_m22_config(ROOT / M22_CONFIG_PATH)
    tc = cfg["semantic_contract"]
    assert tc["absent_schema_slots"] == ["SAEHLG_13", "SAEHLG_22"]
    assert tc["zero_positive_support_schema_slots"] == ["SAEHLG_10", "SAEHLG_29", "SAEHLG_37"]
    assert tc["view_source_columns_count"] == {"CTCSOC": 17, "CTCHLG": 25, "SAESOC": 17, "SAEHLG": 39}
    assert tc["aeacnrib_excluded_from_new_representations"] is True
    assert tc["aeacnrib_preserved_only_for_exact_historical_b01_reproduction"] is True
    assert tc["no_adding_ctc_and_sae_totals"] is True
    assert tc["no_adding_soc_and_hlg_counts_as_event_total"] is True
    assert tc["no_individual_grade_onset_timing_inference"] is True
    # Actual raw schema verification independent of report artifacts.
    import pandas as pd
    cols = set(pd.read_csv(ROOT / "data" / "train.csv", nrows=1, dtype=str).columns)
    assert "SAEHLG_13" not in cols and "SAEHLG_22" not in cols
    assert len([c for c in cols if c.startswith("SAEHLG_")]) == 39
    for c in ("SAEHLG_10", "SAEHLG_29", "SAEHLG_37"):
        assert c in cols


def test_m22_synthetic_verification_all_checks_pass() -> None:
    cfg, _ = load_m22_config(ROOT / M22_CONFIG_PATH)
    res = run_synthetic_verification(cfg)
    assert res["all_checks_passed"] is True
    assert res["check_count"] == 23
    assert res["failed_count"] == 0
    assert res["passed_count"] == 23
    names = {c["check"] for c in res["checks"]}
    for required in (
        "documented_zero_vs_missing_total",
        "positive_total_blank_detail",
        "positive_total_partial_detail",
        "positive_detail_unknown_total",
        "unknown_vs_absent_slot",
        "missing_vs_literal_zero_detail",
        "separate_ctc_sae_semantics",
        "soc_hlg_view_separation",
        "support_boundary_9_vs_10",
        "unsupported_validation_category_handling",
        "pooling_consistency",
        "composition_sum_and_shrinkage",
        "tf_tfidf_and_query_invariance",
        "svd_checks",
        "conditional_burden_checks",
        "forbidden_feature_absence",
    ):
        assert required in names


def test_m22_protected_historical_evidence_pass() -> None:
    cfg, sha = load_m22_config(ROOT / M22_CONFIG_PATH)
    fp = config_fingerprint(sha, cfg["starting_checkpoint"])
    res = verify_protected_evidence(ROOT, cfg, config_sha256=sha, experiment_fingerprint=fp)
    assert res["status"] == "PASS"
    assert res["all_checks_passed"] is True
    assert res["m21_2_config_sha256"] == "941f12e833c988e78b2a0cb9f4d75f6cbc3c1a878ef08b9969f315d292927df0"
    assert res["m21_2_reports_verified"] == 20
    assert res["m21_1a_corrected_reports_verified"] == 4
    assert res["raw_csv_files_verified"] == 19
    assert res["private_m9_4b_artifacts_verified_hash_only"] == 4
    assert res["repository_root_submission_csv_absent"] is True
    assert res["third_party_notebook_modified"] is False
    assert not (ROOT / "submission.csv").exists()

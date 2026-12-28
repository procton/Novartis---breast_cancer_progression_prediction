"""M19 Stage 0 reference reconstruction, novelty and protected-evidence audits."""

from __future__ import annotations

import copy
import hashlib
import json
from pathlib import Path

import pytest

from novartis_pfs.m19.config import (
    EXPECTED_K03_REFERENCE,
    EXPECTED_M12C_REFERENCE,
    M19_STARTING_CHECKPOINT,
    canonical_json,
    load_m19_config,
    sha256_file,
    validate_m19_config,
)

ROOT = Path(__file__).resolve().parents[1]
CONFIG_PATH = ROOT / "configs/m19_asymmetric_residual_survival.json"
REPORTS = ROOT / "reports"


def _load(name: str) -> dict:
    return json.loads((REPORTS / name).read_text(encoding="utf-8"))


def test_m19_config_locked_canonical_and_contract_validation() -> None:
    config, sha = load_m19_config(CONFIG_PATH)
    raw = CONFIG_PATH.read_text(encoding="utf-8")
    assert raw == canonical_json(config)
    assert sha == hashlib.sha256(raw.encode("utf-8")).hexdigest()
    assert config["starting_checkpoint"] == M19_STARTING_CHECKPOINT
    assert config["accepted_previous_status"] == "M18_NO_QUALIFIED_RESEARCH_DIRECTION"
    assert len(config["integrity_requirements"]["preserved_tracked_files_sha256"]) == 760
    assert len(config["integrity_requirements"]["raw_csv_files_sha256"]) == 19
    assert config["resource_policy"]["initial_campaign_wall_budget_seconds"] == 5400
    assert config["runtime_policy"]["kaggle_install_dependencies"] == []
    assert config["m19a"]["equal_component_weights"] == {
        "A": 1.0 / 3.0,
        "B": 1.0 / 3.0,
        "C": 1.0 / 3.0,
    }
    # Any unauthorized threshold change must fail validation.
    tampered = copy.deepcopy(config)
    tampered["qualification_rules"]["route_a_general_discrimination"]["clean_delta_vs_k03_min"] = 0.0
    with pytest.raises(ValueError):
        validate_m19_config(tampered)
    tampered2 = copy.deepcopy(config)
    tampered2["scope_and_constraints"]["cpu_only"] = False
    with pytest.raises(ValueError):
        validate_m19_config(tampered2)


def test_reference_verification_reconstructs_k03_and_m12c_exactly() -> None:
    report = _load("m19_reference_verification.json")
    assert report["milestone"] == "M19"
    assert report["aggregate_only_no_patient_identifiers"] is True
    counts = report["artifact_verification"]["counts"]
    assert counts == {
        "m7_component_checkpoints_verified": 45,
        "k03_schedule_caches_verified": 15,
        "m12c_component_c_folds_verified": 15,
        "m12c_candidate_folds_verified": 15,
    }
    parity = report["artifact_verification"]["parity_checks"]
    assert parity["max_component_c_clean_norm_vs_m7"] == 0.0
    assert parity["max_schedule_cache_clean_vs_reference"] == 0.0
    k03 = report["k03_reconstruction"]
    assert k03["status"] == "PASS"
    assert all(k03["checks"].values())
    assert abs(k03["clean_primary"] - EXPECTED_K03_REFERENCE["clean_primary"]) <= 1e-9
    assert abs(k03["clean_repeat_means"]["2027"] - EXPECTED_K03_REFERENCE["repeat_2027_primary"]) <= 1e-9
    assert k03["worst_frozen_scenario"] == EXPECTED_K03_REFERENCE["worst_frozen_scenario"]
    assert abs(k03["worst_frozen_primary"] - EXPECTED_K03_REFERENCE["worst_frozen_primary"]) <= 1e-9
    assert abs(k03["mean_frozen_primary"] - EXPECTED_K03_REFERENCE["mean_frozen_primary"]) <= 1e-9
    assert k03["worst_schedule_scenario"] == EXPECTED_K03_REFERENCE["worst_schedule_scenario"]
    assert abs(k03["worst_schedule_primary"] - EXPECTED_K03_REFERENCE["worst_schedule_primary"]) <= 1e-8
    assert abs(k03["mean_schedule_primary"] - EXPECTED_K03_REFERENCE["mean_schedule_primary"]) <= 1e-8
    m12c = report["m12c_toxicity_coded_reconstruction"]
    assert m12c["status"] == "PASS"
    assert all(m12c["checks"].values())
    assert abs(m12c["clean_primary"] - EXPECTED_M12C_REFERENCE["clean_primary"]) <= 1e-9
    assert abs(m12c["clean_repeat_means"]["2027"] - EXPECTED_M12C_REFERENCE["repeat_2027_primary"]) <= 1e-9
    cross = m12c["historical_report_crosscheck"]
    assert cross["available"] is True
    assert cross["k03_reference_crosscheck_passed"] is True
    assert cross["m12c_candidate_crosscheck_passed"] is True
    assert cross["m12c_candidate_scenario_primaries_compared"] == 26
    comp = report["m19a_independent_component_reproduction"]
    assert comp["all_within_1e-9"] is True
    for name, expected in (
        ("A_ORIGINAL", 0.6428796863725658),
        ("B_ORIGINAL", 0.6411423820917677),
        ("C_ORIGINAL", 0.6299027104698656),
        ("A_TOX", 0.6416892244936568),
        ("B_TOX", 0.6434176135598667),
    ):
        assert abs(comp["observed_component_standalone_primaries"][name] - expected) <= 1e-9
    assert abs(comp["observed_A_TOX_minus_A_ORIGINAL"] + 0.0011904618789089) <= 1e-9
    assert abs(comp["observed_B_TOX_minus_B_ORIGINAL"] - 0.0022752314680990) <= 1e-9


def test_reference_confirmations_and_novelty_audit() -> None:
    report = _load("m19_reference_verification.json")
    conf = report["explicit_confirmations"]
    assert conf["component_a_b_definitions_consistent_except_authorized_representation"]["passed"] is True
    assert conf["component_c_unchanged"]["passed"] is True
    assert conf["identical_m3_outer_folds_used"]["passed"] is True
    assert conf["component_specific_training_reference_ecdf_normalization_consistent"]["all_passed"] is True
    novelty = _load("m19_novelty_audit.json")
    assert novelty["all_checks_passed"] is True
    assert novelty["assessments"]["asymmetric_combination_A_original_plus_B_tox_plus_C_not_already_evaluated"]["already_evaluated"] is False
    assert novelty["assessments"]["offset_based_cross_fitted_pairwise_residual_correction_not_already_evaluated"]["already_evaluated"] is False
    distinctions = novelty["assessments"]["offset_based_cross_fitted_pairwise_residual_correction_not_already_evaluated"]["explicit_distinctions"]
    assert set(distinctions) == {
        "M15_learned_ensemble_weighting",
        "M16_2_martingale_pseudo_target_regression",
        "M18_environment_balanced_ranking",
        "standard_retraining_on_additional_features",
    }
    assert novelty["token_search_hits"]["M19_A02_COX_TOX_ONLY"] == []
    assert novelty["token_search_hits"]["M19_A03_AFT_TOX_ONLY"] == []
    assert novelty["search_scope"]["outcome_used_for_novelty_assessment"] is False


def test_protected_evidence_discrepancy_audit() -> None:
    report = _load("m19_protected_evidence_audit.json")
    assert report["all_checks_passed"] is True
    assert report["m17a_manifest"]["preserved_tracked_files_count"] == 701
    assert report["m10_manifest"]["preserved_tracked_files_count"] == 326
    assert report["m17a_manifest"]["all_verified"] is True
    assert report["m10_manifest"]["all_verified"] is True
    assert report["m10_manifest"]["subset_of_m17a_manifest"] is True
    disc = report["discrepancy_audit"]
    assert disc["reported_by_m17a_protected_tracked_files"] == 701
    assert disc["reported_by_m18_protected_tracked_files"] == 326
    assert disc["difference_m17a_minus_m18"] == 375
    assert disc["m18_config_uses_m10_manifest_flag"] is True
    assert disc["resolution_status"] == "EXPLAINED_AND_INDEPENDENTLY_VERIFIED_NO_MODIFICATION"
    broader = report["broader_independent_verification"]
    assert broader["tracked_files_at_starting_checkpoint"] == 765
    assert broader["git_blob_mismatches"] == 0
    assert broader["m19_config_protected_tracked_files_count"] == 760
    assert broader["m19_protected_all_verified"] is True
    assert broader["raw_csv_files_verified"] == 19
    assert broader["private_m9_4b_artifacts_hash_verified"] == 4
    assert broader["private_m9_4b_hash_only_no_patient_content_parsed"] is True
    assert broader["submission_csv_present_at_repo_root"] is False
    # All 760 protected files still match the recorded manifest in the working tree,
    # with exact versioned migration entries permitted only where explicitly recorded.
    from novartis_pfs.governance.historical_inventory import historical_manifest_matches
    config, _ = load_m19_config(CONFIG_PATH)
    res = historical_manifest_matches(ROOT, config["integrity_requirements"]["preserved_tracked_files_sha256"])
    assert res["all_match"], res["mismatches"][:5]

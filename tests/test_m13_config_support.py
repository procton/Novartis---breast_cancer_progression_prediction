from __future__ import annotations

import copy
import csv
import json
import re
from pathlib import Path

import pytest

from novartis_pfs.m13.config import (
    ALL_ROBUSTNESS_SCENARIOS,
    ALL_SCENARIOS,
    ENSEMBLE_BY_STANDALONE,
    ENSEMBLE_CANDIDATES,
    EXPECTED_DELIVERABLES,
    EXPECTED_K03_REFERENCE,
    FEATURE_BLOCK_DROPOUT_STRESSES,
    FROZEN_ROBUSTNESS_SCENARIOS,
    FROZEN_SCHEDULE_SCENARIOS,
    M13_CONFIG_SCHEMA,
    M13_MILESTONE,
    M13_STARTING_CHECKPOINT,
    PANEL_ORDER,
    REFERENCE_ID,
    STANDALONE_CANDIDATES,
    M13ConfigError,
    load_m13_config,
    sha256_file,
)
from novartis_pfs.m13.runner import verify_protected_evidence

REPO_ROOT = Path(__file__).resolve().parents[1]
CONFIG_PATH = REPO_ROOT / "configs" / "m13_multihorizon_survival.json"


@pytest.fixture(scope="module")
def m13_bundle():
    return load_m13_config(CONFIG_PATH)


def test_m13_config_contract_and_hash(m13_bundle) -> None:
    config, sha = m13_bundle
    assert sha == sha256_file(CONFIG_PATH)
    assert sha == "fb65e981828d7e875e9f918e3722961a8a641d357e3cb97570822461194097d8"
    assert config["schema_version"] == M13_CONFIG_SCHEMA
    assert config["milestone"] == M13_MILESTONE
    assert config["starting_checkpoint"] == M13_STARTING_CHECKPOINT
    assert config["landmark_relative_time"] == "tau = PROGRESSDAY - 99"
    assert config["horizons_days"] == [90.0, 180.0, 365.0, 540.0, 730.0, 1095.0]
    assert config["interval_boundaries_days"] == [0.0, 90.0, 180.0, 365.0, 540.0, 730.0, 1095.0]
    assert config["feature_representations"]["COMPACT"]["blocks"] == ["clinical_baseline", "ecog"]
    assert config["feature_representations"]["COMPACT"]["raw_feature_count"] == 30
    assert config["feature_representations"]["COMPACT"]["fold_local_preprocessing_only"] is True
    assert config["feature_representations"]["TRANSFER"]["feature_space"] == "F_SHARED_TRANSFER_V2"
    assert config["feature_representations"]["TRANSFER"]["raw_feature_count"] == 146
    assert config["feature_representations"]["TRANSFER"]["fold_local_preprocessing_only"] is True
    assert config["preprocessing"]["fit_on"].startswith("real outer-training")
    assert [p["candidate_id"] for p in config["candidate_panel"]] == list(PANEL_ORDER)
    assert len(config["candidate_panel"]) == 11
    roles = [p["role"] for p in config["candidate_panel"]]
    assert roles.count("reference") == 1 and roles.count("standalone_candidate") == 5 and roles.count("complementary_ensemble") == 5
    for p in config["candidate_panel"]:
        if p["role"] == "complementary_ensemble":
            assert p["new_component_candidate"] in STANDALONE_CANDIDATES
            assert ENSEMBLE_BY_STANDALONE[p["new_component_candidate"]] == p["candidate_id"]
            assert p["ensemble_weights"] == {"k03_reference": 2.0 / 3.0, "new_component": 1.0 / 3.0}
    # Locked method parameters and objective-specific differences.
    ipcw = config["methods"]["ipcw_multi_horizon"]
    pwe = config["methods"]["piecewise_exponential_xgb"]
    pseudo = config["methods"]["pseudo_rmst_xgb"]
    assert ipcw["objective"] == "binary:logistic" and ipcw["model_params"]["num_boost_round"] == 100
    assert ipcw["model_params"]["max_depth"] == 2 and ipcw["model_params"]["eta"] == 0.05
    assert ipcw["support_policy"]["min_positive_events"] == 20
    assert ipcw["support_policy"]["min_negative_events"] == 20
    assert ipcw["support_policy"]["min_censoring_survival"] == 0.05
    assert ipcw["support_policy"]["max_ipcw_weight"] == 10.0
    assert ipcw["support_policy"]["unsupported_policy"] == "fail_closed_candidate_fold_invalid_no_grid_change"
    assert "event_weight_G_left_tau" in ipcw["tie_conventions"]
    assert pwe["objective"] == "count:poisson" and pwe["model_params"]["max_delta_step"] == 0.7
    assert pwe["exposure_units"] == "days" and pwe["hazard_rate_units"] == "events_per_day"
    assert pwe["support_policy"]["zero_exposure_rejected"] is True
    assert pseudo["objective"] == "reg:squarederror" and pseudo["horizon_days"] == 730.0
    assert pseudo["support_policy"] == {"min_at_risk_at_horizon": 50, "min_observed_events_at_or_before_horizon": 20, "horizon_must_be_strictly_positive": True}
    assert config["stress_protocol"]["existing_frozen_scenarios"] == list(FROZEN_ROBUSTNESS_SCENARIOS)
    assert config["stress_protocol"]["existing_schedule_scenarios"] == list(FROZEN_SCHEDULE_SCENARIOS)
    assert config["stress_protocol"]["feature_block_dropout_stresses"] == list(FEATURE_BLOCK_DROPOUT_STRESSES)
    assert config["stress_protocol"]["all_scenarios"] == list(ALL_SCENARIOS)
    assert len(ALL_ROBUSTNESS_SCENARIOS) == 19 and len(ALL_SCENARIOS) == 26
    assert config["stage_b_rules"]["clean_route"]["clean_delta_min"] == 0.001
    assert config["stage_b_rules"]["clean_route"]["minimum_nonnegative_folds"] == 4
    assert config["stage_b_rules"]["robustness_route"]["worst_robustness_delta_min"] == 0.005
    assert config["stage_c_rules"]["route_a_clean_delta_min"] == 0.003
    assert config["stage_c_rules"]["route_b_worst_robustness_delta_min"] == 0.005
    assert config["stage_c_rules"]["no_automatic_promotion"] is True
    assert config["resource_policy"]["initial_campaign_wall_budget_seconds"] == 2700
    assert config["resource_policy"]["max_total_compute_threads"] == 4
    assert config["resource_policy"]["process_tree_memory_target_gib"] == 2.0
    assert config["resource_policy"]["hard_process_tree_ceiling_gib"] == 10.0
    assert config["expected_k03_reference"] == EXPECTED_K03_REFERENCE
    assert config["expected_deliverables"] == list(EXPECTED_DELIVERABLES)
    assert len(config["integrity_requirements"]["preserved_tracked_files_sha256"]) >= 541
    assert len(config["integrity_requirements"]["raw_csv_files_sha256"]) == 19
    assert config["domain_specialization_assessment"]["studietype_routing_metadata_only_never_predictor"] is True
    assert config["domain_specialization_assessment"]["studietype_policy"] == "routing_metadata_only_never_predictor"


def test_m13_config_mutations_fail_loudly(m13_bundle, tmp_path: Path) -> None:
    config, _ = m13_bundle
    mutators = [
        lambda c: c.__setitem__("schema_version", "bad"),
        lambda c: c.__setitem__("milestone", "M12C"),
        lambda c: c.__setitem__("starting_checkpoint", "0" * 40),
        lambda c: c["scope_and_constraints"].__setitem__("cpu_only", False),
        lambda c: c["scope_and_constraints"].__setitem__("no_gpu_or_cuda", False),
        lambda c: c["scope_and_constraints"].__setitem__("no_new_dependencies", False),
        lambda c: c["scope_and_constraints"].__setitem__("no_external_data_acquisition_or_training", False),
        lambda c: c["scope_and_constraints"].__setitem__("no_confirmation_partition_inference_scoring_or_selection", False),
        lambda c: c["scope_and_constraints"].__setitem__("no_full_data_refit", False),
        lambda c: c["scope_and_constraints"].__setitem__("preserve_historical_artifacts_configs_notebooks_raw_csv", False),
        lambda c: c["scope_and_constraints"].__setitem__("allowed_packages", ["numpy", "torch"]),
        lambda c: c["runtime_policy"].__setitem__("kaggle_install_dependencies", ["torch"]),
        lambda c: c["runtime_policy"]["verified_native_kaggle_cpu_runtime"].__setitem__("scipy", "1.18.1"),
        lambda c: c["resource_policy"].__setitem__("max_total_compute_threads", 8),
        lambda c: c["resource_policy"].__setitem__("initial_campaign_wall_budget_seconds", 9000),
        lambda c: c["resource_policy"].__setitem__("process_tree_memory_target_gib", 4.0),
        lambda c: c["resource_policy"].__setitem__("budget_stop_safe_resumable_progress", False),
        lambda c: c.__setitem__("horizons_days", [90.0, 180.0, 365.0, 730.0]),
        lambda c: c.__setitem__("interval_boundaries_days", [0.0, 90.0, 180.0, 365.0, 540.0, 730.0, 1200.0]),
        lambda c: c.__setitem__("landmark_offset_days", 100.0),
        lambda c: c.__setitem__("landmark_relative_time", "tau = PROGRESSDAY"),
        lambda c: c["validation"].__setitem__("development_partition_size", 900),
        lambda c: c["validation"].__setitem__("confirmation_partition_used_for_modeling", True),
        lambda c: c["feature_representations"]["COMPACT"].__setitem__("blocks", ["clinical_baseline"]),
        lambda c: c["feature_representations"]["TRANSFER"].__setitem__("feature_space", "F_ACQUISITION_EXTENDED_V1"),
        lambda c: c["feature_representations"]["TRANSFER"].__setitem__("acquisition_restricted", False),
        lambda c: c["candidate_panel"].pop(),
        lambda c: c["candidate_panel"][1].__setitem__("role", "reference"),
        lambda c: c["candidate_panel"][6].__setitem__("ensemble_weights", {"k03_reference": 0.5, "new_component": 0.5}),
        lambda c: c["candidate_panel"][6].__setitem__("new_component_candidate", "M13_PWE_XGB_TRANSFER"),
        lambda c: c["methods"]["ipcw_multi_horizon"].__setitem__("objective", "reg:squarederror"),
        lambda c: c["methods"]["ipcw_multi_horizon"].__setitem__("projection", "validation_rank_normalize"),
        lambda c: c["methods"]["ipcw_multi_horizon"]["support_policy"].__setitem__("max_ipcw_weight", 100.0),
        lambda c: c["methods"]["ipcw_multi_horizon"]["support_policy"].__setitem__("unsupported_policy", "fallback_clean"),
        lambda c: c["methods"]["piecewise_exponential_xgb"].__setitem__("objective", "binary:logistic"),
        lambda c: c["methods"]["piecewise_exponential_xgb"]["model_params"].__setitem__("max_delta_step", 0.0),
        lambda c: c["methods"]["piecewise_exponential_xgb"]["support_policy"].__setitem__("zero_exposure_rejected", False),
        lambda c: c["methods"]["pseudo_rmst_xgb"].__setitem__("horizon_days", 365.0),
        lambda c: c["methods"]["pseudo_rmst_xgb"]["support_policy"].__setitem__("min_at_risk_at_horizon", 1),
        lambda c: c["stress_protocol"]["existing_frozen_scenarios"].pop(),
        lambda c: c["stress_protocol"]["existing_schedule_scenarios"].pop(),
        lambda c: c["stress_protocol"]["feature_block_dropout_stresses"].pop(),
        lambda c: c["stress_protocol"].__setitem__("outcomes_unchanged", False),
        lambda c: c["stage_b_rules"].__setitem__("repeat_seed", 2028),
        lambda c: c["stage_b_rules"]["clean_route"].__setitem__("clean_delta_min", 0.002),
        lambda c: c["stage_b_rules"]["clean_route"].__setitem__("minimum_nonnegative_folds", 3),
        lambda c: c["stage_b_rules"]["robustness_route"].__setitem__("worst_robustness_delta_min", 0.004),
        lambda c: c["stage_b_rules"].__setitem__("if_no_candidate_passes", "continue"),
        lambda c: c["stage_c_rules"].__setitem__("route_a_clean_delta_min", 0.005),
        lambda c: c["stage_c_rules"].__setitem__("route_b_worst_robustness_delta_min", 0.004),
        lambda c: c["stage_c_rules"].__setitem__("no_automatic_promotion", False),
        lambda c: c["stage_c_rules"]["bootstrap"].__setitem__("seed", 1),
        lambda c: c["domain_specialization_assessment"].__setitem__("studietype_routing_metadata_only_never_predictor", False),
        lambda c: c["domain_specialization_assessment"].__setitem__("no_deployment_routing_implemented_in_m13", False),
        lambda c: c["survival_curve_diagnostics"].__setitem__("horizon_discrimination_censoring_handling", "training_rank"),
        lambda c: c["reporting_contract"].__setitem__("aggregate_only", False),
        lambda c: c["decision_contract"]["allowed_stop_conditions"].pop(),
        lambda c: c["integrity_requirements"]["raw_csv_files_sha256"].__setitem__("data/train.csv", "0" * 64),
        lambda c: c["integrity_requirements"].__setitem__("semantic_erratum_sha256", "0" * 64),
        lambda c: c.__setitem__("expected_deliverables", c["expected_deliverables"][:-1]),
    ]
    for i, mutate in enumerate(mutators):
        mutated = copy.deepcopy(config)
        mutate(mutated)
        p = tmp_path / f"mut_{i}.json"
        p.write_text(json.dumps(mutated, indent=2, sort_keys=True) + "\n", encoding="utf-8")
        with pytest.raises(M13ConfigError):
            load_m13_config(p)
    p = tmp_path / "noncanonical.json"
    p.write_text(json.dumps(config, sort_keys=True), encoding="utf-8")
    with pytest.raises(M13ConfigError):
        load_m13_config(p)


def test_m13_protected_evidence_and_historical_preservation(m13_bundle) -> None:
    config, _ = m13_bundle
    counts = verify_protected_evidence(REPO_ROOT, config)
    assert counts["protected_files_verified"] == len(config["integrity_requirements"]["preserved_tracked_files_sha256"]) >= 541
    assert counts["raw_csvs_verified"] == 19
    assert counts["m12c_reports_verified"] == len(config["integrity_requirements"]["m12c_reports_sha256"])
    assert counts["semantic_erratum_verified"] == 1
    mutated = copy.deepcopy(config)
    rel = next(iter(mutated["integrity_requirements"]["preserved_tracked_files_sha256"]))
    mutated["integrity_requirements"]["preserved_tracked_files_sha256"][rel] = "0" * 64
    with pytest.raises(Exception):
        verify_protected_evidence(REPO_ROOT, mutated)
    assert sha256_file(REPO_ROOT / "configs/k03_calibration.json") == "70aac62b4a7507f532947a57d4e9ef21f437fa6961eee663ba447368ba091ff4"
    assert sha256_file(REPO_ROOT / "configs/m3_validation.json") == "7b0e2f79eb3ceeebfeaad227ed06817479c293e5b1e790fb7838584951f40502"
    assert sha256_file(REPO_ROOT / "reports/m3_fold_manifest.json") == "a6828e4b6e7dd459703a67a914c08bbad2db87dccfc9e49697cecbaac672b210"
    assert sha256_file(REPO_ROOT / "configs/m12c_clinical_information_recovery.json") == "81cc9e82f2facb592606adefafcca5fbb04ecff446f8e8f1fde541bc3830cb40"
    assert sha256_file(REPO_ROOT / "reports/m9_4_confirmation_evaluation.json") == "00a4d63e132cb9a38615c48eb63902726cf6e33d1935b76c92e1f1638ab7a049"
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


def test_m13_reports_config_have_no_patient_identifiers(m13_bundle) -> None:
    config, _ = m13_bundle
    train_ids = set()
    with (REPO_ROOT / "data/train.csv").open(encoding="utf-8", newline="") as handle:
        for row in csv.DictReader(handle):
            train_ids.add(str(row["USUBJID"]))
    files = list(EXPECTED_DELIVERABLES) + ["reports/m13_domain_specialization_assessment.json"]
    for rel in files:
        text = (REPO_ROOT / rel).read_text(encoding="utf-8")
        assert '"USUBJID":' not in text, rel
        assert '"PROGRESSDAY":' not in text, rel
        toks = set(re.findall(r"(?<![0-9a-fA-F])[0-9a-f]{16}(?![0-9a-fA-F])", text))
        assert sorted(toks & train_ids) == [], rel

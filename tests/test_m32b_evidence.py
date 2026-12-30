from __future__ import annotations

import csv
import hashlib
import json
import re
from pathlib import Path

import pytest

from novartis_pfs.m32b.config import (
    CANDIDATE_IDS, CONTROL_IDS, EXACT_DELIVERABLES, M32B_CONFIG_FILE_SHA256,
    M32B_OWNER_RUNTIME_OBSERVATION_CONFIG, PANEL_IDS, RAW_COMPONENT_IDS,
    REFERENCE_IDS, REPORT_PATHS,
)

ROOT = Path(__file__).resolve().parents[1]
REPORTS = ROOT / "reports"


def _load(name: str):
    return json.loads((REPORTS / name).read_text(encoding="utf-8"))


def test_m32b_all_deliverables_identity_and_final_status():
    assert hashlib.sha256((ROOT / "configs/m32b_catboost_kernel_competitive.json").read_bytes()).hexdigest() == M32B_CONFIG_FILE_SHA256
    for rel in EXACT_DELIVERABLES:
        p = ROOT / rel
        assert p.is_file() and p.stat().st_size > 0, rel
    assert len(REPORT_PATHS) == 21
    decision = _load("m32b_qualification_decision.json")
    assert decision["final_scientific_status"] == "M32B_NO_COMPETITIVE_CANDIDATE_IDENTIFIED"
    assert decision["status_token"] == decision["final_scientific_status"]
    assert decision["qualified_route_a"] == [] and decision["qualified_route_b"] == [] and decision["qualified_route_c"] == []
    assert decision["qualified_candidates_any_route"] == []
    assert decision["automatic_promotion"] is False
    assert decision["production_routing_implemented"] is False
    assert decision["no_notebook_or_submission"] is True
    assert decision["controls_and_references_not_route_eligible"] is True
    assert decision["integrity_failures"] == []
    assert set(decision["route_results"]) == set(CANDIDATE_IDS)
    for ctl in CONTROL_IDS:
        assert ctl not in decision["route_results"]
    assert decision["recommendations"]["A_best_registry_candidate"] == "NO_CANDIDATE_QUALIFIES_ROUTE_A"
    assert decision["recommendations"]["B_most_plausible_portable_candidate"] == "NO_CANDIDATE_QUALIFIES_ROUTE_B"
    assert decision["recommendations"]["C_best_experimental_submission_review_candidate"] == "NO_CANDIDATE_QUALIFIES_ROUTE_C"
    md = (REPORTS / "M32B_catboost_kernel_competitive.md").read_text(encoding="utf-8")
    assert "M32B_NO_COMPETITIVE_CANDIDATE_IDENTIFIED" in md
    for phrase in (
        "Executive assessment", "Did CatBoost outperform the matched XGBoost control?",
        "Did native categorical handling help?", "Did discrete hazard learning provide complementary signal?",
        "Did the materially different kernels improve over M16.2?",
        "Did the independent CatBoost/kernel ensemble outperform K06?",
        "Did the fixed complementary ensemble improve K06?",
        "Is any candidate scientifically suitable for K07 review?",
        "Does LightGBM warrant a separate experiment?",
        "Complete sixteen-row clean performance comparison",
    ):
        assert phrase in md, phrase
    assert "did not outperform K06" in md and "none of the three materially different public-style kernels improved" in md
    # LightGBM review covers required questions and no training claim.
    lg = (REPORTS / "m32b_lightgbm_novelty_review.md").read_text(encoding="utf-8")
    for phrase in ("No training", "Previously evaluated", "Survival-specific objective", "Custom Cox", "Comparable-pair", "Discrete hazard", "Native categorical", "dependency availability", "separately authorized"):
        assert phrase.lower() in lg.lower(), phrase
    assert "4.6.0" in lg


def test_m32b_architecture_features_owner_runtime_and_reference_reports():
    arch = _load("m32b_architecture_manifest.json")
    assert arch["config_file_sha256"] == M32B_CONFIG_FILE_SHA256
    assert len(arch["panel_rows"]) == 16 and arch["raw_component_count"] == 10
    assert arch["scope"]["no_lightgbm_training"] is True
    assert arch["scope"]["no_gpu"] is True and arch["scope"]["no_package_installation"] is True
    assert arch["scope"]["no_confirmation_or_hidden_test_access"] is True
    assert arch["scope"]["no_full_data_refit"] is True
    assert arch["scope"]["h3_tabpfn_still_blocked_not_input"] is True
    assert "USUBJID" not in json.dumps(arch)
    feat = _load("m32b_feature_manifest.json")
    assert set(feat["representations"]) == {"F1_COMPACT_NEUTRAL", "F2_COMPACT_NEUTRAL_TOX", "F3_TRANSFER_NEUTRAL", "F4_KERNEL_PUBLIC_SAFE"}
    assert {k: v["raw_feature_count"] for k, v in feat["representations"].items()} == {
        "F1_COMPACT_NEUTRAL": 26, "F2_COMPACT_NEUTRAL_TOX": 34, "F3_TRANSFER_NEUTRAL": 141, "F4_KERNEL_PUBLIC_SAFE": 44,
    }
    for rep, rec in feat["representations"].items():
        assert set(rec["feature_metadata"]) == set(rec["columns"]), rep
        for c, meta in rec["feature_metadata"].items():
            for field in ("source_table", "source_columns", "temporal_eligibility", "semantic_type", "missingness_handling", "availability", "treatment_neutral", "difference_from_historical_implementation", "public_source_methodological_correspondence"):
                assert meta.get(field) not in (None, "", []), (rep, c, field)
            assert meta["treatment_neutral"] is True
    assert len(feat["nominal_categorical_columns"]) == 15
    obs = _load("m32b_owner_runtime_observation.json")
    assert obs["status"] == "PASS" and obs["all_checks_passed"] is True
    assert obs["compatibility_classification"] == "OWNER_OBSERVED_IMPORT_COMPATIBILITY"
    assert obs["independently_verified_numerical_compatibility"] == "NOT_ESTABLISHED_FUTURE_REQUIRED"
    assert obs["deployment_numerical_parity_claimed"] is False
    assert obs["historical_runtime_profile_registry_preserved_byte_identical"] is True
    assert obs["owner_observed_runtime"]["catboost"] == "1.2.10"
    assert obs["owner_observed_runtime"]["lightgbm"] == "4.6.0"
    assert obs["owner_observed_runtime"]["cuda"] == "unavailable"
    assert obs["kaggle_install_dependencies"] == "must_remain_completely_empty"
    ref = _load("m32b_reference_verification.json")
    assert ref["status"] == "PASS" and ref["all_checks_passed"] is True
    assert ref["reconstructed_clean_primaries"]["REF_K06"] == pytest.approx(0.6537023243669238, abs=1e-10)
    assert ref["reconstructed_clean_primaries"]["REF_K05_P3"] == pytest.approx(0.6521840059161509, abs=1e-10)
    assert ref["primary_abs_diffs"] == {"REF_K05_P3": 0.0, "REF_K06": 0.0}
    assert max(ref["max_abs_fold_score_diff_vs_m30_report"].values()) <= 1e-10
    assert max(ref["max_abs_scenario_primary_diff_vs_m30_robustness_report"].values()) <= 1e-10
    assert ref["all_15_folds_complete"] is True and ref["all_45_states_verified"] is True
    assert ref["patient_and_fold_alignment_verified"] is True
    assert ref["transfer_proxy_primary"]["REF_K06"] == pytest.approx(0.6497268713828581, abs=1e-10)
    assert ref["worst_frozen_primary"]["REF_K06"]["minimum_primary"] == pytest.approx(0.6471900026119531, abs=1e-10)
    assert len(ref["fold_scores"]["REF_K06"]) == 15


def test_m32b_objective_integrity_and_numerical_verification_reports():
    cat = _load("m32b_catboost_objective_verification.json")
    assert cat["status"] == "PASS" and cat["all_checks_passed"] is True
    assert cat["synthetic_only_no_real_patient_data"] is True
    assert cat["worker_environment"]["python_version"] == "3.12.12"
    assert cat["worker_environment"]["catboost_module_version"] == "1.2.10"
    assert cat["worker_environment"]["catboost_distribution_version"] == "1.2.10"
    assert cat["worker_environment"]["task_type"] == "CPU"
    assert cat["checks"]["determinism_same_seed_max_abs_diff"] == 0.0
    assert cat["checks"]["row_order_inference_max_abs_diff"] == 0.0
    assert cat["checks"]["batch_composition_inference_max_abs_diff"] == 0.0
    assert cat["checks"]["catboost_info_directory_absent"] is True
    assert cat["checks"]["hazard_checks"]["censored_partial_second_interval_only_first_negative"] is True
    assert cat["checks"]["hazard_checks"]["event_after_last_boundary_all_event_free"] is True
    assert cat["checks"]["cox_risk_corr_true_risk"] > 0.3
    assert cat["checks"]["aft_negative_time_corr_true_risk"] > 0.2
    k = _load("m32b_kernel_objective_verification.json")
    assert k["status"] == "PASS" and k["all_checks_passed"] is True
    assert k["objective_gradient_checks"]["gradients_pass_tolerance_1e_5"] is True
    assert k["objective_gradient_checks"]["cox_finite_difference_max_abs_error"] <= 1e-5
    assert k["objective_gradient_checks"]["pairwise_finite_difference_max_abs_error"] <= 1e-5
    assert k["basis_checks"]["reconstruction_max_abs_diff"] <= 1e-6
    assert k["basis_checks"]["out_of_sample_centering_max_abs_diff"] <= 1e-10
    assert k["basis_checks"]["threshold_equals_max_times_1e7"] is True
    assert k["preprocessing_checks"]["public_vs_m16_train_max_abs_diff"] > 0.01
    inner = _load("m32b_inner_crossfit_integrity.json")
    assert inner["status"] == "PASS" and inner["all_checks_passed"] is True
    assert inner["components_checked"] == 10 and inner["folds_checked"] == 15
    assert inner["outer_fold_isolation_verified"] is True
    assert inner["self_target_exposure_prevented"] is True
    assert inner["confirmation_partition_excluded"] is True
    assert set(inner["component_summary"]) == set(RAW_COMPONENT_IDS)
    for cid, rec in inner["component_summary"].items():
        assert rec["fold_count"] == 15 and rec["inner_fold_records"] == 45
        assert rec["all_alignment_stats_finite"] is True and rec["all_preprocessors_fitted_fold_local"] is True
    num = inner["independent_numerical_verification"]
    assert num["status"] == "PASS" and num["all_checks_passed"] is True
    assert num["fold_score_cells_checked"] == 45 * 16 * 15
    assert num["max_abs_fold_c_diff_vs_reported"] <= 1e-12
    assert num["max_abs_bootstrap_field_diff_vs_reported"] <= 1e-9
    assert num["independent_bootstrap_valid_replicates"] == 2000
    assert num["failures"] == []


def test_m32b_cv_paired_consistency_csv_and_categorical_handling():
    cv = _load("m32b_cv_results.json")
    rows = cv["rows"]
    assert len(rows) == 16 and [r["candidate_id"] for r in rows] == list(PANEL_IDS)
    by = {r["candidate_id"]: r for r in rows}
    assert by["REF_K06"]["clean_primary"] == pytest.approx(0.6537023243669238, abs=1e-10)
    assert by["REF_K05_P3"]["clean_primary"] == pytest.approx(0.6521840059161509, abs=1e-10)
    # Negative primary results consistent with final status.
    assert by["K06_CB_KERNEL_COMPLEMENT"]["clean_primary"] == pytest.approx(0.652863490922, abs=1e-9)
    assert by["K06_CB_KERNEL_COMPLEMENT"]["vs_REF_K06"]["observed_primary_delta"] < 0.0
    assert by["INDEPENDENT_CB_KERNEL"]["clean_primary"] == pytest.approx(0.643379207125, abs=1e-9)
    assert by["CB_COX_NUMERIC"]["clean_primary"] == pytest.approx(0.634774176394, abs=1e-9)
    assert by["CB_COX_CATEGORICAL"]["clean_primary"] == pytest.approx(0.635671602377, abs=1e-9)
    assert by["CTRL_XGB_MATCHED"]["clean_primary"] == pytest.approx(0.639281639320, abs=1e-9)
    assert by["CB_DISCRETE_HAZARD"]["clean_primary"] == pytest.approx(0.618971635171, abs=1e-9)
    # CSV 16 rows, header and consistent reference/control route fields.
    lines = (REPORTS / "m32b_candidate_comparison.csv").read_text(encoding="utf-8").strip().splitlines()
    assert len(lines) - 1 == 16
    csv_rows = list(csv.DictReader(lines))
    assert [r["Candidate"] for r in csv_rows] == list(PANEL_IDS)
    for r in csv_rows:
        rid = r["Candidate"]
        assert float(r["Clean C"]) == pytest.approx(by[rid]["clean_primary"], abs=1e-12)
        if rid in REFERENCE_IDS:
            assert r["Route A"] == "REFERENCE" and r["Route B"] == "REFERENCE" and r["Route C"] == "REFERENCE"
        elif rid in CONTROL_IDS:
            assert r["Route A"] == "CONTROL" and r["Route B"] == "CONTROL" and r["Route C"] == "CONTROL"
        else:
            assert r["Route A"] == "False" and r["Route B"] == "False" and r["Route C"] == "False"
    paired = _load("m32b_paired_comparisons.json")
    assert paired["bootstrap"]["replicates"] == 2000 and paired["bootstrap"]["seed"] == 3201
    assert paired["bootstrap"]["valid_replicates"] == 2000
    assert len(paired["comparisons"]) == 14 * 2
    matched_ids = {m["matched_id"] for m in paired["matched_comparisons"]}
    for req in (
        "catboost_categorical_vs_numeric_control", "catboost_cox_numeric_vs_xgboost_matched",
        "catboost_cox_categorical_vs_xgboost_matched", "kernel_poly3_vs_m16_control",
        "kernel_rbf_vs_m16_control", "kernel_additive_vs_m16_control",
        "cb_trio_vs_categorical_cox", "cb_trio_vs_aft", "cb_trio_vs_discrete_hazard",
        "kernel_composite_vs_poly3", "independent_vs_catboost_trio",
        "independent_vs_kernel_composite", "k06_complement_vs_REF_K06",
    ):
        assert req in matched_ids, req
    comp = _load("m32b_complementarity.json")
    assert len(comp["rows"]) == 14 and len(comp["candidate_correlation_disagreement_matrix"]) == 16
    cat = _load("m32b_categorical_handling.json")
    assert cat["matched_pair"] == ["CB_COX_CATEGORICAL", "CB_COX_NUMERIC"]
    assert cat["numeric_control_feature_width_range"] == [72, 74]
    assert cat["categorical_feature_width_range"] == [34, 34]
    assert len(cat["declared_nominal_columns"]) == 15
    assert cat["categorical_minus_numeric_clean_delta"] == pytest.approx(
        by["CB_COX_CATEGORICAL"]["clean_primary"] - by["CB_COX_NUMERIC"]["clean_primary"], abs=1e-12
    )
    assert cat["native_categorical_improved_clean_significantly"] is False
    # Robustness/transfer/family diagnostics consistency.
    rob = _load("m32b_robustness_results.json")
    tr = _load("m32b_transfer_proxy_results.json")
    fam = _load("m32b_family_diagnostics.json")
    assert rob["all_45_evaluated_states"][0] == "clean" and len(rob["all_45_evaluated_states"]) == 45
    for rid in PANEL_IDS:
        assert tr["rows"][rid]["mean_transfer_proxy_primary"] == pytest.approx(rob["row_summaries"][rid]["transfer_proxy_mean_primary"], abs=1e-12)
    assert len(fam["diagnostic_kernel_clean_c_index"]) == 5
    for did, rec in fam["diagnostic_kernel_clean_c_index"].items():
        assert rec["fold_count"] == 15
        assert 0.4 < rec["mean_over_15_folds"] < 0.7
    cons = _load("m32b_cross_report_consistency.json")
    assert cons["status"] == "PASS" and cons["all_checks_passed"] is True and cons["failures"] == []


def test_m32b_runtime_protected_privacy_and_no_patient_data():
    rt = _load("m32b_runtime_resources.json")
    assert rt["status"] == "PASS"
    assert rt["final_scientific_status"] == "M32B_NO_COMPETITIVE_CANDIDATE_IDENTIFIED"
    assert rt["cpu_only"] is True and rt["no_gpu"] is True
    assert rt["no_dependency_installation"] is True and rt["environment_modified"] is False
    assert rt["no_lightgbm_training"] is True
    assert rt["within_wall_budget"] is True
    assert rt["campaign_wall_seconds"] <= 7200
    assert rt["parent_rss_within_hard_limit"] is True and rt["worker_rss_within_hard_limit"] is True
    assert rt["measured_main_peak_rss_kib"] > 0 and rt["measured_worker_peak_rss_kib_max"] > 0
    assert rt["fold_stage_aggregate_seconds"]["catboost_worker_wall_sum"] > 0
    assert len(rt["fold_timings_seconds"]) == 15
    prot = _load("m32b_protected_evidence.json")
    assert prot["status"] == "PASS" and prot["all_checks_passed"] is True and prot["failures"] == []
    assert prot["raw_csv_count"] == 19 and prot["raw_csv_unchanged"] is True
    assert prot["private_m9_4b_artifacts_verified_hash_only"] == 4 and prot["private_m9_4b_contents_parsed"] is False
    assert prot["third_party_notebooks_unchanged"] is True and prot["third_party_notebooks_executed_or_committed"] is False
    assert prot["local_external_checkpoint_assets_unchanged"] is True
    assert prot["local_external_assets_deserialized_or_downloaded"] is False
    assert prot["historical_runtime_profile_registry_preserved_byte_identical"] is True
    assert prot["root_submission_csv_absent"] is True
    assert prot["privacy_scan_standalone_16hex_clean"] is True
    assert prot["privacy_hits"] == [] and prot["protected_marker_hits"] == []
    assert prot["reports_scanned"] == len(REPORT_PATHS) - 1
    pat = re.compile(r"(?<![0-9A-Za-z._-])[0-9a-f]{16}(?![0-9A-Za-z._-])")
    for rel in REPORT_PATHS:
        text = (ROOT / rel).read_text(encoding="utf-8")
        assert pat.search(text) is None, rel
        assert '"USUBJID"' not in text, rel
    assert not (ROOT / "submission.csv").exists()
    # No patient-level artifacts under reports or src.
    assert list((ROOT / "reports").glob("m32b_*.npz")) == []
    assert list((ROOT / "reports").glob("m32b_*.npy")) == []
    assert list((ROOT / "reports").glob("m32b_*.json")) and all(
        p.stat().st_size < 10 * 1024 * 1024 for p in (ROOT / "reports").glob("m32b_*.json")
    )

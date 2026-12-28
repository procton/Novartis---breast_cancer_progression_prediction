from __future__ import annotations

import csv
import json
import re
from pathlib import Path

from novartis_pfs.deployment.k03_pipeline import sha256_file

REPO_ROOT = Path(__file__).resolve().parents[1]
REPORTS = REPO_ROOT / "reports"


def _load(name: str) -> dict:
    return json.loads((REPORTS / name).read_text(encoding="utf-8"))


def test_k05_full_data_refit_manifest_and_determinism() -> None:
    manifest = _load("k05_training_manifest.json")
    assert manifest["status"] == "COMPLETE"
    assert manifest["candidate_id"] == "K05_ENHANCED_THREE_FAMILY_V4_N07"
    assert manifest["config_sha256"] == "6f1fa38e37175896203fdaad7980d7af8c6eabb3fda83bfd8068131f6ffb6d75"
    assert manifest["scientific_definition_sha256"] == "81d670299a717daa9fa0ee981b3d018d46d9b77eccef60d5576f7fb31c936541"
    tp = manifest["training_population"]
    assert tp["total_patients"] == 1146 and tp["observed_events"] == 606 and tp["right_censored_observations"] == 540
    assert tp["study_type_counts"] == {"2": 1146}
    assert tp["training_membership_sha256"] == "628c7186afa80412528c37b7df4a93dc798d3eb03702c76aaa044646fa1f750f"
    assert tp["training_file_hashes_verified"] is True
    assert manifest["in_sample_concordance_computed"] is False
    assert manifest["historical_confirmation_not_independent"] is True
    comps = manifest["components"]
    assert comps["component_a_aft_ecog"]["raw_feature_count"] == 30
    assert comps["component_a_aft_ecog"]["encoded_feature_count"] == 39
    assert comps["component_a_aft_ecog"]["model_fingerprint"] == "7e75a2fe2a70cbdde216875f436da655c2a909d57eaa7b413728f96a69dd39d1"
    assert comps["component_a_aft_ecog"]["training_reference_fingerprint"] == "00092f708a3f056a97e14acf9a98d54507ac957150ce55df5bafc10a0f67005b"
    assert comps["component_a_aft_ecog"]["training_reference_size"] == 1146
    assert comps["component_b_xgbcox_burden_ecog"]["raw_feature_count"] == 38
    assert comps["component_b_xgbcox_burden_ecog"]["encoded_feature_count"] == 47
    assert comps["component_b_xgbcox_burden_ecog"]["model_fingerprint"] == "3038b90e05d3c0bb89896ec90358f73405d75651e8e06ad3cc81f8bfb25101d5"
    assert comps["component_b_xgbcox_burden_ecog"]["training_reference_fingerprint"] == "c180643bb124438d37b6b211a7eb9d67a6b74f7aefa65abf06d363bff0ff025e"
    c7 = comps["component_c_projected_pairwise_rank"]
    assert c7["raw_feature_count"] == 146 and c7["encoded_feature_count"] == 150
    assert c7["normalization_mode"] == "none_raw_c7_risk_score"
    assert c7["training_reference_fingerprint"] is None and c7["training_reference_size"] is None
    assert c7["projection_fingerprint"] == "e274689b82a1f3b8e1e941481f9e86bec73f28c435c469a744fe0ca683eec262"
    assert c7["coefficient_fingerprint"] == "a3fe631906df05d244e618588aae3c90ee21c1855e6c0291685eb8637aedea15"
    assert c7["model_fingerprint"] == c7["coefficient_fingerprint"]
    assert c7["solver_diagnostics"]["convergence_status"] == "converged"
    assert c7["solver_diagnostics"]["iterations"] == 16
    assert abs(c7["solver_diagnostics"]["objective_value"] - 0.6268911956950838) < 1e-15
    assert c7["solver_diagnostics"]["projection_rank_x"] == 150
    assert c7["solver_diagnostics"]["projection_rank_z"] == 40
    assert c7["solver_diagnostics"]["projection_rank_w"] == 165
    assert c7["solver_diagnostics"]["projection_B_shape"] == [150, 59]
    assert comps["component_a_aft_ecog"]["solver_diagnostics"]["num_boost_round"] == 100
    assert comps["component_b_xgbcox_burden_ecog"]["solver_diagnostics"]["num_boost_round"] == 100
    assert manifest["fit_wall_seconds_by_component"]["total_fit"] > 0
    assert manifest["peak_rss_kib_process"] > 0
    det = _load("k05_deterministic_reproduction.json")
    assert det["status"] == "PASS" and det["all_checks_passed"] is True
    assert det["all_fingerprints_exact_equal"] is True
    assert all(v.get("exact_equal") is True for v in det["array_comparison"].values())
    assert all(v.get("ranks_identical", True) is True for v in det["array_comparison"].values())
    refit = _load("k05_full_data_refit.json")
    assert refit["status"] == "PASS"
    assert refit["candidate_id"] == "K05_ENHANCED_THREE_FAMILY_V4_N07"
    support = refit["feature_support_changes_vs_development"]
    assert support["component_a_aft_ecog"]["encoded_added"] == [] and support["component_a_aft_ecog"]["encoded_dropped"] == []
    assert support["component_b_xgbcox_burden_ecog"]["encoded_added"] == [] and support["component_b_xgbcox_burden_ecog"]["encoded_dropped"] == []
    c_sup = support["component_c_projected_pairwise_rank"]
    assert c_sup["encoded_added"] == ["stage_initial_baseline_gap__missing"]
    assert c_sup["encoded_dropped"] == ["priormed_recorded_class_count", "vs_pulse_pressure_latest"]
    assert c_sup["net_encoded_count_change"] == -1
    assert c_sup["raw_feature_columns_identical"] is True
    scale = refit["component_c_raw_scale_stability_full_vs_development"]
    assert scale["full_coefficient_l2_norm"] > 0 and scale["sd_ratio_full_over_dev"] > 0.9
    assert "no clipping" in scale["scale_review_note"].lower()
    assert refit["measured_resources"]["full_refit_run1_peak_rss_kib"] < 2 * 1024 * 1024


def test_k05_native_runtime_and_cross_environment_parity_reports() -> None:
    prof = _load("k05_native_runtime_profile.json")
    assert prof["status"] == "PASS" and prof["all_checks_passed"] is True
    assert set(prof["supported_runtime_profile_ids"]) == {
        "kaggle-native-python313-numpy213-pandas233-scipy1181-xgboost350-cpu-v1",
        "kaggle-native-python313-numpy213-pandas233-scipy1163-xgboost341-cpu-v1",
    }
    assert len(prof["profile_results"]) == 2
    for name, item in prof["profile_results"].items():
        assert item["k05_compatible"] is True
        assert item["verification_status"] == "PASS"
        assert item["required_api_checks_passed"] is True and item["cpu_execution_verified"] is True
        assert item["notebook_all_runtime_api_checks_passed"] is True
        assert item["cross_runtime_parity_status"] == "PASS"
        assert item["local_notebook_same_runtime_parity_status"] == "PASS"
        assert set(item["module_paths"]) == {"numpy", "pandas", "scipy", "xgboost"}
    cross = _load("k05_cross_environment_parity.json")
    assert cross["status"] == "PASS" and cross["all_checks_passed"] is True
    assert cross["thresholds"]["max_abs_final_prediction_diff"] == 0.002
    assert cross["thresholds"]["within_cohort_spearman_min"] == 0.999
    assert cross["thresholds"]["fixed_before_results"] is True
    assert len(cross["environment_pairs"]) == 2
    for name, pair in cross["environment_pairs"].items():
        assert pair["status"] == "PASS"
        assert pair["native_runtime_verification_status"] == "PASS"
        tc = pair["training_contract_parity"]
        assert tc["all_required_exact_contracts_pass"] is True
        assert tc["training_membership_sha256_exact"] is True
        assert tc["training_counts_exact"] is True
        for cid, cc in tc["component_contracts"].items():
            assert cc["raw_feature_columns_exact"] is True
            assert cc["raw_feature_ordering_exact"] is True
            assert cc["raw_missingness_mask_sha256_exact"] is True
            assert cc["hyperparameters_model_params_exact"] is True
        assert pair["c7_numerical_rank_comparison"]["rank_equal"] is True
        assert pair["c7_coefficient_max_abs_diff"] <= 1e-9
        assert pair["c7_projection_matrix_max_abs_diff"] <= 1e-9
        assert pair["all_fixture_thresholds_pass"] is True
        assert pair["max_final_prediction_abs_diff_observed"] <= 0.002
        assert pair["min_evaluable_spearman_observed"] >= 0.999
        for fname, rec in pair["fixtures"].items():
            assert rec["thresholds_pass"] is True
            assert rec["finite_ref"] is True and rec["finite_native"] is True
            assert rec["ids_and_order_exact"] is True
            assert rec["max_final_prediction_abs_diff"] <= 0.002
            if rec["spearman_evaluable"]:
                assert rec["within_cohort_spearman"] >= 0.999
    assert cross["environment_pairs"]["native_profile1_numpy213_scipy1181_xgboost350"]["c7_coefficient_max_abs_diff"] < 1e-9
    assert cross["environment_pairs"]["native_profile2_numpy213_scipy1163_xgboost341"]["fixtures"]["B_synthetic_37"]["max_final_prediction_abs_diff"] <= 0.002


def test_k05_local_notebook_parity_and_dynamic_inference_reports() -> None:
    local = _load("k05_local_notebook_parity.json")
    assert local["status"] == "PASS" and local["all_checks_passed"] is True
    assert local["same_runtime_tolerance_abs"] == 1e-12
    assert len(local["environment_results"]) == 2
    for env, res in local["environment_results"].items():
        assert res["status"] == "PASS" and res["failure_list"] == []
        assert res["fixture_count"] == 21
        for fname, rec in res["fixtures"].items():
            assert rec["pass"] is True, f"{env}:{fname}"
            if rec.get("expect_reject"):
                assert rec["local_status"] == "REJECTED" and rec["notebook_status"] == "REJECTED"
                assert rec["local_error_type"] == "K05TemporalIntegrityError"
                assert rec["notebook_error_type"] == "K05TemporalIntegrityError"
                assert rec["notebook_submission_absent_after_rejection"] is True
            else:
                assert rec["max_abs_prediction_diff"] <= 1e-12
                assert rec["ids_and_order_identical"] is True
                assert rec["components_and_feature_hashes_equal"] is True
                assert rec["ranks_and_ties_identical"] is True
                assert rec["notebook_clean_process"] is True
                assert rec["notebook_markers_all_present"] is True
                assert rec["submission_file_validation"]["valid"] is True
    dyn = _load("k05_dynamic_inference_validation.json")
    assert dyn["status"] == "PASS" and dyn["all_checks_passed"] is True
    assert len(dyn["fixtures_inventory"]) == 21
    inv = dyn["fixtures_inventory"]
    for required in (
        "A_placeholder_six", "B_synthetic_37", "C_structural_missingness_23", "D_rich_mixed_120",
        "E_toxicity_absent", "F_longitudinal_absent", "G_conservative_prior_timing",
        "H_shuffled_supplementary", "I_reversed_patient_order", "J_batch_1", "J_batch_5",
        "J_batch_11", "J_batch_37", "K_future_day100_longitudinal", "K_blank_longitudinal_day",
        "K_stageinitday_gt99", "K_future_priormed_start", "K_future_priorrad_start",
        "K_future_priorsur_start", "L_identifier_invariance", "M_extreme_c7_stress",
    ):
        assert required in inv, required
    for env, res in dyn["environment_results"].items():
        assert res["status"] == "PASS"
        assert res["all_notebook_processes_no_local_project_import"] is True
        checks = res["checks"]
        assert checks["H_shuffled_supplementary_vs_D_by_id_prediction_pass"] is True
        assert checks["I_reversed_patient_order_vs_D_by_id_prediction_pass"] is True
        assert checks["I_ids_and_input_order_identical"] is True
        for size in (1, 5, 11, 37):
            assert checks[f"J_batch_{size}_vs_D_by_id_prediction_pass"] is True
        assert checks["L_renamed_patient_prediction_matches_D_original"] is True
        assert checks["L_unrelated_companion_prediction_matches_D_source"] is True
        assert checks["toxicity_absent_finite"] is True
        assert checks["longitudinal_absent_finite"] is True
        assert checks["G_conservative_prior_finite"] is True
        assert checks["M_c7_outside_training_reference_range"] is True
        assert checks["M_predictions_finite"] is True
        assert checks["M_n07_arithmetic_exact_pass"] is True
        assert checks["M_no_clipping_or_bounding_pass"] is True
        assert checks["all_fixture_submission_validations_pass"] is True
        assert checks["all_adversarial_rejections_passed"] is True


def test_k05_runtime_resources_dependency_protected_and_readiness_reports() -> None:
    rt = _load("k05_runtime_resources.json")
    assert rt["status"] == "PASS" and rt["cpu_only"] is True
    assert rt["gpu_cuda_torch_tensorflow_used"] is False
    assert rt["new_dependencies_installed"] is False
    assert rt["memory_targets"]["observed_within_preferred_and_hard_limits"] is True
    assert rt["clean_process_notebook_execution"]["target_placeholder_execution_below_30_minutes"] is True
    assert rt["actual_kaggle_cloud_resources_measured"] is False
    assert rt["clean_process_notebook_execution"]["executions_total"] == 42
    dep = (REPORTS / "K05_offline_dependency_report.md").read_text(encoding="utf-8")
    assert "Status: **PASS**" in dep and "completely empty" in dep.lower()
    assert "wheelhouse" in dep.lower()
    prot = _load("k05_protected_evidence_audit.json")
    assert prot["status"] == "PASS" and prot["all_checks_passed"] is True
    assert prot["protected_tracked_files_changed"] == []
    assert prot["protected_tracked_files_missing"] == []
    assert prot["raw_csv_files_verified"] == 19 and prot["raw_csv_hashes_unchanged"] is True
    assert prot["private_m9_4b_artifacts_verified_hash_only"] == 4
    assert prot["private_m9_4b_contents_parsed"] is False
    assert prot["m23_private_checkpoints_verified"] == 15
    assert prot["m3_frozen_files_verified"] == 3
    assert prot["third_party_notebook_unchanged"] is True
    assert prot["repository_root_submission_csv_absent"] is True
    assert prot["hash_locked_readme_architecture_validation_unchanged"] is True
    assert prot["authorized_test_inventory_extension_files"] == []
    assert prot["authorized_test_inventory_extension_validation"] == {}
    gen = _load("k05_notebook_generation.json")
    assert gen["status"] == "PASS"
    assert gen["deterministic_regeneration_byte_identical"] is True
    assert gen["notebook_sha256"] == "d73237c883c1233f4fb5fc80daaff5d958c4dac6c523a28c89cd9c87a5976a45"
    assert gen["notebook_size_bytes"] == 608894
    assert gen["exported_authoritative_definition_count"] == 304
    assert gen["section_count"] == 15
    prov = _load("k05_notebook_provenance.json")
    assert sha256_file(REPORTS / "k05_notebook_provenance.json") == gen["provenance_sha256"]
    assert prov["notebook_sha256"] == gen["notebook_sha256"]
    ready = (REPORTS / "K05_experimental_calibration_readiness.md").read_text(encoding="utf-8")
    assert "K05_READY_FOR_MANUAL_KAGGLE_EXPERIMENTAL_CALIBRATION" in ready
    assert "/kaggle/input/competitions/novartis-breastcancer" in ready and "/kaggle/working/submission.csv" in ready
    assert "Install dependencies completely empty" in ready
    release = (REPORTS / "M25B_full_data_experimental_release.md").read_text(encoding="utf-8")
    assert "K05_READY_FOR_MANUAL_KAGGLE_EXPERIMENTAL_CALIBRATION" in release
    for marker in ("K05_NATIVE_RUNTIME_PASS", "K05_TRAINING_COMPLETE", "K05_INFERENCE_COMPLETE", "K05_SUBMISSION_VALIDATION_PASS"):
        assert marker in ready and marker in release
    # Historical explicit hashes.
    assert sha256_file(REPO_ROOT / "notebooks/k04_1a_native_runtime_ensemble.ipynb") == "322a1e5f46972e6c127c893bc10eaf7025aa7b5a8a1a56d206bab65f80ca55d7"
    assert sha256_file(REPO_ROOT / "configs/k04_1a_kaggle_native_runtime.json") == "552d618fe21d568776cade2e12de92ff4638ec5fa9be5777a0fe67fc7395b6bb"
    assert sha256_file(REPO_ROOT / "configs/k03_calibration.json") == "70aac62b4a7507f532947a57d4e9ef21f437fa6961eee663ba447368ba091ff4"

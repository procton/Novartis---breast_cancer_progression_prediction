from __future__ import annotations

import csv
import hashlib
import json
import re
from pathlib import Path

from novartis_pfs.deployment.k03_pipeline import sha256_file
from novartis_pfs.deployment.k06_notebook import build_k06_notebook, validate_readable_notebook_cells
from novartis_pfs.deployment.k06_pipeline import (
    K06_CATEGORICAL_T02_FIELDS,
    K06_COMPACT_NEUTRAL_COLUMNS,
    K06_CONFIG_FILE_SHA256,
    K06_DEVELOPMENT_PARITY_PRIMARY,
    K06_NOTEBOOK_PATH,
    K06_TRANSFER_T02_COLUMNS,
)
from novartis_pfs.governance.k06_artifacts import (
    K06_AUTHORIZED_EXACT,
    K06_AUTHORIZED_NOTEBOOK_PATH,
    K06_AUTHORIZED_REPORT_PATHS,
    K06_AUTHORIZED_SOURCE_FILES,
    verify_k06_deliverables,
)
from novartis_pfs.governance.release_registry import REGISTRY_PATH, load_release_registry, verify_release_registry
from novartis_pfs.m25r_2.protection import verify_protected_evidence

REPO_ROOT = Path(__file__).resolve().parents[1]
REPORTS = REPO_ROOT / "reports"
CONFIG_PATH = REPO_ROOT / "configs/k06_treatment_neutral_ensemble.json"


def _load(name: str) -> dict:
    return json.loads((REPORTS / name).read_text(encoding="utf-8"))


def test_k06_config_and_scientific_contract_evidence() -> None:
    cfg = json.loads(CONFIG_PATH.read_text(encoding="utf-8"))
    assert sha256_file(CONFIG_PATH) == K06_CONFIG_FILE_SHA256
    assert cfg["release_identifier"] == "K06_TREATMENT_NEUTRAL_THREE_FAMILY_ENSEMBLE"
    assert cfg["selected_research_candidate"] == "T02_COMPLETE_BASELINE_THERAPY_ABLATION"
    assert cfg["accepted_research_status"] == "M29_1_CORRECTED_MULTIPLE_CANDIDATES_IDENTIFIED"
    sc = _load("k06_scientific_contract.json")
    assert sc["release_identifier"] == cfg["release_identifier"]
    assert sc["config_file_sha256"] == K06_CONFIG_FILE_SHA256
    assert sc["scientific_definition_sha256"] == cfg["scientific_definition_sha256"]
    assert sc["reference_reconstruction_status"] == "PASS"
    assert sc["reference_reconstruction_primary"] == K06_DEVELOPMENT_PARITY_PRIMARY
    assert sc["reference_reconstruction_abs_diff"] == 0.0
    assert sc["training_manifest_status"] == "COMPLETE"
    assert sc["treatment_invariance_status"] == "PASS"
    assert sc["statistical_superiority_or_trial_performance_claimed"] is False
    assert sc["route_a"] == "PASS" and sc["route_b"] == "FAIL" and sc["route_c"] == "FAIL_INSUFFICIENT_TRANSFER_SUPPORT"
    assert sc["clean_and_transfer_bootstrap_intervals_include_zero"] is True
    assert sc["production_routing"] is False and sc["automatic_promotion"] is False
    assert sc["accepted_research_evidence"]["reference_clean_primary"] == 0.6521840059161509
    assert sc["accepted_research_evidence"]["selected_clean_primary"] == 0.6537023243669238
    assert sc["accepted_research_evidence"]["clean_delta_vs_reference"] == 0.001518318451
    assert sc["accepted_research_evidence"]["corrected_transfer_proxy_mean"] == 0.649726871383
    assert sc["accepted_research_evidence"]["corrected_transfer_proxy_delta"] == 0.001303301337


def test_k06_reference_reconstruction_training_manifest_and_feature_lineage() -> None:
    ref = _load("k06_reference_reconstruction.json")
    assert ref["status"] == "PASS" and ref["all_checks_passed"] is True and ref["failures"] == []
    assert ref["reconstructed_t02_clean_primary"] == K06_DEVELOPMENT_PARITY_PRIMARY
    assert ref["primary_abs_diff"] == 0.0
    assert ref["max_abs_clean_prediction_difference"] == 0.0
    assert ref["component_max_abs_differences"] == {"A0_norm": 0.0, "B2_norm": 0.0, "C7_T02_raw": 0.0}
    assert len(ref["fold_scores"]) == 15
    assert len(ref["per_fold"]) == 15
    assert ref["metadata_mismatch_count"] == 0
    assert ref["oracle"]["candidate_id"] == "T02_COMPLETE_BASELINE_THERAPY_ABLATION"
    assert ref["oracle"]["oracle_checkpoint_count"] == 15
    assert all(v is True for v in ref["feature_schema_checks"].values() if isinstance(v, bool))
    assert ref["scenario_dispatch_explicit_no_clean_fallback"] is True
    assert set(ref["sentinel_scenario_max_abs_prediction_differences"]) == {
        "K01_S_ECOG_DROPOUT", "S05d_longitudinal_absent", "M12C_S_TOXICITY_ABSENT",
        "S05e_prior_history_absent", "HO05_SIMPLIFIED_TRIAL_LIKE_DOCUMENTATION",
        "HO07_TOXICITY_LONGITUDINAL_REDUCTION", "T05_RARE_DETAIL_PRUNED", "S03_input_ablation",
    }
    assert all(v == 0.0 for v in ref["sentinel_scenario_max_abs_prediction_differences"].values())
    assert all(v == 15 for v in ref["sentinel_scenario_fold_checks"].values())
    dev_ref = ref["development_full_fit_reference"]
    assert dev_ref["development_membership_sha256"] == "f99c6515f5000e2e1153e25591063e1bb707816d609e7ea617552d9610cfa122"
    assert len(dev_ref["components"]) == 3

    tm = _load("k06_training_manifest.json")
    assert tm["status"] == "COMPLETE" and tm["all_checks_passed"] is True
    tp = tm["training_population"]
    assert tp["total_patients"] == 1146 and tp["observed_events"] == 606 and tp["right_censored_observations"] == 540
    assert tp["study_type_counts"] == {"2": 1146}
    assert tp["training_membership_sha256"] == "628c7186afa80412528c37b7df4a93dc798d3eb03702c76aaa044646fa1f750f"
    assert tp["training_file_hashes_verified"] is True
    assert len(tp["training_file_sha256_verified"]) == 9
    assert tp["in_sample_concordance_computed"] is False and tp["confirmation_rescored_or_evaluated"] is False
    assert tm["in_sample_concordance_computed"] is False and tm["historical_confirmation_not_independent"] is True
    comps = tm["components"]
    assert comps["component_a_aft_neutral"]["raw_feature_count"] == 26
    assert comps["component_b_xgbcox_burden_neutral"]["raw_feature_count"] == 34
    assert comps["component_c_projected_pairwise_rank_neutral"]["raw_feature_count"] == 141
    assert comps["component_c_projected_pairwise_rank_neutral"]["encoded_feature_count"] == 142
    assert comps["component_a_aft_neutral"]["encoded_feature_count"] == 35
    assert comps["component_b_xgbcox_burden_neutral"]["encoded_feature_count"] == 43
    assert comps["component_a_aft_neutral"]["training_reference_size"] == 1146
    assert comps["component_b_xgbcox_burden_neutral"]["training_reference_size"] == 1146
    assert comps["component_c_projected_pairwise_rank_neutral"]["training_reference_size"] is None
    assert comps["component_a_aft_neutral"]["normalization_mode"] == "training_reference_step_ecdf_midrank"
    assert comps["component_b_xgbcox_burden_neutral"]["normalization_mode"] == "training_reference_step_ecdf_midrank"
    assert comps["component_c_projected_pairwise_rank_neutral"]["normalization_mode"] == "none_raw_c7_risk_score"
    assert comps["component_a_aft_neutral"]["convergence_status"] == "completed_fixed_rounds"
    assert comps["component_b_xgbcox_burden_neutral"]["convergence_status"] == "completed_fixed_rounds"
    assert comps["component_c_projected_pairwise_rank_neutral"]["convergence_status"] == "converged"
    assert comps["component_c_projected_pairwise_rank_neutral"]["projection_B_shape"] is not None
    assert len(comps["component_c_projected_pairwise_rank_neutral"]["coefficient_names"]) == len(comps["component_c_projected_pairwise_rank_neutral"]["encoded_feature_columns"]) + comps["component_c_projected_pairwise_rank_neutral"]["projection_B_shape"][1]
    det = tm["deterministic_reproduction"]
    assert det["status"] == "PASS" and det["all_array_fingerprints_exact_equal"] is True and det["all_component_fingerprints_exact_equal"] is True
    assert all(v["exact_equal"] is True and v["max_abs_diff"] == 0.0 for v in det["array_comparison"].values())
    assert set(det["array_comparison"]) == {
        "A0__training_raw_predictions", "A0__training_reference_sorted",
        "B2__training_raw_predictions", "B2__training_reference_sorted",
        "C7__training_raw_predictions", "C7__projection_B", "C7__coefficient_array",
        "N07__training_final_predictions",
    }
    assert set(tm["feature_support_changes_vs_development_fitting"]) == set(comps)
    for cid, rec in tm["feature_support_changes_vs_development_fitting"].items():
        assert rec["raw_feature_columns_identical"] is True

    fl = _load("k06_feature_lineage.json")
    assert fl["feature_space_summary"]["component_a_aft_neutral"]["raw_feature_columns"] == list(K06_COMPACT_NEUTRAL_COLUMNS)
    assert fl["feature_space_summary"]["component_c_projected_pairwise_rank_neutral"]["categorical_field_names"] == list(K06_CATEGORICAL_T02_FIELDS)
    assert fl["feature_space_summary"]["component_c_projected_pairwise_rank_neutral"]["raw_feature_columns"] == list(K06_TRANSFER_T02_COLUMNS)
    inv = fl["feature_inclusion_inventory"]
    assert inv["excluded_baseline_therapy_direct_columns"] == ["therapy_class_serd", "therapy_class_nsai", "therapy_class_sai", "therapy_class_chemotherapy"]
    assert inv["excluded_baseline_therapy_derived_columns"] == ["therapy_class_count"]
    assert inv["excluded_categorical_family_T_columns"] == ["therapy_class_serd", "therapy_class_nsai", "therapy_class_sai", "therapy_class_chemotherapy"]
    assert set(inv["p3_excluded_linked_response_reason_features"]) == {
        "priormed_response_favorable", "priormed_response_progression",
        "priormed_response_stable", "priormed_reason_progression_induced",
    }
    treatment_tokens = {"THERAPY1", "THERAPY2", "THERAPY3", "THERAPY4", "THERAPY5", "therapy_class_serd", "therapy_class_nsai", "therapy_class_sai", "therapy_class_chemotherapy", "therapy_class_count"}
    for cid, rec in fl["feature_space_summary"].items():
        assert treatment_tokens.isdisjoint(rec["raw_feature_columns"])
        assert treatment_tokens.isdisjoint(rec["encoded_feature_columns"])
    contract = fl["temporal_and_leakage_contract"]
    assert contract["day_99_inclusive"] is True and contract["day_100_plus_rejected"] is True
    assert contract["explicit_future_prior_starts_rejected"] is True and contract["explicit_future_linked_ends_rejected"] is True
    assert contract["no_identifier_row_order_or_studytype_predictors"] is True


def test_k06_treatment_invariance_evidence() -> None:
    inv = _load("k06_treatment_invariance.json")
    assert inv["status"] == "PASS" and inv["all_checks_passed"] is True
    assert inv["training_and_inference_independence_verified"] is True
    assert inv["inference_modes_all_exact_pass"] is True and inv["training_modes_all_exact_pass"] is True
    expected_modes = {
        "therapy1_flip", "therapy2_flip", "therapy3_flip", "therapy4_flip", "therapy5_flip",
        "all_five_flipped", "multiple_simultaneously_active", "all_zero",
        "valid_missing_values", "coherent_treatment_tuple_permutation",
    }
    assert set(inv["inference_time_perturbation_modes"]) == expected_modes
    assert set(inv["training_time_controlled_full_refit_modes"]) == expected_modes
    for mode, rec in inv["inference_time_perturbation_modes"].items():
        assert rec["status"] == "PASS", mode
        assert rec["final_prediction_max_abs_diff"] == 0.0
        assert all(rec["frame_checks"].values()) and all(rec["prediction_checks"].values())
    for mode, rec in inv["training_time_controlled_full_refit_modes"].items():
        assert rec["status"] == "PASS", mode
        assert rec["final_training_n07_max_abs_diff"] == 0.0
        assert all(rec["frame_checks"].values())
        for comp in rec["component_state_checks"].values():
            assert all(comp.values())
    assert inv["baseline_structural_audit"]["status"] == "PASS"
    assert inv["baseline_inference_runtime_audit"]["status"] == "PASS"
    assert inv["baseline_inference_runtime_audit"]["inference_perturbation_max_abs_diff"] == 0.0
    assert inv["studytype_routing_or_dependence_absent"] is True
    assert inv["inference_fixture"]["patient_count"] == 37


def test_k06_native_runtime_cross_environment_and_local_notebook_parity() -> None:
    native = _load("k06_native_runtime_compatibility.json")
    assert native["status"] == "PASS" and native["all_checks_passed"] is True
    assert set(native["supported_runtime_profile_ids"]) == {
        "kaggle-native-python313-numpy213-pandas233-scipy1181-xgboost350-cpu-v1",
        "kaggle-native-python313-numpy213-pandas233-scipy1163-xgboost341-cpu-v1",
    }
    assert len(native["profile_results"]) == 2
    for name, item in native["profile_results"].items():
        assert item["k06_compatible"] is True
        assert item["verification_status"] == "PASS"
        assert item["required_api_checks_passed"] is True and item["cpu_execution_verified"] is True
        assert item["notebook_all_runtime_api_checks_passed"] is True
        assert item["cross_runtime_parity_status"] == "PASS"
        assert item["local_notebook_same_runtime_parity_status"] == "PASS"
        assert set(item["module_paths"]) == {"numpy", "pandas", "scipy", "xgboost"}
    cross = _load("k06_cross_environment_parity.json")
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
        assert tc["training_membership_sha256_exact"] is True and tc["training_counts_exact"] is True
        for cid, cc in tc["component_contracts"].items():
            assert cc["raw_feature_columns_exact"] is True and cc["raw_feature_columns_exact"] is True
            assert cc["encoded_feature_columns_exact"] is True
            assert cc["raw_missingness_mask_sha256_exact"] is True
            assert cc["preprocessor_fingerprint_exact"] is True
            assert cc["hyperparameters_model_params_exact"] is True
        assert pair["c7_numerical_rank_comparison"]["rank_equal"] is True
        assert pair["c7_coefficient_max_abs_diff"] <= 1e-9
        assert pair["c7_projection_matrix_max_abs_diff"] <= 1e-9
        assert pair["all_fixture_thresholds_pass"] is True
        assert pair["max_final_prediction_abs_diff_observed"] <= 0.002
        assert pair["min_evaluable_spearman_observed"] >= 0.999
        for fname, rec in pair["fixtures"].items():
            assert rec["thresholds_pass"] is True and rec["finite_ref"] is True and rec["finite_native"] is True
            assert rec["ids_and_order_exact"] is True
            assert rec["max_final_prediction_abs_diff"] <= 0.002
            if rec["spearman_evaluable"]:
                assert rec["within_cohort_spearman"] >= 0.999
    local = _load("k06_local_notebook_parity.json")
    assert local["status"] == "PASS" and local["all_checks_passed"] is True
    assert local["same_runtime_tolerance_abs"] == 1e-12
    assert len(local["environment_results"]) == 2
    dyn = local["dynamic_cohort_validation"]
    assert dyn["status"] == "PASS"
    inv = dyn["fixtures_inventory"]
    for required in (
        "A_placeholder_six", "B_synthetic_37", "C_structural_missingness_23",
        "D_all_supplementary_empty_23", "E_missing_optional_files_25", "F_single_patient_1",
        "G_dynamic_1000", "H_therapy5_active", "I_baseline_treatment_perturbation",
        "J_ecog_missing_conflict", "K_prior_medication_temporal_edges",
        "L_future_day100_longitudinal", "L_blank_longitudinal_day", "L_stageinitday_gt99",
        "L_future_priormed_start", "L_future_priorrad_start", "L_future_priorsur_start",
        "R_rich_mixed_120", "R_shuffled_supplementary", "R_reversed_patient_order",
        "R_batch_1", "R_batch_5", "R_batch_11", "R_batch_64",
    ):
        assert required in inv, required
    assert inv["G_dynamic_1000"]["n_rows"] == 1000
    assert len(local["environment_results"]["native_profile1_numpy213_scipy1181_xgboost350"]["fixtures"]) == len(inv)
    for env, res in local["environment_results"].items():
        assert res["status"] == "PASS" and res["failure_list"] == []
        assert res["fixture_count"] == len(inv)
        for fname, rec in res["fixtures"].items():
            assert rec["pass"] is True, f"{env}:{fname}"
            if rec.get("expect_reject"):
                assert rec["local_status"] == "REJECTED" and rec["notebook_status"] == "REJECTED"
                assert rec["local_error_type"] == "K06TemporalIntegrityError"
                assert rec["notebook_error_type"] == "K06TemporalIntegrityError"
                assert rec["notebook_submission_absent_after_rejection"] is True
            else:
                assert rec["max_abs_prediction_diff"] <= 1e-12
                assert rec["ids_and_order_identical"] is True
                assert rec["components_and_feature_hashes_equal"] is True
                assert rec["ranks_and_ties_identical"] is True
                assert rec["notebook_clean_process"] is True
                assert rec["notebook_markers_all_present"] is True
                assert rec["submission_file_validation"]["valid"] is True
    for env, res in dyn["environment_results"].items():
        assert res["status"] == "PASS"
        assert res["all_notebook_processes_no_local_project_import"] is True
        checks = res["checks"]
        assert checks["R_shuffled_supplementary_vs_R_by_id_prediction_pass"] is True
        assert checks["R_reversed_patient_order_vs_R_by_id_prediction_pass"] is True
        assert checks["R_reversed_ids_and_input_order_identical"] is True
        for size in (1, 5, 11, 64):
            assert checks[f"R_batch_{size}_vs_R_by_id_prediction_pass"] is True
        assert checks["H_therapy5_active_vs_B_by_id_prediction_pass"] is True
        assert checks["I_baseline_treatment_perturbation_vs_B_by_id_prediction_pass"] is True
        assert checks["H_therapy5_active_vs_B_by_id_prediction_max_abs_diff"] == 0.0
        assert checks["I_baseline_treatment_perturbation_vs_B_by_id_prediction_max_abs_diff"] == 0.0
        assert checks["all_supplementary_empty_finite"] is True
        assert checks["missing_optional_files_finite"] is True
        assert checks["ecog_missing_conflict_finite"] is True
        assert checks["prior_temporal_edges_finite"] is True
        assert checks["single_patient_finite"] is True and checks["single_patient_n"] == 1
        assert checks["dynamic_1000_finite"] is True and checks["dynamic_1000_n"] == 1000
        assert checks["n07_arithmetic_exact_pass"] is True
        assert checks["n07_arithmetic_max_abs_residual"] <= 1e-12
        assert checks["n07_no_clipping_or_second_normalization_pass"] is True
        assert checks["all_fixture_submission_validations_pass"] is True
        assert checks["all_adversarial_rejections_passed"] is True


def test_k06_notebook_provenance_runtime_resources_decision_and_governance() -> None:
    prov = _load("k06_notebook_provenance.json")
    nb_path = REPO_ROOT / K06_NOTEBOOK_PATH
    assert K06_NOTEBOOK_PATH == K06_AUTHORIZED_NOTEBOOK_PATH
    assert nb_path.is_file() and prov["notebook_path"] == K06_NOTEBOOK_PATH
    assert prov["notebook_sha256"] == sha256_file(nb_path)
    assert prov["notebook_size_bytes"] == nb_path.stat().st_size
    assert prov["notebook_size_bytes"] <= 900000 and prov["notebook_size_bytes"] <= 700000
    assert prov["notebook_size_within_limit"] is True and prov["notebook_size_below_preferred"] is True
    assert prov["status"] == "PASS"
    assert prov["schema_version"] == "k06-notebook-provenance-v1"
    assert prov["starting_repository_commit"] == "1177057df7ed6352ef1f5fabbfc2031da883ca1d"
    assert prov["candidate_id"] == "K06_TREATMENT_NEUTRAL_THREE_FAMILY_ENSEMBLE"
    assert prov["release_identifier"] == "K06_TREATMENT_NEUTRAL_THREE_FAMILY_ENSEMBLE"
    assert prov["selected_research_candidate"] == "T02_COMPLETE_BASELINE_THERAPY_ABLATION"
    assert prov["code_only"] is True and prov["notebook_has_outputs"] is False and prov["execution_counts_present"] is False
    assert prov["cell_counts"]["total"] >= 17 and prov["cell_counts"]["markdown"] >= 18 and prov["cell_counts"]["code"] >= 50
    assert len(prov["notebook_sections"]) == 17
    assert prov["source_provenance"]["source_definition_count"] > 300
    assert prov["source_provenance"]["source_file_count"] >= 20
    assert prov["source_payload_policy"]["notebook_cell_validation_scan"]["no_prohibited_source_mechanisms"] is True
    assert prov["embedded_data_policy"]["patient_identifiers_embedded"] is False
    assert prov["embedded_data_policy"]["fitted_models_embedded"] is False
    assert prov["deterministic_regeneration"]["deterministic_regeneration_byte_identical"] is True
    assert prov["deterministic_regeneration"]["deterministic_regeneration_source_definitions_identical"] is True
    notebook = json.loads(nb_path.read_text(encoding="utf-8"))
    cells = notebook["cells"]
    code_cells = [c for c in cells if c["cell_type"] == "code"]
    md_cells = [c for c in cells if c["cell_type"] == "markdown"]
    assert all(not c.get("outputs") and c.get("execution_count") is None for c in code_cells)
    scan = validate_readable_notebook_cells(cells)
    assert scan["no_prohibited_source_mechanisms"] is True
    assert scan["all_code_cells_compile"] is True
    assert scan["future_annotations_in_every_code_cell"] is True
    md_text = "\n".join("".join(c["source"]) for c in md_cells)
    for section in range(1, 18):
        assert f"## {section}. " in md_text
    code_text = "\n".join("".join(c["source"]) for c in code_cells)
    for token in (
        "DATA_ROOT", "INFERENCE_ROOT", "INFERENCE_SPLIT", "SUBMISSION_PATH",
        "K06_CONFIG", "K06_RUNTIME_VERIFICATION", "K06_TRAINING_ARTIFACT", "K06_INFERENCE_RESULT",
        "/kaggle/input/competitions/novartis-breastcancer", "/kaggle/working/submission.csv",
        "K06_RUNTIME_VERIFIED", "K06_TRAINING_COMPLETE", "K06_TREATMENT_NEUTRALITY_VERIFIED",
        "K06_INFERENCE_COMPLETE", "K06_SUBMISSION_VALIDATED", "K06_NOTEBOOK_EXECUTION_COMPLETE",
        "verify_k06_native_runtime", "fit_k06_training_artifact", "predict_k06_inference",
        "verify_k06_treatment_neutrality_runtime", "write_submission_csv", "validate_submission_file",
    ):
        assert token in code_text, token
    assert code_text.index("verify_k06_native_runtime(K06_LOADED_CONFIG)") < code_text.index("fit_k06_training_artifact(")
    assert code_text.index("fit_k06_training_artifact(") < code_text.index("predict_k06_inference(")
    # Source definitions and cell mapping verify against repository and notebook.
    cell_by_id = {c["id"]: (i, c) for i, c in enumerate(cells)}
    for entry in prov["source_definitions"]:
        src_path = REPO_ROOT / entry["source_file"]
        lines = src_path.read_text(encoding="utf-8").splitlines()
        snippet = "\n".join(lines[entry["source_line_start"] - 1 : entry["source_line_end"]])
        assert hashlib.sha256(snippet.encode()).hexdigest() == entry["source_definition_sha256"]
        assert hashlib.sha256(src_path.read_bytes()).hexdigest() == entry["source_file_sha256"]
        idx, cell = cell_by_id[entry["notebook_cell_id"]]
        assert idx == entry["notebook_cell_index"] and cell["cell_type"] == "code"
        assert snippet in "".join(cell["source"])
    # Directory listing of source files exact for K06.
    for rel in K06_AUTHORIZED_SOURCE_FILES:
        assert (REPO_ROOT / rel).is_file()
    # Deterministic regeneration into temp paths.
    tmp_nb = Path("/tmp/opencode") / "k06_regen_evidence.ipynb"
    tmp_prov = Path("/tmp/opencode") / "k06_regen_evidence_prov.json"
    tmp_nb.parent.mkdir(parents=True, exist_ok=True)
    regen = build_k06_notebook(repo_root=REPO_ROOT, config_path=CONFIG_PATH, notebook_path=tmp_nb, provenance_path=tmp_prov)
    assert tmp_nb.read_bytes() == nb_path.read_bytes()
    assert regen["notebook_sha256"] == prov["notebook_sha256"]
    assert json.loads(tmp_prov.read_text(encoding="utf-8"))["source_definitions"] == prov["source_definitions"]
    tmp_nb.unlink(missing_ok=True); tmp_prov.unlink(missing_ok=True)
    # No patient identifiers or local absolute paths in notebook/provenance/reports.
    ids = set()
    for name in ("data/train.csv", "data/test.csv"):
        with (REPO_ROOT / name).open(encoding="utf-8", newline="") as fh:
            for row in csv.DictReader(fh):
                ids.add(str(row["USUBJID"]))
    assert len(ids) == 1152
    for rel in (K06_NOTEBOOK_PATH, "reports/k06_notebook_provenance.json", *K06_AUTHORIZED_REPORT_PATHS):
        text = (REPO_ROOT / rel).read_text(encoding="utf-8")
        tokens = set(re.findall(r"(?<![0-9a-fA-F])[0-9a-f]{16}(?![0-9a-fA-F])", text))
        assert sorted(tokens & ids) == [], rel
        assert "/home/paogia" not in text, rel
    rt = _load("k06_runtime_resources.json")
    assert rt["status"] == "PASS" and rt["all_checks_passed"] is True
    assert rt["cpu_only"] is True and rt["gpu_cuda_torch_tensorflow_used"] is False
    assert rt["new_dependencies_installed"] is False and rt["runtime_install_commands_used"] is False
    assert rt["campaign_wall_seconds"] <= 3600 and rt["wall_budget_exceeded"] is False
    assert rt["peak_rss_gib_process"] < 2.0 and rt["memory_targets"]["observed_within_preferred_and_hard_limits"] is True
    assert rt["actual_kaggle_cloud_resources_measured"] is False
    assert rt["clean_process_notebook_execution"]["executions_total"] >= 24
    dec = _load("k06_release_decision.json")
    assert dec["final_release_status"] == "K06_READY_FOR_MANUAL_KAGGLE_EXECUTION"
    assert dec["all_checks_passed"] is True and all(dec["checks"].values())
    assert dec["automatic_promotion"] is False and dec["automatic_kaggle_execution"] is False and dec["automatic_kaggle_submission"] is False
    assert dec["production_routing_implemented"] is False
    assert dec["study_dependent_weights_or_calibration_implemented"] is False
    assert dec["next_milestone_started"] is False
    assert dec["historical_references_preserved"]["k05_immutable_historical_experimental_calibration"] is True
    md = _load("k06_release_decision.json")  # no-op to keep load usage
    ready = (REPORTS / "K06_treatment_neutral_release_readiness.md").read_text(encoding="utf-8")
    assert "K06_READY_FOR_MANUAL_KAGGLE_EXECUTION" in ready
    for marker in ("K06_RUNTIME_VERIFIED", "K06_TRAINING_COMPLETE", "K06_TREATMENT_NEUTRALITY_VERIFIED", "K06_INFERENCE_COMPLETE", "K06_SUBMISSION_VALIDATED"):
        assert marker in ready
    assert "/kaggle/input/competitions/novartis-breastcancer" in ready and "/kaggle/working/submission.csv" in ready
    assert "completely empty" in ready.lower()
    # Governance exact paths, release registry, protected evidence.
    ver = verify_k06_deliverables(REPO_ROOT, require_complete=True)
    assert ver["status"] == "PASS" and ver["all_checks_passed"] is True
    assert ver["verified_report_count"] == len(K06_AUTHORIZED_REPORT_PATHS)
    assert ver["registered_exact_count"] == len(K06_AUTHORIZED_EXACT)
    assert ver["privacy_scan_standalone_16hex_clean"] is True
    payload, registry_sha = load_release_registry(REPO_ROOT / REGISTRY_PATH)
    assert len(payload["entries"]) == 15
    registry = verify_release_registry(REPO_ROOT)
    assert registry["status"] == "PASS" and registry["all_checks_passed"] is True
    k06 = registry["entries"]["K06_TREATMENT_NEUTRAL_THREE_FAMILY_ENSEMBLE"]
    assert k06["relative_path"] == K06_NOTEBOOK_PATH
    assert k06["notebook_sha256"] == prov["notebook_sha256"]
    assert k06["size_bytes"] == prov["notebook_size_bytes"]
    assert k06["category"] == "CURRENT_CALIBRATION" and k06["tracked"] is True
    assert registry["k05_identity_verified"] is True
    assert registry["tracked_notebook_count"] == 12
    assert registry["counts_by_category"] == {
        "HISTORICAL_SUBMISSION": 6, "CURRENT_CALIBRATION": 2,
        "RESEARCH": 4, "THIRD_PARTY_REFERENCE": 3,
    }
    assert sha256_file(REPO_ROOT / "notebooks/releases/k05_enhanced_three_family_ensemble.ipynb") == "d73237c883c1233f4fb5fc80daaff5d958c4dac6c523a28c89cd9c87a5976a45"
    assert sha256_file(REPO_ROOT / "configs/k05_experimental_calibration.json") == "6f1fa38e37175896203fdaad7980d7af8c6eabb3fda83bfd8068131f6ffb6d75"
    assert not (REPO_ROOT / "submission.csv").exists()
    prot = verify_protected_evidence(REPO_ROOT, include_new_deliverables=True)
    assert prot["status"] == "PASS" and prot["all_checks_passed"] is True
    assert prot["raw_csv_files_verified"] == 19
    assert prot["private_m9_4b_artifacts_verified_hash_only"] == 4
    assert prot["third_party_notebook_unchanged"] is True
    assert prot["no_root_submission_csv"] is True

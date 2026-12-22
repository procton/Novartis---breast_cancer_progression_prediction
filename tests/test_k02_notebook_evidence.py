from __future__ import annotations

import ast
import csv
import hashlib
import json
import tempfile
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from novartis_pfs.deployment.k01_parity import write_synthetic_inference_fixture
from novartis_pfs.deployment.k02_notebook import (
    K02_NOTEBOOK_GENERATOR_VERSION,
    K02_NOTEBOOK_SCHEMA,
    K02_SOURCE_EXPORTER_VERSION,
    build_k02_notebook,
    execute_k02_notebook,
)
from novartis_pfs.deployment.k02_parity import (
    _verify_provenance_against_repo,
    run_k02_local_notebook_parity,
)
from novartis_pfs.deployment.k02_pipeline import load_k02_config, validate_submission_file
from novartis_pfs.deployment.k02_verification import (
    K01_MODEL_ID,
    K02_FIXED_LABEL,
    M6_NESTED_LABEL,
)
from novartis_pfs.modeling.contracts import verify_frozen_m3_framework

REPO_ROOT = Path(__file__).resolve().parents[1]
DATA_ROOT = REPO_ROOT / "data"
REPORTS = REPO_ROOT / "reports"
CONFIG_PATH = REPO_ROOT / "configs" / "k02_calibration.json"
M6_CONFIG_PATH = REPO_ROOT / "configs" / "m6_advanced_survival_modeling.json"
K01_CONFIG_PATH = REPO_ROOT / "configs" / "k01_calibration.json"
K01_NOTEBOOK_PATH = REPO_ROOT / "notebooks" / "k01_ecog_calibration.ipynb"
NOTEBOOK_PATH = REPO_ROOT / "notebooks" / "k02_xgb_aft_ecog.ipynb"
PROVENANCE_PATH = REPORTS / "k02_notebook_provenance.json"
PARITY_PATH = REPORTS / "k02_local_notebook_parity.json"
M3_CONFIG_PATH = REPO_ROOT / "configs" / "m3_validation.json"
M3_MANIFEST_PATH = REPORTS / "m3_fold_manifest.json"
K02_REPORT_FILES = (
    "k02_fixed_config_cv.json",
    "k02_robustness_results.json",
    "k02_notebook_provenance.json",
    "k02_local_notebook_parity.json",
    "K02_calibration_readiness.md",
    "K02_offline_dependency_report.md",
)
FROZEN_M6_CONFIG_SHA = "69b7df8bd98a82866846ae664f9ea5c03ced05565bfd209f985f1f39529bf3bb"
FROZEN_M3_MANIFEST_SHA = "a6828e4b6e7dd459703a67a914c08bbad2db87dccfc9e49697cecbaac672b210"
FROZEN_K01_NOTEBOOK_SHA = "7c64c497271d9f5069148ff85de5375b0e73bd85b48f90a8aabf408d9016f82f"
FROZEN_K01_CONFIG_SHA = "3c86388f0f9255187c39737cbbe47a77556acb8638ccf935d02916dc6ab5b950"


def _sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _load(name: str) -> dict:
    return json.loads((REPORTS / name).read_text(encoding="utf-8"))


def test_k02_fixed_config_cv_evidence() -> None:
    if not (DATA_ROOT / "train.csv").is_file():
        pytest.skip("local authorized competition data not present")
    cfg, cfg_sha = load_k02_config(CONFIG_PATH)
    fixed = _load("k02_fixed_config_cv.json")
    assert fixed["schema_version"] == "k02-fixed-config-cv-v1"
    assert fixed["starting_checkpoint"] == "3a44841ddb71db028fb52d0e19cbd43dce128482"
    assert fixed["k02_config_sha256"] == cfg_sha
    assert fixed["candidate_id"] == "C1_AFT_XGB_ECOG"
    assert fixed["locked_configuration_id"] == "aft_d2_eta0.05_n100"
    assert fixed["m6_parameter_verification"]["all_locked_parameters_match_m6"] is True
    assert fixed["m6_parameter_verification"]["offset_days_match"] is True
    locked = fixed["locked_configuration"]
    assert locked["feature_blocks"] == ["clinical_baseline", "ecog"]
    assert locked["raw_feature_count"] == 30
    assert locked["missingness_policy"] == "clinical_value_focused"
    assert locked["model_family"] == "xgboost_aft"
    assert locked["model_library"] == "xgboost-cpu"
    assert locked["model_library_version"] == "3.5.0"
    assert locked["objective"] == "survival:aft"
    assert locked["config_id"] == "aft_d2_eta0.05_n100"
    assert locked["negative_predictions_allowed"] is True
    assert locked["grid_search"] is False
    assert locked["early_stopping_used"] is False
    assert fixed["fixed_config_fold_count"] == 15
    assert fixed["fixed_config_all_folds_complete"] is True
    assert len(fixed["fixed_config_fold_results"]) == 15
    assert fixed["fixed_config_primary_c_index"] == pytest.approx(
        0.642866029254, abs=1e-12
    )
    assert fixed["fixed_config_primary_delta_vs_k01"] == pytest.approx(
        0.014299861909000011, abs=1e-12
    )
    assert fixed["fixed_config_primary_delta_vs_m6_nested"] == pytest.approx(
        0.002949049016999994, abs=1e-12
    )
    assert fixed["fixed_config_primary_delta_vs_m6_nested"] > 0.0
    assert fixed["fixed_config_pair_count_weighted_sensitivity"] == pytest.approx(
        0.642928362828, abs=1e-12
    )
    assert len(fixed["fixed_config_repeat_means"]) == 3
    for repeat in fixed["fixed_config_repeat_means"]:
        assert 0.6 < repeat["mean_outer_fold_c_index"] < 0.7
    for fold in fixed["fixed_config_fold_results"]:
        assert fold["model_id"] == K02_FIXED_LABEL
        assert fold["config_id"] == "aft_d2_eta0.05_n100"
        assert fold["objective"] == "survival:aft"
        assert fold["aft_loss_distribution"] == "normal"
        assert fold["aft_loss_distribution_scale"] == 1.0
        assert fold["num_boost_round"] == 100
        assert fold["booster_num_boosted_rounds"] == 100
        assert fold["convergence_status"] == "completed_fixed_rounds"
        assert fold["early_stopping_used"] is False
        assert fold["prediction_finite"] is True
        assert fold["warnings_count"] == 0
        assert fold["target_bounds"]["offset_days"] == 99.0
        assert fold["target_bounds"]["observed_lower_equals_upper_equals_tau"] is True
        assert fold["target_bounds"]["censored_lower_equals_tau"] is True
        assert fold["target_bounds"]["censored_upper_positive_inf"] is True
        assert fold["negative_prediction_count"] == fold["n_patients"]
        assert fold["model_params"] == {
            "max_depth": 2,
            "eta": 0.05,
            "min_child_weight": 5.0,
            "subsample": 0.8,
            "colsample_bytree": 0.8,
            "reg_lambda": 1.0,
            "reg_alpha": 0.0,
            "seed": 0,
            "nthread": 2,
        }
        assert len(fold["model_structure_sha256"]) == 64
    assert fixed["target_bound_verification"]["all_folds_verified"] is True
    k01 = fixed["k01_fixed_reference"]
    assert k01["verification_status"] == "PASS"
    assert k01["recomputed_primary"] == pytest.approx(0.6285661673447844, abs=1e-12)
    assert k01["abs_diff_from_locked"] <= 1e-12
    assert len(k01["recomputed_fold_results"]) == 15
    m6 = fixed["m6_nested_reference"]
    assert m6["m6_locked_selected_config_count"] == 10
    assert m6["observed_selected_config_count"] == 10
    assert m6["different_selected_config_count"] == 5
    assert m6["m6_selected_config_counts"] == {
        "aft_d2_eta0.05_n100": 10,
        "aft_d3_eta0.05_n120": 5,
    }
    assert m6["fixed_matches_m6_predictions_when_same_config"] is True
    assert m6["fixed_vs_m6_same_config_prediction_max_abs_diff"] == 0.0
    assert m6["fixed_vs_m6_other_config_prediction_max_abs_diff"] > 0.0
    assert m6["m6_nested_primary_c_index"] == pytest.approx(0.639916980237, abs=1e-9)
    assert m6["m6_reference_abs_diff"] <= 1e-9
    assert len(m6["m6_nested_fold_results"]) == 15
    pa = fixed["paired_fold_deltas"]
    assert pa["k02_fixed_minus_k01_fixed"]["mean_paired_fold_delta"] == pytest.approx(
        0.014299861909000011, abs=1e-12
    )
    assert pa["k02_fixed_minus_m6_nested"]["mean_paired_fold_delta"] > 0.0
    assert pa["m6_nested_minus_k01_fixed"]["mean_paired_fold_delta"] == pytest.approx(
        0.011350812892, abs=1e-9
    )
    boot = fixed["paired_bootstrap"]
    assert boot["bootstrap_replicates"] == 2000
    assert boot["valid_replicates"] == 2000
    assert boot["seed"] == 3201
    comparisons = {c["candidate"] + "|" + c["champion"]: c for c in boot["comparisons"]}
    k02_vs_k01 = comparisons[K02_FIXED_LABEL + "|" + K01_MODEL_ID]
    assert k02_vs_k01["observed_primary_delta"] == pytest.approx(
        0.014299861909000011, abs=1e-12
    )
    assert k02_vs_k01["bootstrap_delta_ci_95_low"] < k02_vs_k01["observed_primary_delta"]
    assert k02_vs_k01["bootstrap_delta_ci_95_high"] > k02_vs_k01["observed_primary_delta"]
    k02_vs_m6 = comparisons[K02_FIXED_LABEL + "|" + M6_NESTED_LABEL]
    assert k02_vs_m6["observed_primary_delta"] > 0.0
    assert k02_vs_m6["bootstrap_delta_ci_95_low"] > 0.0
    assert k02_vs_m6["bootstrap_delta_ci_95_high"] > k02_vs_m6["bootstrap_delta_ci_95_low"]
    assert (M6_NESTED_LABEL + "|" + K01_MODEL_ID) in comparisons
    readiness = fixed["fixed_configuration_readiness"]
    assert readiness["status"] == "PASS"
    assert readiness["clean_primary_greater_than_k01_reference"] is True
    assert readiness["no_invalid_predictions_or_failed_fits"] is True
    assert readiness["all_15_outer_folds_complete"] is True
    assert readiness["observed_improvement_over_k01"] > 0.010
    runtime = fixed["runtime_and_completion"]
    assert runtime["all_15_folds_complete"] is True
    assert runtime["invalid_prediction_count"] == 0
    assert runtime["failed_fit_count"] == 0
    assert runtime["bad_booster_round_count"] == 0
    assert runtime["prediction_finite_all_folds"] is True
    assert runtime["prediction_negative_allowed"] is True
    assert len(runtime["negative_prediction_counts_per_fold"]) == 15
    assert all(c > 0 for c in runtime["negative_prediction_counts_per_fold"])
    assert fixed["execution"]["patient_level_oof_committed"] is False


def test_k02_robustness_evidence_and_guardrails() -> None:
    if not (DATA_ROOT / "train.csv").is_file():
        pytest.skip("local authorized competition data not present")
    cfg, cfg_sha = load_k02_config(CONFIG_PATH)
    fixed = _load("k02_fixed_config_cv.json")
    rob = _load("k02_robustness_results.json")
    assert rob["schema_version"] == "k02-robustness-results-v1"
    assert rob["k02_config_sha256"] == cfg_sha
    assert rob["starting_checkpoint"] == "3a44841ddb71db028fb52d0e19cbd43dce128482"
    assert rob["model_ids"] == [K01_MODEL_ID, "K02_C1_AFT_XGB_ECOG_FIXED"]
    assert rob["scenarios_evaluated"] == cfg["robustness"]["scenarios_evaluated"]
    assert len(rob["scenarios_evaluated"]) == 13
    assert set(rob["scenarios_evaluated"]) == {
        "S01", "S02_75pct", "S02_50pct", "S04", "S05a_ecg_absent",
        "S05b_qol_absent", "S05c_ecg_and_qol_absent", "S05d_longitudinal_absent",
        "S05e_prior_history_absent", "S03_input_ablation",
        "K01_S_ECOG_DROPOUT", "K01_S_ECOG_BASELINE_ONLY", "K01_S_ECOG_FOLLOWUP_ONLY",
    }
    assert rob["scope"]["development_patients_only"] is True
    assert rob["scope"]["confirmation_partition_accessed_for_modeling_or_evaluation"] is False
    assert rob["scope"]["outcomes_unchanged_in_all_scenarios"] is True
    assert rob["scope"]["preprocessing_refit_on_stressed_validation"] is False
    for model_id in rob["model_ids"]:
        block = rob["stress_by_model"][model_id]
        assert len(block["scenarios"]) == 13
        for sid, scenario in block["scenarios"].items():
            assert scenario["fold_count"] == 15
            assert len(scenario["folds"]) == 15
            assert scenario["outcomes_unchanged"] is True
            assert scenario["preprocessing_refit_on_stress"] is False
            assert 0.5 < scenario["clean_primary_c_index"] < 0.75
            assert 0.5 < scenario["stressed_primary_c_index"] < 0.75
            if scenario["invariant_required"]:
                assert scenario["all_folds_predictions_identical_to_clean"] is True
    k02 = rob["stress_by_model"]["K02_C1_AFT_XGB_ECOG_FIXED"]
    k01 = rob["stress_by_model"][K01_MODEL_ID]
    assert k02["clean_primary_c_index"] == pytest.approx(
        fixed["fixed_config_primary_c_index"], abs=1e-12
    )
    assert k01["clean_primary_c_index"] == pytest.approx(0.6285661673447844, abs=1e-12)
    assert k02["worst_stress_primary"] == pytest.approx(0.6382273329686489, abs=1e-12)
    assert k02["worst_stress_scenario"] == "K01_S_ECOG_BASELINE_ONLY"
    assert k01["worst_stress_primary"] == pytest.approx(0.6209325704686913, abs=1e-12)
    assert k01["worst_stress_scenario"] == "K01_S_ECOG_BASELINE_ONLY"
    cross = rob["m6_k01_reference_crosscheck"]
    assert cross["all_scenario_stressed_primary_match_within_1e_8"] is True
    assert cross["clean_primary_match_within_1e_8"] is True
    assert cross["scenario_max_abs_diff"] <= 1e-12
    assert cross["m6_worst_stressed_primary"] == pytest.approx(0.6209325704686913, abs=1e-12)
    guard = rob["guardrails"]
    assert guard["status"] == "PASS"
    assert guard["clean_fixed_cv_improves_on_k01"] is True
    assert guard["k01_fixed_primary_reference"] == pytest.approx(0.628566167345, abs=1e-12)
    assert guard["k02_clean_primary"] == pytest.approx(
        fixed["fixed_config_primary_c_index"], abs=1e-12
    )
    assert guard["k01_clean_primary_recomputed"] == pytest.approx(
        0.6285661673447844, abs=1e-12
    )
    assert guard["worst_stress_not_below_k01_worst_reference"] is True
    assert guard["k01_worst_stressed_reference"] == pytest.approx(0.620932570469, abs=1e-12)
    assert guard["k01_worst_stressed_reference_exact_recomputed"] == pytest.approx(
        0.6209325704686913, abs=1e-12
    )
    assert guard["k02_worst_stressed_primary"] >= 0.620932570469
    assert guard["k02_worst_stressed_primary"] == pytest.approx(
        k02["worst_stress_primary"], abs=1e-12
    )
    assert guard["no_invalid_predictions_or_failed_fits"] is True
    assert guard["invalid_prediction_count"] == 0
    assert guard["failed_fit_count"] == 0
    assert guard["all_15_outer_folds_complete_all_scenarios"] is True
    assert guard["all_target_bounds_valid"] is True
    comps = rob["scenario_comparison_k02_vs_k01_fixed"]
    assert set(comps) == set(rob["scenarios_evaluated"])
    assert all(item["delta_k02_minus_k01_stressed"] > 0.0 for item in comps.values())
    trade = rob["scenario_tradeoff_investigation"]
    assert trade["adverse_scenarios_any_negative"] == []
    assert trade["materially_adverse_scenarios_below_threshold"] == []
    assert trade["worst_relative_delta"] > 0.0
    assert trade["threshold_delta_k02_minus_k01_stressed"] == -0.005
    for model_id in rob["model_ids"]:
        s03 = rob["S03"][model_id]
        assert s03["input_ablation_paired_delta"] == 0.0
        assert s03["all_folds_predictions_identical_to_clean"] is True
        assert s03["acquisition_sensitive_raw_features"] == []
        assert s03["acquisition_restricted"] is True
    assert rob["execution"]["wall_seconds"] > 0.0


def test_k02_notebook_readable_provenance_policy_and_deterministic_regeneration(
    tmp_path: Path,
) -> None:
    cfg, cfg_sha = load_k02_config(CONFIG_PATH)
    assert _sha(CONFIG_PATH) == cfg_sha
    assert _sha(K01_NOTEBOOK_PATH) == FROZEN_K01_NOTEBOOK_SHA
    assert _sha(K01_CONFIG_PATH) == FROZEN_K01_CONFIG_SHA
    assert _sha(M6_CONFIG_PATH) == FROZEN_M6_CONFIG_SHA
    assert _sha(M3_MANIFEST_PATH) == FROZEN_M3_MANIFEST_SHA
    # K01/M6 evidence and raw/M3 framework unchanged via local contract.
    contract, _bundle = verify_frozen_m3_framework(
        DATA_ROOT, M3_CONFIG_PATH, M3_MANIFEST_PATH
    )
    assert contract.m3_manifest_sha256 == FROZEN_M3_MANIFEST_SHA
    prov = _load("k02_notebook_provenance.json")
    assert prov["schema_version"] == K02_NOTEBOOK_SCHEMA == "k02-notebook-provenance-v2"
    assert prov["starting_repository_commit"] == "3a44841ddb71db028fb52d0e19cbd43dce128482"
    assert prov["starting_checkpoint"] == "3a44841ddb71db028fb52d0e19cbd43dce128482"
    assert prov["candidate_id"] == "C1_AFT_XGB_ECOG"
    assert prov["generator_version"] == K02_NOTEBOOK_GENERATOR_VERSION
    assert prov["source_exporter_version"] == K02_SOURCE_EXPORTER_VERSION
    assert prov["notebook_path"] == "notebooks/k02_xgb_aft_ecog.ipynb"
    assert prov["notebook_sha256"] == _sha(NOTEBOOK_PATH)
    assert prov["notebook_size_bytes"] == NOTEBOOK_PATH.stat().st_size
    assert prov["code_only"] is True and prov["notebook_has_outputs"] is False
    assert prov["execution_counts_present"] is False
    assert prov["locked_config_file_sha256"] == cfg_sha
    assert prov["m3_validation_config_sha256"] == _sha(M3_CONFIG_PATH)
    notebook = json.loads(NOTEBOOK_PATH.read_text(encoding="utf-8"))
    code_cells = [c for c in notebook["cells"] if c["cell_type"] == "code"]
    assert all(not c.get("outputs") for c in code_cells)
    assert all(c.get("execution_count") is None for c in code_cells)
    assert len(notebook["cells"]) >= 30
    sections = prov["notebook_sections"]
    assert len(sections) == 9
    assert [s["section"] for s in sections] == list(range(1, 10))
    all_md = "\n".join(
        "".join(c["source"]) for c in notebook["cells"] if c["cell_type"] == "markdown"
    )
    expected_titles = [
        "1. Configuration and imports",
        "2. Data loading and validation",
        "3. Feature engineering",
        "4. Frozen development partition reconstruction",
        "5. Fold-verified preprocessing",
        "6. XGBoost AFT model training",
        "7. Test inference",
        "8. Submission generation and validation",
        "9. Aggregate execution summary",
    ]
    for title in expected_titles:
        assert f"## {title}" in all_md
    scan = prov["source_payload_policy"]["notebook_cell_validation_scan"]
    assert scan["all_code_cells_compile"] is True
    assert scan["future_annotations_in_every_code_cell"] is True
    assert scan["plain_python_source_cells"] is True
    assert scan["local_project_import_nodes"] == []
    assert scan["forbidden_import_nodes"] == []
    assert scan["forbidden_dynamic_call_nodes"] == []
    assert scan["forbidden_text_pattern_hits"] == {}
    assert scan["all_section_headings_present"] is True
    assert scan["no_prohibited_source_mechanisms"] is True
    policy = prov["source_payload_policy"]
    assert policy["plain_readable_python_cells"] is True
    assert policy["base64_encoded_source_present"] is False
    assert policy["compressed_source_payloads_present"] is False
    assert policy["embedded_zip_modules_present"] is False
    assert policy["runtime_module_extraction_or_reconstruction"] is False
    assert policy["dynamic_exec_of_source_strings"] is False
    assert policy["obfuscated_python_present"] is False
    assert policy["runtime_imports_from_local_project_repository"] is False
    # No prohibited mechanisms or runtime install commands appear in notebook source.
    full_source = "\n".join("".join(c["source"]) for c in code_cells)
    for forbidden in ("base64", "zlib", "pip install", "wheelhouse", "exec(", "eval("):
        assert forbidden not in full_source.lower()
    # Direct imports of required libraries (no version checks/diagnostics section).
    import_cell = next(
        "".join(c["source"]) for c in code_cells if c.get("id") == "k02-s01-imports"
    )
    for import_line in (
        "import numpy as np",
        "import pandas as pd",
        "import scipy",
        "import xgboost as xgb",
    ):
        assert import_line in import_cell
    tree = ast.parse(import_cell)
    for node in ast.walk(tree):
        if isinstance(node, ast.Call) and isinstance(node.func, ast.Name):
            assert node.func.id not in {"__import__", "exec", "eval", "compile"}
    # Embedded config environment and AFT semantics.
    assert "K02_DATA_ROOT" in full_source and "K02_SUBMISSION_PATH" in full_source
    assert "/kaggle/input/competitions/novartis-breastcancer" in full_source
    assert "/kaggle/working/submission.csv" in full_source
    assert "negative" in full_source.lower()
    assert "PROGRESSDAY - 99" in full_source
    assert "survival:aft" in full_source
    # Provenance source integrity against repository and mapped cells.
    prov_check = _verify_provenance_against_repo(
        repo_root=REPO_ROOT, notebook_path=NOTEBOOK_PATH, provenance_path=PROVENANCE_PATH
    )
    assert prov_check["provenance_checks_passed"] is True
    assert prov_check["notebook_sha256_matches_file"] is True
    assert prov_check["source_file_hashes_match_repo"] is True
    assert prov_check["source_definition_hashes_match_repo"] is True
    assert prov_check["source_definitions_present_verbatim_in_mapped_cells"] is True
    assert prov_check["source_definition_cell_mappings_valid"] is True
    assert prov_check["readable_source_policy_scan_passed"] is True
    assert prov["source_provenance"]["source_file_count"] == 11
    assert prov["source_provenance"]["source_definition_count"] == len(
        prov["source_definitions"]
    )
    assert prov["source_provenance"]["source_definition_count"] > 150
    assert prov["source_provenance"]["starting_repository_commit"] == (
        "3a44841ddb71db028fb52d0e19cbd43dce128482"
    )
    # Embedded locked K02 config checksum matches; runtime dependency manifest.
    assert cfg_sha in full_source
    dep_manifest = prov["runtime_dependency_manifest"]
    assert dep_manifest["required_import_modules"] == [
        "numpy", "pandas", "scipy", "xgboost"
    ]
    assert dep_manifest["pinned_runtime_packages"] == [
        "numpy==2.5.5", "pandas==2.3.3", "scipy==1.18.1", "xgboost-cpu==3.5.0"
    ]
    assert dep_manifest["pinned_versions_reference"]["xgboost-cpu"] == "3.5.0"
    assert dep_manifest["configured_via_kaggle_install_dependencies"] is True
    assert dep_manifest["runtime_dependency_diagnostics_section_present"] is False
    assert dep_manifest["runtime_dependency_installation_commands_present"] is False
    assert dep_manifest["custom_dependency_bundles_supported"] is False
    assert dep_manifest["xgboost_cpu_backend"] is True
    assert dep_manifest["gpu_required"] is False
    for absent in ("lifelines", "autograd-gamma", "scikit-learn", "scikit-survival"):
        assert absent in dep_manifest["intentionally_absent"]
    # Deterministic regeneration matches committed bytes.
    regen_path = tmp_path / "regen_k02.ipynb"
    regen_prov = build_k02_notebook(
        repo_root=REPO_ROOT,
        config_path=CONFIG_PATH,
        notebook_path=regen_path,
        provenance_path=None,
    )
    assert _sha(regen_path) == _sha(NOTEBOOK_PATH) == regen_prov["notebook_sha256"]


def test_k02_local_notebook_parity_evidence() -> None:
    if not (DATA_ROOT / "train.csv").is_file():
        pytest.skip("local authorized competition data not present")
    cfg, cfg_sha = load_k02_config(CONFIG_PATH)
    parity = _load("k02_local_notebook_parity.json")
    assert parity["schema_version"] == "k02-local-notebook-parity-v1"
    assert parity["parity_status"] == "PASS"
    assert parity["notebook_path"] == "notebooks/k02_xgb_aft_ecog.ipynb"
    assert parity["notebook_sha256"] == _sha(NOTEBOOK_PATH)
    assert parity["new_notebook_provenance_sha256"] == _sha(PROVENANCE_PATH)
    assert parity["locked_config_file_sha256"] == cfg_sha
    assert parity["m3_validation_config_sha256"] == _sha(M3_CONFIG_PATH)
    prov_check = parity["new_notebook_provenance"]
    assert prov_check["provenance_checks_passed"] is True
    regen = parity["deterministic_regeneration"]
    assert regen["matches_committed_notebook"] is True
    assert regen["regenerated_notebook_sha256"] == _sha(NOTEBOOK_PATH)
    comp = parity["pairwise_comparisons"][
        "authoritative_local_vs_generated_k02_notebook"
    ]
    assert comp["pair_passes"] is True
    assert comp["tolerance"] == 1e-12
    membership = comp["training_membership"]
    assert membership["development_patients_left"] == 974
    assert membership["development_patients_right"] == 974
    assert membership["development_membership_sha256_equal"] is True
    assert membership["confirmation_patient_count_left"] == 172
    assert membership["confirmation_patient_count_right"] == 172
    assert membership["split_fingerprints_verified_left"] is True
    assert membership["split_fingerprints_verified_right"] is True
    bounds = comp["target_bound_parity"]
    assert bounds["target_bounds_equal"] is True
    assert bounds["target_bound_flags_ok"] is True
    assert bounds["time_offset_days_left"] == 99.0
    assert bounds["time_offset_days_right"] == 99.0
    assert bounds["left"]["observed_lower_equals_upper_equals_tau"] is True
    assert bounds["left"]["censored_lower_equals_tau"] is True
    assert bounds["left"]["censored_upper_positive_inf"] is True
    assert bounds["left"]["n_events"] == 515 and bounds["left"]["n_censored"] == 459
    fp = comp["feature_parity"]
    assert fp["raw_feature_names_order_equal"] is True
    assert fp["raw_missingness_masks_equal"] is True
    assert fp["raw_feature_values_max_abs_diff"] == 0.0
    assert fp["raw_feature_values_exact"] is True
    assert fp["encoded_feature_names_order_equal"] is True
    assert fp["encoded_missingness_masks_equal"] is True
    assert fp["encoded_feature_values_max_abs_diff"] == 0.0
    assert fp["encoded_feature_count_left"] == fp["encoded_feature_count_right"] == 39
    model = comp["model_parity"]
    assert model["model_family_left"] == model["model_family_right"] == "xgboost_aft"
    assert model["objective_left"] == model["objective_right"] == "survival:aft"
    assert model["config_parameters_equal"] is True
    assert model["model_params_equal"] is True
    assert model["booster_rounds_left"] == model["booster_rounds_right"] == 100
    assert model["booster_rounds_equal"] is True
    assert model["model_structure_sha256_equal"] is True
    assert model["convergence_status_left"] == model["convergence_status_right"] == (
        "completed_fixed_rounds"
    )
    assert model["early_stopping_used_left"] is False
    assert model["early_stopping_used_right"] is False
    pred = comp["prediction_parity"]
    assert pred["inference_row_count_left"] == pred["inference_row_count_right"] == 6
    assert pred["inference_feature_names_order_equal"] is True
    assert pred["inference_raw_values_max_abs_diff"] == 0.0
    assert pred["inference_raw_missingness_masks_equal"] is True
    assert pred["inference_encoded_feature_names_order_equal"] is True
    assert pred["inference_encoded_values_max_abs_diff"] == 0.0
    assert pred["prediction_max_abs_diff"] == 0.0
    assert pred["prediction_max_relative_diff"] == 0.0
    assert pred["prediction_rank_identical"] is True
    assert pred["prediction_rank_spearman"] == pytest.approx(1.0, abs=1e-12)
    assert pred["predictions_finite_numeric"] is True
    assert pred["predictions_may_be_negative"] is True
    assert pred["negative_prediction_count_left"] == 6
    assert pred["negative_prediction_count_right"] == 6
    sub = comp["submission_file_parity"]
    assert sub["row_count_left"] == sub["row_count_right"] == 6
    assert sub["id_order_equal"] is True
    assert sub["prediction_max_abs_diff"] == 0.0
    validations = parity["submission_validation"]
    for key in ("authoritative_local_pipeline", "generated_k02_notebook"):
        v = validations[key]
        assert v["row_count"] == 6
        assert v["ids_match_test"] is True
        assert v["predictions_may_be_negative"] is True
        assert v["predictions_negative_allowed"] is True
        assert v["predictions_finite_numeric"] is True
        assert v["file_utf8_valid"] is True
    synth = parity["synthetic_fixture_parity"]
    assert synth["n_rows"] == 37
    assert synth["all_pairs_pass"] is True
    assert all(synth["fixture_characteristics"].values())
    spair = synth["pairwise_comparisons"][
        "authoritative_local_vs_generated_k02_notebook"
    ]
    assert spair["pair_passes"] is True
    assert spair["row_count_left"] == spair["row_count_right"] == 37
    assert spair["ids_order_equal"] is True
    assert spair["file_id_order_equal"] is True
    assert spair["prediction_max_abs_diff"] == 0.0
    assert spair["prediction_rank_identical"] is True
    assert spair["file_prediction_max_abs_diff"] == 0.0
    assert spair["predictions_finite_numeric"] is True
    assert spair["negative_prediction_count_left"] == 37
    assert spair["negative_prediction_count_right"] == 37
    assert spair["left_submission_validation"]["predictions_may_be_negative"] is True
    assert spair["right_submission_validation"]["predictions_may_be_negative"] is True
    assert spair["right_submission_validation"]["row_order_matches_input"] is True
    assert synth["notebook_sample_submission_summary"]["row_count"] == 37
    assert synth["notebook_sample_submission_summary"]["validated"] is True
    assert parity["notebook_stdout_aggregate_only"]["stdout_contains_locked_candidate_id"] is True
    assert parity["notebook_stdout_aggregate_only"]["stdout_contains_patient_id_like_lines"] is False


def test_k02_notebook_actual_execution_dynamic_fixture_and_no_patient_ids(
    tmp_path: Path,
) -> None:
    if not (DATA_ROOT / "train.csv").is_file():
        pytest.skip("local authorized competition data not present")
    # Actual notebook execution on a 5-row dynamic fixture with negative predictions.
    fixture_root = tmp_path / "fixture"
    write_synthetic_inference_fixture(
        DATA_ROOT,
        fixture_root,
        n_rows=5,
        seed_tag="k02_nb_exec",
        mixed_studytpe=True,
        unseen_categories=True,
        missing_ecog_patients=True,
        include_sample_submission=True,
        extra_target_columns=True,
    )
    output = tmp_path / "submission.csv"
    ns, stdout = execute_k02_notebook(
        NOTEBOOK_PATH,
        env_overrides={
            "K02_DATA_ROOT": str(DATA_ROOT.resolve()),
            "K02_INFERENCE_ROOT": str(fixture_root.resolve()),
            "K02_INFERENCE_SPLIT": "test",
            "K02_SUBMISSION_PATH": str(output),
        },
    )
    result = ns["K02_RESULT"]
    summary = ns["_K02_SUMMARY"]
    test_ids = [
        str(x)
        for x in pd.read_csv(fixture_root / "test.csv", dtype=str)["USUBJID"]
    ]
    assert result.submission_path == output.as_posix()
    assert output.is_file()
    val = validate_submission_file(output, test_ids)
    assert val["row_count"] == 5
    assert val["ids_match_test"] is True
    assert val["predictions_may_be_negative"] is True
    assert val["file_utf8_valid"] is True
    frame = pd.read_csv(output, dtype={"USUBJID": str})
    assert frame["USUBJID"].tolist() == test_ids
    assert np.isfinite(frame["prediction"].to_numpy(dtype=float)).all()
    assert bool((frame["prediction"].to_numpy(dtype=float) < 0).any())
    assert summary["candidate_id"] == "C1_AFT_XGB_ECOG"
    assert summary["locked_configuration_id"] == "aft_d2_eta0.05_n100"
    assert summary["objective"] == "survival:aft"
    assert summary["booster_num_boost_round"] == 100
    assert summary["encoded_feature_count"] == 39
    assert summary["model_convergence_status"] == "completed_fixed_rounds"
    assert summary["negative_predictions_allowed"] is True
    assert summary["inference_predictions_finite_numeric"] is True
    assert summary["target_bounds"]["observed_lower_equals_upper_equals_tau"] is True
    # Stdout is aggregate-only; no patient identifiers or prediction rows printed.
    for pid in test_ids:
        assert pid not in stdout
    assert "K02_RESULT" not in stdout
    assert "data_root" in stdout or "candidate_id" in stdout
    # No patient identifiers in committed K02 notebook/report artifacts/docs.
    ids: set[str] = set()
    for filename in ("train.csv", "test.csv"):
        with (DATA_ROOT / filename).open(newline="", encoding="utf-8") as handle:
            reader = csv.reader(handle)
            next(reader)
            for row in reader:
                ids.add(row[0])
    assert len(ids) == 1152
    files = [NOTEBOOK_PATH, CONFIG_PATH, REPORTS / "k02_fixed_config_cv.json",
             REPORTS / "k02_robustness_results.json", REPORTS / "k02_notebook_provenance.json",
             REPORTS / "k02_local_notebook_parity.json"]
    for extra in ("K02_calibration_readiness.md", "K02_offline_dependency_report.md"):
        p = REPORTS / extra
        if p.is_file():
            files.append(p)
    for path in files:
        text = path.read_text(encoding="utf-8")
        assert not any(pid in text for pid in ids), path.name
    # K02 notebook/report does not embed raw records or precomputed predictions.
    notebook_text = NOTEBOOK_PATH.read_text(encoding="utf-8")
    assert "PROGRESSDAY" in notebook_text  # target definition text is expected
    assert "train.csv" in notebook_text
    assert not any(pid in notebook_text for pid in ids)

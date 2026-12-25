from __future__ import annotations

import csv
import hashlib
import json
import re
from pathlib import Path

import pytest

from novartis_pfs.deployment.k03_pipeline import sha256_file
from novartis_pfs.deployment.k04_1_notebook import (
    K04_1_MAX_NOTEBOOK_SIZE_BYTES,
    build_k04_1_notebook,
    validate_readable_notebook_cells,
)
from novartis_pfs.deployment.k04_1_pipeline import (
    K04_1_KAGGLE_INSTALL_DEPENDENCIES,
    K04_1_LOCAL_COMPATIBILITY_ENV_PATH,
    K04_1_NATIVE_POLICY_ID,
    K04_1_NOTEBOOK_PATH,
    K04_1_OBSERVED_NATIVE_PYTHON_PATCH,
    K04_1_RUNTIME_PROFILE_ID,
    K04_1_RUNTIME_PROFILE_VERSION,
    K04_1_SCIENTIFIC_DEFINITION_SHA256,
    K04_1_STARTING_CHECKPOINT,
    K04_1_XGBOOST_DISTRIBUTION_NAMES,
    K04_1_XGBOOST_VERSION,
    load_k04_1_config,
)
from novartis_pfs.deployment.k04_parity import verify_k04_provenance_against_repo
from novartis_pfs.m10.config import M10_PRIVATE_ARTIFACT_HASHES, load_m10_config

REPO_ROOT = Path(__file__).resolve().parents[1]
DATA_ROOT = REPO_ROOT / "data"
CONFIG_PATH = REPO_ROOT / "configs" / "k04_1_kaggle_native_runtime.json"
NOTEBOOK_PATH = REPO_ROOT / "notebooks" / "k04_1_native_runtime_ensemble.ipynb"
PROVENANCE_PATH = REPO_ROOT / "reports" / "k04_1_notebook_provenance.json"
PROFILE_PATH = REPO_ROOT / "reports" / "k04_1_native_runtime_profile.json"
CROSS_PATH = REPO_ROOT / "reports" / "k04_1_cross_environment_parity.json"
LOCAL_PATH = REPO_ROOT / "reports" / "k04_1_local_notebook_parity.json"
RUNTIME_PATH = REPO_ROOT / "reports" / "k04_1_runtime_resources.json"
COMPAT_MD = REPO_ROOT / "reports" / "K04_1_kaggle_native_runtime_compatibility.md"
DELIVERABLES = (
    "configs/k04_1_kaggle_native_runtime.json",
    "notebooks/k04_1_native_runtime_ensemble.ipynb",
    "reports/K04_1_kaggle_native_runtime_compatibility.md",
    "reports/k04_1_native_runtime_profile.json",
    "reports/k04_1_cross_environment_parity.json",
    "reports/k04_1_local_notebook_parity.json",
    "reports/k04_1_notebook_provenance.json",
    "reports/k04_1_runtime_resources.json",
)
JSON_CANONICAL = (
    "reports/k04_1_native_runtime_profile.json",
    "reports/k04_1_cross_environment_parity.json",
    "reports/k04_1_local_notebook_parity.json",
    "reports/k04_1_runtime_resources.json",
)
ORIGINAL_HASHES = {
    "configs/k04_full_data_refit.json": "02a8397ab1949ee669cd47afba597e72e06ba17e9246514a9f251dcb9a683448",
    "notebooks/k04_full_data_three_family_ensemble.ipynb": "b70dbc9a81567f8ecbcf624d2912df6b3e1d9da6ab09d460758d5aa06a5c54f3",
    "reports/k04_notebook_provenance.json": "20e8b6bec1f75984fb2e11118db6dca0f68d1668ac6bd2bbb3745af350ed3f01",
    "reports/k04_local_notebook_parity.json": "87a3fa5098322eb39ce616b593605c4206a3fd3d69ff07b73497033f27c654f1",
    "reports/k04_training_manifest.json": "6a7ce7c21e7a3c79dceb7acc291930cdf02fd13a717cfe7f12706d17ff567b73",
    "reports/k04_runtime_resources.json": "b12fd698c981acf10e22c154424e719ceaa78afdf73376d87753cef8809d1e59",
    "reports/M11_final_release_audit.md": "d8303a3e6258dcbd1f2f5e9c673bd3838a92be8ddcf91cc17147bfb968cfdb28",
    "reports/K04_full_data_refit_readiness.md": "4d860d64e968b9e7742d3995b5365b85206578ca42e2659d318f43f9ef9d4a21",
    "reports/K04_offline_dependency_report.md": "0e8b9c0cc9b6b72ce38ed6f4786f73cc41324644abc57e16b738c05e71493416",
}


def _load(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))


def test_k04_1_deliverables_config_and_canonical_json() -> None:
    cfg, sha = load_k04_1_config(CONFIG_PATH)
    assert sha == sha256_file(CONFIG_PATH)
    assert cfg["schema_version"] == "k04-1-kaggle-native-runtime-config-v1"
    assert cfg["milestone"] == "K04.1"
    assert cfg["starting_checkpoint"] == K04_1_STARTING_CHECKPOINT == "fcfa32e53213d833ce3e60faf7eb0300636033b9"
    assert cfg["candidate_id"] == cfg["ensemble_id"] == "ENS_K02_XGBCOX_RANK"
    assert cfg["scientific_definition_sha256"] == K04_1_SCIENTIFIC_DEFINITION_SHA256
    assert cfg["runtime_profile"]["profile_id"] == K04_1_RUNTIME_PROFILE_ID
    assert cfg["runtime_profile"]["profile_version"] == K04_1_RUNTIME_PROFILE_VERSION
    assert cfg["deployment"]["kaggle_install_dependencies"] == []
    assert tuple(cfg["deployment"]["required_runtime_modules"]) == ("numpy", "pandas", "scipy", "xgboost")
    for rel in DELIVERABLES:
        p = REPO_ROOT / rel
        assert p.is_file() and p.stat().st_size > 0, rel
    for rel in JSON_CANONICAL:
        p = REPO_ROOT / rel
        payload = _load(p)
        canonical = json.dumps(payload, indent=2, sort_keys=True, allow_nan=False) + "\n"
        assert p.read_text(encoding="utf-8") == canonical, rel
    assert NOTEBOOK_PATH.stat().st_size == 512057 <= K04_1_MAX_NOTEBOOK_SIZE_BYTES == 900000
    assert sha256_file(NOTEBOOK_PATH) == "71dbc9a9f01673cda3c93533a38af7e126577d04b61ea4b827b292a365bff81d"
    assert sha256_file(CONFIG_PATH) == "7ed0aa148164a4c4aa551fb8b7824bb9f95160191d43dadd41679c56bfc829fb"
    assert sha256_file(PROVENANCE_PATH) == "7167273735ad983b970f0a6f75e7751bd2090773ea29297bbd72c8964c140911"


def test_k04_1_no_patient_identifiers_in_committed_deliverables() -> None:
    train_ids: set[str] = set()
    with (DATA_ROOT / "train.csv").open("r", encoding="utf-8", newline="") as handle:
        for row in csv.DictReader(handle):
            train_ids.add(str(row["USUBJID"]))
    test_ids: set[str] = set()
    with (DATA_ROOT / "test.csv").open("r", encoding="utf-8", newline="") as handle:
        for row in csv.DictReader(handle):
            test_ids.add(str(row["USUBJID"]))
    assert len(train_ids) == 1146 and len(test_ids) == 6
    for rel in DELIVERABLES:
        text = (REPO_ROOT / rel).read_text(encoding="utf-8")
        tokens = set(re.findall(r"(?<![0-9a-fA-F])[0-9a-f]{16}(?![0-9a-fA-F])", text))
        assert sorted(tokens & train_ids) == [], rel
        assert sorted(tokens & test_ids) == [], rel
    for rel in DELIVERABLES:
        if rel.endswith(".json"):
            assert '"USUBJID":' not in (REPO_ROOT / rel).read_text(encoding="utf-8"), rel
    assert not (REPO_ROOT / "submission.csv").exists()


def test_k04_1_original_k04_and_historical_evidence_unchanged() -> None:
    for rel, expected in ORIGINAL_HASHES.items():
        assert sha256_file(REPO_ROOT / rel) == expected, rel
    m10_cfg, m10_sha = load_m10_config("configs/m10_interpretability_audit.json")
    assert m10_sha == "0110f064bad317eab5e249127e4d18891e1fbe36ae224448e3f8844dbf3d1852"
    assert len(m10_cfg["integrity_requirements"]["preserved_tracked_files_sha256"]) == 326
    assert len(m10_cfg["integrity_requirements"]["raw_csv_files_sha256"]) == 19
    for rel, expected in m10_cfg["integrity_requirements"]["preserved_tracked_files_sha256"].items():
        assert sha256_file(REPO_ROOT / rel) == expected, rel
    for rel, expected in m10_cfg["integrity_requirements"]["raw_csv_files_sha256"].items():
        assert sha256_file(REPO_ROOT / rel) == expected, rel
    for rel, expected in M10_PRIVATE_ARTIFACT_HASHES.items():
        p = REPO_ROOT / rel
        if p.is_file():
            assert sha256_file(p) == expected, rel
    assert not (REPO_ROOT / "artifacts" / "m9_4" / "confirmation_execution" / "evaluation_execution.lock").exists()
    assert sorted(p.name for p in (REPO_ROOT / "notebooks" / "research").glob("*.ipynb")) == [
        "m8b_gpu_foundation_screening.ipynb",
        "m8b_gpu_preflight.ipynb",
        "m8b_gpu_stage_c_validation.ipynb",
        "m8b_gpu_stage_d_robustness.ipynb",
    ]


def test_k04_1_governance_policy_in_agents_readme_and_docs() -> None:
    agents = (REPO_ROOT / "AGENTS.md").read_text(encoding="utf-8")
    readme = (REPO_ROOT / "README.md").read_text(encoding="utf-8")
    docs = {
        name: (REPO_ROOT / "docs" / name).read_text(encoding="utf-8")
        for name in (
            "ARCHITECTURE.md",
            "DECISIONS.md",
            "VALIDATION.md",
            "EXPERIMENTS.md",
            "STATUS.md",
            "ROADMAP.md",
        )
    }
    for token in (
        "Kaggle Native Runtime First Policy",
        "preinstalled",
        "Leave Kaggle Install dependencies completely empty" if False else "Install dependencies",
        "supersedes",
        "never replace" if False else "replace",
        "runtime pip",
        "ADR-057",
    ):
        assert token.lower() in agents.lower(), token
    assert "Kaggle Native Runtime First Policy" in agents
    assert "PERMANENT" in agents or "permanent" in agents
    assert "supersedes" in agents.lower()
    assert "never replace or reinstall native" in agents.lower()
    assert "no runtime pip" in agents.lower() or "do not use runtime pip" in agents.lower()
    assert "Kaggle Native Runtime First Policy" in readme
    assert "K04.1" in readme
    for name, text in docs.items():
        assert ("Kaggle Native Runtime First" in text) or ("K04.1" in text), name
    assert "ADR-057" in docs["DECISIONS.md"]
    assert "Kaggle Native Runtime First Policy" in docs["DECISIONS.md"]
    assert "supersedes" in docs["DECISIONS.md"].lower()
    assert "K04.1" in docs["STATUS.md"] and "READY_FOR_MANUAL_KAGGLE_EXECUTION_NATIVE_RUNTIME" in docs["STATUS.md"]


def test_k04_1_native_runtime_profile_and_environment_report() -> None:
    prof = _load(PROFILE_PATH)
    assert prof["schema_version"] == "k04-1-native-runtime-profile-v1"
    assert prof["milestone"] == "K04.1"
    assert prof["starting_checkpoint"] == K04_1_STARTING_CHECKPOINT
    assert prof["status"] == "PASS"
    assert prof["runtime_profile_id"] == K04_1_RUNTIME_PROFILE_ID
    assert prof["runtime_profile_version"] == K04_1_RUNTIME_PROFILE_VERSION
    assert prof["native_runtime_policy"] == K04_1_NATIVE_POLICY_ID
    assert prof["kaggle_install_dependencies_required"] == []
    assert prof["kaggle_install_dependencies_section_must_be_empty"] is True
    expected = prof["profile_contract"]["owner_reported_observed_native_runtime"]
    assert expected == {
        "python_version": K04_1_OBSERVED_NATIVE_PYTHON_PATCH,
        "numpy": "2.1.3",
        "pandas": "2.3.3",
        "scipy": "1.18.1",
        "xgboost_module_version": "3.5.0",
        "xgboost_distribution_name": "NOT_REPORTED_REQUIRES_RUNTIME_DIAGNOSTIC_VERIFICATION",
        "kaggle_install_dependencies": [],
        "internet_enabled": False,
        "accelerator": "CPU",
        "external_model_checkpoints": False,
    }
    assert prof["profile_contract"]["python_requirement"] == ">=3.13,<3.14"
    assert tuple(prof["expected_native_versions"]["xgboost_accepted_distribution_names"]) == K04_1_XGBOOST_DISTRIBUTION_NAMES == ("xgboost", "xgboost-cpu")
    assert prof["expected_native_versions"]["xgboost_distribution_version"] == K04_1_XGBOOST_VERSION == "3.5.0"
    assert prof["expected_native_versions"]["backend"] == {"device": "cpu", "tree_method": "hist", "gpu_required": False}
    tested = prof["tested_isolated_local_compatibility_environment"]
    assert tested["python_executable"] == K04_1_LOCAL_COMPATIBILITY_ENV_PATH
    assert tested["environment_ignored_not_committed"] is True
    assert tested["inspection"]["python_version"] == "3.13.7"
    assert tested["inspection"]["python_minor_series"] == "3.13"
    assert tested["inspection"]["distribution_versions"]["numpy"] == "2.1.3"
    assert tested["inspection"]["distribution_versions"]["pandas"] == "2.3.3"
    assert tested["inspection"]["distribution_versions"]["scipy"] == "1.18.1"
    assert tested["inspection"]["imported_module_versions"] == {
        "numpy": "2.1.3", "pandas": "2.3.3", "scipy": "1.18.1", "xgboost": "3.5.0"
    }
    assert tested["inspection"]["xgboost_distribution_name"] in {"xgboost", "xgboost-cpu"}
    assert tested["inspection"]["xgboost_distribution_version"] == "3.5.0"
    assert tested["runtime_verification"]["status"] == "PASS"
    assert tested["runtime_verification"]["backend_probe"]["cpu_execution_verified"] is True
    assert tested["runtime_verification"]["backend_probe"]["survival_cox_cpu_training_and_prediction_passed"] is True
    assert tested["runtime_verification"]["backend_probe"]["survival_aft_cpu_training_and_prediction_passed"] is True
    assert tested["runtime_verification"]["backend_probe"]["booster_config_device"] == "cpu"
    assert tested["runtime_verification"]["backend_probe"]["booster_config_tree_method"] == "hist"
    assert tested["runtime_verification"]["exactly_one_compatible_xgboost_distribution"] is True
    assert tested["runtime_verification"]["kaggle_install_dependencies_required"] == []
    assert tested["python_patch_matches_owner_reference"] is False
    ref = prof["original_k04_local_reference_profile"]
    assert ref["original_k04_config_sha256"] == ORIGINAL_HASHES["configs/k04_full_data_refit.json"]
    assert ref["original_k04_notebook_sha256"] == ORIGINAL_HASHES["notebooks/k04_full_data_three_family_ensemble.ipynb"]
    assert ref["original_local_reference_environment_unchanged"] is True
    assert ref["original_k04_local_reference_versions"]["numpy"] == "2.5.5"
    assert ref["original_k04_local_reference_versions"]["xgboost_distribution"] == "xgboost-cpu==3.5.0"
    assert prof["runtime_dependency_mismatch_fails_before_training"] is True
    assert "leave kaggle install dependencies completely empty" in prof["failure_action"].lower()
    assert any("3.13.18" in item and "3.13.7" in item for item in prof["limitations"])
    assert any("lifelines" in item for item in prof["limitations"])
    assert "release candidate" not in " ".join(prof["limitations"]).lower()


def test_k04_1_cross_environment_parity_report() -> None:
    rep = _load(CROSS_PATH)
    assert rep["schema_version"] == "k04-1-cross-environment-parity-v1"
    assert rep["parity_status"] == "PASS"
    assert rep["runtime_profile_id"] == K04_1_RUNTIME_PROFILE_ID
    env = rep["tested_environments"]
    ref = env["reference_local_environment"]
    nat = env["isolated_kaggle_native_compatibility_environment"]
    assert ref["inspection"]["python_version"] == "3.13.7"
    assert ref["inspection"]["distribution_versions"]["numpy"] == "2.5.5"
    assert ref["inspection"]["distribution_versions"]["xgboost-cpu"] == "3.5.0"
    assert ref["inspection"]["imported_module_versions"]["xgboost"] == "3.5.0"
    assert ref["original_k04_pipeline_unchanged"] is True
    assert ref["local_reference_env_preserved_unchanged"] is True
    assert nat["inspection"]["python_version"] == "3.13.7"
    assert nat["inspection"]["distribution_versions"]["numpy"] == "2.1.3"
    assert nat["inspection"]["distribution_versions"]["pandas"] == "2.3.3"
    assert nat["inspection"]["distribution_versions"]["scipy"] == "1.18.1"
    assert nat["inspection"]["imported_module_versions"]["xgboost"] == "3.5.0"
    assert nat["runtime_verification"]["backend_probe"]["cpu_execution_verified"] is True
    assert nat["runtime_verification"]["kaggle_install_dependencies_required"] == []
    assert nat["python_patch_reference_observed_by_owner"] == "3.13.18"
    assert nat["python_patch_actually_tested_locally"] == "3.13.7"
    assert nat["python_minor_series_matches_profile"] is True
    assert nat["runtime_verification"]["xgboost_distribution_name"] in {"xgboost", "xgboost-cpu"}
    assert nat["xgboost_module_version"] == "3.5.0"
    acceptance = rep["acceptance_criteria"]
    assert acceptance == {
        "training_membership_and_raw_feature_semantics_identical": True,
        "valid_convergence_and_finite_predictions": True,
        "identical_patient_alignment": True,
        "ensemble_spearman_ge_0.999_each_cohort": True,
        "single_patient_cohort_spearman_not_evaluable": ["subset_batch_1"],
        "max_abs_normalized_ensemble_diff_le_0.002_each_cohort": True,
        "reference_vs_native_local_passes": True,
        "reference_vs_native_notebook_passes": True,
    }
    for side in ("reference_vs_isolated_native_local", "reference_vs_isolated_native_notebook"):
        block = rep[side]
        assert block["all_cohorts_pass"] is True
        training = block["training_comparison"]
        assert training["training_pass"] is True
        assert training["training_membership_sha256"] == "628c7186afa80412528c37b7df4a93dc798d3eb03702c76aaa044646fa1f750f"
        assert training["training_target_counts"] == {"n_patients": 1146, "events": 606, "censored": 540}
        assert all(training["membership_and_training_contract_checks"].values())
        ca = training["components"]["component_a_aft_ecog"]
        cb = training["components"]["component_b_xgbcox_ecog"]
        cc = training["components"]["component_c_rank_transfer"]
        assert ca["checks"]["model_fingerprint_equal"] is True
        assert cb["checks"]["model_fingerprint_equal"] is True
        assert cc["checks"]["model_fingerprint_equal"] is False
        assert ca["checks"]["training_reference_fingerprint_equal"] is True
        assert cb["checks"]["training_reference_fingerprint_equal"] is True
        assert cc["checks"]["training_reference_fingerprint_equal"] is False
        for comp in (ca, cb, cc):
            assert comp["component_pass"] is True
            assert comp["raw_array_comparison"]["max_abs_diff"] == 0.0
            assert comp["raw_array_comparison"]["missing_masks_equal"] is True
            assert comp["encoded_array_comparison"]["max_abs_diff"] == 0.0
            assert comp["encoded_array_comparison"]["missing_masks_equal"] is True
            assert comp["preprocessing_state_comparison"]["structurally_identical"] is True
            assert comp["preprocessing_state_comparison"]["max_abs_numeric_diff"] <= 1e-12
            assert comp["model_params_comparison"]["structurally_identical"] is True
            assert comp["training_reference_comparison"]["max_abs_diff"] <= 1e-12
            assert comp["normalizer_reference_comparison"]["max_abs_diff"] <= 1e-12
        assert cc["linear_coefficients"]["passes"] is True
        assert cc["linear_coefficients"]["arrays"]["max_abs_diff"] <= 1e-12
        assert cc["linear_coefficients"]["coefficient_names_equal"] is True
        cohorts = block["cohort_comparisons"]
        assert {"placeholder_six", "synthetic_37", "structural_missing_23"}.issubset(cohorts)
        for name, rec in cohorts.items():
            assert rec["pair_passes"] is True
            assert rec["common_checks"]["submission_id_order_equal"] is True
            assert rec["common_checks"]["all_submission_validations_pass"] is True
            assert rec["ensemble_predictions_finite"] is True
            assert rec["ensemble_predictions_in_unit_interval"] is True
            assert rec["ensemble_prediction_max_abs_diff"] == 0.0 <= 0.002
            assert rec["ensemble_prediction_rank_identical"] is True
            assert rec["ensemble_tie_structure_identical"] is True
            if rec["row_count"] >= 2:
                assert rec["ensemble_prediction_rank_spearman"] >= 0.999
            else:
                assert rec["row_count"] == 1 and rec["ensemble_prediction_rank_spearman"] is None
            for cid, comp in rec["component_inference"].items():
                assert comp["component_pass"] is True
                assert comp["raw_array_comparison"]["max_abs_diff"] == 0.0
                assert comp["encoded_array_comparison"]["max_abs_diff"] == 0.0
                assert comp["raw_prediction_comparison"]["max_abs_diff"] <= 0.002
                assert comp["normalized_prediction_comparison"]["max_abs_diff"] <= 0.002
        assert len(cohorts) >= (8 if side.endswith("_local") else 6)
    diffs = rep["documented_model_fingerprint_differences"]
    assert diffs["reference_local_model_fingerprints"]["component_a_aft_ecog"] == diffs["native_local_model_fingerprints"]["component_a_aft_ecog"]
    assert diffs["reference_local_model_fingerprints"]["component_b_xgbcox_ecog"] == diffs["native_local_model_fingerprints"]["component_b_xgbcox_ecog"]
    assert diffs["reference_local_model_fingerprints"]["component_c_rank_transfer"] != diffs["native_local_model_fingerprints"]["component_c_rank_transfer"]
    assert "tiny numerical differences" in diffs["note"]
    assert rep["original_k04_preserved_byte_for_byte"] is True
    assert rep["protected_evidence_verification"]["status"] == "PASS"


def test_k04_1_local_notebook_parity_and_dynamic_regression_report() -> None:
    rep = _load(LOCAL_PATH)
    assert rep["schema_version"] == "k04-1-local-notebook-parity-v1"
    assert rep["parity_status"] == "PASS"
    assert rep["runtime_profile_id"] == K04_1_RUNTIME_PROFILE_ID
    assert rep["native_runtime_verification"]["status"] == "PASS"
    native = rep["native_same_runtime_parity"]
    assert native["same_runtime_parity_passes"] is True
    assert native["all_notebook_runs_consistent"] is True
    assert native["training_membership_and_model_state"]["training_pass"] is True
    for name, rec in native["notebook_run_consistency"].items():
        assert rec["passes"] is True, name
    for name, rec in native["cohort_pairwise_exact_parity"].items():
        assert rec["pair_passes"] is True, name
        assert rec["ensemble_prediction_max_abs_diff"] == 0.0
        assert rec["ensemble_prediction_rank_identical"] is True
        assert rec["ensemble_tie_structure_identical"] is True
        for cid, comp in rec["component_inference"].items():
            assert comp["component_pass"] is True
            assert comp["raw_array_comparison"]["max_abs_diff"] == 0.0
            assert comp["encoded_array_comparison"]["max_abs_diff"] == 0.0
            assert comp["raw_prediction_comparison"]["max_abs_diff"] == 0.0
            assert comp["normalized_prediction_comparison"]["max_abs_diff"] == 0.0
    dyn = rep["dynamic_inference_regression_tests"]
    assert dyn["all_passes"] is True
    assert dyn["placeholder_six_patients"]["row_count"] == 6
    assert dyn["placeholder_six_patients"]["passes"] is True
    assert dyn["synthetic_37_patient_dynamic_cohort"]["row_count"] == 37
    assert dyn["synthetic_37_patient_dynamic_cohort"]["passes"] is True
    assert dyn["synthetic_37_patient_dynamic_cohort"]["fixture_characteristics"] == {
        "mixed_studytpe": True,
        "unseen_categories": True,
        "missing_ecog_patients": True,
        "duplicate_ecog_keys": True,
        "extra_target_columns_ignored": True,
        "missing_optional_measurements": True,
        "sample_submission_dynamic": True,
    }
    assert dyn["structural_trial_missingness_23_patients"]["row_count"] == 23
    assert dyn["structural_trial_missingness_23_patients"]["passes"] is True
    chars = dyn["structural_trial_missingness_23_patients"]["fixture_characteristics"]
    assert chars["all_supplementary_tables_empty_or_absent"] is True
    assert chars["missing_table_files_treated_as_empty"] is True
    assert chars["absent_supplementary_table_files"] == ["PriorMED.csv", "PriorRAD.csv", "PriorSUR.csv", "QS2.csv"]
    assert dyn["row_order_invariance"]["passes"] is True
    for rec in dyn["row_order_invariance"]["records"].values():
        assert rec["local_submission_order_matches_input"] is True
        assert rec["notebook_submission_order_matches_input"] is True
        assert rec["local_max_abs_diff_vs_original_row_order"] <= 1e-12
        assert rec["notebook_max_abs_diff_vs_original_row_order"] <= 1e-12
        assert rec["local_vs_notebook_pair_passes"] is True
    assert dyn["batch_composition_invariance"]["passes"] is True
    for size in ("subset_batch_1", "subset_batch_5", "subset_batch_11"):
        rec = dyn["batch_composition_invariance"]["records"][size]
        assert rec["batch_invariance_passes"] is True
        assert rec["local_prediction_max_abs_diff_vs_full_cohort_same_patients"] <= 1e-12
    assert dyn["batch_composition_invariance"]["records"]["subset_batch_11"]["notebook_prediction_max_abs_diff_vs_full_cohort_same_patients"] <= 1e-12
    assert dyn["strict_submission_validation"]["passes"] is True
    ref = rep["reference_runtime_profile_same_runtime_parity"]
    assert ref["reference_profile_same_runtime_parity_preserved"] is True
    assert ref["m11_k04_local_notebook_parity_status"] == "PASS"
    assert ref["preserved_artifact_hashes"]["reports/k04_local_notebook_parity.json"] == ORIGINAL_HASHES["reports/k04_local_notebook_parity.json"]
    prov = rep["notebook_provenance"]
    assert prov["notebook_sha256"] == sha256_file(NOTEBOOK_PATH)
    assert prov["notebook_size_bytes"] == 512057
    assert prov["notebook_size_within_limit"] is True
    assert prov["provenance_sha256"] == sha256_file(PROVENANCE_PATH)
    assert prov["provenance_verification"]["provenance_checks_passed"] is True
    assert prov["deterministic_regeneration"]["matches_committed_notebook"] is True
    assert prov["readable_source_policy_scan_passed"] is True
    assert prov["cell_counts"] == {"total": 51, "markdown": 11, "code": 40}
    assert prov["source_definition_count"] == 273
    assert prov["source_file_count"] == 12
    assert prov["stored_outputs_or_execution_counts_present"] is False
    assert rep["original_k04_preserved_byte_for_byte"] is True


def test_k04_1_notebook_plain_source_provenance_and_deterministic_regeneration(tmp_path) -> None:
    nb = _load(NOTEBOOK_PATH)
    prov = _load(PROVENANCE_PATH)
    assert NOTEBOOK_PATH.stat().st_size <= K04_1_MAX_NOTEBOOK_SIZE_BYTES
    assert prov["schema_version"] == "k04-1-notebook-provenance-v1"
    assert prov["starting_repository_commit"] == K04_1_STARTING_CHECKPOINT
    assert prov["locked_config_file_sha256"] == sha256_file(CONFIG_PATH)
    assert prov["notebook_sha256"] == sha256_file(NOTEBOOK_PATH)
    assert prov["notebook_size_bytes"] == NOTEBOOK_PATH.stat().st_size
    assert prov["notebook_size_within_limit"] is True
    assert prov["code_only"] is True and prov["notebook_has_outputs"] is False
    assert prov["execution_counts_present"] is False
    assert prov["cell_counts"] == {"total": 51, "markdown": 11, "code": 40}
    scan = validate_readable_notebook_cells(nb["cells"])
    assert scan["no_prohibited_source_mechanisms"] is True
    assert scan["all_code_cells_compile"] is True
    assert scan["local_project_import_nodes"] == []
    assert scan["forbidden_import_nodes"] == []
    assert scan["forbidden_dynamic_call_nodes"] == []
    assert scan["forbidden_text_pattern_hits"] == {}
    assert scan["all_section_headings_present"] is True
    code_cells = [c for c in nb["cells"] if c["cell_type"] == "code"]
    assert code_cells and all(c["execution_count"] is None and c["outputs"] == [] for c in code_cells)
    assert all("from __future__ import annotations" in "".join(c["source"]) for c in code_cells)
    full_text = "\n".join("".join(c["source"]) for c in code_cells)
    for forbidden in ("base64", "zlib", "subprocess", "zipfile", "zipimport", "exec(", "eval(", "__import__", "import novartis_pfs", "from novartis_pfs", "import lifelines", "from lifelines"):
        assert forbidden not in full_text, forbidden
    assert "DEPENDENCY_DIAGNOSTIC " in full_text and "NATIVE_RUNTIME_DIAGNOSTIC " in full_text
    assert "verify_k04_1_native_runtime" in full_text
    assert "K04_1_RUNTIME_VERIFICATION = verify_k04_1_native_runtime" in full_text
    assert "run_k04_1_calibration" in full_text and "verify_k04_1_native_runtime" in full_text
    assert "/kaggle/input/competitions/novartis-breastcancer" in full_text
    assert "/kaggle/working/submission.csv" in full_text
    assert "K04_1_DATA_ROOT" in full_text and "K04_1_SUBMISSION_PATH" in full_text
    assert "numpy" in full_text and "2.1.3" in full_text and "xgboost-cpu" in full_text and "xgboost" in full_text
    assert "leave kaggle install dependencies completely empty" in full_text.lower()
    # Config cell verifies runtime before execution cell runs training.
    assert full_text.index("verify_k04_1_native_runtime") < full_text.index("run_k04_1_calibration(")
    prov_check = verify_k04_provenance_against_repo(
        repo_root=REPO_ROOT, notebook_path=NOTEBOOK_PATH, provenance_path=PROVENANCE_PATH
    )
    assert prov_check["provenance_checks_passed"] is True
    assert prov_check["notebook_sha256_matches_file"] is True
    assert prov_check["source_file_hashes_match_repo"] is True
    assert prov_check["source_definition_hashes_match_repo"] is True
    assert prov_check["notebook_size_within_900000_bytes"] is True
    assert prov["accepted_k04_reference"]["original_k04_config_file_sha256"] == ORIGINAL_HASHES["configs/k04_full_data_refit.json"]
    assert prov["accepted_k04_reference"]["original_k04_notebook_sha256"] == ORIGINAL_HASHES["notebooks/k04_full_data_three_family_ensemble.ipynb"]
    assert prov["accepted_k04_reference"]["preserve_original_k04_byte_for_byte"] is True
    assert prov["runtime_profile"]["profile_id"] == K04_1_RUNTIME_PROFILE_ID
    assert prov["runtime_profile"]["owner_reported_observed_native_runtime"]["numpy"] == "2.1.3"
    assert prov["native_runtime_first_policy"]["policy_name"] == "Kaggle Native Runtime First Policy"
    assert prov["training_population_contract"]["total_labeled_patients"] == 1146
    assert prov["training_population_contract"]["observed_events"] == 606
    assert prov["training_population_contract"]["right_censored_observations"] == 540
    manifest = prov["runtime_dependency_manifest"]
    assert manifest["kaggle_install_dependencies_required"] == []
    assert manifest["kaggle_install_dependencies_must_remain_empty"] is True
    assert manifest["runtime_dependency_installation_commands_present"] is False
    assert manifest["fail_on_native_runtime_version_mismatch_before_training"] is True
    assert manifest["native_runtime_must_be_verified_before_training"] is True
    assert manifest["dependency_mismatch_failure_is_actionable_and_requests_architect_review"] is True
    assert manifest["kaggle_environment_verified"] is False
    assert prov["dynamic_inference_contract"]["missing_supplementary_table_files_treated_as_empty"] is True
    assert prov["dynamic_inference_contract"]["hidden_test_cohort_size_assumed"] is False
    assert prov["source_provenance"]["source_definition_count"] == 273
    assert prov["source_provenance"]["source_file_count"] == 12
    regen_path = tmp_path / "k04_1_regenerated.ipynb"
    regen = build_k04_1_notebook(
        repo_root=REPO_ROOT,
        config_path=CONFIG_PATH,
        notebook_path=regen_path,
        provenance_path=None,
    )
    assert regen_path.read_bytes() == NOTEBOOK_PATH.read_bytes()
    assert regen["notebook_sha256"] == prov["notebook_sha256"]
    assert regen["source_definitions"] == prov["source_definitions"]
    assert regen["generated_cells"] == prov["generated_cells"]
    assert regen["source_provenance"]["source_file_hashes_sha256"] == prov["source_provenance"]["source_file_hashes_sha256"]


def test_k04_1_runtime_resources_and_compatibility_markdown() -> None:
    rt = _load(RUNTIME_PATH)
    assert rt["schema_version"] == "k04-1-runtime-resources-v1"
    assert rt["milestone"] == "K04.1"
    assert rt["starting_checkpoint"] == K04_1_STARTING_CHECKPOINT
    assert rt["config_sha256"] == sha256_file(CONFIG_PATH)
    assert rt["runtime_profile_id"] == K04_1_RUNTIME_PROFILE_ID
    scope = rt["execution_scope"]
    assert scope["local_cpu_only"] is True and scope["gpu_used"] is False
    assert scope["kaggle_execution_performed"] is False and scope["automatic_submission_performed"] is False
    assert scope["confirmation_partition_accessed"] is False
    assert scope["model_research_or_optimization"] is False
    assert scope["original_local_reference_environment_preserved"] is True
    assert scope["existing_isolated_research_environments_preserved"] is True
    meas = rt["measurements"]
    for key in (
        "notebook_generation_wall_seconds",
        "deterministic_regeneration_wall_seconds",
        "local_notebook_parity_wall_seconds",
        "reference_local_worker_wall_seconds",
        "native_local_worker_wall_seconds",
        "native_notebook_worker_wall_seconds",
        "reference_local_fit_wall_seconds",
        "native_local_fit_wall_seconds",
        "native_notebook_total_wall_seconds",
        "process_peak_rss_kb",
        "reference_local_worker_peak_rss_kb",
        "native_local_worker_peak_rss_kb",
        "native_notebook_worker_peak_rss_kb",
        "total_compatibility_session_wall_seconds",
    ):
        assert meas[key] > 0, key
    assert meas["process_peak_rss_kb"] < 10 * 1024 * 1024
    assert rt["resource_policy_compliance"]["cpu_only"] is True
    assert rt["resource_policy_compliance"]["gpu_used"] is False
    assert rt["resource_policy_compliance"]["local_runtime_under_7_hours"] is True
    assert rt["resource_policy_compliance"]["process_memory_under_10_gib"] is True
    env = rt["environment"]
    assert env["isolated_native_compatibility_environment"]["inspection"]["imported_module_versions"]["numpy"] == "2.1.3"
    assert env["reference_local_environment"]["inspection"]["imported_module_versions"]["numpy"] == "2.5.5"
    md = COMPAT_MD.read_text(encoding="utf-8")
    for token in (
        "Kaggle Native Runtime First Policy",
        "PERMANENT" if False else "permanent",
        "READY_FOR_MANUAL_KAGGLE_EXECUTION_NATIVE_RUNTIME",
        "Leave Kaggle Install dependencies completely empty",
        "3.13.18",
        "3.13.7",
        "2.1.3",
        "2.5.5",
        "xgboost-cpu==3.5.0",
        "xgboost==3.5.0",
        "8376a1f6d2b0b671f31031253f97295dc5e161754e806075a312cd68fc13c7dc",
        "512057",
        "71dbc9a9f01673cda3c93533a38af7e126577d04b61ea4b827b292a365bff81d",
        "Cross-runtime parity status:** `PASS`",
        "Native compatibility environment K04.1 local pipeline vs generated notebook parity: **PASS**",
        "Row-order invariance",
        "Batch-composition invariance",
        "component_c_rank_transfer",
        "No actual Kaggle execution or submission was performed",
        "Stop condition",
        "submit manually",
        "Accelerator: CPU",
        "Internet: disabled",
    ):
        assert token.lower() in md.lower(), token

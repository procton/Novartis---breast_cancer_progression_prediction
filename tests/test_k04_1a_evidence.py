from __future__ import annotations

import csv
import hashlib
import json
import re
from pathlib import Path

from novartis_pfs.deployment.k03_pipeline import sha256_file
from novartis_pfs.deployment.k04_1a_notebook import (
    K04_1A_MAX_NOTEBOOK_SIZE_BYTES,
    build_k04_1a_notebook,
    validate_readable_notebook_cells,
)
from novartis_pfs.deployment.k04_1a_pipeline import (
    K04_1A_NOTEBOOK_PATH,
    K04_1A_PYTHON_REQUIREMENT,
    K04_1A_RUNTIME_PROFILE_REGISTRY_CANONICAL_SHA256,
    K04_1A_RUNTIME_PROFILE_REGISTRY_FILE_SHA256,
    K04_1A_RUNTIME_PROFILE_REGISTRY_PATH,
    K04_1A_STARTING_CHECKPOINT,
    load_k04_1a_config,
)
from novartis_pfs.deployment.k04_1a_parity import verify_k04_provenance_against_repo
from novartis_pfs.m10.config import M10_PRIVATE_ARTIFACT_HASHES, load_m10_config

REPO_ROOT = Path(__file__).resolve().parents[1]
DATA_ROOT = REPO_ROOT / "data"
CONFIG_PATH = REPO_ROOT / "configs/k04_1a_kaggle_native_runtime.json"
REGISTRY_PATH = REPO_ROOT / K04_1A_RUNTIME_PROFILE_REGISTRY_PATH
NOTEBOOK_PATH = REPO_ROOT / K04_1A_NOTEBOOK_PATH
PROVENANCE_PATH = REPO_ROOT / "reports/k04_1a_notebook_provenance.json"
PROFILE_PATH = REPO_ROOT / "reports/k04_1a_native_runtime_profile.json"
CROSS_PATH = REPO_ROOT / "reports/k04_1a_cross_environment_parity.json"
LOCAL_PATH = REPO_ROOT / "reports/k04_1a_local_notebook_parity.json"
RUNTIME_PATH = REPO_ROOT / "reports/k04_1a_runtime_resources.json"
COMPAT_MD = REPO_ROOT / "reports/K04_1a_kaggle_native_runtime_registry_compatibility.md"
DELIVERABLES = (
    "configs/kaggle_native_runtime_profile_registry.json",
    "configs/k04_1a_kaggle_native_runtime.json",
    "notebooks/k04_1a_native_runtime_ensemble.ipynb",
    "reports/K04_1a_kaggle_native_runtime_registry_compatibility.md",
    "reports/k04_1a_native_runtime_profile.json",
    "reports/k04_1a_cross_environment_parity.json",
    "reports/k04_1a_local_notebook_parity.json",
    "reports/k04_1a_notebook_provenance.json",
    "reports/k04_1a_runtime_resources.json",
)
JSON_CANONICAL = (
    "configs/kaggle_native_runtime_profile_registry.json",
    "configs/k04_1a_kaggle_native_runtime.json",
    "reports/k04_1a_native_runtime_profile.json",
    "reports/k04_1a_cross_environment_parity.json",
    "reports/k04_1a_local_notebook_parity.json",
    "reports/k04_1a_runtime_resources.json",
)
ORIGINAL_K04_K04_1_HASHES = {
    "configs/k04_full_data_refit.json": "02a8397ab1949ee669cd47afba597e72e06ba17e9246514a9f251dcb9a683448",
    "notebooks/k04_full_data_three_family_ensemble.ipynb": "b70dbc9a81567f8ecbcf624d2912df6b3e1d9da6ab09d460758d5aa06a5c54f3",
    "reports/k04_notebook_provenance.json": "20e8b6bec1f75984fb2e11118db6dca0f68d1668ac6bd2bbb3745af350ed3f01",
    "reports/k04_local_notebook_parity.json": "87a3fa5098322eb39ce616b593605c4206a3fd3d69ff07b73497033f27c654f1",
    "reports/k04_training_manifest.json": "6a7ce7c21e7a3c79dceb7acc291930cdf02fd13a717cfe7f12706d17ff567b73",
    "reports/k04_runtime_resources.json": "b12fd698c981acf10e22c154424e719ceaa78afdf73376d87753cef8809d1e59",
    "reports/M11_final_release_audit.md": "d8303a3e6258dcbd1f2f5e9c673bd3838a92be8ddcf91cc17147bfb968cfdb28",
    "reports/K04_full_data_refit_readiness.md": "4d860d64e968b9e7742d3995b5365b85206578ca42e2659d318f43f9ef9d4a21",
    "reports/K04_offline_dependency_report.md": "0e8b9c0cc9b6b72ce38ed6f4786f73cc41324644abc57e16b738c05e71493416",
    "configs/k04_1_kaggle_native_runtime.json": "7ed0aa148164a4c4aa551fb8b7824bb9f95160191d43dadd41679c56bfc829fb",
    "notebooks/k04_1_native_runtime_ensemble.ipynb": "71dbc9a9f01673cda3c93533a38af7e126577d04b61ea4b827b292a365bff81d",
    "reports/k04_1_notebook_provenance.json": "7167273735ad983b970f0a6f75e7751bd2090773ea29297bbd72c8964c140911",
    "reports/k04_1_native_runtime_profile.json": "2ff2e1b14545bd67a9de6c5c6aad1196fcdfcefbb7b46db2fd7f98abc5d4b05a",
    "reports/k04_1_cross_environment_parity.json": "848169e555baf133a545cdc981079e42443b8ee8db81af7b95ee99263f303a21",
    "reports/k04_1_local_notebook_parity.json": "7518747c3923356f9ce564e116e4fdf51c4eecafd99762e7a75f2e51d7246fec",
    "reports/k04_1_runtime_resources.json": "776ea4ab295312d816c76ed17aa42c154e9f2fe7e2c0ad4c0ef5cb1920960af6",
    "reports/K04_1_kaggle_native_runtime_compatibility.md": "56c5daadec629b6da1d8a6025d44fa11d9de59549cc302d2262595afd194495a",
}


def _load(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))


def test_k04_1a_deliverables_config_and_canonical_json() -> None:
    cfg, sha = load_k04_1a_config(CONFIG_PATH)
    assert sha == sha256_file(CONFIG_PATH)
    assert sha == "552d618fe21d568776cade2e12de92ff4638ec5fa9be5777a0fe67fc7395b6bb"
    assert cfg["milestone"] == "K04.1a"
    assert cfg["starting_checkpoint"] == K04_1A_STARTING_CHECKPOINT == "12daa9893324a8acb9f55a1e794690384c8173ab"
    registry = _load(REGISTRY_PATH)
    assert sha256_file(REGISTRY_PATH) == K04_1A_RUNTIME_PROFILE_REGISTRY_FILE_SHA256 == "965fd02406cde48d8d0f649c25120c7fdfce83bc36e6099ca1aa2123dde9b049"
    assert hashlib.sha256(json.dumps(registry, sort_keys=True, separators=(",", ":"), allow_nan=False).encode()).hexdigest() == K04_1A_RUNTIME_PROFILE_REGISTRY_CANONICAL_SHA256 == "c2286280e5193200c826cc47aa3c516c5e54ce43e4557568ac98861285da49eb"
    assert cfg["runtime_profile_registry"] == registry
    assert [p["profile_id"] for p in registry["profiles"]] == [
        "kaggle-native-python313-numpy213-pandas233-scipy1181-xgboost350-cpu-v1",
        "kaggle-native-python313-numpy213-pandas233-scipy1163-xgboost341-cpu-v1",
    ]
    for rel in DELIVERABLES:
        p = REPO_ROOT / rel
        assert p.is_file() and p.stat().st_size > 0, rel
    for rel in JSON_CANONICAL:
        p = REPO_ROOT / rel
        payload = _load(p)
        # Compact registry file uses canonical JSON object formatting like other locked configs.
        canonical = json.dumps(payload, indent=2, sort_keys=True, allow_nan=False) + "\n"
        assert p.read_text(encoding="utf-8") == canonical, rel
    assert NOTEBOOK_PATH.stat().st_size == 536631 <= K04_1A_MAX_NOTEBOOK_SIZE_BYTES == 900000
    assert sha256_file(NOTEBOOK_PATH) == "322a1e5f46972e6c127c893bc10eaf7025aa7b5a8a1a56d206bab65f80ca55d7"
    assert sha256_file(PROVENANCE_PATH) == "20e63852e0e2027081f2cb303b5a71ee9971a6472a64a8f342f0c5c911601dd1"


def test_k04_1a_no_patient_identifiers_in_committed_deliverables() -> None:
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
        if rel.endswith(".json"):
            assert '"USUBJID":' not in text, rel
        assert "/home/paogia" not in text, rel
    assert not (REPO_ROOT / "submission.csv").exists()


def test_k04_1a_original_k04_k04_1_and_historical_evidence_unchanged() -> None:
    for rel, expected in ORIGINAL_K04_K04_1_HASHES.items():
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


def test_k04_1a_governance_policy_in_agents_readme_and_docs() -> None:
    agents = (REPO_ROOT / "AGENTS.md").read_text(encoding="utf-8")
    readme = (REPO_ROOT / "README.md").read_text(encoding="utf-8")
    docs = {
        name: (REPO_ROOT / "docs" / name).read_text(encoding="utf-8")
        for name in ("ARCHITECTURE.md", "DECISIONS.md", "VALIDATION.md", "EXPERIMENTS.md", "STATUS.md", "ROADMAP.md")
    }
    for token in (
        "Kaggle Native Runtime First Policy",
        "registry-based",
        "ADR-057",
        "ADR-058",
        "Discover the actual native runtime",
        "independently validated",
        "Never modify Kaggle base libraries to force compatibility",
        "unsupported profiles",
        "request Architect review",
    ):
        assert token.lower() in agents.lower(), token
    assert "K04.1a" in readme and "kaggle_native_runtime_profile_registry.json" in readme
    assert "Kaggle Native Runtime First Policy" in readme
    for name, text in docs.items():
        assert "K04.1a" in text, name
        assert "Kaggle Native Runtime First" in text or "registry-based" in text, name
    assert "ADR-057" in docs["DECISIONS.md"] and "ADR-058" in docs["DECISIONS.md"]
    assert "registry-based" in docs["DECISIONS.md"].lower()
    assert "K04.1a" in docs["STATUS.md"] and "READY_FOR_MANUAL_KAGGLE_EXECUTION_NATIVE_RUNTIME" in docs["STATUS.md"]


def test_k04_1a_native_runtime_profile_report() -> None:
    prof = _load(PROFILE_PATH)
    assert prof["schema_version"] == "k04-1a-native-runtime-profile-v1"
    assert prof["milestone"] == "K04.1a"
    assert prof["starting_checkpoint"] == K04_1A_STARTING_CHECKPOINT
    assert prof["status"] == "PASS"
    assert prof["runtime_profile_selection"] == "automatic_from_locked_registry"
    assert prof["runtime_profile_id"] == "kaggle-native-python313-numpy213-pandas233-scipy1163-xgboost341-cpu-v1"
    assert prof["runtime_profile_version"] == "1"
    assert prof["runtime_profile_registry_path"] == K04_1A_RUNTIME_PROFILE_REGISTRY_PATH
    assert prof["runtime_profile_registry_file_sha256"] == K04_1A_RUNTIME_PROFILE_REGISTRY_FILE_SHA256
    assert prof["runtime_profile_registry_canonical_sha256"] == K04_1A_RUNTIME_PROFILE_REGISTRY_CANONICAL_SHA256
    assert prof["runtime_profile_registry_schema_version"] == "kaggle-native-runtime-profile-registry-v1"
    assert prof["runtime_profile_registry_version"] == "1"
    registry = _load(REGISTRY_PATH)
    assert prof["runtime_profile_registry"] == registry
    old_id = "kaggle-native-python313-numpy213-pandas233-scipy1181-xgboost350-cpu-v1"
    new_id = "kaggle-native-python313-numpy213-pandas233-scipy1163-xgboost341-cpu-v1"
    assert prof["accepted_profile_ids"] == [old_id, new_id]
    assert prof["matched_profile_count"] == 1
    assert prof["automatic_profile_identification_required"] is True
    assert prof["unknown_profile_fails_actionably"] is True
    assert prof["kaggle_install_dependencies_required"] == []
    assert prof["kaggle_install_dependencies_section_must_be_empty"] is True
    assert "leave kaggle install dependencies completely empty" in prof["failure_action"].lower()
    tested = prof["tested_isolated_local_compatibility_environment"]
    assert tested["inspection"]["python_version"] == "3.13.7"
    assert tested["inspection"]["python_minor_series"] == "3.13"
    assert tested["inspection"]["distribution_versions"] == {
        "numpy": "2.1.3", "pandas": "2.3.3", "scipy": "1.16.3", "xgboost": "3.4.1"
    }
    assert tested["inspection"]["imported_module_versions"] == {
        "numpy": "2.1.3", "pandas": "2.3.3", "scipy": "1.16.3", "xgboost": "3.4.1"
    }
    assert tested["inspection"]["xgboost_distribution_name"] == "xgboost"
    assert tested["inspection"]["xgboost_distribution_version"] == "3.4.1"
    assert set(tested["inspection"]["module_paths"]) == {"numpy", "pandas", "scipy", "xgboost"}
    for mod, mod_path in tested["inspection"]["module_paths"].items():
        assert mod_path.startswith("./experiments/local/k04_1a/venv_kaggle_native_341/lib/python3.13/site-packages/")
        assert mod_path.endswith(f"/{mod}/__init__.py")
    verification = tested["runtime_verification"]
    assert verification["status"] == "PASS"
    assert verification["runtime_profile_id"] == new_id
    assert verification["automatic_profile_identification"] is True
    assert verification["matched_profile_count"] == 1
    assert verification["accepted_profile_ids"] == [old_id, new_id]
    assert verification["required_native_api_checks"] == [
        "numpy.char", "scipy.linalg.cholesky", "scipy.optimize.minimize", "scipy.special.expit",
        "xgboost.DMatrix", "xgboost.train", "xgboost survival:cox", "xgboost survival:aft",
    ]
    probe = verification["backend_probe"]
    assert probe["all_required_api_checks_passed"] is True
    assert probe["cpu_execution_verified"] is True
    assert probe["booster_config_device"] == "cpu"
    assert probe["booster_config_tree_method"] == "hist"
    for check_name in verification["required_native_api_checks"]:
        assert probe["api_checks"][check_name]["passes"] is True
    assert prof["expected_native_versions"]["numpy"] == "2.1.3"
    assert prof["expected_native_versions"]["pandas"] == "2.3.3"
    assert prof["expected_native_versions"]["scipy"] == "1.16.3"
    assert prof["expected_native_versions"]["xgboost_module"] == "3.4.1"
    assert prof["expected_native_versions"]["xgboost_distribution_version"] == "3.4.1"
    assert prof["original_k04_local_reference_profile"]["profile_id"] == "original-local-k04-python313-numpy255-pandas233-scipy1181-xgboostcpu350-cpu-v1"
    assert prof["original_k04_local_reference_profile"]["original_local_reference_environment_unchanged"] is True
    assert prof["accepted_k04_1_native_reference_profile"]["accepted_reference_profile_preserved_unchanged"] is True
    assert prof["original_k04_local_reference_profile"]["original_k04_local_reference_versions"]["numpy"] == "2.5.5"
    assert prof["accepted_k04_1_native_reference_profile"]["k04_1_config_sha256"] == ORIGINAL_K04_K04_1_HASHES["configs/k04_1_kaggle_native_runtime.json"]
    assert any("3.13.x" in item and "3.13.7" in item for item in prof["limitations"])
    assert any("lifelines" in item for item in prof["limitations"])


def test_k04_1a_cross_environment_parity_report() -> None:
    rep = _load(CROSS_PATH)
    assert rep["schema_version"] == "k04-1a-cross-environment-parity-v1"
    assert rep["parity_status"] == "PASS"
    assert rep["runtime_profile_id"] == "kaggle-native-python313-numpy213-pandas233-scipy1163-xgboost341-cpu-v1"
    assert rep["runtime_profile_selection"] == "automatic_from_locked_registry"
    assert rep["runtime_profile_registry_canonical_sha256"] == K04_1A_RUNTIME_PROFILE_REGISTRY_CANONICAL_SHA256
    old_id = "kaggle-native-python313-numpy213-pandas233-scipy1181-xgboost350-cpu-v1"
    new_id = "kaggle-native-python313-numpy213-pandas233-scipy1163-xgboost341-cpu-v1"
    assert rep["accepted_profile_ids"] == [old_id, new_id]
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
    assert nat["inspection"]["distribution_versions"] == {
        "numpy": "2.1.3", "pandas": "2.3.3", "scipy": "1.16.3", "xgboost": "3.4.1"
    }
    assert nat["inspection"]["imported_module_versions"] == {
        "numpy": "2.1.3", "pandas": "2.3.3", "scipy": "1.16.3", "xgboost": "3.4.1"
    }
    assert nat["runtime_verification"]["status"] == "PASS"
    assert nat["runtime_verification"]["runtime_profile_id"] == new_id
    assert nat["automatic_profile_identification"] is True
    assert nat["accepted_profile_ids"] == [old_id, new_id]
    assert nat["kaggle_install_dependencies_required"] == []
    assert nat["python_minor_series_matches_profile"] is True
    assert nat["python_patch_actually_tested_locally"] == "3.13.7"
    assert nat["python_patch_reference_observed_by_owner"] == "3.13.x"
    assert nat["runtime_verification"]["xgboost_distribution_name"] == "xgboost"
    assert nat["runtime_verification"]["xgboost_distribution_version"] == "3.4.1"
    assert nat["xgboost_module_version"] == "3.4.1"
    assert set(nat["module_paths"]) == {"numpy", "pandas", "scipy", "xgboost"}
    assert all(p.startswith("./experiments/local/k04_1a/venv_kaggle_native_341/") for p in nat["module_paths"].values())
    acc = rep["acceptance_criteria"]
    assert acc == {
        "training_membership_and_raw_feature_semantics_identical": True,
        "valid_convergence_and_finite_predictions": True,
        "exact_local_to_notebook_parity_within_same_runtime": True,
        "all_dynamic_inference_regression_tests_pass": True,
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
        assert ca["component_pass"] is True and cb["component_pass"] is True and cc["component_pass"] is True
        for comp in (ca, cb, cc):
            assert comp["raw_array_comparison"]["max_abs_diff"] == 0.0
            assert comp["raw_array_comparison"]["missing_masks_equal"] is True
            assert comp["encoded_array_comparison"]["max_abs_diff"] == 0.0
            assert comp["encoded_array_comparison"]["missing_masks_equal"] is True
            assert comp["preprocessing_state_comparison"]["structurally_identical"] is True
            assert comp["preprocessing_state_comparison"]["max_abs_numeric_diff"] <= 1e-12
            assert comp["model_params_comparison"]["structurally_identical"] is True
            assert comp["checks"]["convergence_valid"] is True
            assert comp["checks"]["training_reference_finite_and_shape_equal"] is True
            assert comp["checks"]["normalizer_reference_finite_and_shape_equal"] is True
        assert ca["model_fingerprint_equal"] is False
        assert cb["model_fingerprint_equal"] is False
        assert cc["model_fingerprint_equal"] is False
        assert ca["training_reference_fingerprint_equal"] is True
        assert cb["training_reference_fingerprint_equal"] is False
        assert cc["training_reference_fingerprint_equal"] is False
        assert ca["training_reference_max_abs_diff"] == 0.0
        assert 0.002 < cb["training_reference_max_abs_diff"] < 0.004
        assert cb["training_reference_rank_identical"] is True
        assert cb["training_reference_rank_spearman"] >= 0.999999999
        assert cc["linear_coefficients"]["passes"] is True
        assert cc["linear_coefficients"]["arrays"]["max_abs_diff"] <= 1e-12
        assert ca["reference_model_library_version"] == "3.5.0"
        assert ca["native_model_library_version"] == "3.4.1"
        assert cb["reference_model_library_version"] == "3.5.0"
        assert cb["native_model_library_version"] == "3.4.1"
        assert cc["reference_model_library_version"] == cc["native_model_library_version"] == "m6-survival-models-v1"
        for name, rec in block["cohort_comparisons"].items():
            assert rec["pair_passes"] is True
            assert rec["common_checks"]["submission_id_order_equal"] is True
            assert rec["common_checks"]["all_submission_validations_pass"] is True
            assert rec["ensemble_prediction_max_abs_diff"] == 0.0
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
                if cid == "component_b_xgbcox_ecog":
                    assert comp["raw_prediction_max_abs_diff"] > 0.0
                assert comp["normalized_prediction_max_abs_diff"] == 0.0
                assert comp["raw_prediction_rank_identical"] is True
                assert comp["normalized_prediction_rank_identical"] is True
        assert len(block["cohort_comparisons"]) >= (8 if side.endswith("_local") else 6)
    doc = rep["xgboost_version_difference_documentation"]
    assert doc["reference_environment"]["xgboost_module"] == "3.5.0"
    assert doc["reference_environment"]["xgboost_distribution"] == "xgboost-cpu==3.5.0"
    assert doc["reference_environment"]["scipy"] == "1.18.1"
    assert doc["reference_environment"]["numpy"] == "2.5.5"
    assert doc["native_environment"]["xgboost_module"] == "3.4.1"
    assert doc["native_environment"]["xgboost_distribution"] == "xgboost==3.4.1"
    assert doc["native_environment"]["scipy"] == "1.16.3"
    assert doc["native_environment"]["numpy"] == "2.1.3"
    assert doc["native_environment"]["selected_profile"] == new_id
    cd = doc["component_differences"]
    assert set(cd) == {"component_a_aft_ecog", "component_b_xgbcox_ecog", "component_c_rank_transfer"}
    assert cd["component_a_aft_ecog"]["training_reference_max_abs_diff"] == 0.0
    assert cd["component_b_xgbcox_ecog"]["training_reference_max_abs_diff"] > 0.0
    assert cd["component_b_xgbcox_ecog"]["model_fingerprint_equal"] is False
    assert cd["component_b_xgbcox_ecog"]["training_reference_fingerprint_equal"] is False
    assert cd["component_b_xgbcox_ecog"]["training_reference_rank_identical"] is True
    assert max(cd["component_b_xgbcox_ecog"]["raw_prediction_max_abs_diff_by_cohort"].values()) > 0.0
    assert max(cd["component_b_xgbcox_ecog"]["normalized_prediction_max_abs_diff_by_cohort"].values()) == 0.0
    assert max(cd["component_c_rank_transfer"]["normalized_prediction_max_abs_diff_by_cohort"].values()) == 0.0
    assert max(cd["component_a_aft_ecog"]["normalized_prediction_max_abs_diff_by_cohort"].values()) == 0.0
    ens_doc = doc["reference_vs_native_local_ensemble_differences"]
    assert set(ens_doc) == set(rep["reference_vs_isolated_native_local"]["cohort_comparisons"])
    assert all(v["ensemble_prediction_max_abs_diff"] == 0.0 for v in ens_doc.values())
    assert rep["protected_evidence_verification"]["status"] == "PASS"
    assert rep["original_k04_preserved_byte_for_byte"] is True
    assert rep["accepted_k04_1_preserved_byte_for_byte"] is True
    assert any("XGBoost 3.4.1" in item and "3.5.0" in item for item in rep["limitations"])
    assert any("SciPy 1.16.3" in item and "1.18.1" in item for item in rep["limitations"])


def test_k04_1a_local_notebook_parity_report() -> None:
    rep = _load(LOCAL_PATH)
    assert rep["schema_version"] == "k04-1a-local-notebook-parity-v1"
    assert rep["parity_status"] == "PASS"
    assert rep["runtime_profile_id"] == "kaggle-native-python313-numpy213-pandas233-scipy1163-xgboost341-cpu-v1"
    assert rep["runtime_profile_version"] == "1"
    assert rep["runtime_profile_selection"] == "automatic_from_locked_registry"
    assert rep["native_runtime_verification"]["status"] == "PASS"
    assert rep["native_runtime_verification"]["runtime_profile_id"] == rep["runtime_profile_id"]
    assert rep["native_runtime_verification"]["automatic_profile_identification"] is True
    assert rep["notebook_runtime_verification"]["status"] == "PASS"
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
    assert dyn["placeholder_six_patients"]["row_count"] == 6 and dyn["placeholder_six_patients"]["passes"] is True
    assert dyn["synthetic_37_patient_dynamic_cohort"]["row_count"] == 37 and dyn["synthetic_37_patient_dynamic_cohort"]["passes"] is True
    assert dyn["structural_trial_missingness_23_patients"]["row_count"] == 23
    assert dyn["structural_trial_missingness_23_patients"]["passes"] is True
    assert dyn["structural_trial_missingness_23_patients"]["fixture_characteristics"]["absent_supplementary_table_files"] == [
        "PriorMED.csv", "PriorRAD.csv", "PriorSUR.csv", "QS2.csv"
    ]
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
    assert dyn["strict_submission_validation"]["passes"] is True
    preserved = rep["reference_runtime_profile_same_runtime_parity"]
    assert preserved["original_local_k04_reference_profile"]["reference_profile_same_runtime_parity_preserved"] is True
    assert preserved["accepted_k04_1_native_reference_profile"]["reference_profile_same_runtime_parity_preserved"] is True
    assert preserved["accepted_k04_1_native_reference_profile"]["k04_1_same_runtime_parity_passes"] is True
    assert preserved["accepted_k04_1_native_reference_profile"]["k04_1_dynamic_inference_tests_pass"] is True
    prov = rep["notebook_provenance"]
    assert prov["notebook_sha256"] == sha256_file(NOTEBOOK_PATH)
    assert prov["notebook_size_bytes"] == 536631
    assert prov["notebook_size_within_limit"] is True
    assert prov["provenance_sha256"] == sha256_file(PROVENANCE_PATH)
    assert prov["provenance_verification"]["provenance_checks_passed"] is True
    assert prov["deterministic_regeneration"]["matches_committed_notebook"] is True
    assert prov["readable_source_policy_scan_passed"] is True
    assert prov["cell_counts"] == {"total": 51, "markdown": 11, "code": 40}
    assert prov["source_definition_count"] == 285
    assert prov["source_file_count"] == 12
    assert prov["stored_outputs_or_execution_counts_present"] is False
    assert rep["original_k04_preserved_byte_for_byte"] is True
    assert rep["accepted_k04_1_preserved_byte_for_byte"] is True


def test_k04_1a_notebook_plain_source_provenance_and_deterministic_regeneration(tmp_path) -> None:
    nb = _load(NOTEBOOK_PATH)
    prov = _load(PROVENANCE_PATH)
    assert NOTEBOOK_PATH.stat().st_size == 536631 <= K04_1A_MAX_NOTEBOOK_SIZE_BYTES == 900000
    assert prov["schema_version"] == "k04-1a-notebook-provenance-v1"
    assert prov["starting_repository_commit"] == K04_1A_STARTING_CHECKPOINT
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
    for forbidden in ("base64", "zlib", "subprocess", "zipfile", "zipimport", "exec(", "eval(", "__import__", "import novartis_pfs", "from novartis_pfs"):
        assert forbidden not in full_text, forbidden
    assert "DEPENDENCY_DIAGNOSTIC " in full_text and "NATIVE_RUNTIME_DIAGNOSTIC " in full_text
    assert "verify_k04_1a_native_runtime" in full_text
    assert "K04_1A_RUNTIME_VERIFICATION = verify_k04_1a_native_runtime" in full_text
    assert "run_k04_1a_calibration" in full_text
    assert "/kaggle/input/competitions/novartis-breastcancer" in full_text
    assert "/kaggle/working/submission.csv" in full_text
    assert "K04_1A_DATA_ROOT" in full_text and "K04_1A_SUBMISSION_PATH" in full_text
    assert "runtime_profile_registry" in full_text
    assert "kaggle-native-python313-numpy213-pandas233-scipy1181-xgboost350-cpu-v1" in full_text
    assert "kaggle-native-python313-numpy213-pandas233-scipy1163-xgboost341-cpu-v1" in full_text
    assert "1.16.3" in full_text and "3.4.1" in full_text and "1.18.1" in full_text and "3.5.0" in full_text
    assert "leave kaggle install dependencies completely empty" in full_text.lower()
    # Registry verification before any production training.
    assert full_text.index("verify_k04_1a_native_runtime") < full_text.index("run_k04_1a_calibration(")
    prov_check = verify_k04_provenance_against_repo(
        repo_root=REPO_ROOT, notebook_path=NOTEBOOK_PATH, provenance_path=PROVENANCE_PATH
    )
    assert prov_check["provenance_checks_passed"] is True
    assert prov_check["notebook_sha256_matches_file"] is True
    assert prov_check["source_file_hashes_match_repo"] is True
    assert prov_check["source_definition_hashes_match_repo"] is True
    assert prov_check["notebook_size_within_900000_bytes"] is True
    assert prov["accepted_k04_reference"]["original_k04_config_file_sha256"] == ORIGINAL_K04_K04_1_HASHES["configs/k04_full_data_refit.json"]
    assert prov["accepted_k04_1_reference"]["config_sha256"] == ORIGINAL_K04_K04_1_HASHES["configs/k04_1_kaggle_native_runtime.json"]
    assert prov["runtime_profile_selection"] == "automatic_from_locked_registry"
    assert prov["runtime_profile_registry_canonical_sha256"] == K04_1A_RUNTIME_PROFILE_REGISTRY_CANONICAL_SHA256
    assert prov["runtime_profile_registry_path"] == K04_1A_RUNTIME_PROFILE_REGISTRY_PATH
    assert prov["runtime_profile_registry_version"] == "1"
    assert [p["profile_id"] for p in prov["accepted_runtime_profiles"]] == [
        "kaggle-native-python313-numpy213-pandas233-scipy1181-xgboost350-cpu-v1",
        "kaggle-native-python313-numpy213-pandas233-scipy1163-xgboost341-cpu-v1",
    ]
    assert prov["native_runtime_first_policy"]["policy_name"] == "Kaggle Native Runtime First Policy"
    assert prov["native_runtime_first_policy"]["registry_based_native_runtime_compatibility"] is True
    assert prov["training_population_contract"]["total_labeled_patients"] == 1146
    assert prov["training_population_contract"]["observed_events"] == 606
    assert prov["training_population_contract"]["right_censored_observations"] == 540
    manifest = prov["runtime_dependency_manifest"]
    assert manifest["kaggle_install_dependencies_required"] == []
    assert manifest["kaggle_install_dependencies_must_remain_empty"] is True
    assert manifest["runtime_profile_selection"] == "automatic_from_locked_registry"
    assert manifest["runtime_profile_registry_canonical_sha256"] == K04_1A_RUNTIME_PROFILE_REGISTRY_CANONICAL_SHA256
    assert manifest["runtime_profile_registry_version"] == "1"
    assert manifest["required_native_import_checks"] == [
        "numpy.char", "scipy.linalg.cholesky", "scipy.optimize.minimize", "scipy.special.expit",
        "xgboost.DMatrix", "xgboost.train", "xgboost survival:cox", "xgboost survival:aft",
    ]
    assert manifest["unknown_profile_fails_actionably"] is True
    assert manifest["registry_profile_import_api_checks_required"] is True
    assert manifest["runtime_dependency_installation_commands_present"] is False
    assert manifest["fail_on_native_runtime_version_mismatch_before_training"] is True
    assert manifest["native_runtime_must_be_verified_before_training"] is True
    assert manifest["dependency_mismatch_failure_is_actionable_and_requests_architect_review"] is True
    assert manifest["kaggle_environment_verified"] is False
    assert prov["dynamic_inference_contract"]["missing_supplementary_table_files_treated_as_empty"] is True
    assert prov["dynamic_inference_contract"]["hidden_test_cohort_size_assumed"] is False
    assert prov["source_provenance"]["source_definition_count"] == 285
    assert prov["source_provenance"]["source_file_count"] == 12
    regen_path = tmp_path / "k04_1a_regenerated.ipynb"
    regen = build_k04_1a_notebook(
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


def test_k04_1a_runtime_resources_and_compatibility_markdown() -> None:
    rt = _load(RUNTIME_PATH)
    assert rt["schema_version"] == "k04-1a-runtime-resources-v1"
    assert rt["milestone"] == "K04.1a"
    assert rt["starting_checkpoint"] == K04_1A_STARTING_CHECKPOINT
    assert rt["config_sha256"] == sha256_file(CONFIG_PATH)
    assert rt["runtime_profile_id"] == "kaggle-native-python313-numpy213-pandas233-scipy1163-xgboost341-cpu-v1"
    assert rt["runtime_profile_selection"] == "automatic_from_locked_registry"
    assert rt["runtime_profile_registry_canonical_sha256"] == K04_1A_RUNTIME_PROFILE_REGISTRY_CANONICAL_SHA256
    scope = rt["execution_scope"]
    assert scope["local_cpu_only"] is True and scope["gpu_used"] is False
    assert scope["kaggle_execution_performed"] is False and scope["automatic_submission_performed"] is False
    assert scope["confirmation_partition_accessed"] is False
    assert scope["model_research_or_optimization"] is False
    assert scope["original_local_reference_environment_preserved"] is True
    assert scope["existing_isolated_research_environments_preserved"] is True
    meas = rt["measurements"]
    for key in (
        "notebook_generation_wall_seconds", "deterministic_regeneration_wall_seconds",
        "local_notebook_parity_wall_seconds", "reference_local_worker_wall_seconds",
        "native_local_worker_wall_seconds", "native_notebook_worker_wall_seconds",
        "reference_local_fit_wall_seconds", "native_local_fit_wall_seconds",
        "native_notebook_total_wall_seconds", "process_peak_rss_kb",
        "reference_local_worker_peak_rss_kb", "native_local_worker_peak_rss_kb",
        "native_notebook_worker_peak_rss_kb", "total_compatibility_session_wall_seconds",
    ):
        assert meas[key] > 0, key
    assert meas["process_peak_rss_kb"] < 10 * 1024 * 1024
    assert rt["resource_policy_compliance"]["cpu_only"] is True
    assert rt["resource_policy_compliance"]["local_runtime_under_7_hours"] is True
    assert rt["resource_policy_compliance"]["process_memory_under_10_gib"] is True
    env = rt["environment"]
    assert env["isolated_native_compatibility_environment"]["inspection"]["imported_module_versions"] == {
        "numpy": "2.1.3", "pandas": "2.3.3", "scipy": "1.16.3", "xgboost": "3.4.1"
    }
    assert env["reference_local_environment"]["inspection"]["imported_module_versions"]["numpy"] == "2.5.5"
    md = COMPAT_MD.read_text(encoding="utf-8")
    for token in (
        "K04.1a — Registry-Based Kaggle Native Runtime Profile Alignment",
        "Kaggle Native Runtime First Policy",
        "ADR-057 / ADR-058",
        "READY_FOR_MANUAL_KAGGLE_EXECUTION_NATIVE_RUNTIME",
        "kaggle-native-python313-numpy213-pandas233-scipy1181-xgboost350-cpu-v1",
        "kaggle-native-python313-numpy213-pandas233-scipy1163-xgboost341-cpu-v1",
        "1.18.1", "3.5.0", "1.16.3", "3.4.1",
        "numpy.char", "scipy.linalg.cholesky", "scipy.optimize.minimize", "scipy.special.expit",
        "xgboost survival:cox", "xgboost survival:aft",
        "Leave Kaggle Install dependencies completely empty",
        "Original local K04 and accepted K04.1 artifacts/historical evidence verified unchanged",
        "Cross-runtime parity status:** `PASS`",
        "exact model-state/features/references/predictions/ranks/ties/IDs 0.0 differences",
        "Row-order permutation/reversal/independently shuffled tables",
        "Batch-composition invariance sizes 1/5/11",
        "component_b_xgbcox_ecog",
        "0.00284767150879",
        "1.000000000000",
        "K04.1a notebook and deterministic generation",
        "536631 bytes",
        "322a1e5f46972e6c127c893bc10eaf7025aa7b5a8a1a56d206bab65f80ca55d7",
        "no actual Kaggle execution or submission was performed",
        "Submit manually",
    ):
        assert token.lower() in md.lower(), token

from __future__ import annotations

import copy
import json
import os
import subprocess
import sys
from pathlib import Path

import pytest

from novartis_pfs.deployment.k03_pipeline import sha256_file
from novartis_pfs.deployment.k04_1_pipeline import (
    K04_1_EXPECTED_DISTRIBUTION_VERSIONS,
    K04_1_EXPECTED_MODULE_VERSIONS,
    K04_1_KAGGLE_INSTALL_DEPENDENCIES,
    K04_1_LOCAL_COMPATIBILITY_ENV_PATH,
    K04_1_RUNTIME_FAILURE_ACTION,
    K04_1_RUNTIME_PROFILE_ID,
    K04_1_RUNTIME_PROFILE_VERSION,
    K04_1_SCIENTIFIC_DEFINITION_SHA256,
    K04_1_STARTING_CHECKPOINT,
    K04_1_XGBOOST_DISTRIBUTION_NAMES,
    K04_1_XGBOOST_VERSION,
    K04_1PipelineError,
    K04_1RuntimeCompatibilityError,
    _runtime_profile_expected_contract,
    _validate_runtime_profile,
    inspect_native_environment,
    load_k04_1_config,
    verify_k04_1_native_runtime,
)
from novartis_pfs.deployment.k04_pipeline import load_k04_config

REPO_ROOT = Path(__file__).resolve().parents[1]
CONFIG_PATH = REPO_ROOT / "configs" / "k04_1_kaggle_native_runtime.json"
ORIGINAL_K04_CONFIG = REPO_ROOT / "configs" / "k04_full_data_refit.json"
NOTEBOOK_PATH = REPO_ROOT / "notebooks" / "k04_1_native_runtime_ensemble.ipynb"
NATIVE_PYTHON = REPO_ROOT / K04_1_LOCAL_COMPATIBILITY_ENV_PATH


@pytest.fixture(scope="module")
def k04_1_config_bundle():
    return load_k04_1_config(CONFIG_PATH)


def test_k04_1_config_preserves_k04_science_and_runtime_profile(k04_1_config_bundle) -> None:
    cfg, sha = k04_1_config_bundle
    assert sha == sha256_file(CONFIG_PATH)
    assert cfg["schema_version"] == "k04-1-kaggle-native-runtime-config-v1"
    assert cfg["milestone"] == "K04.1"
    assert cfg["starting_checkpoint"] == K04_1_STARTING_CHECKPOINT == "fcfa32e53213d833ce3e60faf7eb0300636033b9"
    assert cfg["candidate_id"] == cfg["ensemble_id"] == "ENS_K02_XGBCOX_RANK"
    assert cfg["scientific_definition_sha256"] == K04_1_SCIENTIFIC_DEFINITION_SHA256 == "8376a1f6d2b0b671f31031253f97295dc5e161754e806075a312cd68fc13c7dc"
    k04_parsed = json.loads(ORIGINAL_K04_CONFIG.read_text(encoding="utf-8"))
    assert cfg["k04_scientific_config"] == k04_parsed
    loaded_k04, _ = load_k04_config(cfg["k04_scientific_config"])
    assert loaded_k04["candidate_id"] == "ENS_K02_XGBCOX_RANK"
    assert loaded_k04["training_population"]["total_labeled_patients"] == 1146
    assert loaded_k04["training_population"]["observed_events"] == 606
    assert loaded_k04["training_population"]["right_censored_observations"] == 540
    assert cfg["accepted_k04_reference"]["original_k04_config_file_sha256"] == sha256_file(ORIGINAL_K04_CONFIG)
    assert cfg["accepted_k04_reference"]["original_k04_notebook_sha256"] == sha256_file(
        REPO_ROOT / "notebooks/k04_full_data_three_family_ensemble.ipynb"
    )
    assert cfg["accepted_k04_reference"]["preserve_original_k04_byte_for_byte"] is True
    profile = cfg["runtime_profile"]
    assert profile == _runtime_profile_expected_contract()
    assert profile["profile_id"] == K04_1_RUNTIME_PROFILE_ID
    assert profile["profile_version"] == K04_1_RUNTIME_PROFILE_VERSION == "1"
    assert profile["native_runtime_policy"] == "kaggle_native_runtime_first"
    assert profile["python_requirement"] == ">=3.13,<3.14"
    observed = profile["owner_reported_observed_native_runtime"]
    assert observed["python_version"] == "3.13.18"
    assert observed["numpy"] == "2.1.3"
    assert observed["pandas"] == "2.3.3"
    assert observed["scipy"] == "1.18.1"
    assert observed["xgboost_module_version"] == "3.5.0"
    assert observed["kaggle_install_dependencies"] == []
    assert observed["internet_enabled"] is False
    assert observed["accelerator"] == "CPU"
    assert observed["external_model_checkpoints"] is False
    assert profile["expected_module_versions"] == K04_1_EXPECTED_MODULE_VERSIONS
    assert profile["expected_distribution_versions"] == K04_1_EXPECTED_DISTRIBUTION_VERSIONS
    assert tuple(profile["xgboost_accepted_distribution_names"]) == K04_1_XGBOOST_DISTRIBUTION_NAMES == ("xgboost", "xgboost-cpu")
    assert profile["xgboost_expected_version"] == K04_1_XGBOOST_VERSION == "3.5.0"
    assert profile["require_exactly_one_compatible_xgboost_distribution"] is True
    assert profile["backend_requirements"]["device"] == "cpu"
    assert profile["backend_requirements"]["tree_method"] == "hist"
    assert profile["backend_requirements"]["gpu_required"] is False
    assert profile["backend_requirements"]["kaggle_install_dependencies_must_be_empty"] is True
    assert profile["cross_runtime_tolerances"]["ensemble_spearman_min"] == 0.999
    assert profile["cross_runtime_tolerances"]["max_abs_normalized_ensemble_prediction_diff"] == 0.002
    assert tuple(cfg["deployment"]["kaggle_install_dependencies"]) == K04_1_KAGGLE_INSTALL_DEPENDENCIES == ()
    assert cfg["deployment"]["install_dependencies_section_must_be_empty"] is True
    assert cfg["deployment"]["runtime_install_commands_allowed"] is False
    assert cfg["deployment"]["automatic_submission_allowed"] is False
    policy = cfg["native_runtime_first_policy"]
    assert policy["policy_name"] == "Kaggle Native Runtime First Policy"
    assert policy["policy_status"] == "PERMANENT_MANDATORY_PROJECT_GOVERNANCE"
    assert policy["supersedes_earlier_instructions_requiring_kaggle_replicate_local_versions"] is True
    assert all(
        policy[k] is True
        for k in policy
        if k not in {"policy_name", "policy_status", "applies_to"}
    )


def test_k04_1_config_mutations_rejected(k04_1_config_bundle) -> None:
    cfg, _ = k04_1_config_bundle
    mutations = []
    c = copy.deepcopy(cfg); c["schema_version"] = "bad"; mutations.append(c)
    c = copy.deepcopy(cfg); c["milestone"] = "K04"; mutations.append(c)
    c = copy.deepcopy(cfg); c["starting_checkpoint"] = "0" * 40; mutations.append(c)
    c = copy.deepcopy(cfg); c["candidate_id"] = "OTHER"; mutations.append(c)
    c = copy.deepcopy(cfg); c["scientific_definition_sha256"] = "0" * 64; mutations.append(c)
    c = copy.deepcopy(cfg); c["authorization"]["no_new_model_research"] = False; mutations.append(c)
    c = copy.deepcopy(cfg); c["authorization"]["automatic_submission_authorized"] = True; mutations.append(c)
    c = copy.deepcopy(cfg); c["authorization"]["no_runtime_package_installation"] = False; mutations.append(c)
    c = copy.deepcopy(cfg); c["accepted_k04_reference"]["original_k04_notebook_sha256"] = "0" * 64; mutations.append(c)
    c = copy.deepcopy(cfg); c["accepted_k04_reference"]["preserve_original_k04_byte_for_byte"] = False; mutations.append(c)
    c = copy.deepcopy(cfg); c["runtime_profile"]["profile_id"] = "other"; mutations.append(c)
    c = copy.deepcopy(cfg); c["runtime_profile"]["owner_reported_observed_native_runtime"]["numpy"] = "2.5.5"; mutations.append(c)
    c = copy.deepcopy(cfg); c["runtime_profile"]["owner_reported_observed_native_runtime"]["kaggle_install_dependencies"] = ["numpy==2.1.3"]; mutations.append(c)
    c = copy.deepcopy(cfg); c["runtime_profile"]["expected_module_versions"]["numpy"] = "2.5.5"; mutations.append(c)
    c = copy.deepcopy(cfg); c["runtime_profile"]["xgboost_accepted_distribution_names"] = ["xgboost-cpu"]; mutations.append(c)
    c = copy.deepcopy(cfg); c["runtime_profile"]["xgboost_expected_version"] = "3.6.0"; mutations.append(c)
    c = copy.deepcopy(cfg); c["runtime_profile"]["backend_requirements"]["gpu_required"] = True; mutations.append(c)
    c = copy.deepcopy(cfg); c["runtime_profile"]["backend_requirements"]["device"] = "cuda"; mutations.append(c)
    c = copy.deepcopy(cfg); c["runtime_profile"]["cross_runtime_tolerances"]["ensemble_spearman_min"] = 0.9; mutations.append(c)
    c = copy.deepcopy(cfg); c["native_runtime_first_policy"]["never_replace_or_reinstall_native_base_libraries_without_owner_authorization"] = False; mutations.append(c)
    c = copy.deepcopy(cfg); c["native_runtime_first_policy"]["supersedes_earlier_instructions_requiring_kaggle_replicate_local_versions"] = False; mutations.append(c)
    c = copy.deepcopy(cfg); c["k04_scientific_config"]["components"]["component_a_aft_ecog"]["model_params"]["eta"] = 0.1; mutations.append(c)
    c = copy.deepcopy(cfg); c["k04_scientific_config"]["training_population"]["total_labeled_patients"] = 974; mutations.append(c)
    c = copy.deepcopy(cfg); c["k04_scientific_config"]["ensemble"]["weights"]["component_a_aft_ecog"] = 0.5; mutations.append(c)
    c = copy.deepcopy(cfg); c["deployment"]["kaggle_install_dependencies"] = ["numpy==2.1.3"]; mutations.append(c)
    c = copy.deepcopy(cfg); c["deployment"]["install_dependencies_section_must_be_empty"] = False; mutations.append(c)
    c = copy.deepcopy(cfg); c["deployment"]["native_runtime_must_be_verified_before_training"] = False; mutations.append(c)
    c = copy.deepcopy(cfg); c["deployment"]["runtime_install_commands_allowed"] = True; mutations.append(c)
    c = copy.deepcopy(cfg); c["deployment"]["automatic_submission_allowed"] = True; mutations.append(c)
    c = copy.deepcopy(cfg); c["deployment"]["max_notebook_size_bytes"] = 1000000; mutations.append(c)
    for mutated in mutations:
        with pytest.raises(K04_1PipelineError):
            load_k04_1_config(mutated)
    profile = _runtime_profile_expected_contract()
    profile["profile_id"] = "bad"
    with pytest.raises(K04_1PipelineError):
        _validate_runtime_profile(profile)


def test_k04_1_runtime_verification_accepts_native_and_rejects_mismatch(monkeypatch, k04_1_config_bundle) -> None:
    cfg, _ = k04_1_config_bundle
    profile = cfg["runtime_profile"]
    actual = inspect_native_environment()
    # Main local reference environment differs from the observed Kaggle-native profile; native compatibility env should pass.
    if (
        actual["imported_module_versions"] == {"numpy": "2.1.3", "pandas": "2.3.3", "scipy": "1.18.1", "xgboost": "3.5.0"}
        and len(actual["xgboost_distribution_candidates_present"]) == 1
        and actual["xgboost_distribution_candidates_present"][0] in {"xgboost", "xgboost-cpu"}
    ):
        result = verify_k04_1_native_runtime(profile)
        assert result["status"] == "PASS"
    else:
        with pytest.raises(K04_1RuntimeCompatibilityError) as excinfo:
            verify_k04_1_native_runtime(profile)
        msg = str(excinfo.value).lower()
        assert "native runtime profile mismatch" in msg
        assert "leave kaggle install dependencies completely empty" in msg
        assert "request architect review" in msg
    # Simulated valid runtime with either compatible xgboost distribution name.
    import novartis_pfs.deployment.k04_1_pipeline as k041

    for xgb_name in ("xgboost", "xgboost-cpu"):
        fake_env = {
            "python_version": "3.13.18",
            "python_version_info": [3, 13, 18],
            "python_minor_series": "3.13",
            "observed_native_python_patch_reference": "3.13.18",
            "distribution_available": {"numpy": True, "pandas": True, "scipy": True, "xgboost": xgb_name == "xgboost", "xgboost-cpu": xgb_name == "xgboost-cpu"},
            "distribution_versions": {"numpy": "2.1.3", "pandas": "2.3.3", "scipy": "1.18.1", xgb_name: "3.5.0"},
            "imported_module_versions": {"numpy": "2.1.3", "pandas": "2.3.3", "scipy": "1.18.1", "xgboost": "3.5.0"},
            "xgboost_distribution_candidates_checked": ["xgboost", "xgboost-cpu"],
            "xgboost_distribution_candidates_present": [xgb_name],
            "xgboost_distribution_name": xgb_name,
            "xgboost_distribution_version": "3.5.0",
            "kaggle_install_dependencies_required": [],
        }
        monkeypatch.setattr(k041, "inspect_native_environment", lambda: fake_env)
        monkeypatch.setattr(
            k041,
            "_xgboost_cpu_probe",
            lambda: {
                "cpu_execution_verified": True,
                "predictions_finite": True,
                "survival_cox_cpu_training_and_prediction_passed": True,
                "survival_aft_cpu_training_and_prediction_passed": True,
                "required_apis_present": True,
            },
        )
        result = verify_k04_1_native_runtime(profile)
        assert result["status"] == "PASS"
        assert result["xgboost_distribution_name"] == xgb_name
        assert result["kaggle_install_dependencies_required"] == []
        assert result["backend_probe"]["cpu_execution_verified"] is True
        # Simulated ambiguous or wrong runtime is rejected loudly with actionable failure action.
        for bad_change in (
            {"xgboost_distribution_candidates_present": ["xgboost", "xgboost-cpu"]},
            {"xgboost_distribution_candidates_present": []},
            {"distribution_versions": {**fake_env["distribution_versions"], "numpy": "2.5.5"}},
            {"imported_module_versions": {**fake_env["imported_module_versions"], "xgboost": "3.6.0"}},
        ):
            bad_env = copy.deepcopy(fake_env)
            bad_env.update(bad_change)
            monkeypatch.setattr(k041, "inspect_native_environment", lambda be=bad_env: be)
            with pytest.raises(K04_1RuntimeCompatibilityError) as excinfo:
                verify_k04_1_native_runtime(profile)
            assert K04_1_RUNTIME_FAILURE_ACTION in str(excinfo.value)
        monkeypatch.setattr(k041, "inspect_native_environment", lambda: fake_env)


def test_k04_1_native_environment_and_notebook_execute_locally(tmp_path) -> None:
    if not NATIVE_PYTHON.is_file():
        pytest.skip("K04.1 isolated Kaggle-native compatibility environment not present locally")
    env = os.environ.copy()
    env["PYTHONPATH"] = str((REPO_ROOT / "src").resolve()) + (
        os.pathsep + env["PYTHONPATH"] if env.get("PYTHONPATH") else ""
    )
    env["PYTHONNOUSERSITE"] = "1"
    code = r'''
import json
from pathlib import Path
from novartis_pfs.deployment.k04_1_pipeline import load_k04_1_config, inspect_native_environment, verify_k04_1_native_runtime
from novartis_pfs.deployment.k04_1_notebook import execute_k04_1_notebook
cfg,_=load_k04_1_config("configs/k04_1_kaggle_native_runtime.json")
verify=verify_k04_1_native_runtime(cfg["runtime_profile"])
out=Path("__OUT__")
ns,stdout=execute_k04_1_notebook("notebooks/k04_1_native_runtime_ensemble.ipynb",env_overrides={"K04_1_DATA_ROOT":str(Path("data").resolve()),"K04_1_INFERENCE_ROOT":str(Path("data").resolve()),"K04_1_INFERENCE_SPLIT":"test","K04_1_SUBMISSION_PATH":str(out)})
r=ns["K04_1_RESULT"]
print("K04_1_TEST_JSON:"+json.dumps({
 "verify_status":verify["status"],
 "python_version":verify["python_version"],
 "numpy":verify["imported_module_versions"]["numpy"],
 "xgboost_distribution":verify["xgboost_distribution_name"],
 "xgboost_module":verify["xgboost_module_version"],
 "cpu_probe":verify["backend_probe"]["cpu_execution_verified"],
 "kaggle_install_dependencies_required":verify["kaggle_install_dependencies_required"],
 "notebook_runtime_status":ns["K04_1_RUNTIME_VERIFICATION"]["status"],
 "training_patients":r.training.training_target_counts["n_patients"],
 "events":r.training.training_target_counts["events"],
 "censored":r.training.training_target_counts["censored"],
 "model_fingerprints":{c:r.training.components[c].model_fingerprint for c in r.training.component_order},
 "submission_written":out.is_file(),
 "submission_rows":len(r.inference.original_order_ids),
 "stdout_no_ids":all(pid not in stdout for pid in r.inference.original_order_ids),
 "stdout_contains_empty_install_dependencies_statement":"Leave Kaggle Install dependencies completely empty" in stdout or "leave Kaggle Install dependencies completely empty" in stdout,
 "summary_kaggle_install_dependencies_required":ns["_K04_1_SUMMARY"]["kaggle_install_dependencies_required"],
 "summary_milestone":ns["_K04_1_SUMMARY"]["milestone"],
},sort_keys=True))
'''
    out_path = tmp_path / "native_notebook_submission.csv"
    code = code.replace("__OUT__", str(out_path))
    proc = subprocess.run(
        [str(NATIVE_PYTHON), "-c", code],
        cwd=str(REPO_ROOT),
        env=env,
        capture_output=True,
        text=True,
        timeout=180,
    )
    assert proc.returncode == 0, proc.stderr[-3000:]
    lines = [line for line in proc.stdout.splitlines() if line.startswith("K04_1_TEST_JSON:")]
    assert len(lines) == 1
    payload = json.loads(lines[0].split("K04_1_TEST_JSON:", 1)[1])
    assert payload["verify_status"] == "PASS"
    assert payload["numpy"] == "2.1.3"
    assert payload["xgboost_module"] == "3.5.0"
    assert payload["xgboost_distribution"] in {"xgboost", "xgboost-cpu"}
    assert payload["cpu_probe"] is True
    assert payload["kaggle_install_dependencies_required"] == []
    assert payload["notebook_runtime_status"] == "PASS"
    assert payload["training_patients"] == 1146
    assert payload["events"] == 606 and payload["censored"] == 540
    assert payload["submission_written"] is True
    assert payload["submission_rows"] == 6
    assert payload["stdout_no_ids"] is True
    assert payload["stdout_contains_empty_install_dependencies_statement"] is True
    assert payload["summary_kaggle_install_dependencies_required"] == []
    assert payload["summary_milestone"] == "K04.1"
    assert sha256_file(NOTEBOOK_PATH) == "71dbc9a9f01673cda3c93533a38af7e126577d04b61ea4b827b292a365bff81d"

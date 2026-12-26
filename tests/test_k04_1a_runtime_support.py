from __future__ import annotations

import copy
import hashlib
import json
import os
import subprocess
from pathlib import Path

import pytest

from novartis_pfs.deployment.k03_pipeline import sha256_file
from novartis_pfs.deployment.k04_1a_pipeline import (
    K04_1A_CONFIG_SCHEMA,
    K04_1A_EXPECTED_COMPATIBILITY_REPORTS,
    K04_1A_KAGGLE_INSTALL_DEPENDENCIES,
    K04_1A_LOCAL_COMPATIBILITY_ENV_PATH,
    K04_1A_MAX_NOTEBOOK_SIZE_BYTES,
    K04_1A_NOTEBOOK_PATH,
    K04_1A_PYTHON_MINOR_SERIES,
    K04_1A_PYTHON_REQUIREMENT,
    K04_1A_REQUIRED_NATIVE_IMPORT_CHECKS,
    K04_1A_RUNTIME_FAILURE_ACTION,
    K04_1A_RUNTIME_PROFILE_REGISTRY_CANONICAL_SHA256,
    K04_1A_RUNTIME_PROFILE_REGISTRY_FILE_SHA256,
    K04_1A_RUNTIME_PROFILE_REGISTRY_PATH,
    K04_1A_STARTING_CHECKPOINT,
    K04_1APipelineError,
    K04_1ARuntimeCompatibilityError,
    load_k04_1a_config,
    verify_k04_1a_native_runtime,
)
from novartis_pfs.deployment.k04_pipeline import load_k04_config

REPO_ROOT = Path(__file__).resolve().parents[1]
CONFIG_PATH = REPO_ROOT / "configs" / "k04_1a_kaggle_native_runtime.json"
REGISTRY_PATH = REPO_ROOT / K04_1A_RUNTIME_PROFILE_REGISTRY_PATH
ORIGINAL_K04_CONFIG = REPO_ROOT / "configs" / "k04_full_data_refit.json"
NOTEBOOK_PATH = REPO_ROOT / K04_1A_NOTEBOOK_PATH
NEW_NATIVE_PYTHON = REPO_ROOT / K04_1A_LOCAL_COMPATIBILITY_ENV_PATH
OLD_NATIVE_PYTHON = REPO_ROOT / "experiments/local/k04_1/venv_kaggle_native/bin/python"

OLD_PROFILE_ID = "kaggle-native-python313-numpy213-pandas233-scipy1181-xgboost350-cpu-v1"
NEW_PROFILE_ID = "kaggle-native-python313-numpy213-pandas233-scipy1163-xgboost341-cpu-v1"


@pytest.fixture(scope="module")
def k04_1a_config_bundle():
    return load_k04_1a_config(CONFIG_PATH)


def _subprocess_env() -> dict[str, str]:
    env = os.environ.copy()
    env["PYTHONPATH"] = str((REPO_ROOT / "src").resolve()) + (
        os.pathsep + env["PYTHONPATH"] if env.get("PYTHONPATH") else ""
    )
    env["PYTHONNOUSERSITE"] = "1"
    return env


def test_k04_1a_registry_config_and_scientific_preservation(k04_1a_config_bundle) -> None:
    cfg, sha = k04_1a_config_bundle
    registry = json.loads(REGISTRY_PATH.read_text(encoding="utf-8"))
    assert sha == sha256_file(CONFIG_PATH)
    assert sha256_file(REGISTRY_PATH) == K04_1A_RUNTIME_PROFILE_REGISTRY_FILE_SHA256
    canonical_registry = json.dumps(registry, sort_keys=True, separators=(",", ":"), allow_nan=False)
    assert hashlib.sha256(canonical_registry.encode()).hexdigest() == K04_1A_RUNTIME_PROFILE_REGISTRY_CANONICAL_SHA256
    assert cfg["schema_version"] == K04_1A_CONFIG_SCHEMA
    assert cfg["milestone"] == "K04.1a"
    assert cfg["starting_checkpoint"] == K04_1A_STARTING_CHECKPOINT == "12daa9893324a8acb9f55a1e794690384c8173ab"
    assert cfg["candidate_id"] == cfg["ensemble_id"] == "ENS_K02_XGBCOX_RANK"
    assert cfg["scientific_definition_sha256"] == "8376a1f6d2b0b671f31031253f97295dc5e161754e806075a312cd68fc13c7dc"
    k04_parsed = json.loads(ORIGINAL_K04_CONFIG.read_text(encoding="utf-8"))
    assert cfg["k04_scientific_config"] == k04_parsed
    loaded_k04, _ = load_k04_config(cfg["k04_scientific_config"])
    assert loaded_k04["training_population"]["total_labeled_patients"] == 1146
    assert loaded_k04["training_population"]["observed_events"] == 606
    assert loaded_k04["training_population"]["right_censored_observations"] == 540
    assert cfg["runtime_profile_registry_path"] == K04_1A_RUNTIME_PROFILE_REGISTRY_PATH
    assert cfg["runtime_profile_registry_file_sha256"] == K04_1A_RUNTIME_PROFILE_REGISTRY_FILE_SHA256
    assert cfg["runtime_profile_registry_canonical_sha256"] == K04_1A_RUNTIME_PROFILE_REGISTRY_CANONICAL_SHA256
    assert cfg["runtime_profile_registry"] == registry
    assert registry["schema_version"] == "kaggle-native-runtime-profile-registry-v1"
    assert registry["registry_version"] == "1"
    assert registry["python_requirement"] == K04_1A_PYTHON_REQUIREMENT == ">=3.13,<3.14"
    assert registry["python_minor_series"] == K04_1A_PYTHON_MINOR_SERIES == "3.13"
    assert tuple(registry["required_runtime_modules"]) == ("numpy", "pandas", "scipy", "xgboost")
    assert tuple(registry["required_native_import_checks"]) == K04_1A_REQUIRED_NATIVE_IMPORT_CHECKS
    assert list(registry["required_native_import_checks"]) == [
        "numpy.char", "scipy.linalg.cholesky", "scipy.optimize.minimize", "scipy.special.expit",
        "xgboost.DMatrix", "xgboost.train", "xgboost survival:cox", "xgboost survival:aft",
    ]
    assert all(registry["governance_rules"].values())
    profiles = registry["profiles"]
    assert [p["profile_id"] for p in profiles] == [OLD_PROFILE_ID, NEW_PROFILE_ID]
    assert all(p["status"] == "independently_validated" for p in profiles)
    assert profiles[0]["profile_version"] == "1" and profiles[1]["profile_version"] == "1"
    assert profiles[0]["expected_module_versions"] == {
        "numpy": "2.1.3", "pandas": "2.3.3", "scipy": "1.18.1", "xgboost": "3.5.0"
    }
    assert profiles[1]["expected_module_versions"] == {
        "numpy": "2.1.3", "pandas": "2.3.3", "scipy": "1.16.3", "xgboost": "3.4.1"
    }
    for p in profiles:
        assert p["expected_distribution_versions"] == {
            "numpy": "2.1.3", "pandas": "2.3.3", "scipy": p["expected_module_versions"]["scipy"]
        }
        assert p["xgboost_accepted_distribution_names"] == ["xgboost", "xgboost-cpu"]
        assert p["xgboost_expected_version"] == p["expected_module_versions"]["xgboost"]
        assert p["backend_requirements"]["device"] == "cpu"
        assert p["backend_requirements"]["tree_method"] == "hist"
        assert p["backend_requirements"]["gpu_required"] is False
        assert p["backend_requirements"]["require_native_api_checks"] is True
        assert p["owner_reported_observed_native_runtime"]["kaggle_install_dependencies"] == []
        assert p["backend_requirements"]["kaggle_install_dependencies_must_be_empty"] is True
    assert profiles[1]["owner_reported_observed_native_runtime"]["python_version"] == "3.13.x"
    assert profiles[1]["expected_module_versions"]["scipy"] == "1.16.3"
    assert profiles[1]["expected_module_versions"]["xgboost"] == "3.4.1"
    assert cfg["accepted_references"]["accepted_k04_reference"]["original_k04_config_file_sha256"] == sha256_file(ORIGINAL_K04_CONFIG)
    assert cfg["accepted_references"]["accepted_k04_1_reference"]["config_sha256"] == sha256_file(
        REPO_ROOT / "configs/k04_1_kaggle_native_runtime.json"
    )
    assert cfg["accepted_references"]["accepted_k04_1_reference"]["preserve_byte_for_byte"] is True
    assert list(cfg["deployment"]["kaggle_install_dependencies"]) == list(K04_1A_KAGGLE_INSTALL_DEPENDENCIES) == []
    assert cfg["deployment"]["install_dependencies_section_must_be_empty"] is True
    assert cfg["deployment"]["runtime_install_commands_allowed"] is False
    assert cfg["deployment"]["automatic_submission_allowed"] is False
    assert cfg["deployment"]["max_notebook_size_bytes"] == K04_1A_MAX_NOTEBOOK_SIZE_BYTES == 900000
    assert cfg["deployment"]["notebook_path"] == K04_1A_NOTEBOOK_PATH
    assert tuple(cfg["expected_compatibility_reports"]) == K04_1A_EXPECTED_COMPATIBILITY_REPORTS
    policy = cfg["native_runtime_first_policy"]
    for key in (
        "registry_based_native_runtime_compatibility",
        "discover_actual_native_runtime",
        "match_independently_validated_profiles",
        "validate_required_imports_and_apis",
        "unsupported_profiles_escalate_to_architect",
        "never_modify_kaggle_base_libraries_to_force_compatibility",
        "supersedes_earlier_instructions_requiring_kaggle_replicate_local_versions",
    ):
        assert policy[key] is True


def test_k04_1a_config_and_registry_mutations_rejected(k04_1a_config_bundle) -> None:
    cfg, _ = k04_1a_config_bundle
    mutations = []
    c = copy.deepcopy(cfg); c["schema_version"] = "bad"; mutations.append(c)
    c = copy.deepcopy(cfg); c["milestone"] = "K04.1"; mutations.append(c)
    c = copy.deepcopy(cfg); c["starting_checkpoint"] = "0" * 40; mutations.append(c)
    c = copy.deepcopy(cfg); c["candidate_id"] = "OTHER"; mutations.append(c)
    c = copy.deepcopy(cfg); c["scientific_definition_sha256"] = "0" * 64; mutations.append(c)
    c = copy.deepcopy(cfg); c["authorization"]["no_new_model_research"] = False; mutations.append(c)
    c = copy.deepcopy(cfg); c["authorization"]["no_modification_of_k04_1_config_or_notebook_or_evidence"] = False; mutations.append(c)
    c = copy.deepcopy(cfg); c["authorization"]["automatic_submission_authorized"] = True; mutations.append(c)
    c = copy.deepcopy(cfg); c["accepted_references"]["accepted_k04_1_reference"]["notebook_sha256"] = "0" * 64; mutations.append(c)
    c = copy.deepcopy(cfg); c["runtime_profile_registry"]["registry_version"] = "2"; mutations.append(c)
    c = copy.deepcopy(cfg); c["runtime_profile_registry"]["profiles"][1]["expected_module_versions"]["scipy"] = "1.18.1"; mutations.append(c)
    c = copy.deepcopy(cfg); c["runtime_profile_registry"]["profiles"][1]["expected_module_versions"]["xgboost"] = "3.5.0"; mutations.append(c)
    c = copy.deepcopy(cfg); c["runtime_profile_registry"]["profiles"][0]["status"] = "unvalidated"; mutations.append(c)
    c = copy.deepcopy(cfg); c["runtime_profile_registry"]["profiles"].append(copy.deepcopy(c["runtime_profile_registry"]["profiles"][1])); mutations.append(c)
    c = copy.deepcopy(cfg); c["runtime_profile_registry"]["governance_rules"]["no_silent_fallback"] = False; mutations.append(c)
    c = copy.deepcopy(cfg); c["runtime_profile_registry_file_sha256"] = "0" * 64; mutations.append(c)
    c = copy.deepcopy(cfg); c["runtime_profile_registry_canonical_sha256"] = "0" * 64; mutations.append(c)
    c = copy.deepcopy(cfg); c["k04_scientific_config"]["training_population"]["total_labeled_patients"] = 974; mutations.append(c)
    c = copy.deepcopy(cfg); c["k04_scientific_config"]["components"]["component_a_aft_ecog"]["model_params"]["eta"] = 0.1; mutations.append(c)
    c = copy.deepcopy(cfg); c["native_runtime_first_policy"]["registry_based_native_runtime_compatibility"] = False; mutations.append(c)
    c = copy.deepcopy(cfg); c["deployment"]["kaggle_install_dependencies"] = ["numpy==2.1.3"]; mutations.append(c)
    c = copy.deepcopy(cfg); c["deployment"]["install_dependencies_section_must_be_empty"] = False; mutations.append(c)
    c = copy.deepcopy(cfg); c["deployment"]["notebook_path"] = "notebooks/k04_1_native_runtime_ensemble.ipynb"; mutations.append(c)
    c = copy.deepcopy(cfg); c["deployment"]["automatic_submission_allowed"] = True; mutations.append(c)
    c = copy.deepcopy(cfg); c["expected_compatibility_reports"] = []; mutations.append(c)
    for mutated in mutations:
        with pytest.raises(K04_1APipelineError):
            load_k04_1a_config(mutated)


def test_k04_1a_registry_auto_selection_and_unknown_profile_failure() -> None:
    # Main local reference environment is not an independently validated native Kaggle profile; no fallback allowed.
    with pytest.raises(K04_1ARuntimeCompatibilityError) as excinfo:
        verify_k04_1a_native_runtime(json.loads(REGISTRY_PATH.read_text(encoding="utf-8")))
    msg = str(excinfo.value).lower()
    assert "no independently validated native runtime profile matches" in msg
    assert OLD_PROFILE_ID in str(excinfo.value)
    assert NEW_PROFILE_ID in str(excinfo.value)
    assert "leave kaggle install dependencies completely empty" in msg
    assert "request architect review" in msg
    assert K04_1A_RUNTIME_FAILURE_ACTION in str(excinfo.value)
    # Both isolated validated environments automatically select their own exact profile.
    code = r'''
import json
from novartis_pfs.deployment.k04_1a_pipeline import verify_k04_1a_native_runtime
reg=json.load(open("configs/kaggle_native_runtime_profile_registry.json"))
r=verify_k04_1a_native_runtime(reg)
print("K04_1A_RUNTIME_JSON:"+json.dumps(r,sort_keys=True))
'''
    for python, expected_id, expected_versions in (
        (NEW_NATIVE_PYTHON, NEW_PROFILE_ID, {"numpy": "2.1.3", "pandas": "2.3.3", "scipy": "1.16.3", "xgboost": "3.4.1"}),
        (OLD_NATIVE_PYTHON, OLD_PROFILE_ID, {"numpy": "2.1.3", "pandas": "2.3.3", "scipy": "1.18.1", "xgboost": "3.5.0"}),
    ):
        if not python.is_file():
            pytest.skip(f"isolated environment missing: {python}")
        proc = subprocess.run(
            [str(python), "-c", code], cwd=str(REPO_ROOT), env=_subprocess_env(),
            capture_output=True, text=True, timeout=120,
        )
        assert proc.returncode == 0, proc.stderr[-2000:]
        line = [ln for ln in proc.stdout.splitlines() if ln.startswith("K04_1A_RUNTIME_JSON:")]
        assert len(line) == 1
        payload = json.loads(line[0].split("K04_1A_RUNTIME_JSON:", 1)[1])
        assert payload["status"] == "PASS"
        assert payload["runtime_profile_id"] == expected_id
        assert payload["runtime_profile_version"] == "1"
        assert payload["automatic_profile_identification"] is True
        assert payload["matched_profile_count"] == 1
        assert payload["accepted_profile_ids"] == [OLD_PROFILE_ID, NEW_PROFILE_ID]
        assert payload["distribution_versions"] == expected_versions
        assert payload["imported_module_versions"] == expected_versions
        assert payload["kaggle_install_dependencies_required"] == []
        assert payload["kaggle_install_dependencies_must_remain_empty"] is True
        probe = payload["backend_probe"]
        assert probe["all_required_api_checks_passed"] is True
        assert probe["cpu_execution_verified"] is True
        assert probe["booster_config_device"] == "cpu"
        assert probe["booster_config_tree_method"] == "hist"
        for check_name in K04_1A_REQUIRED_NATIVE_IMPORT_CHECKS:
            assert probe["api_checks"][check_name]["passes"] is True
        assert set(payload["module_paths"]) == {"numpy", "pandas", "scipy", "xgboost"}


def _run_notebook_in_env(python: Path, output_csv: Path, *, expect_fingerprints: dict[str, str], expect_refs: dict[str, str]) -> dict:
    if not python.is_file():
        pytest.skip(f"isolated environment missing: {python}")
    code = r'''
import json, os
from pathlib import Path
from novartis_pfs.deployment.k04_1a_notebook import execute_k04_1a_notebook
out=Path(os.environ["K04_1A_TEST_SUBMISSION_PATH"])
ns,stdout=execute_k04_1a_notebook("notebooks/k04_1a_native_runtime_ensemble.ipynb",env_overrides={
 "K04_1A_DATA_ROOT":str(Path("data").resolve()),
 "K04_1A_INFERENCE_ROOT":str(Path("data").resolve()),
 "K04_1A_INFERENCE_SPLIT":"test",
 "K04_1A_SUBMISSION_PATH":str(out),
})
r=ns["K04_1A_RESULT"]; v=ns["K04_1A_RUNTIME_VERIFICATION"]; s=ns["_K04_1A_SUMMARY"]
print("K04_1A_NB_JSON:"+json.dumps({
 "runtime_status":v["status"],"profile_id":v["runtime_profile_id"],"profile_version":v["runtime_profile_version"],
 "python_version":v["python_version"],"distribution_versions":v["distribution_versions"],
 "imported_module_versions":v["imported_module_versions"],"api_checks_passed":v["backend_probe"]["all_required_api_checks_passed"],
 "cpu_backend_verified":v["backend_probe"]["cpu_execution_verified"],"kaggle_install_dependencies_required":v["kaggle_install_dependencies_required"],
 "milestone":s["milestone"],"summary_profile_id":s["runtime_profile_id"],"automatic_profile_identification":s["automatic_profile_identification"],
 "training_patients":r.training.training_target_counts["n_patients"],
 "events":r.training.training_target_counts["events"],"censored":r.training.training_target_counts["censored"],
 "model_fingerprints":{c:r.training.components[c].model_fingerprint for c in r.training.component_order},
 "reference_fingerprints":{c:r.training.components[c].training_reference_fingerprint for c in r.training.component_order},
 "submission_written":out.is_file(),"submission_rows":len(r.inference.original_order_ids),
 "stdout_no_ids":all(pid not in stdout for pid in r.inference.original_order_ids),
 "stdout_empty_install_phrase":"leave kaggle install dependencies completely empty" in stdout.lower(),
 "ensemble_finite":bool(r.inference.validation_summary.get("predictions_finite_numeric",False)),
},sort_keys=True))
'''
    env = _subprocess_env()
    env["K04_1A_TEST_SUBMISSION_PATH"] = str(output_csv)
    proc = subprocess.run(
        [str(python), "-c", code], cwd=str(REPO_ROOT), env=env,
        capture_output=True, text=True, timeout=180,
    )
    assert proc.returncode == 0, proc.stderr[-3000:]
    lines = [ln for ln in proc.stdout.splitlines() if ln.startswith("K04_1A_NB_JSON:")]
    assert len(lines) == 1
    payload = json.loads(lines[0].split("K04_1A_NB_JSON:", 1)[1])
    assert payload["runtime_status"] == "PASS"
    assert payload["profile_version"] == "1"
    assert payload["api_checks_passed"] is True
    assert payload["cpu_backend_verified"] is True
    assert payload["kaggle_install_dependencies_required"] == []
    assert payload["milestone"] == "K04.1a"
    assert payload["summary_profile_id"] == payload["profile_id"]
    assert payload["automatic_profile_identification"] is True
    assert (payload["training_patients"], payload["events"], payload["censored"]) == (1146, 606, 540)
    assert payload["model_fingerprints"] == expect_fingerprints
    assert payload["reference_fingerprints"] == expect_refs
    assert payload["submission_written"] is True and payload["submission_rows"] == 6
    assert payload["stdout_no_ids"] is True
    assert payload["stdout_empty_install_phrase"] is True
    assert payload["ensemble_finite"] is True
    return payload


def test_k04_1a_new_native_notebook_execution(tmp_path) -> None:
    payload = _run_notebook_in_env(
        NEW_NATIVE_PYTHON,
        tmp_path / "k04_1a_new_submission.csv",
        expect_fingerprints={
            "component_a_aft_ecog": "eb4d80bf67b0a8db0850f7aa3aaab701139be8a9145dafe01914f6b4392722fb",
            "component_b_xgbcox_ecog": "53a3219f499a16d3b3a86e4d46a5614da7d8499de57d9d214dff5688fbc9af2b",
            "component_c_rank_transfer": "bc3924789a16c82aad502c66111dfdb72944ea1b2473c929a6dc3b3e02d237f6",
        },
        expect_refs={
            "component_a_aft_ecog": "1bbe0f821b6123312dce5091d0be1f90feb4b4f0aa6348f140d82fc991c6f1fa",
            "component_b_xgbcox_ecog": "eeaf0750bc2d439e6158fb7b7ada36d75f52f836b9ad4d12d568cb508ea3df3d",
            "component_c_rank_transfer": "291cfb5e0a51a1bbfec3c5f4b9c4ee7fe7eca1f63773b16899fb27cddbb6b7c4",
        },
    )
    assert payload["profile_id"] == NEW_PROFILE_ID
    assert payload["distribution_versions"] == {"numpy": "2.1.3", "pandas": "2.3.3", "scipy": "1.16.3", "xgboost": "3.4.1"}
    assert payload["imported_module_versions"] == {"numpy": "2.1.3", "pandas": "2.3.3", "scipy": "1.16.3", "xgboost": "3.4.1"}


def test_k04_1a_accepted_old_profile_runtime_preserved() -> None:
    if not OLD_NATIVE_PYTHON.is_file():
        pytest.skip("accepted K04.1 isolated environment not present")
    code = r'''
import json
from novartis_pfs.deployment.k04_1a_pipeline import verify_k04_1a_native_runtime
reg=json.load(open("configs/kaggle_native_runtime_profile_registry.json"))
r=verify_k04_1a_native_runtime(reg)
print("K04_1A_OLD_PROFILE:"+json.dumps({"profile_id":r["runtime_profile_id"],"status":r["status"],"dist":r["distribution_versions"],"api":r["backend_probe"]["all_required_api_checks_passed"]},sort_keys=True))
'''
    proc = subprocess.run(
        [str(OLD_NATIVE_PYTHON), "-c", code], cwd=str(REPO_ROOT), env=_subprocess_env(),
        capture_output=True, text=True, timeout=120,
    )
    assert proc.returncode == 0, proc.stderr[-2000:]
    line = [ln for ln in proc.stdout.splitlines() if ln.startswith("K04_1A_OLD_PROFILE:")]
    assert len(line) == 1
    payload = json.loads(line[0].split("K04_1A_OLD_PROFILE:", 1)[1])
    assert payload == {
        "profile_id": OLD_PROFILE_ID, "status": "PASS",
        "dist": {"numpy": "2.1.3", "pandas": "2.3.3", "scipy": "1.18.1", "xgboost": "3.5.0"},
        "api": True,
    }

def test_k04_1a_unvalidated_or_mismatched_registry_runtime_fails_loudly(monkeypatch) -> None:
    registry = json.loads(REGISTRY_PATH.read_text(encoding="utf-8"))
    mutated = copy.deepcopy(registry)
    mutated["profiles"][1]["status"] = "candidate_unvalidated"
    with pytest.raises(K04_1APipelineError):
        verify_k04_1a_native_runtime(mutated)
    import novartis_pfs.deployment.k04_1a_pipeline as k041a
    fake_env = {
        "python_version": "3.13.7",
        "python_version_info": [3, 13, 7],
        "python_minor_series": "3.13",
        "python_executable": "/bad/python",
        "distribution_available": {"numpy": True, "pandas": True, "scipy": True, "xgboost": True, "xgboost-cpu": False},
        "distribution_versions": {"numpy": "2.1.3", "pandas": "2.3.3", "scipy": "1.17.0", "xgboost": "3.4.1"},
        "imported_module_versions": {"numpy": "2.1.3", "pandas": "2.3.3", "scipy": "1.17.0", "xgboost": "3.4.1"},
        "module_paths": {},
        "xgboost_distribution_candidates_checked": ["xgboost", "xgboost-cpu"],
        "xgboost_distribution_candidates_present": ["xgboost"],
        "xgboost_distribution_name": "xgboost",
        "xgboost_distribution_version": "3.4.1",
        "kaggle_install_dependencies_required": [],
    }
    monkeypatch.setattr(k041a, "inspect_native_environment", lambda: fake_env)
    with pytest.raises(K04_1ARuntimeCompatibilityError) as excinfo:
        verify_k04_1a_native_runtime(registry)
    msg = str(excinfo.value).lower()
    assert "no independently validated native runtime profile matches" in msg
    assert "scipy" in msg and "1.17.0" in msg
    assert "leave kaggle install dependencies completely empty" in msg
    assert "request architect review" in msg
    # Ambiguous multiple xgboost distributions cannot match either profile.
    ambiguous = copy.deepcopy(fake_env)
    ambiguous["distribution_versions"]["scipy"] = "1.16.3"
    ambiguous["imported_module_versions"]["scipy"] = "1.16.3"
    ambiguous["distribution_available"]["xgboost-cpu"] = True
    ambiguous["distribution_versions"]["xgboost-cpu"] = "3.4.1"
    ambiguous["xgboost_distribution_candidates_present"] = ["xgboost", "xgboost-cpu"]
    ambiguous["xgboost_distribution_name"] = None
    ambiguous["xgboost_distribution_version"] = None
    monkeypatch.setattr(k041a, "inspect_native_environment", lambda: ambiguous)
    with pytest.raises(K04_1ARuntimeCompatibilityError) as excinfo2:
        verify_k04_1a_native_runtime(registry)
    msg2 = str(excinfo2.value).lower()
    assert "no independently validated native runtime profile matches" in msg2
    assert "xgboost" in msg2 and "xgboost-cpu" in msg2
    assert "request architect review" in msg2

from __future__ import annotations

import copy
import json
import os
import subprocess
import sys
from pathlib import Path

import pytest

from novartis_pfs.m25.release_inventory import K05_RELEASE_NOTEBOOK_PATH
from novartis_pfs.deployment.k05_pipeline import (
    K05_RUNTIME_FAILURE_ACTION,
    K05RuntimeProfileError,
    k05_validate_runtime_profile_registry,
    load_k05_config,
    verify_k05_native_runtime,
)

REPO_ROOT = Path(__file__).resolve().parents[1]
CONFIG_PATH = REPO_ROOT / "configs/k05_experimental_calibration.json"
NOTEBOOK_PATH = REPO_ROOT / K05_RELEASE_NOTEBOOK_PATH
WORKER_PATH = REPO_ROOT / "src/novartis_pfs/deployment/k05_notebook_worker.py"
OLD_NATIVE_PYTHON = REPO_ROOT / "experiments/local/k04_1/venv_kaggle_native/bin/python"
NEW_NATIVE_PYTHON = REPO_ROOT / "experiments/local/k04_1a/venv_kaggle_native_341/bin/python"
OLD_PROFILE_ID = "kaggle-native-python313-numpy213-pandas233-scipy1181-xgboost350-cpu-v1"
NEW_PROFILE_ID = "kaggle-native-python313-numpy213-pandas233-scipy1163-xgboost341-cpu-v1"


def _env_with_src() -> dict[str, str]:
    env = os.environ.copy()
    env["PYTHONPATH"] = str(REPO_ROOT / "src") + (os.pathsep + env["PYTHONPATH"] if env.get("PYTHONPATH") else "")
    return env


def test_k05_registry_validation_and_research_environment_fail_closed() -> None:
    cfg, _ = load_k05_config(CONFIG_PATH)
    registry = cfg["deployment"]["runtime_profile_registry"]
    k05_validate_runtime_profile_registry(registry)
    bad = copy.deepcopy(registry); bad["registry_version"] = "2"
    with pytest.raises(K05RuntimeProfileError):
        k05_validate_runtime_profile_registry(bad)
    bad = copy.deepcopy(registry); bad["profiles"][0]["status"] = "unvalidated"
    with pytest.raises(K05RuntimeProfileError):
        k05_validate_runtime_profile_registry(bad)
    bad = copy.deepcopy(registry); bad["profiles"][0]["kaggle_install_dependencies"] = ["numpy==2.1.3"]
    with pytest.raises(K05RuntimeProfileError):
        k05_validate_runtime_profile_registry(bad)
    # Research .venv has NumPy 2.5.5 and is not a validated native profile: must fail actionably.
    with pytest.raises(K05RuntimeProfileError) as exc:
        verify_k05_native_runtime(cfg)
    msg = str(exc.value)
    assert K05_RUNTIME_FAILURE_ACTION in msg
    assert "leave kaggle install dependencies completely empty" in msg.lower()


def test_k05_runtime_mismatch_and_ambiguous_xgboost_rejected(monkeypatch) -> None:
    import novartis_pfs.deployment.k05_pipeline as kp
    cfg, _ = load_k05_config(CONFIG_PATH)
    base_env = kp.k05_inspect_native_environment()
    bad = copy.deepcopy(base_env)
    bad["distribution_versions"]["numpy"] = "9.9.9"
    bad["imported_module_versions"]["numpy"] = "9.9.9"
    monkeypatch.setattr(kp, "k05_inspect_native_environment", lambda: copy.deepcopy(bad))
    with pytest.raises(K05RuntimeProfileError) as exc:
        kp.verify_k05_native_runtime(cfg)
    assert K05_RUNTIME_FAILURE_ACTION in str(exc.value)
    amb = copy.deepcopy(base_env)
    amb["xgboost_distribution_candidates_present"] = ["xgboost", "xgboost-cpu"]
    monkeypatch.setattr(kp, "k05_inspect_native_environment", lambda: copy.deepcopy(amb))
    with pytest.raises(K05RuntimeProfileError):
        kp.verify_k05_native_runtime(cfg)
    minor = copy.deepcopy(base_env)
    minor["python_minor_series"] = "3.12"
    monkeypatch.setattr(kp, "k05_inspect_native_environment", lambda: copy.deepcopy(minor))
    with pytest.raises(K05RuntimeProfileError):
        kp.verify_k05_native_runtime(cfg)


def test_k05_actual_native_profiles_verify() -> None:
    code = r'''
import json
from novartis_pfs.deployment.k05_pipeline import load_k05_config, verify_k05_native_runtime
cfg,_=load_k05_config("configs/k05_experimental_calibration.json")
r=verify_k05_native_runtime(cfg)
print("K05_RUNTIME_JSON:"+json.dumps(r,sort_keys=True))
'''
    for python, expected_id, expected_versions in (
        (OLD_NATIVE_PYTHON, OLD_PROFILE_ID, {"numpy": "2.1.3", "pandas": "2.3.3", "scipy": "1.18.1", "xgboost": "3.5.0"}),
        (NEW_NATIVE_PYTHON, NEW_PROFILE_ID, {"numpy": "2.1.3", "pandas": "2.3.3", "scipy": "1.16.3", "xgboost": "3.4.1"}),
    ):
        if not python.is_file():
            pytest.skip(f"isolated native environment missing: {python}")
        proc = subprocess.run([str(python), "-c", code], cwd=str(REPO_ROOT), env=_env_with_src(), capture_output=True, text=True, timeout=120)
        assert proc.returncode == 0, proc.stderr[-2000:]
        lines = [ln for ln in proc.stdout.splitlines() if ln.startswith("K05_RUNTIME_JSON:")]
        assert len(lines) == 1
        payload = json.loads(lines[0].split("K05_RUNTIME_JSON:", 1)[1])
        assert payload["status"] == "PASS"
        assert payload["runtime_profile_id"] == expected_id
        assert payload["distribution_versions"] == expected_versions
        assert payload["imported_module_versions"] == expected_versions
        assert payload["xgboost_distribution_name"] == "xgboost"
        assert payload["backend_probe"]["all_required_api_checks_passed"] is True
        assert payload["backend_probe"]["cpu_execution_verified"] is True
        assert payload["backend_probe"]["booster_config_device"] == "cpu"
        assert payload["backend_probe"]["booster_config_tree_method"] == "hist"
        assert payload["kaggle_install_dependencies_required"] == []


def test_k05_clean_process_notebook_execution_and_unsupported_runtime_failure(tmp_path) -> None:
    # Unsupported local research environment fails closed before training.
    out_fail = tmp_path / "fail_case"
    env = os.environ.copy(); env.pop("PYTHONPATH", None)
    sub_fail = out_fail / "submission.csv"
    cmd = [
        sys.executable, str(WORKER_PATH), "--notebook", str(NOTEBOOK_PATH),
        "--data-root", str(REPO_ROOT / "data"), "--inference-root", str(REPO_ROOT / "data"),
        "--submission-path", str(sub_fail), "--outdir", str(out_fail),
    ]
    proc = subprocess.run(cmd, cwd=str(REPO_ROOT), env=env, capture_output=True, text=True, timeout=120)
    assert proc.returncode == 2
    data = json.loads((out_fail / "result.json").read_text(encoding="utf-8"))
    assert data["status"] == "FAILED"
    assert data["error_type"] == "K05RuntimeProfileError"
    assert "leave kaggle install dependencies completely empty" in data["error_message"].lower()
    assert not sub_fail.exists()
    assert data["stdout_markers"]["K05_TRAINING_COMPLETE"] is False
    # Both native profiles execute the generated plain-Python notebook cleanly from scratch.
    for idx, (python, expected_id) in enumerate((
        (OLD_NATIVE_PYTHON, OLD_PROFILE_ID), (NEW_NATIVE_PYTHON, NEW_PROFILE_ID)
    )):
        if not python.is_file():
            pytest.skip(f"isolated native environment missing: {python}")
        outdir = tmp_path / f"native_{idx}"
        submission = outdir / "submission.csv"
        cmd = [
            str(python), str(WORKER_PATH), "--notebook", str(NOTEBOOK_PATH),
            "--data-root", str(REPO_ROOT / "data"), "--inference-root", str(REPO_ROOT / "data"),
            "--submission-path", str(submission), "--outdir", str(outdir),
        ]
        proc = subprocess.run(cmd, cwd=str(REPO_ROOT), env=env, capture_output=True, text=True, timeout=180)
        assert proc.returncode == 0, proc.stderr[-2000:]
        res = json.loads((outdir / "result.json").read_text(encoding="utf-8"))
        assert res["status"] == "PASS"
        assert res["local_project_import_present_in_sys_modules"] is False
        assert res["runtime_verification"]["runtime_profile_id"] == expected_id
        assert res["runtime_api_checks_passed"] is True and res["cpu_backend_verified"] is True
        assert res["training_population"] == {"n_patients": 1146, "events": 606, "censored": 540}
        assert res["training_membership_sha256"] == "628c7186afa80412528c37b7df4a93dc798d3eb03702c76aaa044646fa1f750f"
        assert all(res["stdout_markers"].values())
        assert res["submission_file_exists_after_execution"] is True
        text = submission.read_text(encoding="utf-8")
        assert text.splitlines()[0] == "USUBJID,prediction" and len(text.splitlines()) == 7
        assert res["components"]["component_a_aft_ecog"]["raw_feature_count"] == 30
        assert res["components"]["component_b_xgbcox_burden_ecog"]["raw_feature_count"] == 38
        assert res["components"]["component_c_projected_pairwise_rank"]["raw_feature_count"] == 146

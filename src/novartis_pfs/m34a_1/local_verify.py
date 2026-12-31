"""Local safe verification harness for M34A.1 notebook and synthetic interfaces."""

from __future__ import annotations

import contextlib
import hashlib
import importlib.machinery
import io
import json
import os
import shutil
import subprocess
import sys
import tempfile
import time
import types
import zipfile
from pathlib import Path
from typing import Any

from .config import (
    M34A_1_CONFIG_PATH,
    M34A_1_NOTEBOOK_PATH,
    M34A_1_PROVENANCE_PATH,
    load_config,
    sha256_bytes,
    sha256_file,
)
from .notebook import build_m34a_1_notebook, verify_m34a_1_notebook


def execute_notebook_cells(
    notebook_path: str | Path,
    *,
    input_root: str | Path,
    working_dir: str | Path,
    extra_modules: dict[str, Any] | None = None,
) -> tuple[dict[str, Any], str]:
    nb = json.loads(Path(notebook_path).read_text(encoding="utf-8"))
    codes = ["".join(c["source"]) for c in nb["cells"] if c["cell_type"] == "code"]
    restore_prefixes = ("tabpfn", "survivalpfn", "torch")
    saved_modules = {
        k: v for k, v in sys.modules.items()
        if any(k == p or k.startswith(p + ".") for p in restore_prefixes)
    }
    saved_path = list(sys.path)
    saved_env = dict(os.environ)
    namespace: dict[str, Any] = {"__name__": "__main__"}
    out = io.StringIO()
    try:
        for name, mod in (extra_modules or {}).items():
            sys.modules[name] = mod
        os.environ["M34A_1_INPUT_ROOT"] = str(input_root)
        os.environ["M34A_1_WORKING_DIR"] = str(working_dir)
        os.environ["HF_HUB_OFFLINE"] = "1"
        os.environ["TORCH_FORCE_WEIGHTS_ONLY_LOAD"] = "1"
        os.environ["CUDA_VISIBLE_DEVICES"] = ""
        with contextlib.redirect_stdout(out):
            for idx, source in enumerate(codes):
                exec(compile(source, f"<m34a1-notebook-cell-{idx}>", "exec"), namespace)
        return namespace, out.getvalue()
    finally:
        for name in list(sys.modules):
            if any(name == p or name.startswith(p + ".") for p in restore_prefixes):
                if name not in saved_modules:
                    del sys.modules[name]
        sys.modules.update(saved_modules)
        sys.path[:] = saved_path
        os.environ.clear()
        os.environ.update(saved_env)


def _fake_torch_module() -> types.ModuleType:
    mod = types.ModuleType("torch")
    mod.__version__ = "0.0.0-test-double"
    mod.__spec__ = importlib.machinery.ModuleSpec("torch", loader=None)
    mod.__file__ = "<test-double-torch>"
    class _TensorVal:
        def __init__(self, v):
            self.v = float(v)
        def sum(self):
            return self
        def item(self):
            return self.v
        def detach(self):
            return self
        def cpu(self):
            return self
        def numpy(self):
            import numpy as np
            return np.asarray(self.v)
    class _Cuda:
        @staticmethod
        def is_available():
            return False
    mod.cuda = _Cuda()
    mod.tensor = lambda xs: _TensorVal(sum(float(x) for x in xs))
    mod.set_num_threads = lambda n: None
    mod.get_num_threads = lambda: 4
    mod.manual_seed = lambda seed: None
    return mod


def _fake_subprocess_module() -> types.ModuleType:
    """Simulated controlled pip runner for test doubles only; extracts the test wheel into --target."""
    mod = types.ModuleType("subprocess")
    mod.__spec__ = importlib.machinery.ModuleSpec("subprocess", loader=None)
    class _Completed:
        def __init__(self, returncode, stdout="", stderr=""):
            self.returncode = returncode
            self.stdout = stdout
            self.stderr = stderr
    def _run(cmd, *args, **kwargs):
        try:
            cmd = [str(x) for x in cmd]
            if "--target" not in cmd:
                return _Completed(2, "", "test-double runner: missing --target")
            target = Path(cmd[cmd.index("--target") + 1])
            wheel = Path(cmd[-1])
            if not wheel.is_file():
                return _Completed(3, "", "test-double runner: wheel missing")
            target.mkdir(parents=True, exist_ok=True)
            with zipfile.ZipFile(wheel, "r") as zf:
                zf.extractall(target)
            return _Completed(0, "test-double offline wheel extraction complete", "")
        except Exception as exc:
            return _Completed(4, "", f"test-double runner error: {type(exc).__name__}: {exc}")
    mod.run = _run
    return mod


def _write_zip_wheel(path: Path, files: dict[str, str]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(path, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        for name, content in sorted(files.items()):
            zf.writestr(name, content)


def build_verified_test_fixture(repo_root: str | Path, temp_root: str | Path) -> dict[str, Any]:
    """Create tiny synthetic files and a derived test-only config/notebook.

    This fixture is explicitly a test double for API wiring only; it is never
    represented as real TabPFN or real pretrained model verification.
    """
    root = Path(repo_root).resolve()
    td = Path(temp_root)
    inp = td / "input"
    work = td / "working"
    inp.mkdir(parents=True, exist_ok=True)
    work.mkdir(parents=True, exist_ok=True)
    # Fake SurvivalPFN source package (test double)
    sp_root = inp / "fixture_survivalpfn"
    pkg = sp_root / "survivalpfn"
    pkg.mkdir(parents=True, exist_ok=True)
    (pkg / "__init__.py").write_text('__version__ = "0.1.0-test-double"\nfrom .survival_estimator import SurvivalEstimator\n', encoding="utf-8")
    (pkg / "survival_estimator.py").write_text(
        'import numpy as np\n'
        'class _Curve:\n'
        '    def __init__(self, med, rmst): self._med=med; self._rmst=rmst\n'
        '    def median(self): return self._med\n'
        '    def rmst(self): return self._rmst\n'
        'class SurvivalEstimator:\n'
        '    def __init__(self, device="cpu", model_path=None, verbose=False, **kw):\n'
        '        if not str(model_path).endswith(".pt"): raise ValueError("bad checkpoint")\n'
        '    def fit(self, X, T, delta): self._x=np.asarray(X, dtype=float); return self\n'
        '    def predict_event_distribution(self, X):\n'
        '        z=np.abs(np.asarray(X, dtype=float)).mean(axis=1)\n'
        '        return _Curve(100.0+z, 80.0+z)\n',
        encoding="utf-8",
    )
    sp_ckpt = inp / "fixture_survivalpfn" / "survivalpfn_v0.1.pt"
    sp_ckpt.write_bytes(b"TEST-DOUBLE-SURVIVALPFN-CHECKPOINT-NOT-REAL")
    # Fake TabPFN wheels (one wheel containing a test-double package)
    wheels_dir = inp / "fixture_tabpfn_wheels"
    wheel_name = "tabpfn-0.0.1-py3-none-any.whl"
    wheel_path = wheels_dir / wheel_name
    _write_zip_wheel(wheel_path, {
        "tabpfn/__init__.py": (
            '__version__ = "0.0.1-test-double"\n'
            'import numpy as np\n'
            'class TabPFNClassifier:\n'
            '    @classmethod\n'
            '    def create_default_for_version(cls, version, **kw): return cls()\n'
            '    def fit(self, X, y): self._n=len(np.unique(y)); return self\n'
            '    def predict_proba(self, X):\n'
            '        x=np.asarray(X, dtype=float); p=1.0/(1.0+np.exp(-np.clip(x[:,0],-2,2)))\n'
            '        return np.column_stack([1.0-p, p])\n'
            'class TabPFNRegressor:\n'
            '    @classmethod\n'
            '    def create_default_for_version(cls, version, **kw): return cls()\n'
            '    def fit(self, X, y): return self\n'
            '    def predict(self, X): return np.asarray(X, dtype=float)[:,0]*0.5\n'
        ),
        "tabpfn/constants.py": 'class ModelVersion:\n    V2 = "v2"\n',
        "tabpfn-0.0.1.dist-info/METADATA": (
            "Metadata-Version: 2.1\nName: tabpfn\nVersion: 0.0.1\n"
            "Requires-Python: >=3.10\nRequires-Dist: numpy>=1.0\n"
        ),
        "tabpfn-0.0.1.dist-info/WHEEL": "Wheel-Version: 1.0\nGenerator: m34a1-test\nRoot-Is-Purelib: true\nTag: py3-none-any\n",
        "tabpfn-0.0.1.dist-info/RECORD": "",
    })
    ckpt_dir = inp / "fixture_tabpfn_models" / "Other" / "default" / "1"
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    clf_ckpt = ckpt_dir / "tabpfn-v2-classifier.ckpt"
    reg_ckpt = ckpt_dir / "tabpfn-v2-regressor.ckpt"
    clf_ckpt.write_bytes(b"TEST-DOUBLE-TABPFN-CLASSIFIER-CHECKPOINT-NOT-REAL")
    reg_ckpt.write_bytes(b"TEST-DOUBLE-TABPFN-REGRESSOR-CHECKPOINT-NOT-REAL")
    cfg, raw, _sha = load_config(root)
    cfg = json.loads(raw)
    # Override expected asset identities with synthetic test-double hashes.
    cfg["resources"]["A_survivalpfn_offline"]["expected_checkpoint"] = {
        "filename": sp_ckpt.name, "size": sp_ckpt.stat().st_size,
        "sha256": sha256_file(sp_ckpt), "required": True,
    }
    source_manifest = {}
    for f in sorted(pkg.rglob("*.py")):
        rel = f.relative_to(sp_root).as_posix()
        source_manifest[rel] = {"size": f.stat().st_size, "sha256": sha256_file(f)}
    cfg["resources"]["A_survivalpfn_offline"]["expected_source_manifest"] = source_manifest
    cfg["resources"]["B_tabpfn_offline_wheels"]["expected_wheels"] = [{
        "filename": wheel_name, "package": "tabpfn", "version": "0.0.1",
        "license": "Apache-2.0", "size": wheel_path.stat().st_size,
        "sha256": sha256_file(wheel_path), "required": True,
    }]
    cfg["resources"]["C_tabpfn_v2_checkpoints"]["expected_checkpoints"] = {
        "classifier": {"filename": clf_ckpt.name, "size": clf_ckpt.stat().st_size, "sha256": sha256_file(clf_ckpt), "required": True},
        "regressor": {"filename": reg_ckpt.name, "size": reg_ckpt.stat().st_size, "sha256": sha256_file(reg_ckpt), "required": True},
    }
    cfg["runtime_exception"]["allowed_wheel_filenames"] = [wheel_name]
    cfg["gates"]["owner_authorization_granted"] = True
    cfg["gates"]["license_gate_for_private_synthetic_inference"] = True
    cfg["license_assessment"]["summary"]["private_synthetic_inference_qualified"] = True
    cfg_path = td / "fixture_config.json"
    cfg_path.write_text(json.dumps(cfg, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    nb_path = td / "fixture_notebook.ipynb"
    prov_path = td / "fixture_provenance.json"
    prov = build_m34a_1_notebook(root, config_path=cfg_path, notebook_path=nb_path, provenance_path=prov_path, write_files=True, require_locked_config=False)
    return {"input_root": inp, "working_dir": work, "config_path": cfg_path, "notebook_path": nb_path, "provenance": prov}


def _summarize_notebook_run(ns: dict[str, Any], stdout: str, work: Path) -> dict[str, Any]:
    report_path = work / "m34a_1_runtime_diagnostic.json"
    report = json.loads(report_path.read_text(encoding="utf-8")) if report_path.is_file() else None
    sanitized_stdout = stdout[-1200:].replace(str(work), "<working_dir>")
    return {
        "report_written": report_path.is_file(),
        "report_path": "<working_dir>/m34a_1_runtime_diagnostic.json",
        "stdout_tail": sanitized_stdout,
        "mode_declared": ns.get("MODE_DECLARED"),
        "mode_executed": ns.get("MODE_EXECUTED"),
        "gate_failed": ns.get("GATE_EVALUATION", {}).get("failed_gates"),
        "asset_discovery_blockers": ns.get("ASSET_DISCOVERY", {}).get("blockers"),
        "package_init_status": ns.get("PACKAGE_INIT", {}).get("status"),
        "classifier_status": ns.get("TABPFN_CLASSIFIER_RESULT", {}).get("status"),
        "regressor_status": ns.get("TABPFN_REGRESSOR_RESULT", {}).get("status"),
        "survivalpfn_status": ns.get("SURVIVALPN_RESULT", {}).get("status"),
        "combined_smoke_all_passed": ns.get("COMBINED_SMOKE", {}).get("all_three_pretrained_estimators_available_and_passed"),
        "native_integrity_after_init": ns.get("NATIVE_INIT_INTEGRITY", {}).get("all_protected_native_packages_unchanged"),
        "no_submission_csv_generated": ns.get("FINAL_REPORT", {}).get("no_submission_csv_generated"),
        "report_summary": {
            "mode_executed": report.get("mode_executed") if report else None,
            "outstanding_blocker_count": len(report.get("outstanding_blockers", [])) if report else None,
            "classification_package_version": (report.get("tabpfn_classifier_synthetic", {}) or {}).get("package_version") if report else None,
            "survival_package_version": (report.get("survivalpfn_synthetic", {}) or {}).get("package_version") if report else None,
            "no_submission_csv_generated": report.get("no_submission_csv_generated") if report else None,
        } if report else None,
    }


def run_discovery_fixture(repo_root: str | Path) -> dict[str, Any]:
    root = Path(repo_root).resolve()
    with tempfile.TemporaryDirectory(prefix="m34a1-discovery-") as td:
        td = Path(td)
        inp = td / "input"
        work = td / "working"
        inp.mkdir()
        work.mkdir()
        ns, out = execute_notebook_cells(root / M34A_1_NOTEBOOK_PATH, input_root=inp, working_dir=work)
        summary = _summarize_notebook_run(ns, out, work)
        summary["submission_csv_absent"] = not (work / "submission.csv").exists()
        summary["mode_is_discovery"] = summary["mode_executed"] == "MODE_DISCOVERY"
        summary["no_inference_executed"] = all(summary.get(k) == "SKIPPED_MODE_DISCOVERY" for k in ("classifier_status", "regressor_status", "survivalpfn_status"))
        summary["no_package_init"] = summary.get("package_init_status") == "SKIPPED_MODE_DISCOVERY"
        return summary


def run_verified_test_double_fixture(repo_root: str | Path) -> dict[str, Any]:
    root = Path(repo_root).resolve()
    with tempfile.TemporaryDirectory(prefix="m34a1-verified-fixture-") as td:
        td = Path(td)
        fixture = build_verified_test_fixture(root, td)
        orig_run = subprocess.run
        def _fake_pip_run(cmd, *args, **kwargs):
            try:
                cmd = [str(x) for x in cmd]
                if "--target" not in cmd:
                    return types.SimpleNamespace(returncode=2, stdout="", stderr="test-double runner: missing --target")
                target = Path(cmd[cmd.index("--target") + 1])
                wheel = Path(cmd[-1])
                if not wheel.is_file():
                    return types.SimpleNamespace(returncode=3, stdout="", stderr="test-double runner: wheel missing")
                target.mkdir(parents=True, exist_ok=True)
                with zipfile.ZipFile(wheel, "r") as zf:
                    zf.extractall(target)
                return types.SimpleNamespace(returncode=0, stdout="test-double offline wheel extraction complete", stderr="")
            except Exception as exc:
                return types.SimpleNamespace(returncode=4, stdout="", stderr=f"test-double runner error: {type(exc).__name__}: {exc}")
        try:
            subprocess.run = _fake_pip_run
            ns, out = execute_notebook_cells(
                fixture["notebook_path"], input_root=fixture["input_root"], working_dir=fixture["working_dir"],
                extra_modules={"torch": _fake_torch_module()},
            )
        finally:
            subprocess.run = orig_run
        summary = _summarize_notebook_run(ns, out, fixture["working_dir"])
        summary["mocked_api_test_only"] = True
        summary["package_initialization_test_double_only"] = True
        summary["not_real_pretrained_model_verification"] = True
        summary["local_pip_available_or_used"] = False
        summary["test_double_version_markers"] = {
            "classifier_package_version": (ns.get("TABPFN_CLASSIFIER_RESULT", {}) or {}).get("package_version"),
            "survivalpfn_package_version": (ns.get("SURVIVALPN_RESULT", {}) or {}).get("package_version"),
            "torch_version": ns.get("RUNTIME_BASELINE", {}).get("module_probes", {}).get("torch", {}).get("version"),
        }
        summary["mode_is_verified"] = summary["mode_executed"] == "MODE_VERIFIED_RUNTIME"
        summary["package_install_used_controlled_target"] = summary.get("package_init_status") == "INSTALLED" and bool(ns.get("PACKAGE_INIT", {}).get("target"))
        summary["all_three_test_doubles_passed"] = all(summary.get(k) == "PASS" for k in ("classifier_status", "regressor_status", "survivalpfn_status"))
        summary["combined_smoke_test_doubles_passed"] = summary.get("combined_smoke_all_passed") is True
        summary["native_integrity_preserved"] = summary.get("native_integrity_after_init") is True
        summary["submission_csv_absent"] = not (fixture["working_dir"] / "submission.csv").exists()
        summary["fixture_notebook_sha256"] = fixture["provenance"]["notebook_sha256"]
        return summary


def run_actual_survivalpfn_probe(repo_root: str | Path) -> dict[str, Any]:
    root = Path(repo_root).resolve()
    env_python = root / "experiments/local/m8a/venv/bin/python"
    probe_script = root / "scripts/m34a_1_survivalpfn_probe.py"
    ckpt = root / "experiments/local/m8a/checkpoints/survivalpfn_v0.1.pt"
    source = root / "experiments/local/m8a/upstream/survivalpfn"
    if not env_python.is_file() or not ckpt.is_file() or not source.is_dir() or not probe_script.is_file():
        return {
            "status": "NOT_EXECUTED_ENV_OR_ASSET_ABSENT",
            "executed": False, "mocked": False,
            "env_python_present": env_python.is_file(),
            "checkpoint_present": ckpt.is_file(),
            "source_present": source.is_dir(),
            "probe_script_present": probe_script.is_file(),
        }
    with tempfile.TemporaryDirectory(prefix="m34a1-sp-probe-") as td:
        out_json = Path(td) / "survivalpfn_probe.json"
        env = dict(os.environ)
        env.update({"HF_HUB_OFFLINE": "1", "TORCH_FORCE_WEIGHTS_ONLY_LOAD": "1", "CUDA_VISIBLE_DEVICES": "", "OMP_NUM_THREADS": "4", "OPENBLAS_NUM_THREADS": "4"})
        proc = subprocess.run(
            [str(env_python), str(probe_script), "--repo-root", str(root), "--checkpoint", str(ckpt), "--source-root", str(source), "--output", str(out_json)],
            capture_output=True, text=True, timeout=300, env=env, check=False,
        )
        if proc.returncode != 0 or not out_json.is_file():
            return {"status": "FAILED", "executed": False, "mocked": False, "returncode": proc.returncode, "stderr_tail": (proc.stderr or "")[-1000:], "stdout_tail": (proc.stdout or "")[-1000:]}
        res = json.loads(out_json.read_text(encoding="utf-8"))
        res["checkpoint_path"] = "experiments/local/m8a/checkpoints/survivalpfn_v0.1.pt"
        res["source_root"] = "experiments/local/m8a/upstream/survivalpfn"
        res["returncode"] = proc.returncode
        res["probe_script_output_aggregate_only"] = True
        return res


def run_local_verification(repo_root: str | Path = ".") -> dict[str, Any]:
    root = Path(repo_root).resolve()
    t0 = time.perf_counter()
    config, config_raw, config_sha = load_config(root)
    nb_check = verify_m34a_1_notebook(root)
    with tempfile.TemporaryDirectory(prefix="m34a1-regen-") as td:
        td = Path(td)
        prov1 = build_m34a_1_notebook(root, notebook_path=td / "a.ipynb", provenance_path=td / "a.json", write_files=True)
        prov2 = build_m34a_1_notebook(root, notebook_path=td / "b.ipynb", provenance_path=td / "b.json", write_files=True)
        bytes1 = (td / "a.ipynb").read_bytes()
        bytes2 = (td / "b.ipynb").read_bytes()
        committed = (root / M34A_1_NOTEBOOK_PATH).read_bytes()
        regen_ok = bool(bytes1 == bytes2 == committed and prov1["notebook_sha256"] == prov2["notebook_sha256"] == sha256_bytes(committed))
        regen_info = {
            "deterministic_byte_exact_regeneration": regen_ok,
            "regenerated_sha256_a": prov1["notebook_sha256"],
            "regenerated_sha256_b": prov2["notebook_sha256"],
            "committed_sha256": sha256_bytes(committed),
            "size_bytes": len(committed),
        }
    discovery = run_discovery_fixture(root)
    verified_mock = run_verified_test_double_fixture(root)
    actual_survival = run_actual_survivalpfn_probe(root)
    local_tabpfn_present = any((root / p).exists() for p in ("experiments/local/m8a/checkpoints/tabpfn-v2-classifier.ckpt", "experiments/local/m8a/checkpoints/tabpfn-v2-regressor.ckpt"))
    # actual local checkpoint hash verification
    local_ckpt = root / config["resources"]["A_survivalpfn_offline"]["local_ignored_checkpoint"]
    local_ckpt_present = local_ckpt.is_file()
    local_ckpt_sha = sha256_file(local_ckpt) if local_ckpt_present else None
    local_ckpt_matches = bool(local_ckpt_sha == config["resources"]["A_survivalpfn_offline"]["expected_checkpoint"]["sha256"])
    checks = {
        "notebook_policy_scan_pass": nb_check["all_checks_passed"],
        "notebook_deterministic_regeneration": regen_ok,
        "discovery_fixture_mode_discovery": discovery["mode_is_discovery"],
        "discovery_fixture_report_written": discovery["report_written"],
        "discovery_fixture_no_inference": discovery["no_inference_executed"],
        "discovery_fixture_no_package_init": discovery["no_package_init"],
        "discovery_fixture_no_submission": discovery["submission_csv_absent"],
        "verified_fixture_test_doubles_mode_verified": verified_mock["mode_is_verified"],
        "verified_fixture_controlled_install_pass": verified_mock["package_install_used_controlled_target"],
        "verified_fixture_all_three_test_doubles_pass": verified_mock["all_three_test_doubles_passed"],
        "verified_fixture_combined_smoke_pass": verified_mock["combined_smoke_test_doubles_passed"],
        "verified_fixture_native_integrity": verified_mock["native_integrity_preserved"],
        "verified_fixture_no_submission": verified_mock["submission_csv_absent"],
        "actual_local_survivalpfn_checkpoint_hash_match": local_ckpt_matches,
        "actual_local_survivalpfn_synthetic_pass": actual_survival.get("status") == "PASS" and actual_survival.get("executed") is True and actual_survival.get("mocked") is False,
        "actual_local_tabpfn_assets_absent_expected": not local_tabpfn_present,
        "discovery_and_verified_modes_distinct": discovery["mode_executed"] != verified_mock["mode_executed"],
    }
    return {
        "schema_version": "m34a-1-local-verification-v1",
        "milestone": "M34A.1",
        "date": config["date"],
        "aggregate_only_no_patient_identifiers": True,
        "config_sha256": config_sha,
        "notebook_provenance_check": nb_check,
        "deterministic_regeneration": regen_info,
        "discovery_mode_fixture_result": discovery,
        "verified_runtime_test_double_result": verified_mock,
        "actual_local_survivalpfn_result": actual_survival,
        "actual_local_tabpfn_result": {
            "status": "NOT_EXECUTED_LOCAL_ASSETS_ABSENT" if not local_tabpfn_present else "LOCAL_ASSETS_PRESENT_NOT_EXECUTED_IN_THIS_HARNESS",
            "executed": False, "mocked": False,
            "reason": "TabPFN package, offline wheels and both TabPFN v2 checkpoints are absent locally; no download or install performed. Only test-double API wiring was verified.",
            "local_tabpfn_assets_present": local_tabpfn_present,
        },
        "local_survivalpfn_ignored_asset_check": {
            "relative_path": config["resources"]["A_survivalpfn_offline"]["local_ignored_checkpoint"],
            "present": local_ckpt_present, "sha256": local_ckpt_sha,
            "expected_sha256": config["resources"]["A_survivalpfn_offline"]["expected_checkpoint"]["sha256"],
            "hash_matches": local_ckpt_matches,
            "size_bytes": local_ckpt.stat().st_size if local_ckpt_present else None,
            "expected_size_bytes": config["resources"]["A_survivalpfn_offline"]["expected_checkpoint"]["size"],
            "not_committed_to_git": True,
        },
        "checks": checks,
        "all_local_checks_passed": all(checks.values()),
        "runtime_seconds": float(time.perf_counter() - t0),
        "mocked_vs_actual_distinction": {
            "mocked_api_tests": ["verified_runtime_test_double_result (fake TabPFN wheel/source and fake torch; API wiring only)"],
            "actual_local_pretrained_execution": ["actual_local_survivalpfn_result (real local ignored SurvivalPFN v0.1 checkpoint and local upstream source in existing isolated CPU environment; synthetic fixture only)"],
            "not_executed_actual": ["TabPFN v2 classifier/regressor (local assets absent; Kaggle attachment required)"],
        },
    }

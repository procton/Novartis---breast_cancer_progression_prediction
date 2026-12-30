"""Subprocess client for the isolated M8B CatBoost worker."""

from __future__ import annotations

import json
import os
import subprocess
import sys
import time
from pathlib import Path
from typing import Any, Mapping

import numpy as np

from .config import M32B_WORKER_PYTHON, sha256_file

WORKER_ENV = {
    "OMP_NUM_THREADS": "1",
    "MKL_NUM_THREADS": "1",
    "OPENBLAS_NUM_THREADS": "1",
    "NUMEXPR_NUM_THREADS": "1",
    "PYTHONHASHSEED": "0",
    "CATBOOST_NO_GPU": "1",
}


class M32BWorkerClientError(RuntimeError):
    """Worker unavailable, failed, wrong environment or invalid output."""


def worker_environment_info(repo_root: str | Path) -> dict[str, Any]:
    root = Path(repo_root).resolve()
    python = root / M32B_WORKER_PYTHON
    info: dict[str, Any] = {
        "worker_python_relative": M32B_WORKER_PYTHON,
        "worker_python_exists": python.is_file(),
        "worker_python_executable": bool(python.is_file() and os.access(python, os.X_OK)),
        "worker_python_sha256": sha256_file(python) if python.is_file() else None,
        "main_python_executable": sys.executable,
        "expected_worker_python_version": "3.12.12",
        "expected_catboost_distribution": "catboost==1.2.10",
        "expected_catboost_module": "1.2.10",
        "environment_modified": False,
        "package_installation_performed": False,
    }
    if not info["worker_python_executable"]:
        info["blocker"] = f"Existing CatBoost worker interpreter not executable: {M32B_WORKER_PYTHON}"
        return info
    probe = (
        "import json,sys,importlib,importlib.metadata as md\n"
        "info={'python_version':sys.version.split()[0],'executable':sys.executable}\n"
        "for name in ('numpy','pandas','scipy'):\n"
        "    try: info[name+'_version']=str(importlib.import_module(name).__version__)\n"
        "    except Exception as e: info[name+'_error']=type(e).__name__\n"
        "try:\n"
        "    import catboost; info['catboost_module_version']=str(catboost.__version__); info['catboost_import_ok']=True\n"
        "except Exception as e: info['catboost_import_ok']=False; info['catboost_import_error']=type(e).__name__+': '+str(e)\n"
        "try: info['catboost_distribution_version']=md.version('catboost')\n"
        "except Exception as e: info['catboost_distribution_error']=type(e).__name__\n"
        "info['torch_imported']='torch' in sys.modules; info['tensorflow_imported']='tensorflow' in sys.modules; info['xgboost_imported']='xgboost' in sys.modules\n"
        "print(json.dumps(info,sort_keys=True))\n"
    )
    proc = subprocess.run(
        [str(python), "-c", probe], cwd=root, capture_output=True, text=True,
        env={**os.environ, **WORKER_ENV}, timeout=120, check=False,
    )
    if proc.returncode != 0:
        info["worker_probe_error"] = (proc.stderr or proc.stdout)[-800:]
        info["blocker"] = "CatBoost worker environment probe failed"
        return info
    try:
        parsed = json.loads(proc.stdout.strip().splitlines()[-1])
    except Exception as exc:
        info["worker_probe_error"] = f"JSON parse failure: {exc}"
        info["blocker"] = "CatBoost worker probe output unreadable"
        return info
    info["worker_probe"] = parsed
    problems = []
    if parsed.get("python_version") != "3.12.12":
        problems.append(f"python_version={parsed.get('python_version')}")
    if parsed.get("catboost_module_version") != "1.2.10":
        problems.append(f"catboost_module={parsed.get('catboost_module_version')}")
    if parsed.get("catboost_distribution_version") != "1.2.10":
        problems.append(f"catboost_distribution={parsed.get('catboost_distribution_version')}")
    if parsed.get("torch_imported") or parsed.get("tensorflow_imported"):
        problems.append("prohibited_torch_or_tensorflow_imported")
    if problems:
        info["blocker"] = "CatBoost worker environment mismatch: " + ", ".join(problems)
    return info


def _run_worker(repo_root: str | Path, job_dir: str | Path, request: Mapping[str, Any],
                arrays: Mapping[str, np.ndarray] | None, timeout: int = 1500) -> tuple[dict[str, Any], dict[str, np.ndarray]]:
    root = Path(repo_root).resolve()
    python = root / M32B_WORKER_PYTHON
    if not python.is_file() or not os.access(python, os.X_OK):
        raise M32BWorkerClientError(f"Worker interpreter unavailable: {M32B_WORKER_PYTHON}")
    jdir = Path(job_dir)
    jdir.mkdir(parents=True, exist_ok=True)
    stamp = f"job_{os.getpid()}_{time.time_ns()}"
    req_path = jdir / f"{stamp}_request.json"
    out_path = jdir / f"{stamp}_output.json"
    req_path.write_text(json.dumps(request, indent=2, sort_keys=True, allow_nan=False) + "\n", encoding="utf-8")
    if arrays is not None:
        np.savez_compressed(out_path.with_suffix(".req.npz"), **{
            k: (np.asarray(v) if np.asarray(v).dtype.kind in ("U", "S") else np.asarray(v, dtype=float))
            for k, v in arrays.items()
        })
    env = {**os.environ, **WORKER_ENV}
    t0 = time.perf_counter()
    proc = subprocess.run(
        [str(python), str(root / "src/novartis_pfs/m32b/catboost_worker.py"), str(req_path), str(out_path)],
        cwd=root, capture_output=True, text=True, env=env, timeout=timeout, check=False,
    )
    wall = time.perf_counter() - t0
    if proc.returncode != 0 or not out_path.is_file():
        detail_path = out_path
        detail = detail_path.read_text(encoding="utf-8")[:800] if detail_path.is_file() else (proc.stderr or proc.stdout)[-1500:]
        raise M32BWorkerClientError(f"M32B CatBoost worker failed (rc={proc.returncode}): {detail}")
    meta = json.loads(out_path.read_text(encoding="utf-8"))
    if meta.get("status") == "FAILED":
        raise M32BWorkerClientError(f"Worker reported failure: {meta}")
    out_arrays: dict[str, np.ndarray] = {}
    if arrays is not None:
        if meta.get("schema_version") != "m32b-catboost-worker-result-v1":
            raise M32BWorkerClientError("Unexpected worker output schema")
        arr_path = Path(meta.get("arrays_npz", ""))
        if not arr_path.is_file():
            raise M32BWorkerClientError("Worker output arrays npz missing")
        with np.load(arr_path, allow_pickle=False) as z:
            for k in z.files:
                arr = np.asarray(z[k], dtype=float)
                if not np.isfinite(arr).all():
                    raise M32BWorkerClientError(f"Non-finite worker output array: {k}")
                out_arrays[k] = arr
        try:
            arr_path.unlink()
        except OSError:
            pass
    for p in (req_path, out_path.with_suffix(".req.npz"), out_path):
        try:
            p.unlink()
        except OSError:
            pass
    meta["client_observed_wall_seconds"] = float(wall)
    return meta, out_arrays


def run_catboost_self_test(repo_root: str | Path, job_dir: str | Path) -> dict[str, Any]:
    meta, _ = _run_worker(repo_root, job_dir, {"schema_version": "m32b-catboost-worker-self-test-v1", "mode": "self_test"}, None, timeout=180)
    if meta.get("schema_version") != "m32b-catboost-objective-verification-v1":
        raise M32BWorkerClientError("Unexpected self-test schema")
    return meta


def run_catboost_fold_job(repo_root: str | Path, job_dir: str | Path, request: Mapping[str, Any],
                          arrays: Mapping[str, np.ndarray]) -> tuple[dict[str, Any], dict[str, np.ndarray]]:
    return _run_worker(repo_root, job_dir, request, arrays, timeout=1500)

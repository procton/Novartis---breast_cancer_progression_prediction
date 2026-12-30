"""Subprocess client for the isolated M31B scikit-learn worker."""

from __future__ import annotations

import json
import os
import subprocess
import sys
import time
from pathlib import Path
from typing import Any, Mapping

import numpy as np

from .config import M31B_WORKER_PYTHON

WORKER_ENV = {
    "OMP_NUM_THREADS": "1",
    "MKL_NUM_THREADS": "1",
    "OPENBLAS_NUM_THREADS": "1",
    "NUMEXPR_NUM_THREADS": "1",
    "PYTHONHASHSEED": "0",
}


class M31BWorkerError(RuntimeError):
    """Worker unavailable, failed, prohibited import or invalid output."""


def worker_environment_info(repo_root: str | Path) -> dict[str, Any]:
    root = Path(repo_root).resolve()
    python = root / M31B_WORKER_PYTHON
    info: dict[str, Any] = {
        "worker_python_relative": M31B_WORKER_PYTHON,
        "worker_python_exists": python.is_file(),
        "worker_python_executable": bool(python.is_file() and os.access(python, os.X_OK)),
        "main_python_executable": sys.executable,
        "main_sklearn_available": False,
        "worker_sklearn_available": False,
    }
    try:
        import sklearn  # type: ignore

        info["main_sklearn_available"] = True
        info["main_sklearn_version"] = str(sklearn.__version__)
    except Exception as exc:
        info["main_sklearn_import_error"] = f"{type(exc).__name__}: {exc}"
    if not info["worker_python_executable"]:
        info["blocker"] = f"Existing CPU-compatible worker interpreter not executable: {M31B_WORKER_PYTHON}"
        return info
    probe = (
        "import json,sys,importlib.metadata as md\n"
        "info={'sklearn_available':False,'torch_imported':False,'tensorflow_imported':False,'xgboost_imported':False}\n"
        "for name in ('numpy','pandas','scipy'):\n    try:\n        m=__import__(name); info[name+'_version']=str(m.__version__)\n    except Exception as e: info[name+'_error']=type(e).__name__\n"
        "try:\n    import sklearn; info['sklearn_available']=True; info['sklearn_version']=str(sklearn.__version__)\n"
        "except Exception as e: info['sklearn_import_error']=type(e).__name__+': '+str(e)\n"
        "info['sklearn_distribution_version']=md.version('scikit-learn') if info['sklearn_available'] else None\n"
        "info['torch_imported']='torch' in sys.modules; info['tensorflow_imported']='tensorflow' in sys.modules; info['xgboost_imported']='xgboost' in sys.modules\n"
        "info['python_version']=sys.version.split()[0]; info['executable']=sys.executable\n"
        "print(json.dumps(info,sort_keys=True))\n"
    )
    proc = subprocess.run(
        [str(python), "-c", probe], cwd=root, capture_output=True, text=True,
        env={**os.environ, **WORKER_ENV}, timeout=120, check=False,
    )
    if proc.returncode != 0:
        info["worker_probe_error"] = (proc.stderr or proc.stdout)[-500:]
        info["blocker"] = "Worker sklearn/import probe failed; no estimator substituted."
        return info
    try:
        parsed = json.loads(proc.stdout.strip().splitlines()[-1])
    except Exception as exc:
        info["worker_probe_error"] = f"JSON parse failure: {exc}"
        return info
    info["worker_probe"] = parsed
    info["worker_sklearn_available"] = bool(parsed.get("sklearn_available"))
    if not info["worker_sklearn_available"]:
        info["blocker"] = f"scikit-learn unavailable in worker: {parsed.get('sklearn_import_error')}"
    if parsed.get("torch_imported") or parsed.get("tensorflow_imported") or parsed.get("xgboost_imported"):
        info["blocker"] = "Worker probe imported prohibited module"
    return info


def run_worker_job(
    *,
    repo_root: str | Path,
    job_dir: str | Path,
    request: Mapping[str, Any],
    arrays: Mapping[str, np.ndarray],
) -> tuple[dict[str, Any], dict[str, np.ndarray]]:
    root = Path(repo_root).resolve()
    python = root / M31B_WORKER_PYTHON
    if not python.is_file() or not os.access(python, os.X_OK):
        raise M31BWorkerError(f"Worker interpreter unavailable: {M31B_WORKER_PYTHON}")
    jdir = Path(job_dir)
    jdir.mkdir(parents=True, exist_ok=True)
    stamp = f"job_{os.getpid()}_{time.time_ns()}"
    req_path = jdir / f"{stamp}_request.json"
    out_path = jdir / f"{stamp}_output.json"
    req_path.write_text(json.dumps(request, indent=2, sort_keys=True, allow_nan=False) + "\n", encoding="utf-8")
    # Worker reads arrays from output_path.with_suffix('.req.npz').
    arr_req_path = out_path.with_suffix(".req.npz")
    np.savez_compressed(arr_req_path, **{k: np.asarray(v, dtype=float) for k, v in arrays.items()})
    env = {**os.environ, **WORKER_ENV}
    t0 = time.perf_counter()
    proc = subprocess.run(
        [str(python), str(root / "src/novartis_pfs/m31b/worker.py"), str(req_path), str(out_path)],
        cwd=root, capture_output=True, text=True, env=env, timeout=7000, check=False,
    )
    wall = time.perf_counter() - t0
    if proc.returncode != 0 or not out_path.is_file():
        raise M31BWorkerError(f"M31B worker failed (rc={proc.returncode}): {(proc.stderr or proc.stdout)[-1500:]}")
    meta = json.loads(out_path.read_text(encoding="utf-8"))
    if meta.get("schema_version") != "m31b-worker-result-v1":
        raise M31BWorkerError("Unexpected worker output schema")
    envm = meta.get("environment", {})
    if envm.get("torch_imported") or envm.get("tensorflow_imported") or envm.get("xgboost_imported"):
        raise M31BWorkerError("Prohibited module imported in worker environment")
    if meta.get("prohibited_torch_tensorflow_imported") is not False:
        raise M31BWorkerError("Worker did not attest absence of prohibited imports")
    arr_path = Path(meta.get("arrays_npz", ""))
    if not arr_path.is_file():
        raise M31BWorkerError("Worker output arrays npz missing")
    out_arrays: dict[str, np.ndarray] = {}
    with np.load(arr_path, allow_pickle=False) as z:
        for k in z.files:
            arr = np.asarray(z[k], dtype=float)
            if not bool(np.isfinite(arr).all()):
                raise M31BWorkerError(f"Non-finite worker output array: {k}")
            out_arrays[k] = arr
    meta["client_observed_wall_seconds"] = float(wall)
    for p in (req_path, arr_req_path, out_path, arr_path):
        try:
            p.unlink()
        except OSError:
            pass
    return meta, out_arrays

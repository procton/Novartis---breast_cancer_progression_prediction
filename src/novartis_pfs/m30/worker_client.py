"""Subprocess client for the isolated existing sklearn RMST12 worker."""

from __future__ import annotations

import json
import os
import subprocess
import sys
import time
from pathlib import Path
from typing import Any, Mapping, Sequence

import numpy as np

from novartis_pfs.m30.config import RMST_WORKER_PYTHON

WORKER_ENV = {
    "OMP_NUM_THREADS": "1",
    "MKL_NUM_THREADS": "1",
    "OPENBLAS_NUM_THREADS": "1",
    "NUMEXPR_NUM_THREADS": "1",
    "PYTHONHASHSEED": "0",
}


class M30WorkerError(RuntimeError):
    """Worker unavailable, failed or returned invalid output."""


def worker_environment_info(repo_root: str | Path) -> dict[str, Any]:
    root = Path(repo_root).resolve()
    python = root / RMST_WORKER_PYTHON
    info: dict[str, Any] = {
        "worker_python_relative": RMST_WORKER_PYTHON,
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
        info["blocker"] = (
            f"Existing CPU-compatible worker interpreter not executable: {RMST_WORKER_PYTHON}; "
            "no package installation or estimator substitution performed."
        )
        return info
    probe_code = (
        "import json,sys,importlib.metadata as md\n"
        "info={'sklearn_available':False,'torch_imported':False,'tensorflow_imported':False}\n"
        "for name in ('numpy','pandas','scipy'):\n"
        "    try:\n        m=__import__(name); info[name+'_version']=str(m.__version__)\n"
        "    except Exception as e: info[name+'_error']=type(e).__name__\n"
        "try:\n"
        "    import sklearn; info['sklearn_available']=True; info['sklearn_version']=str(sklearn.__version__)\n"
        "except Exception as e: info['sklearn_import_error']=type(e).__name__+': '+str(e)\n"
        "info['sklearn_distribution_version']=md.version('scikit-learn') if info['sklearn_available'] else None\n"
        "info['torch_imported']='torch' in sys.modules\n"
        "info['tensorflow_imported']='tensorflow' in sys.modules\n"
        "info['xgboost_imported']='xgboost' in sys.modules\n"
        "info['python_version']=sys.version.split()[0]\n"
        "info['executable']=sys.executable\n"
        "print(json.dumps(info,sort_keys=True))\n"
    )
    env = {**os.environ, **WORKER_ENV}
    proc = subprocess.run(
        [str(python), "-c", probe_code], cwd=root, capture_output=True, text=True,
        env=env, timeout=120, check=False,
    )
    if proc.returncode != 0:
        info["worker_probe_error"] = (proc.stderr or proc.stdout)[-500:]
        info["blocker"] = "Worker sklearn/import probe failed; no estimator substitution performed."
        return info
    try:
        parsed = json.loads(proc.stdout.strip().splitlines()[-1])
    except Exception as exc:
        info["worker_probe_error"] = f"JSON parse failure: {exc}"
        return info
    info["worker_probe"] = parsed
    info["worker_sklearn_available"] = bool(parsed.get("sklearn_available"))
    if not info["worker_sklearn_available"]:
        info["blocker"] = (
            "scikit-learn unavailable in existing worker interpreter "
            f"({RMST_WORKER_PYTHON}): {parsed.get('sklearn_import_error')}; "
            "no installation or silent estimator substitution performed."
        )
    return info


def run_worker_job(
    *,
    repo_root: str | Path,
    job_dir: str | Path,
    request: Mapping[str, Any],
    arrays: Mapping[str, np.ndarray],
) -> tuple[dict[str, Any], dict[str, np.ndarray]]:
    root = Path(repo_root).resolve()
    python = root / RMST_WORKER_PYTHON
    if not python.is_file() or not os.access(python, os.X_OK):
        raise M30WorkerError(f"Worker interpreter unavailable: {RMST_WORKER_PYTHON}")
    jdir = Path(job_dir)
    jdir.mkdir(parents=True, exist_ok=True)
    stamp = f"job_{os.getpid()}_{time.time_ns()}"
    req_path = jdir / f"{stamp}_request.json"
    out_path = jdir / f"{stamp}_output.json"
    npz_path = req_path.with_suffix(".npz")
    req_path.write_text(json.dumps(request, indent=2, sort_keys=True, allow_nan=False) + "\n", encoding="utf-8")
    np.savez_compressed(npz_path, **{k: np.asarray(v, dtype=float) for k, v in arrays.items()})
    env = {**os.environ, **WORKER_ENV}
    t0 = time.perf_counter()
    proc = subprocess.run(
        [str(python), str(root / "src/novartis_pfs/m30/rmst_worker.py"), str(req_path), str(out_path)],
        cwd=root, capture_output=True, text=True, env=env, timeout=6000, check=False,
    )
    wall = time.perf_counter() - t0
    if proc.returncode != 0 or not out_path.is_file():
        raise M30WorkerError(
            f"RMST12 worker failed (rc={proc.returncode}): {(proc.stderr or proc.stdout)[-1200:]}"
        )
    meta = json.loads(out_path.read_text(encoding="utf-8"))
    if meta.get("schema_version") != "m30-rmst-worker-result-v1":
        raise M30WorkerError("Unexpected worker output schema")
    if meta.get("environment", {}).get("torch_imported") or meta.get("environment", {}).get("tensorflow_imported"):
        raise M30WorkerError("Prohibited torch/tensorflow import in worker environment")
    if meta.get("prohibited_torch_tensorflow_imported") is not False:
        raise M30WorkerError("Worker did not attest absence of prohibited imports")
    arr_path = Path(meta.get("arrays_npz", ""))
    if not arr_path.is_file():
        raise M30WorkerError("Worker output arrays npz missing")
    out_arrays: dict[str, np.ndarray] = {}
    with np.load(arr_path, allow_pickle=False) as z:
        for k in z.files:
            arr = np.asarray(z[k], dtype=float)
            if not bool(np.isfinite(arr).all()):
                raise M30WorkerError(f"Non-finite worker output array: {k}")
            out_arrays[k] = arr
    meta["client_observed_wall_seconds"] = float(wall)
    meta["request_path"] = str(req_path.relative_to(root)) if req_path.is_relative_to(root) else str(req_path)
    meta["output_path"] = str(out_path.relative_to(root)) if out_path.is_relative_to(root) else str(out_path)
    # Cleanup ephemeral job files (checkpoints are stored separately in fold/worker cache).
    for p in (req_path, npz_path, out_path, arr_path):
        try:
            p.unlink()
        except OSError:
            pass
    return meta, out_arrays

#!/usr/bin/env python3
"""Isolated-venv M9.3 CPU survival worker.

Runs under experiments/local/m8b/venv_cpu/bin/python. For each requested
candidate/fold job, validates the locked M8B candidate config, calls the accepted
M8B CPU adapter once with concatenated training/clean/stress query rows (one fit
and one prediction call from the same fitted state), splits predictions by case
and persists atomic per-candidate result artifacts. Never accesses hidden data.
"""

from __future__ import annotations

import hashlib
import importlib.metadata as md
import json
import os
import platform
import resource
import sys
import time
from pathlib import Path

import numpy as np

WORKER_SCHEMA = "m9-3-worker-result-v1"
WORKER_PROTOCOL = "m9-3-cpu-worker-v1"


def _sha256_text(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def _canonical_json(obj) -> str:
    return json.dumps(obj, sort_keys=True, separators=(",", ":"), allow_nan=False)


def _sha256_file(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _array_fingerprint(arr: np.ndarray) -> str:
    a = np.ascontiguousarray(np.asarray(arr, dtype=np.float64).astype("<f8"))
    return hashlib.sha256(a.tobytes()).hexdigest()


def _atomic_write_json(path: Path, payload: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + f".tmp.{os.getpid()}")
    tmp.write_text(json.dumps(payload, sort_keys=True, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    tmp.replace(path)


def _atomic_write_npz(path: Path, arrays: dict[str, np.ndarray]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + f".tmp.{os.getpid()}.npz")
    np.savez_compressed(tmp, **arrays)
    tmp.replace(path)


def _load_inputs(npz_path: Path) -> dict[str, np.ndarray]:
    with np.load(npz_path, allow_pickle=False) as z:
        return {str(k): np.asarray(z[k]) for k in z.files}


def main() -> int:
    if len(sys.argv) != 2:
        raise SystemExit("Usage: cpu_worker.py REQUEST_JSON")
    request_path = Path(sys.argv[1]).resolve()
    request = json.loads(request_path.read_text(encoding="utf-8"))
    if request.get("worker_protocol") != WORKER_PROTOCOL:
        raise SystemExit("Invalid M9.3 worker protocol")
    repo_src = Path(__file__).resolve().parents[2]
    if str(repo_src) not in sys.path:
        sys.path.insert(0, str(repo_src))
    from novartis_pfs.m8b.cpu_survival import predict_cpu_candidate

    m8b_config_path = Path(request["m8b_config_path"]).resolve()
    m8b_config = json.loads(m8b_config_path.read_text(encoding="utf-8"))
    candidates_by_id = {
        str(c["candidate_id"]): c
        for c in m8b_config["candidates"]
        if c.get("execution_scope") == "local_cpu_isolated"
    }
    arrays = _load_inputs(Path(request["input_npz"]))
    packages = {}
    for name in ("numpy", "pandas", "scipy", "scikit-learn", "scikit-survival", "catboost", "xgboost-cpu"):
        try:
            packages[name] = md.version(name)
        except Exception:
            packages[name] = None
    completed = []
    for job in request["jobs"]:
        candidate_id = str(job["candidate_id"])
        candidate = candidates_by_id.get(candidate_id)
        if candidate is None:
            raise RuntimeError(f"M9.3 worker unknown M8B CPU candidate: {candidate_id}")
        if candidate != job["candidate_config"]:
            raise RuntimeError(f"M9.3 worker candidate config mismatch vs locked M8B config: {candidate_id}")
        if candidate.get("execution_scope") != "local_cpu_isolated" or candidate.get("device") != "cpu":
            raise RuntimeError(f"M9.3 worker candidate is not local isolated CPU: {candidate_id}")
        prefix = str(job["job_prefix"])
        X_train = np.asarray(arrays[f"{prefix}__X_train"], dtype=np.float32)
        time_train = np.asarray(arrays[f"{prefix}__time_train"], dtype=float).reshape(-1)
        event_train = np.asarray(arrays[f"{prefix}__event_train"], dtype=int).reshape(-1)
        X_query = np.asarray(arrays[f"{prefix}__X_query"], dtype=np.float32)
        case_ids = [str(x) for x in job["case_ids"]]
        case_row_counts = {str(k): int(v) for k, v in job["case_row_counts"].items()}
        if set(case_row_counts) != set(case_ids):
            raise RuntimeError(f"M9.3 worker case order mismatch: {candidate_id}")
        n_train = int(job["n_train"])
        if X_train.ndim != 2 or X_query.ndim != 2 or X_train.shape[1] != X_query.shape[1]:
            raise RuntimeError(f"M9.3 worker feature matrix shape mismatch: {candidate_id}")
        if len(time_train) != len(X_train) or len(event_train) != len(X_train) or n_train != len(X_train):
            raise RuntimeError(f"M9.3 worker training target length mismatch: {candidate_id}")
        if not (bool(np.isfinite(X_train).all()) and bool(np.isfinite(X_query).all())):
            raise RuntimeError(f"M9.3 worker non-finite feature values: {candidate_id}")
        if not bool(np.isfinite(time_train).all()) or bool(np.any(time_train <= 0.0)):
            raise RuntimeError(f"M9.3 worker landmark-relative time must be finite >0: {candidate_id}")
        if not bool(np.isin(event_train, [0, 1]).all()) or int(np.sum(event_train)) == 0:
            raise RuntimeError(f"M9.3 worker invalid event indicator vector: {candidate_id}")
        if sum(case_row_counts.values()) != len(X_query):
            raise RuntimeError(f"M9.3 worker query row count mismatch: {candidate_id}")
        if case_ids[0] != "train_reference" or case_row_counts["train_reference"] != n_train:
            raise RuntimeError(f"M9.3 worker first query block must be training reference: {candidate_id}")
        if not bool(np.array_equal(X_query[:n_train], X_train)):
            raise RuntimeError(f"M9.3 worker training reference query block differs from X_train: {candidate_id}")
        if int(job.get("expected_encoded_feature_count", -1)) != int(X_train.shape[1]):
            raise RuntimeError(f"M9.3 worker encoded feature count mismatch: {candidate_id}")
        t0 = time.perf_counter()
        res = predict_cpu_candidate(candidate, X_train, time_train, event_train, X_query)
        call_seconds = time.perf_counter() - t0
        preds = np.asarray(res["predictions"], dtype=np.float64).reshape(-1)
        if len(preds) != len(X_query) or not bool(np.isfinite(preds).all()):
            raise RuntimeError(f"M9.3 worker adapter returned invalid predictions: {candidate_id}")
        meta = dict(res["metadata"])
        if meta.get("model_kind") != candidate["model_kind"]:
            raise RuntimeError(f"M9.3 worker adapter metadata model_kind mismatch: {candidate_id}")
        if meta.get("risk_conversion") != candidate["primary_risk_conversion"]:
            raise RuntimeError(f"M9.3 worker adapter risk conversion mismatch: {candidate_id}")
        split_arrays: dict[str, np.ndarray] = {}
        offset = 0
        for cid in case_ids:
            count = int(case_row_counts[cid])
            split_arrays[cid] = preds[offset:offset + count].copy()
            offset += count
        if offset != len(preds):
            raise RuntimeError(f"M9.3 worker prediction split mismatch: {candidate_id}")
        npz_path = Path(job["result_npz"])
        json_path = Path(job["result_json"])
        _atomic_write_npz(npz_path, split_arrays)
        meta_out = {
            "schema_version": WORKER_SCHEMA,
            "worker_protocol": WORKER_PROTOCOL,
            "m9_3_config_sha256": request["m9_3_config_sha256"],
            "m9b_config_sha256": request["m9b_config_sha256"],
            "fold": dict(request["fold"]),
            "candidate_id": candidate_id,
            "candidate_config_sha256": _sha256_text(_canonical_json(candidate)),
            "model_kind": candidate["model_kind"],
            "feature_representation": candidate["feature_representation"],
            "case_ids": case_ids,
            "case_row_counts": case_row_counts,
            "n_train": n_train,
            "query_row_count": int(len(X_query)),
            "encoded_feature_count": int(X_train.shape[1]),
            "time_train_min": float(np.min(time_train)),
            "time_train_max": float(np.max(time_train)),
            "event_train_count": int(np.sum(event_train)),
            "censored_train_count": int(len(event_train) - np.sum(event_train)),
            "single_adapter_call_same_fitted_state_for_all_cases": True,
            "adapter_call_seconds": float(call_seconds),
            "worker_wall_seconds": float(call_seconds),
            "worker_peak_rss_kb": int(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss),
            "python_version": platform.python_version(),
            "packages": packages,
            "adapter_metadata": meta,
            "prediction_fingerprints": {cid: _array_fingerprint(arr) for cid, arr in split_arrays.items()},
            "npz_sha256": _sha256_file(npz_path),
        }
        meta_out["artifact_checksum_sha256"] = _sha256_text(_canonical_json(meta_out))
        _atomic_write_json(json_path, meta_out)
        completed.append(candidate_id)
    print(json.dumps({"status": "PASS", "completed_candidates": completed}, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

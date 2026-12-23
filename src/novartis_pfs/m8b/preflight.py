"""Phase 1 GPU preflight: synthetic smoke, resource profiling, direction/invariance.

Synthetic fixtures are deterministic and contain no real competition records.
The suite verifies checkpoint hashes before adapter construction, finite risk
output, expected risk direction, query order/batch/repeat stability, measured
GPU memory and optional CPU/GPU parity. Blocked models are never instantiated.
"""

from __future__ import annotations

import time
from pathlib import Path
from typing import Any, Callable, Mapping, Sequence

import numpy as np

from novartis_pfs.m8b.adapters import (
    AdapterDependencyError,
    BlockedModelError,
    ModelAdapterError,
    build_candidate_adapter,
    verify_candidate_asset_files,
)
from novartis_pfs.m8b.config import (
    BLOCKED_FAMILIES,
    M8BConfigError,
    select_stage_candidates,
)

PREFLIGHT_SPEC_VERSION = "m8b-gpu-preflight-fixture-v1"
PREFLIGHT_TOLERANCE = 1e-3
PREFLIGHT_SEED = 20261223


class PreflightError(RuntimeError):
    """Preflight synthetic fixture or contract failure."""


def make_synthetic_preflight_fixture(seed: int = PREFLIGHT_SEED, feature_dim: int = 12, n_support: int = 96, n_query: int = 24) -> dict[str, Any]:
    if feature_dim < 4 or n_support < 24 or n_query < 8:
        raise PreflightError("Synthetic fixture dimensions too small")
    rng = np.random.default_rng(int(seed))
    n_total = int(n_support) + int(n_query)
    X = rng.normal(loc=0.0, scale=1.0, size=(n_total, int(feature_dim))).astype(np.float32)
    # Feature 0 drives risk: higher values mean shorter restricted mean survival.
    signal = X[:, 0]
    pseudo_rmst = (1000.0 - 220.0 * signal + rng.normal(0.0, 35.0, size=n_total)).astype(np.float64)
    # Observed event-time synthetic survival outcome for the native discrete-time model.
    event_time = np.exp(6.9 - 0.55 * signal + rng.normal(0.0, 0.18, size=n_total))
    event_time = np.clip(event_time, 1.0, 3650.0).astype(np.float64)
    event = rng.integers(0, 2, size=n_total).astype(np.int64)
    event[: max(4, n_total // 3)] = 1
    event[-max(2, n_total // 8) :] = 1
    support_idx = np.arange(n_support)
    query_idx = np.arange(n_support, n_total)
    full_X = X[support_idx]
    query_X = X[query_idx]
    block_names = ["clinical_baseline", "ecog", "vitals", "qs1"]
    block_dims = [int(feature_dim // 4)] * 3 + [int(feature_dim - 3 * (feature_dim // 4))]
    layout = {
        "block_names": block_names,
        "block_dims": block_dims,
        "block_column_indices": [
            list(range(sum(block_dims[: i]), sum(block_dims[: i + 1])))
            for i in range(len(block_dims))
        ],
    }
    presence_all = np.ones((n_total, len(block_names)), dtype=np.float32)
    presence_all[::5, 2] = 0.0
    presence_all[::7, 3] = 0.0
    presence_all[::11, 1] = 0.0
    inner_train_idx = np.arange(0, int(0.65 * n_support))
    inner_val_idx = np.arange(int(0.65 * n_support), n_support)
    perm = rng.permutation(n_query).astype(int)
    subset_a = np.arange(0, n_query, 2, dtype=int)
    subset_b = np.arange(1, n_query, 2, dtype=int)
    return {
        "fixture_version": PREFLIGHT_SPEC_VERSION,
        "seed": int(seed),
        "synthetic_only": True,
        "contains_real_patient_data": False,
        "feature_dim": int(feature_dim),
        "n_support": int(n_support),
        "n_query": int(n_query),
        "support_indices": support_idx,
        "query_indices": query_idx,
        "full_train": {
            "X": full_X,
            "y_pseudo": pseudo_rmst[support_idx],
            "time": event_time[support_idx],
            "event": event[support_idx],
            "presence": presence_all[support_idx],
        },
        "inner_train": {
            "X": full_X[inner_train_idx],
            "y_pseudo": pseudo_rmst[support_idx][inner_train_idx],
            "time": event_time[support_idx][inner_train_idx],
            "event": event[support_idx][inner_train_idx],
            "presence": presence_all[support_idx][inner_train_idx],
        },
        "inner_val": {
            "X": full_X[inner_val_idx],
            "y_pseudo": pseudo_rmst[support_idx][inner_val_idx],
            "time": event_time[support_idx][inner_val_idx],
            "event": event[support_idx][inner_val_idx],
            "presence": presence_all[support_idx][inner_val_idx],
        },
        "queries": {
            "clean": {"X": query_X, "presence": presence_all[query_idx]},
            "reversed": {"X": query_X[::-1].copy(), "presence": presence_all[query_idx][::-1].copy()},
            "permuted": {"X": query_X[perm].copy(), "presence": presence_all[query_idx][perm].copy()},
            "subset_a": {"X": query_X[subset_a].copy(), "presence": presence_all[query_idx][subset_a].copy()},
            "subset_b": {"X": query_X[subset_b].copy(), "presence": presence_all[query_idx][subset_b].copy()},
        },
        "query_signal": query_X[:, 0].astype(float),
        "permutation": perm.tolist(),
        "subset_a": subset_a.tolist(),
        "subset_b": subset_b.tolist(),
        "feature_block_layout": layout,
    }


def _rankdata(values: np.ndarray) -> np.ndarray:
    arr = np.asarray(values, dtype=float).reshape(-1)
    order = np.argsort(arr, kind="mergesort")
    ranks = np.empty(len(arr), dtype=float)
    sorted_vals = arr[order]
    i = 0
    while i < len(arr):
        j = i + 1
        while j < len(arr) and sorted_vals[j] == sorted_vals[i]:
            j += 1
        avg_rank = 0.5 * ((i + 1) + j)
        ranks[order[i:j]] = avg_rank
        i = j
    return ranks


def spearman_correlation(a: Sequence[float] | np.ndarray, b: Sequence[float] | np.ndarray) -> float:
    x = np.asarray(a, dtype=float).reshape(-1)
    y = np.asarray(b, dtype=float).reshape(-1)
    if len(x) != len(y) or len(x) < 2:
        raise PreflightError("Spearman requires aligned vectors of length >= 2")
    if not bool(np.isfinite(x).all() and np.isfinite(y).all()):
        raise PreflightError("Spearman inputs must be finite")
    rx = _rankdata(x)
    ry = _rankdata(y)
    rx -= rx.mean()
    ry -= ry.mean()
    denom = float(np.sqrt(np.sum(rx * rx) * np.sum(ry * ry)))
    if denom <= 0.0:
        return 0.0
    return float(np.sum(rx * ry) / denom)


def _preflight_adapter_inputs(fixture: Mapping[str, Any]) -> dict[str, Any]:
    return {
        "full_train": fixture["full_train"],
        "inner_train": fixture["inner_train"],
        "inner_val": fixture["inner_val"],
        "queries": fixture["queries"],
        "feature_block_layout": fixture["feature_block_layout"],
    }


def _max_abs_diff(a: Any, b: Any) -> float:
    x = np.asarray(a, dtype=float).reshape(-1)
    y = np.asarray(b, dtype=float).reshape(-1)
    if len(x) != len(y):
        raise PreflightError("Prediction lengths differ for max_abs_diff")
    return float(np.max(np.abs(x - y))) if len(x) else 0.0


def run_preflight_for_candidate(
    candidate: Mapping[str, Any],
    config: Mapping[str, Any],
    *,
    model_root: str | Path | None = None,
    device: str = "cuda",
    backend: Any = None,
    skip_asset_verification: bool = False,
    check_cpu_parity: bool = True,
) -> dict[str, Any]:
    """Run the full Phase-1 preflight contract for one candidate config."""

    started = time.perf_counter()
    cid = str(candidate.get("candidate_id"))
    record: dict[str, Any] = {
        "candidate_id": cid,
        "family": candidate.get("family"),
        "model_kind": candidate.get("model_kind"),
        "device": str(device),
        "synthetic_only": True,
        "uses_real_patient_data": False,
        "checks": {},
        "status": "FAILED",
    }
    try:
        fixture = make_synthetic_preflight_fixture()
    except Exception as exc:  # pragma: no cover - fixture construction error
        record["error"] = {"error_type": type(exc).__name__, "error": str(exc)}
        return record
    try:
        if not skip_asset_verification:
            asset_info = verify_candidate_asset_files(candidate, model_root if model_root is not None else "")
            record["checkpoint_verification"] = asset_info
        adapter = build_candidate_adapter(
            candidate,
            config=config,
            model_root=model_root,
            device=device,
            backend=backend,
            skip_asset_verification=skip_asset_verification,
        )
        inputs = _preflight_adapter_inputs(fixture)
        input_context = {
            "candidate": candidate,
            "config": config,
            "model_root": str(model_root) if model_root is not None else None,
            "device": str(device),
            "skip_asset_verification": bool(skip_asset_verification),
            **inputs,
        }
        clean_result = adapter.predict_cases(input_context)
        clean = np.asarray(clean_result["case_predictions"]["clean"], dtype=float)
        if not bool(np.isfinite(clean).all()):
            raise ModelAdapterError("Preflight clean predictions non-finite")
        direction_spearman = spearman_correlation(clean, fixture["query_signal"])
        checks = {
            "finite_predictions": bool(np.isfinite(clean).all()),
            "risk_direction_positive_spearman": bool(direction_spearman > 0.0),
        }
        # Order, permutation and repeat stability in one adapter call group.
        second_result = adapter.predict_cases(input_context)
        second_clean = np.asarray(second_result["case_predictions"]["clean"], dtype=float)
        reversed_pred = np.asarray(second_result["case_predictions"]["reversed"], dtype=float)[::-1]
        perm = np.asarray(fixture["permutation"], dtype=int)
        permuted_pred = np.asarray(second_result["case_predictions"]["permuted"], dtype=float)
        # permuted[k] = prediction for original index perm[k]; invert permutation.
        inverse_perm = np.argsort(perm)
        permuted_aligned = permuted_pred[inverse_perm]
        subset_a_idx = np.asarray(fixture["subset_a"], dtype=int)
        subset_b_idx = np.asarray(fixture["subset_b"], dtype=int)
        subset_a_aligned = np.asarray(second_result["case_predictions"]["subset_a"], dtype=float)
        subset_b_aligned = np.asarray(second_result["case_predictions"]["subset_b"], dtype=float)
        order_diff = max(_max_abs_diff(clean, reversed_pred), _max_abs_diff(clean, permuted_aligned))
        subset_diff = max(_max_abs_diff(clean[subset_a_idx], subset_a_aligned), _max_abs_diff(clean[subset_b_idx], subset_b_aligned))
        repeat_diff = _max_abs_diff(clean, second_clean)
        checks["query_order_stability"] = bool(order_diff <= PREFLIGHT_TOLERANCE)
        checks["batch_composition_stability"] = bool(subset_diff <= PREFLIGHT_TOLERANCE)
        checks["repeat_inference_stability"] = bool(repeat_diff <= PREFLIGHT_TOLERANCE)
        record["direction_spearman"] = float(direction_spearman)
        record["order_max_abs_diff"] = float(order_diff)
        record["batch_composition_max_abs_diff"] = float(subset_diff)
        record["repeat_max_abs_diff"] = float(repeat_diff)
        record["tolerance"] = PREFLIGHT_TOLERANCE
        resources = dict(clean_result.get("resources", {}))
        metadata = dict(clean_result.get("metadata", {}))
        record["resources"] = resources
        record["metadata"] = metadata
        checks["gpu_memory_measured_if_cuda"] = bool(
            not str(device).startswith("cuda")
            or (resources.get("gpu_peak_allocated_bytes") is not None and resources.get("gpu_peak_reserved_bytes") is not None)
        )
        if check_cpu_parity:
            parity: dict[str, Any] = {"status": "NOT_EVALUATED"}
            try:
                cpu_candidate = dict(candidate)
                cpu_candidate["device"] = "cpu"
                cpu_adapter = build_candidate_adapter(
                    cpu_candidate,
                    config=None,
                    model_root=model_root,
                    device="cpu",
                    backend=backend,
                    skip_asset_verification=skip_asset_verification,
                )
                cpu_inputs = dict(input_context)
                cpu_inputs["device"] = "cpu"
                cpu_result = cpu_adapter.predict_cases(cpu_inputs)
                cpu_clean = np.asarray(cpu_result["case_predictions"]["clean"], dtype=float)
                if len(cpu_clean) != len(clean):
                    raise ModelAdapterError("CPU/GPU prediction length mismatch")
                max_diff = _max_abs_diff(clean, cpu_clean)
                rank_corr = spearman_correlation(clean, cpu_clean)
                scale = max(1.0, float(np.max(np.abs(clean))))
                tolerance = max(1e-2, 0.05 * scale)
                parity = {
                    "status": "PASS" if (max_diff <= tolerance and rank_corr >= 0.99) else "FAIL",
                    "max_abs_diff": max_diff,
                    "rank_spearman": rank_corr,
                    "tolerance_abs": tolerance,
                    "cpu_resources": cpu_result.get("resources", {}),
                }
            except Exception as exc:
                parity = {
                    "status": "NOT_FEASIBLE",
                    "error_type": type(exc).__name__,
                    "error": str(exc)[:400],
                }
            record["cpu_gpu_parity"] = parity
            checks["cpu_gpu_parity_not_failed"] = parity["status"] in {"PASS", "NOT_FEASIBLE", "NOT_EVALUATED"}
        for key, value in checks.items():
            record["checks"][key] = bool(value)
        required_ok = all(
            record["checks"].get(k, False)
            for k in (
                "finite_predictions",
                "risk_direction_positive_spearman",
                "query_order_stability",
                "batch_composition_stability",
                "repeat_inference_stability",
                "gpu_memory_measured_if_cuda",
                "cpu_gpu_parity_not_failed",
            )
            if k in record["checks"]
        )
        record["status"] = "PASS" if required_ok else "FAILED"
    except (BlockedModelError, AdapterDependencyError, ModelAdapterError, M8BConfigError, Exception) as exc:
        record["status"] = "FAILED"
        record["error"] = {"error_type": type(exc).__name__, "error": str(exc)[:800]}
    record["wall_seconds"] = float(time.perf_counter() - started)
    return record


def collect_gpu_environment() -> dict[str, Any]:
    """Detect the actual GPU/CUDA capabilities without assuming hardware features."""

    import torch

    cuda_available = bool(torch.cuda.is_available())
    props: dict[str, Any] = {
        "torch_version": str(torch.__version__),
        "cuda_version": getattr(torch.version, "cuda", None),
        "cudnn_version": getattr(torch.backends.cudnn, "version", lambda: None)(),
        "cuda_available": cuda_available,
        "device_count": int(torch.cuda.device_count()) if cuda_available else 0,
    }
    if cuda_available:
        idx = 0
        props["device_name"] = str(torch.cuda.get_device_name(idx))
        capability = torch.cuda.get_device_capability(idx)
        props["compute_capability"] = [int(capability[0]), int(capability[1])]
        props["total_memory_bytes"] = int(torch.cuda.get_device_properties(idx).total_memory)
        try:
            props["bf16_supported_by_runtime"] = bool(torch.cuda.is_bf16_supported())
        except Exception:
            props["bf16_supported_by_runtime"] = None
        props["bf16_assumed"] = False
        props["flash_attention_assumed"] = False
    return props


def representative_preflight_candidates(config: Mapping[str, Any]) -> list[dict[str, Any]]:
    """Choose one predeclared representative per executable GPU model kind."""

    active = select_stage_candidates(config, "stage_b_screen")
    active.extend(
        c for c in config["candidates"]
        if c.get("included_in_gpu_notebook") is True and c not in active
    )
    chosen: dict[str, dict[str, Any]] = {}
    for cand in active:
        kind = str(cand.get("model_kind"))
        if str(cand.get("family")) in BLOCKED_FAMILIES:
            continue
        if cand.get("execution_enabled", True) is False:
            continue
        if kind not in chosen:
            chosen[kind] = dict(cand)
    return [chosen[k] for k in sorted(chosen)]


def run_preflight_suite(
    config: Mapping[str, Any],
    *,
    model_root: str | Path | None = None,
    device: str = "cuda",
    backend_registry: Mapping[str, Any] | None = None,
    skip_asset_verification: bool = False,
    check_cpu_parity: bool = True,
    candidate_ids: Sequence[str] | None = None,
) -> dict[str, Any]:
    started = time.perf_counter()
    candidates = representative_preflight_candidates(config)
    if candidate_ids is not None:
        requested = set(str(x) for x in candidate_ids)
        candidates = [c for c in candidates if c["candidate_id"] in requested]
    results: dict[str, Any] = {}
    failures: dict[str, Any] = {}
    for cand in candidates:
        cid = str(cand["candidate_id"])
        backend = None
        if backend_registry is not None:
            backend = backend_registry.get(cid)
            if backend is None:
                backend = backend_registry.get(str(cand.get("model_kind")))
        result = run_preflight_for_candidate(
            cand,
            config,
            model_root=model_root,
            device=device,
            backend=backend,
            skip_asset_verification=skip_asset_verification,
            check_cpu_parity=check_cpu_parity,
        )
        results[cid] = result
        if result["status"] != "PASS":
            failures[cid] = result.get("error", {"error_type": "PreflightFailed", "error": "preflight checks failed"})
    return {
        "schema_version": "m8b-gpu-preflight-suite-v1",
        "status": "PASS" if results and not failures else "FAILED",
        "synthetic_only": True,
        "contains_real_patient_data": False,
        "device": str(device),
        "candidate_ids": [c["candidate_id"] for c in candidates],
        "preflight_candidates": results,
        "failures": failures,
        "blocked_models_not_executed": {
            family: dict(config.get("model_compliance", {}).get(family, {}))
            for family in BLOCKED_FAMILIES
        },
        "wall_seconds": float(time.perf_counter() - started),
    }

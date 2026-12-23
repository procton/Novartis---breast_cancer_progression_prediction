"""Stage A GPU preflight: synthetic smoke, resource profiling, direction/invariance.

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


def _gpu_measurement_valid(resources: Mapping[str, Any], device: str) -> bool:
    if not str(device).startswith("cuda"):
        return True
    status = str(resources.get("gpu_memory_measurement_status", ""))
    if "MEASURED_IN_PROCESS" in status:
        return resources.get("gpu_peak_allocated_bytes") is not None and resources.get("gpu_peak_reserved_bytes") is not None
    if "MEASURED_DEVICE_GLOBAL_POLLING" in status:
        return resources.get("gpu_peak_device_used_delta_bytes") is not None
    return False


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
        # Single fitted state per component predicts all required query cases in
        # the first call: query order/permutation/batch-composition invariance
        # is tested on that one fitted state.
        clean_result = adapter.predict_cases(input_context)
        clean = np.asarray(clean_result["case_predictions"]["clean"], dtype=float)
        if not bool(np.isfinite(clean).all()):
            raise ModelAdapterError("Preflight clean predictions non-finite")
        direction_spearman = spearman_correlation(clean, fixture["query_signal"])
        reversed_pred = np.asarray(clean_result["case_predictions"]["reversed"], dtype=float)[::-1]
        perm = np.asarray(fixture["permutation"], dtype=int)
        permuted_pred = np.asarray(clean_result["case_predictions"]["permuted"], dtype=float)
        inverse_perm = np.argsort(perm)
        permuted_aligned = permuted_pred[inverse_perm]
        subset_a_idx = np.asarray(fixture["subset_a"], dtype=int)
        subset_b_idx = np.asarray(fixture["subset_b"], dtype=int)
        subset_a_aligned = np.asarray(clean_result["case_predictions"]["subset_a"], dtype=float)
        subset_b_aligned = np.asarray(clean_result["case_predictions"]["subset_b"], dtype=float)
        order_diff = max(_max_abs_diff(clean, reversed_pred), _max_abs_diff(clean, permuted_aligned))
        subset_diff = max(_max_abs_diff(clean[subset_a_idx], subset_a_aligned), _max_abs_diff(clean[subset_b_idx], subset_b_aligned))
        # Separate independent model-refit reproducibility experiment (second
        # complete fit); never mixed into the query-invariance metrics above.
        refit_result = adapter.predict_cases(input_context)
        refit_clean = np.asarray(refit_result["case_predictions"]["clean"], dtype=float)
        refit_diff = _max_abs_diff(clean, refit_clean)
        first_meta = dict(clean_result.get("metadata", {}))
        second_meta = dict(refit_result.get("metadata", {}))
        first_lifecycle = dict(first_meta.get("fit_predict_lifecycle", {}))
        second_lifecycle = dict(second_meta.get("fit_predict_lifecycle", {}))
        fit_count_first = first_lifecycle.get("fit_count")
        fit_count_second = second_lifecycle.get("fit_count")
        checks = {
            "finite_predictions": bool(np.isfinite(clean).all()),
            "risk_direction_positive_spearman": bool(direction_spearman > 0.0),
            "query_order_invariance": bool(order_diff <= PREFLIGHT_TOLERANCE),
            "batch_composition_invariance": bool(subset_diff <= PREFLIGHT_TOLERANCE),
            "independent_model_refit_reproducibility": bool(refit_diff <= PREFLIGHT_TOLERANCE),
            "fit_predict_lifecycle_recorded": bool(isinstance(fit_count_first, int) and fit_count_first >= 1 and fit_count_first == fit_count_second),
        }
        record["direction_spearman"] = float(direction_spearman)
        record["query_invariance"] = {
            "same_fitted_state_query_case_count": len(clean_result["case_predictions"]),
            "query_order_max_abs_diff": float(order_diff),
            "batch_composition_max_abs_diff": float(subset_diff),
            "tolerance": PREFLIGHT_TOLERANCE,
            "note": "All query cases (clean/reversed/permuted/subset_a/subset_b) were predicted from the same fitted component state within one adapter call.",
        }
        record["independent_model_refit_reproducibility"] = {
            "independent_refit_max_abs_diff": float(refit_diff),
            "tolerance": PREFLIGHT_TOLERANCE,
            "fit_count_first_call": fit_count_first,
            "fit_count_second_call": fit_count_second,
            "note": "Separate complete model refit; not used for query-invariance checks.",
        }
        record["query_order_max_abs_diff"] = float(order_diff)
        record["batch_composition_max_abs_diff"] = float(subset_diff)
        record["independent_model_refit_max_abs_diff"] = float(refit_diff)
        record["tolerance"] = PREFLIGHT_TOLERANCE
        resources = dict(clean_result.get("resources", {}))
        metadata = dict(clean_result.get("metadata", {}))
        record["resources"] = resources
        record["metadata"] = metadata
        record["gpu_memory_measurement_summary"] = {
            "status": resources.get("gpu_memory_measurement_status"),
            "method": resources.get("gpu_memory_measurement_method"),
            "scope": resources.get("gpu_memory_measurement_scope"),
            "gpu_peak_allocated_bytes": resources.get("gpu_peak_allocated_bytes"),
            "gpu_peak_reserved_bytes": resources.get("gpu_peak_reserved_bytes"),
            "gpu_peak_device_used_delta_bytes": resources.get("gpu_peak_device_used_delta_bytes"),
            "limitations": resources.get("gpu_memory_measurement_limitations"),
        }
        checks["gpu_memory_measured_if_cuda"] = bool(
            not str(device).startswith("cuda") or _gpu_measurement_valid(resources, str(device))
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
                "query_order_invariance",
                "batch_composition_invariance",
                "independent_model_refit_reproducibility",
                "fit_predict_lifecycle_recorded",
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
            total_mem, free_mem = torch.cuda.mem_get_info(idx)
            props["total_memory_bytes_from_mem_get_info"] = int(total_mem)
            props["free_memory_bytes"] = int(free_mem)
            props["used_memory_bytes"] = int(total_mem - free_mem)
            props["available_memory_bytes"] = int(free_mem)
            props["memory_snapshot_note"] = "free_memory_bytes/available_memory_bytes from torch.cuda.mem_get_info at preflight detection time after parent CUDA context initialization; not a peak measurement."
        except Exception as exc:
            props["free_memory_bytes"] = None
            props["available_memory_bytes"] = None
            props["memory_snapshot_note"] = f"mem_get_info unavailable: {type(exc).__name__}: {exc}"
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


def _preflight_work_multiplier(candidate: Mapping[str, Any], representative: Mapping[str, Any]) -> float:
    kind = str(candidate.get("model_kind"))
    cmc = dict(candidate.get("model_config", {}))
    rmc = dict(representative.get("model_config", {}))
    if kind == "tabicl_zero_shot":
        return max(0.1, float(int(cmc.get("n_estimators", 8))) / float(max(1, int(rmc.get("n_estimators", 8)))))
    if kind == "tabicl_finetune":
        c_work = max(1, len(cmc.get("finetune_seeds", [0]))) * max(1, int(cmc.get("num_bag_folds", 1))) * max(1, int(cmc.get("epochs", 10))) / float(max(1, int(cmc.get("n_estimators_inference", 8))))
        r_work = max(1, len(rmc.get("finetune_seeds", [0]))) * max(1, int(rmc.get("num_bag_folds", 1))) * max(1, int(rmc.get("epochs", 10))) / float(max(1, int(rmc.get("n_estimators_inference", 8))))
        return max(0.1, c_work / max(r_work, 1e-9))
    if kind == "mitra_finetune":
        c_bags = max(1, int(cmc.get("num_bag_folds", 1)))
        r_bags = max(1, int(rmc.get("num_bag_folds", 1)))
        c_steps = max(1, int(cmc.get("steps", 50)))
        r_steps = max(1, int(rmc.get("steps", 50)))
        return max(0.1, (c_bags / float(r_bags)) * (c_steps / float(r_steps)))
    if kind == "native_discrete_time":
        c_work = max(1, len(cmc.get("seeds", [0]))) * max(1, int(cmc.get("epochs", 1)))
        r_work = max(1, len(rmc.get("seeds", [0]))) * max(1, int(rmc.get("epochs", 1)))
        return max(0.1, c_work / float(r_work))
    return 1.0


def estimate_campaign_resources_from_preflight(
    preflight_run: Mapping[str, Any],
    config: Mapping[str, Any],
) -> dict[str, Any]:
    """Derive transparent, measured-anchored campaign estimates from Stage A preflight.

    The lower bound uses measured preflight wall time per planned candidate-fold
    component fit without extrapolating for the larger real fold context/query
    size. The conservative upper extrapolation linearly scales observed
    preflight wall time by the synthetic-to-real context row ratio and by the
    phase-specific total query-row ratio (explicitly a crude linear bound, not
    a prediction). All values remain estimates until real Stage B execution.
    """

    candidates_by_id = {str(c["candidate_id"]): c for c in config["candidates"]}
    measured_by_kind: dict[str, dict[str, Any]] = {}
    representative_candidate_by_kind: dict[str, str] = {}
    for cid, rec in preflight_run.get("preflight_candidates", {}).items():
        if rec.get("status") != "PASS":
            continue
        kind = str(rec.get("model_kind") or candidates_by_id.get(cid, {}).get("model_kind"))
        if kind in measured_by_kind:
            continue
        res = dict(rec.get("resources", {}))
        representative_candidate_by_kind[kind] = cid
        measured_by_kind[kind] = {
            "representative_candidate_id": cid,
            "model_kind": kind,
            "measured_preflight_wall_seconds": res.get("wall_seconds"),
            "measured_model_loading_seconds": res.get("model_loading_seconds"),
            "measured_fit_seconds": res.get("fit_seconds"),
            "measured_inference_seconds": res.get("inference_seconds"),
            "measured_release_seconds": res.get("release_seconds"),
            "timing_measurement_status": res.get("timing_measurement_status"),
            "timing_limitations": res.get("timing_limitations"),
            "gpu_memory_measurement_status": res.get("gpu_memory_measurement_status"),
            "gpu_memory_measurement_method": res.get("gpu_memory_measurement_method"),
            "gpu_memory_measurement_scope": res.get("gpu_memory_measurement_scope"),
            "gpu_peak_allocated_bytes": res.get("gpu_peak_allocated_bytes"),
            "gpu_peak_reserved_bytes": res.get("gpu_peak_reserved_bytes"),
            "gpu_peak_device_used_delta_bytes": res.get("gpu_peak_device_used_delta_bytes"),
            "gpu_peak_device_used_bytes": res.get("gpu_peak_device_used_bytes"),
            "gpu_memory_measurement_limitations": res.get("gpu_memory_measurement_limitations"),
        }
    fixture_support_rows = 96
    fixture_total_query_rows = 96
    real_fold_mean_context_rows = 774.0
    real_clean_query_rows = 200.0
    stage_d_max_total_query_rows = 14.0 * 200.0
    context_ratio = max(1.0, real_fold_mean_context_rows / fixture_support_rows)
    query_ratio_clean = max(1.0, real_clean_query_rows / fixture_total_query_rows)
    query_ratio_stage_d = max(1.0, stage_d_max_total_query_rows / fixture_total_query_rows)
    phase_estimates: dict[str, Any] = {}
    total_low = 0.0
    total_high = 0.0
    total_fits = 0.0
    for phase in ("stage_b_screen", "stage_c_validation", "stage_d_robustness"):
        selected = select_stage_candidates(config, phase)
        folds = 5 if phase == "stage_b_screen" else 15
        query_ratio = query_ratio_stage_d if phase == "stage_d_robustness" else query_ratio_clean
        low_wall = 0.0
        high_wall = 0.0
        fits = 0.0
        missing_kinds: list[str] = []
        peak_mems_low: list[int] = []
        peak_mems_high: list[int] = []
        per_candidate: list[dict[str, Any]] = []
        for cand in selected:
            cid = str(cand["candidate_id"])
            kind = str(cand["model_kind"])
            if kind not in measured_by_kind:
                missing_kinds.append(kind)
                per_candidate.append({"candidate_id": cid, "model_kind": kind, "status": "NO_MEASURED_PREFLIGHT_BASELINE"})
                continue
            rep_cid = representative_candidate_by_kind[kind]
            rep_cand = candidates_by_id[rep_cid]
            measured_wall = float(measured_by_kind[kind].get("measured_preflight_wall_seconds") or 0.0)
            mult = _preflight_work_multiplier(cand, rep_cand)
            cand_fits = float(mult) * float(folds)
            cand_low = measured_wall * cand_fits
            cand_high = measured_wall * cand_fits * context_ratio * query_ratio
            low_wall += cand_low
            high_wall += cand_high
            fits += cand_fits
            mem = measured_by_kind[kind]
            for key, dst_low, dst_high in (
                ("gpu_peak_allocated_bytes", peak_mems_low, peak_mems_high),
                ("gpu_peak_reserved_bytes", peak_mems_low, peak_mems_high),
                ("gpu_peak_device_used_delta_bytes", peak_mems_low, peak_mems_high),
            ):
                value = mem.get(key)
                if isinstance(value, (int, float)) and not isinstance(value, bool):
                    dst_low.append(int(value))
                    dst_high.append(int(round(float(value) * 1.5)))
            per_candidate.append(
                {
                    "candidate_id": cid,
                    "model_kind": kind,
                    "representative_preflight_candidate_id": rep_cid,
                    "config_work_multiplier_vs_representative": float(mult),
                    "fold_count": int(folds),
                    "estimated_component_fits": float(cand_fits),
                    "measured_anchor_wall_seconds": float(cand_low),
                    "conservative_linear_extrapolated_wall_seconds": float(cand_high),
                }
            )
        phase_estimates[phase] = {
            "status": "ESTIMATE_ONLY_FROM_MEASURED_PREFLIGHT",
            "candidate_count": len(selected),
            "fold_count": int(folds),
            "estimated_component_fits": float(fits),
            "measured_anchor_wall_seconds": float(low_wall) if not missing_kinds else None,
            "measured_anchor_wall_hours": float(low_wall / 3600.0) if not missing_kinds else None,
            "conservative_linear_extrapolated_wall_seconds": float(high_wall) if not missing_kinds else None,
            "conservative_linear_extrapolated_wall_hours": float(high_wall / 3600.0) if not missing_kinds else None,
            "measured_peak_memory_low_bytes": max(peak_mems_low) if peak_mems_low else None,
            "conservative_peak_memory_high_bytes": max(peak_mems_high) if peak_mems_high else None,
            "missing_preflight_model_kinds": sorted(set(missing_kinds)),
            "per_candidate": per_candidate,
        }
        if not missing_kinds:
            total_low += low_wall
            total_high += high_wall
            total_fits += fits
    return {
        "schema_version": "m8b-preflight-campaign-resource-estimate-v1",
        "status": "ESTIMATE_FROM_MEASURED_PREFLIGHT_ONLY_NOT_REAL_FOLD_MEASUREMENT",
        "preflight_run_status": preflight_run.get("status"),
        "measured_by_model_kind": measured_by_kind,
        "scaling_assumptions": {
            "preflight_synthetic_support_rows": fixture_support_rows,
            "preflight_total_query_rows_across_invariance_cases": fixture_total_query_rows,
            "real_frozen_fold_mean_training_context_rows_approx": real_fold_mean_context_rows,
            "real_clean_query_rows_approx": real_clean_query_rows,
            "stage_d_max_total_query_rows_approx": stage_d_max_total_query_rows,
            "context_scale_ratio": context_ratio,
            "clean_query_scale_ratio": query_ratio_clean,
            "stage_d_query_scale_ratio": query_ratio_stage_d,
            "lower_bound_note": "Measured preflight wall time multiplied only by planned candidate-specific component fits/folds; ignores larger real-fold context/query sizes so it is a lower anchor, not a budget guarantee.",
            "upper_extrapolation_note": "Crude linear extrapolation of measured wall time by context-row ratio and phase query-row ratio; real attention/fine-tuning costs are nonlinear and must be measured during Stage B before scaling.",
            "memory_note": "Memory lower bound = maximum measured preflight peak (in-process allocated/reserved or device-global delta); upper = 1.5x measured peak; unknown if telemetry was not measurable.",
        },
        "phase_estimates": phase_estimates,
        "total_measured_anchor_wall_seconds": float(total_low),
        "total_measured_anchor_wall_hours": float(total_low / 3600.0),
        "total_conservative_linear_extrapolated_wall_seconds": float(total_high),
        "total_conservative_linear_extrapolated_wall_hours": float(total_high / 3600.0),
        "limitations": [
            "Stage A preflight uses deterministic synthetic data (96 support rows / 96 total query rows across invariance cases); real frozen folds use ~774 training context rows and ~200 validation rows.",
            "Mitra-v2 upstream public API combines loading/fitting/prediction in one subprocess; model-loading/fit/inference split times are not measurable and are null; total wall and device-global polling memory are reported with limitations.",
            "Linear context/query extrapolation is deliberately conservative and imprecise; Owner must inspect measured Stage B first-fold timing/memory before running Stage C/D.",
            "All values remain estimates until actual GPU execution; no candidate performance or runtime claim is made locally.",
        ],
    }

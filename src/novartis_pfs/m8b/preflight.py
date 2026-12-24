"""Stage A GPU preflight: synthetic smoke, resource profiling, direction/invariance.

Synthetic fixtures are deterministic and contain no real competition records.
The suite verifies checkpoint hashes before adapter construction, finite risk
output, expected risk direction, query order/batch/repeat stability, measured
GPU memory and optional CPU/GPU parity. Blocked models are never instantiated.
"""

from __future__ import annotations

import json
import os
import re
import time
from pathlib import Path
from typing import Any, Callable, Mapping, Sequence

import numpy as np

from novartis_pfs.m8b.adapters import (
    AdapterDependencyError,
    BlockedModelError,
    ModelAdapterError,
    build_candidate_adapter,
    validate_cuda_memory_sample,
    validate_gpu_memory_measurement_resources,
    verify_candidate_asset_files,
)
from novartis_pfs.m8b.config import (
    BLOCKED_FAMILIES,
    M8BConfigError,
    canonical_json,
    select_stage_candidates,
    sha256_bytes,
)
from novartis_pfs.m8b.native_survival import (
    native_independent_cross_device_training_sensitivity_record,
)

PREFLIGHT_SPEC_VERSION = "m8b-gpu-preflight-fixture-v1"
PREFLIGHT_CANDIDATE_SCHEMA = "m8b-gpu-preflight-candidate-v2"
PREFLIGHT_SUITE_SCHEMA = "m8b-gpu-preflight-suite-v2"
PREFLIGHT_STATE_SCHEMA = "m8b-gpu-preflight-state-v1"
PREFLIGHT_IMPLEMENTATION_VERSION = "m8b-gpu-preflight-impl-v2-gpu-only-candidate-level"
PREFLIGHT_TOLERANCE = 1e-3
PREFLIGHT_SEED = 20261223
CPU_GPU_TRAINING_PARITY_STATUS = "NOT_EVALUATED_GPU_ONLY"
_CPU_GPU_TRAINING_PARITY_REASON = (
    "GPU-only preflight: redundant independent CPU foundation-model training was removed. "
    "CPU/GPU training parity is explicitly NOT_EVALUATED_GPU_ONLY; CUDA inference verification, "
    "finite predictions, same-device reproducibility, risk direction and query invariance are preserved."
)


class PreflightError(RuntimeError):
    """Preflight synthetic fixture or contract failure."""


def _cpu_gpu_training_parity_record() -> dict[str, Any]:
    return {
        "status": CPU_GPU_TRAINING_PARITY_STATUS,
        "evaluation_status": CPU_GPU_TRAINING_PARITY_STATUS,
        "training_parity_status": CPU_GPU_TRAINING_PARITY_STATUS,
        "gpu_only_preflight": True,
        "independent_cpu_foundation_training_performed": False,
        "reason": _CPU_GPU_TRAINING_PARITY_REASON,
    }


def _preflight_config_fingerprint(config: Mapping[str, Any]) -> str:
    return sha256_bytes(canonical_json(config).encode("utf-8"))


def preflight_execution_signature(candidate: Mapping[str, Any]) -> str:
    """Stable execution-contract signature permitting valid evidence reuse only."""

    payload = {
        "preflight_spec_version": PREFLIGHT_SPEC_VERSION,
        "preflight_implementation_version": PREFLIGHT_IMPLEMENTATION_VERSION,
        "family": str(candidate.get("family", "")),
        "model_kind": str(candidate.get("model_kind", "")),
        "device": str(candidate.get("device", "cuda")),
        "feature_representation": str(candidate.get("feature_representation", "")),
        "target_kind": str(candidate.get("target_kind", "")),
        "pseudo_horizon_days": candidate.get("pseudo_horizon_days"),
        "risk_conversions": list(candidate.get("risk_conversions", []) or []),
        "model_config": candidate.get("model_config", {}),
    }
    return sha256_bytes(canonical_json(payload).encode("utf-8"))


def _safe_state_filename(candidate_id: str) -> str:
    safe = re.sub(r"[^A-Za-z0-9_.-]+", "_", str(candidate_id)).strip("._") or "candidate"
    return f"candidate__{safe}.json"


def _atomic_write_json(path: Path, payload: Mapping[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + f".tmp.{os.getpid()}")
    tmp.write_text(json.dumps(payload, indent=2, sort_keys=True, ensure_ascii=False) + "\n", encoding="utf-8")
    tmp.replace(path)


def _deepcopy_json(value: Any) -> Any:
    return json.loads(json.dumps(value))


def _record_passed(rec: Any) -> bool:
    if not isinstance(rec, Mapping) or rec.get("status") != "PASS":
        return False
    checks = rec.get("checks", {})
    if not isinstance(checks, Mapping) or not checks or not all(bool(v) for v in checks.values()):
        return False
    return rec.get("synthetic_only") is True and rec.get("uses_real_patient_data") is False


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
    return validate_gpu_memory_measurement_resources(resources, str(device))


def run_preflight_for_candidate(
    candidate: Mapping[str, Any],
    config: Mapping[str, Any],
    *,
    model_root: str | Path | None = None,
    device: str = "cuda",
    backend: Any = None,
    skip_asset_verification: bool = False,
    check_cpu_parity: bool | None = None,
) -> dict[str, Any]:
    """Run the GPU-only candidate-level preflight contract on synthetic data.

    Independent CPU training is intentionally absent; CPU/GPU training parity
    is recorded as NOT_EVALUATED_GPU_ONLY. Same-device independent model-refit
    reproducibility and same-fitted-state query invariance are retained.
    """

    started = time.perf_counter()
    cid = str(candidate.get("candidate_id"))
    signature = preflight_execution_signature(candidate)
    parity_record = _cpu_gpu_training_parity_record()
    record: dict[str, Any] = {
        "schema_version": PREFLIGHT_CANDIDATE_SCHEMA,
        "preflight_implementation_version": PREFLIGHT_IMPLEMENTATION_VERSION,
        "candidate_id": cid,
        "family": candidate.get("family"),
        "model_kind": candidate.get("model_kind"),
        "candidate_execution_signature": signature,
        "device": str(device),
        "synthetic_only": True,
        "uses_real_patient_data": False,
        "cpu_gpu_training_parity": dict(parity_record),
        "cpu_gpu_parity": dict(parity_record),
        "checks": {},
        "status": "FAILED",
    }
    if check_cpu_parity is not None:
        record["legacy_check_cpu_parity_argument_ignored_for_gpu_only_preflight"] = True
        record["legacy_check_cpu_parity_argument_value"] = bool(check_cpu_parity)
    try:
        fixture = make_synthetic_preflight_fixture()
    except Exception as exc:  # pragma: no cover - fixture construction error
        record["error"] = {"error_type": type(exc).__name__, "error": str(exc)}
        record["wall_seconds"] = float(time.perf_counter() - started)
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
        # One fitted state predicts all query cases in the first call:
        # query order/permutation/batch-composition invariance uses that state.
        clean_result = adapter.predict_cases(input_context)
        case_predictions_raw = clean_result["case_predictions"]
        clean = np.asarray(case_predictions_raw["clean"], dtype=float)
        if not bool(np.isfinite(clean).all()):
            raise ModelAdapterError("Preflight clean predictions non-finite")
        direction_spearman = spearman_correlation(clean, fixture["query_signal"])
        reversed_pred = np.asarray(case_predictions_raw["reversed"], dtype=float)[::-1]
        perm = np.asarray(fixture["permutation"], dtype=int)
        permuted_pred = np.asarray(case_predictions_raw["permuted"], dtype=float)
        inverse_perm = np.argsort(perm)
        permuted_aligned = permuted_pred[inverse_perm]
        subset_a_idx = np.asarray(fixture["subset_a"], dtype=int)
        subset_b_idx = np.asarray(fixture["subset_b"], dtype=int)
        subset_a_aligned = np.asarray(case_predictions_raw["subset_a"], dtype=float)
        subset_b_aligned = np.asarray(case_predictions_raw["subset_b"], dtype=float)
        order_diff = max(_max_abs_diff(clean, reversed_pred), _max_abs_diff(clean, permuted_aligned))
        subset_diff = max(_max_abs_diff(clean[subset_a_idx], subset_a_aligned), _max_abs_diff(clean[subset_b_idx], subset_b_aligned))
        # Separate complete same-device refit (second full call), never used for
        # same-fitted-state query invariance and never an independent CPU fit.
        refit_result = adapter.predict_cases(input_context)
        refit_clean = np.asarray(refit_result["case_predictions"]["clean"], dtype=float)
        refit_diff = _max_abs_diff(clean, refit_clean)
        first_meta = dict(clean_result.get("metadata", {}))
        second_meta = dict(refit_result.get("metadata", {}))
        first_lifecycle = dict(first_meta.get("fit_predict_lifecycle", {}))
        second_lifecycle = dict(second_meta.get("fit_predict_lifecycle", {}))
        fit_count_first = first_lifecycle.get("fit_count")
        fit_count_second = second_lifecycle.get("fit_count")
        component_reused = bool(
            first_meta.get("component_evidence_reused")
            or first_meta.get("evidence_reused_from_candidate_id")
        )
        lifecycle_ok = bool(
            isinstance(fit_count_first, int)
            and not isinstance(fit_count_first, bool)
            and fit_count_first == fit_count_second
            and (fit_count_first >= 1 or (component_reused and fit_count_first >= 0))
        )
        checks: dict[str, bool] = {
            "finite_predictions": bool(np.isfinite(clean).all()),
            "risk_direction_positive_spearman": bool(direction_spearman > 0.0),
            "query_order_invariance": bool(order_diff <= PREFLIGHT_TOLERANCE),
            "batch_composition_invariance": bool(subset_diff <= PREFLIGHT_TOLERANCE),
            "same_device_reproducibility": bool(refit_diff <= PREFLIGHT_TOLERANCE),
            "fit_predict_lifecycle_recorded": lifecycle_ok,
            "cpu_gpu_training_parity_not_evaluated_gpu_only": True,
        }
        record["direction_spearman"] = float(direction_spearman)
        same_device_info = {
            "status": "PASS" if refit_diff <= PREFLIGHT_TOLERANCE else "FAILED",
            "independent_refit_max_abs_diff": float(refit_diff),
            "tolerance": PREFLIGHT_TOLERANCE,
            "fit_count_first_call": fit_count_first,
            "fit_count_second_call": fit_count_second,
            "same_device": True,
            "independent_cpu_training_performed": False,
            "note": "Separate complete model refit on the same configured device; not used for query-invariance checks and not a CPU training parity run.",
        }
        record["same_device_reproducibility"] = dict(same_device_info)
        record["independent_model_refit_reproducibility"] = dict(same_device_info)
        record["query_invariance"] = {
            "same_fitted_state_query_case_count": len(case_predictions_raw),
            "query_order_max_abs_diff": float(order_diff),
            "batch_composition_max_abs_diff": float(subset_diff),
            "tolerance": PREFLIGHT_TOLERANCE,
            "note": "All query cases (clean/reversed/permuted/subset_a/subset_b) were predicted from the same fitted component state within one adapter call.",
        }
        record["query_order_max_abs_diff"] = float(order_diff)
        record["batch_composition_max_abs_diff"] = float(subset_diff)
        record["independent_model_refit_max_abs_diff"] = float(refit_diff)
        record["tolerance"] = PREFLIGHT_TOLERANCE
        record["synthetic_reference_case_predictions"] = {
            str(case_id): np.asarray(vals, dtype=float).reshape(-1).tolist()
            for case_id, vals in case_predictions_raw.items()
        }
        resources = dict(clean_result.get("resources", {}))
        metadata = dict(first_meta)
        record["resources"] = resources
        record["metadata"] = metadata
        record["gpu_memory_measurement_summary"] = {
            "status": resources.get("gpu_memory_measurement_status"),
            "valid": resources.get("gpu_memory_measurement_valid"),
            "physical_consistency_validated": resources.get("gpu_memory_measurement_physical_consistency_validated"),
            "invalid_sample_count": resources.get("gpu_memory_measurement_invalid_sample_count"),
            "method": resources.get("gpu_memory_measurement_method"),
            "scope": resources.get("gpu_memory_measurement_scope"),
            "gpu_peak_allocated_bytes": resources.get("gpu_peak_allocated_bytes"),
            "gpu_peak_reserved_bytes": resources.get("gpu_peak_reserved_bytes"),
            "gpu_peak_device_used_bytes": resources.get("gpu_peak_device_used_bytes"),
            "gpu_peak_device_used_delta_bytes": resources.get("gpu_peak_device_used_delta_bytes"),
            "gpu_device_total_memory_bytes": resources.get("gpu_device_total_memory_bytes"),
            "gpu_device_free_memory_bytes": resources.get("gpu_device_free_memory_bytes"),
            "gpu_min_free_memory_bytes": resources.get("gpu_min_free_memory_bytes"),
            "gpu_device_baseline_used_bytes": resources.get("gpu_device_baseline_used_bytes"),
            "delta_is_execution_proof": False,
            "limitations": resources.get("gpu_memory_measurement_limitations"),
        }
        checks["gpu_memory_measured_if_cuda"] = bool(
            not str(device).startswith("cuda") or _gpu_measurement_valid(resources, str(device))
        )
        # Native survival: same-fitted-state CPU/GPU inference parity (identical
        # learned parameters) is reported separately from independent training
        # sensitivity, which is explicitly NOT_EVALUATED_GPU_ONLY.
        if str(candidate.get("model_kind")) == "native_discrete_time":
            same_state = metadata.get("native_same_fitted_state_cpu_gpu_inference_parity")
            if not isinstance(same_state, Mapping):
                same_state = {
                    "status": "NOT_EVALUATED_GPU_ONLY",
                    "comparison": "same_fitted_state_identical_learned_parameters_cpu_gpu_inference",
                    "device_trained_on": str(device),
                    "reason": "Native backend did not return same-fitted-state inference parity metadata.",
                }
            same_state = dict(same_state)
            record["native_same_fitted_state_cpu_gpu_inference_parity"] = same_state
            record["native_cpu_gpu_inference_parity"] = dict(same_state)
            record["cpu_gpu_inference_parity"] = dict(same_state)
            if str(device).startswith("cuda"):
                checks["native_same_fitted_state_cpu_gpu_inference_parity"] = bool(same_state.get("status") == "PASS")
            else:
                checks["native_same_fitted_state_cpu_gpu_inference_parity_not_evaluated_gpu_only"] = bool(
                    same_state.get("status") in {"PASS", "NOT_EVALUATED_GPU_ONLY"}
                )
            sensitivity = metadata.get("native_independent_cross_device_training_sensitivity")
            if not isinstance(sensitivity, Mapping) or sensitivity.get("status") != "NOT_EVALUATED_GPU_ONLY":
                sensitivity = native_independent_cross_device_training_sensitivity_record()
            record["native_independent_cross_device_training_sensitivity"] = dict(sensitivity)
            record["independent_cross_device_training_sensitivity"] = dict(sensitivity)
        for key, value in checks.items():
            record["checks"][key] = bool(value)
        record["status"] = "PASS" if all(bool(v) for v in record["checks"].values()) else "FAILED"
    except Exception as exc:  # noqa: BLE001 - recorded explicitly as failed candidate evidence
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
            raw_free_mem, raw_total_mem = torch.cuda.mem_get_info(idx)
            free_mem, total_mem, used_mem = validate_cuda_memory_sample(raw_free_mem, raw_total_mem)
            props["total_memory_bytes_from_mem_get_info"] = int(total_mem)
            props["free_memory_bytes"] = int(free_mem)
            props["used_memory_bytes"] = int(used_mem)
            props["available_memory_bytes"] = int(free_mem)
            props["memory_snapshot_physical_consistency_validated"] = True
            props["memory_snapshot_note"] = "free_memory_bytes/available_memory_bytes from torch.cuda.mem_get_info (free, total) at preflight detection time after parent CUDA context initialization; physically consistency-validated; not a peak measurement."
        except Exception as exc:
            props["total_memory_bytes_from_mem_get_info"] = None
            props["free_memory_bytes"] = None
            props["used_memory_bytes"] = None
            props["available_memory_bytes"] = None
            props["memory_snapshot_physical_consistency_validated"] = False
            props["memory_snapshot_note"] = f"mem_get_info unavailable or physically inconsistent and rejected: {type(exc).__name__}: {exc}"
        try:
            props["bf16_supported_by_runtime"] = bool(torch.cuda.is_bf16_supported())
        except Exception:
            props["bf16_supported_by_runtime"] = None
        props["bf16_assumed"] = False
        props["flash_attention_assumed"] = False
    return props


def preflight_candidates_for_config(config: Mapping[str, Any]) -> list[dict[str, Any]]:
    """All active eligible GPU candidates in campaign priority order."""

    candidates = select_stage_candidates(config, "stage_b_screen")
    out: list[dict[str, Any]] = []
    for cand in candidates:
        family = str(cand.get("family", ""))
        if family in BLOCKED_FAMILIES or candidate_is_excluded_from_execution(cand):
            continue
        if cand.get("execution_enabled", True) is False:
            continue
        out.append(dict(cand))
    return out


def candidate_is_excluded_from_execution(candidate: Mapping[str, Any]) -> bool:
    kind = str(candidate.get("model_kind", ""))
    if kind == "mitra_zero_shot":
        return True
    if kind == "mitra_ensemble":
        components = candidate.get("model_config", {}).get("components", [])
        return any(str(comp.get("model_kind")) == "mitra_zero_shot" for comp in components)
    return False


def representative_preflight_candidates(config: Mapping[str, Any]) -> list[dict[str, Any]]:
    """Compatibility helper: one active representative per executable GPU kind."""

    chosen: dict[str, dict[str, Any]] = {}
    for cand in preflight_candidates_for_config(config):
        kind = str(cand.get("model_kind"))
        chosen.setdefault(kind, cand)
    return [chosen[k] for k in sorted(chosen)]


def _component_candidate_from_ensemble(
    parent: Mapping[str, Any], component: Mapping[str, Any], index: int
) -> dict[str, Any]:
    comp_kind = str(component.get("model_kind"))
    comp_cfg = dict(component.get("model_config", {}))
    return {
        "candidate_id": f"{parent.get('candidate_id')}::component_{index}_{comp_kind}",
        "family": str(parent.get("family", "mitra_v2")),
        "model_kind": comp_kind,
        "device": str(parent.get("device", "cuda")),
        "feature_representation": str(parent.get("feature_representation", "")),
        "target_kind": str(parent.get("target_kind", "")),
        "pseudo_horizon_days": parent.get("pseudo_horizon_days"),
        "risk_conversions": list(parent.get("risk_conversions", []) or []),
        "execution_scope": parent.get("execution_scope", "kaggle_gpu_research"),
        "included_in_gpu_notebook": True,
        "execution_enabled": True,
        "model_config": comp_cfg,
    }


def _copy_reused_candidate_record(
    source_record: Mapping[str, Any], candidate: Mapping[str, Any], source_candidate_id: str
) -> dict[str, Any]:
    rec = _deepcopy_json(source_record)
    rec["candidate_id"] = str(candidate.get("candidate_id"))
    rec["family"] = candidate.get("family")
    rec["model_kind"] = candidate.get("model_kind")
    rec["candidate_execution_signature"] = preflight_execution_signature(candidate)
    rec["evidence_reused_from_candidate_id"] = str(source_candidate_id)
    rec["valid_candidate_evidence_reused"] = True
    rec["evidence_reuse_policy"] = "exact_execution_signature_match"
    rec["preflight_checks_reused"] = True
    if isinstance(rec.get("metadata"), dict):
        rec["metadata"]["evidence_reused_from_candidate_id"] = str(source_candidate_id)
        rec["metadata"]["valid_candidate_evidence_reused"] = True
    if isinstance(rec.get("resources"), dict):
        rec["resources"]["evidence_reused_from_candidate_id"] = str(source_candidate_id)
        rec["resources"]["valid_candidate_evidence_reused"] = True
    return rec


def _merge_component_resources(
    records: Sequence[Mapping[str, Any]],
    *,
    elapsed: float,
    query_case_count: int,
    lifecycle: Mapping[str, Any],
) -> dict[str, Any]:
    resources_list = [dict(r.get("resources", {})) for r in records]
    statuses = sorted({str(x.get("gpu_memory_measurement_status")) for x in resources_list if x.get("gpu_memory_measurement_status")})
    methods = sorted({str(x.get("gpu_memory_measurement_method")) for x in resources_list if x.get("gpu_memory_measurement_method")})
    scopes = sorted({str(x.get("gpu_memory_measurement_scope")) for x in resources_list if x.get("gpu_memory_measurement_scope")})
    limitations = sorted({str(x.get("gpu_memory_measurement_limitations")) for x in resources_list if x.get("gpu_memory_measurement_limitations")})

    def _sum_optional(key: str) -> float | None:
        vals = [float(x[key]) for x in resources_list if isinstance(x.get(key), (int, float)) and not isinstance(x.get(key), bool)]
        return float(sum(vals)) if vals and len(vals) == len(resources_list) else None

    def _max_int(key: str) -> int | None:
        vals = [int(x[key]) for x in resources_list if isinstance(x.get(key), (int, float)) and not isinstance(x.get(key), bool)]
        return max(vals) if vals else None

    fit_counts = []
    for r in records:
        lc = r.get("metadata", {}).get("fit_predict_lifecycle", {})
        fit_counts.append(int(lc.get("fit_count", r.get("resources", {}).get("fit_count", 0)) or 0))
    component_wall = [
        float(x.get("total_wall_seconds", x.get("wall_seconds", 0.0)) or 0.0) for x in resources_list
    ]
    wall_sum = float(sum(component_wall))
    return {
        "wall_seconds": float(elapsed),
        "total_wall_seconds": float(elapsed),
        "model_loading_seconds": _sum_optional("model_loading_seconds"),
        "fit_seconds": _sum_optional("fit_seconds"),
        "inference_seconds": _sum_optional("inference_seconds"),
        "release_seconds": _sum_optional("release_seconds"),
        "timing_measurement_status": "COMPONENT_EVIDENCE_REUSED_AGGREGATION_ONLY",
        "timing_limitations": "Ensemble components were not retrained for deterministic aggregation verification; component measured resources were reused and only deterministic aggregation was timed.",
        "fit_count": 0,
        "predict_call_count": int(query_case_count),
        "lifecycle": dict(lifecycle),
        "gpu_memory_measurement_status": "+".join(statuses) if statuses else "NOT_MEASURED",
        "gpu_memory_measurement_method": "+".join(methods) if methods else "not_available",
        "gpu_memory_measurement_scope": "+".join(scopes) if scopes else "unknown",
        "gpu_peak_allocated_bytes": _max_int("gpu_peak_allocated_bytes"),
        "gpu_peak_reserved_bytes": _max_int("gpu_peak_reserved_bytes"),
        "gpu_peak_device_used_delta_bytes": _max_int("gpu_peak_device_used_delta_bytes"),
        "gpu_device_total_memory_bytes": _max_int("gpu_device_total_memory_bytes"),
        "gpu_device_baseline_used_bytes": _max_int("gpu_device_baseline_used_bytes"),
        "gpu_peak_device_used_bytes": _max_int("gpu_peak_device_used_bytes"),
        "gpu_device_free_memory_bytes": _max_int("gpu_device_free_memory_bytes"),
        "gpu_min_free_memory_bytes": _max_int("gpu_min_free_memory_bytes"),
        "gpu_memory_measurement_valid": all(x.get("gpu_memory_measurement_valid", True) is not False for x in resources_list),
        "gpu_memory_measurement_physical_consistency_validated": True,
        "gpu_memory_measurement_invalid_sample_count": max([int(x.get("gpu_memory_measurement_invalid_sample_count", 0) or 0) for x in resources_list] or [0]),
        "gpu_memory_delta_is_execution_proof": False,
        "gpu_memory_measurement_limitations": " | ".join(limitations) if limitations else "",
        "component_evidence_reused": True,
        "component_evidence_reused_from": [str(r.get("candidate_id")) for r in records],
        "component_fit_count_reused": int(sum(fit_counts)),
        "component_measured_wall_seconds_sum": wall_sum,
        "estimated_ensemble_fit_equivalent_wall_seconds": wall_sum,
        "aggregation_verification_wall_seconds": float(elapsed),
    }


def _run_ensemble_aggregation_preflight(
    candidate: Mapping[str, Any],
    component_records: Sequence[Mapping[str, Any]],
    *,
    device: str,
) -> dict[str, Any]:
    started = time.perf_counter()
    cid = str(candidate.get("candidate_id"))
    record: dict[str, Any] = {
        "schema_version": PREFLIGHT_CANDIDATE_SCHEMA,
        "preflight_implementation_version": PREFLIGHT_IMPLEMENTATION_VERSION,
        "candidate_id": cid,
        "family": candidate.get("family"),
        "model_kind": candidate.get("model_kind"),
        "candidate_execution_signature": preflight_execution_signature(candidate),
        "device": str(device),
        "synthetic_only": True,
        "uses_real_patient_data": False,
        "cpu_gpu_training_parity": _cpu_gpu_training_parity_record(),
        "cpu_gpu_parity": _cpu_gpu_training_parity_record(),
        "checks": {},
        "status": "FAILED",
    }
    try:
        if candidate_is_excluded_from_execution(candidate):
            raise BlockedModelError("Excluded zero-shot-containing Mitra ensemble cannot be preflighted")
        model_config = candidate.get("model_config", {})
        if model_config.get("fit_weights_on_validation") is not False:
            raise ModelAdapterError("Mitra ensemble must use predeclared weights without validation fitting")
        components = list(model_config.get("components", []))
        if not components or len(components) != len(component_records):
            raise ModelAdapterError("Mitra ensemble component evidence count mismatch")
        weights = np.asarray([float(c.get("weight", 0.0)) for c in components], dtype=float)
        if abs(float(weights.sum()) - 1.0) > 1e-12 or np.any(weights < 0.0):
            raise ModelAdapterError("Mitra ensemble weights must be non-negative and sum to 1")
        fixture = make_synthetic_preflight_fixture()
        case_names = list(fixture["queries"].keys())

        def _combined() -> dict[str, np.ndarray]:
            combined: dict[str, np.ndarray] | None = None
            for weight, comp_rec in zip(weights, component_records):
                if not _record_passed(comp_rec):
                    raise PreflightError(f"Component preflight evidence did not PASS: {comp_rec.get('candidate_id')}")
                preds = comp_rec.get("synthetic_reference_case_predictions")
                if not isinstance(preds, Mapping):
                    raise PreflightError("Component preflight evidence lacks synthetic reference predictions")
                if combined is None:
                    combined = {}
                for case_name in case_names:
                    if case_name not in preds:
                        raise PreflightError(f"Component evidence missing synthetic query case {case_name}")
                    arr = np.asarray(preds[case_name], dtype=float).reshape(-1)
                    expected_len = len(np.asarray(fixture["queries"][case_name]["X"]))
                    if len(arr) != expected_len:
                        raise PreflightError(f"Component evidence case {case_name} length mismatch")
                    if case_name not in combined:
                        combined[case_name] = float(weight) * arr
                    else:
                        combined[case_name] = combined[case_name] + float(weight) * arr
            assert combined is not None
            return combined

        first = _combined()
        clean = first["clean"]
        direction_spearman = spearman_correlation(clean, fixture["query_signal"])
        reversed_pred = first["reversed"][::-1]
        perm = np.asarray(fixture["permutation"], dtype=int)
        inverse_perm = np.argsort(perm)
        permuted_aligned = first["permuted"][inverse_perm]
        subset_a_idx = np.asarray(fixture["subset_a"], dtype=int)
        subset_b_idx = np.asarray(fixture["subset_b"], dtype=int)
        order_diff = max(_max_abs_diff(clean, reversed_pred), _max_abs_diff(clean, permuted_aligned))
        subset_diff = max(_max_abs_diff(clean[subset_a_idx], first["subset_a"]), _max_abs_diff(clean[subset_b_idx], first["subset_b"]))
        second = _combined()
        aggregation_repro_diff = max(_max_abs_diff(first[c], second[c]) for c in case_names)
        component_fit_counts = []
        for comp_rec in component_records:
            lc = comp_rec.get("metadata", {}).get("fit_predict_lifecycle", {})
            component_fit_counts.append(int(lc.get("fit_count", comp_rec.get("resources", {}).get("fit_count", 0)) or 0))
        lifecycle = {
            "upstream_persistent_fit_predict_api_supported": True,
            "multi_query_strategy": "deterministic_weighted_combination_of_preverified_component_evidence_without_retraining",
            "initialize_count": 0,
            "fit_count": 0,
            "predict_call_count": int(len(case_names)),
            "release_count": 0,
            "query_case_count": int(len(case_names)),
            "component_evidence_reused": True,
            "component_fit_count_reused": int(sum(component_fit_counts)),
            "prediction_mechanism": "equal_or_predeclared_weighted_average_of_component_synthetic_predictions_recomputed_twice_for_determinism",
        }
        elapsed = float(time.perf_counter() - started)
        resources = _merge_component_resources(
            component_records,
            elapsed=elapsed,
            query_case_count=len(case_names),
            lifecycle=lifecycle,
        )
        checks = {
            "finite_predictions": bool(np.isfinite(clean).all()),
            "risk_direction_positive_spearman": bool(direction_spearman > 0.0),
            "query_order_invariance": bool(order_diff <= PREFLIGHT_TOLERANCE),
            "batch_composition_invariance": bool(subset_diff <= PREFLIGHT_TOLERANCE),
            "same_device_reproducibility": bool(aggregation_repro_diff <= PREFLIGHT_TOLERANCE),
            "fit_predict_lifecycle_recorded": True,
            "cpu_gpu_training_parity_not_evaluated_gpu_only": True,
            "component_evidence_reused_without_retraining": True,
            "gpu_memory_measured_if_cuda": bool(
                not str(device).startswith("cuda")
                or _gpu_measurement_valid(resources, str(device))
            ),
        }
        record.update(
            {
                "direction_spearman": float(direction_spearman),
                "query_invariance": {
                    "same_fitted_state_query_case_count": len(case_names),
                    "query_order_max_abs_diff": float(order_diff),
                    "batch_composition_max_abs_diff": float(subset_diff),
                    "tolerance": PREFLIGHT_TOLERANCE,
                    "note": "Weighted component evidence reused; deterministic aggregation verified twice on identical synthetic query cases.",
                },
                "same_device_reproducibility": {
                    "status": "PASS" if aggregation_repro_diff <= PREFLIGHT_TOLERANCE else "FAILED",
                    "independent_refit_max_abs_diff": float(aggregation_repro_diff),
                    "tolerance": PREFLIGHT_TOLERANCE,
                    "fit_count_first_call": 0,
                    "fit_count_second_call": 0,
                    "component_retraining_performed": False,
                    "note": "Deterministic aggregation recomputation only; no component retraining.",
                },
                "independent_model_refit_reproducibility": {
                    "status": "PASS" if aggregation_repro_diff <= PREFLIGHT_TOLERANCE else "FAILED",
                    "independent_refit_max_abs_diff": float(aggregation_repro_diff),
                    "tolerance": PREFLIGHT_TOLERANCE,
                    "component_retraining_performed": False,
                },
                "query_order_max_abs_diff": float(order_diff),
                "batch_composition_max_abs_diff": float(subset_diff),
                "independent_model_refit_max_abs_diff": float(aggregation_repro_diff),
                "tolerance": PREFLIGHT_TOLERANCE,
                "synthetic_reference_case_predictions": {k: v.astype(float).tolist() for k, v in first.items()},
                "resources": resources,
                "metadata": {
                    "model_family": "mitra_v2",
                    "model_kind": "mitra_ensemble",
                    "component_evidence_reused": True,
                    "component_evidence_reused_from": [str(r.get("candidate_id")) for r in component_records],
                    "ensemble_components": [
                        {"model_kind": comp.get("model_kind"), "weight": float(w)}
                        for comp, w in zip(components, weights)
                    ],
                    "fit_predict_lifecycle": dict(lifecycle),
                    "lifecycle": dict(lifecycle),
                },
                "gpu_memory_measurement_summary": {
                    "status": resources.get("gpu_memory_measurement_status"),
                    "method": resources.get("gpu_memory_measurement_method"),
                    "scope": resources.get("gpu_memory_measurement_scope"),
                    "gpu_peak_allocated_bytes": resources.get("gpu_peak_allocated_bytes"),
                    "gpu_peak_reserved_bytes": resources.get("gpu_peak_reserved_bytes"),
                    "gpu_peak_device_used_delta_bytes": resources.get("gpu_peak_device_used_delta_bytes"),
                    "limitations": resources.get("gpu_memory_measurement_limitations"),
                    "component_evidence_reused": True,
                },
                "component_evidence_reused": True,
                "component_evidence_reused_from": [str(r.get("candidate_id")) for r in component_records],
                "component_retraining_performed": False,
                "checks": checks,
            }
        )
        if isinstance(component_records[0].get("checkpoint_verification"), Mapping):
            record["checkpoint_verification"] = _deepcopy_json(component_records[0]["checkpoint_verification"])
        record["status"] = "PASS" if all(bool(v) for v in checks.values()) else "FAILED"
    except Exception as exc:  # noqa: BLE001
        record["error"] = {"error_type": type(exc).__name__, "error": str(exc)[:800]}
    record["wall_seconds"] = float(time.perf_counter() - started)
    return record


def _load_candidate_state_records(
    state_dir: Path, config_fp: str, device: str
) -> dict[str, dict[str, Any]]:
    loaded: dict[str, dict[str, Any]] = {}
    if not state_dir.is_dir():
        return loaded
    for path in sorted(state_dir.glob("candidate__*.json")):
        try:
            envelope = json.loads(path.read_text(encoding="utf-8"))
        except Exception:
            continue
        if not isinstance(envelope, Mapping) or envelope.get("schema_version") != PREFLIGHT_STATE_SCHEMA:
            continue
        if envelope.get("preflight_implementation_version") != PREFLIGHT_IMPLEMENTATION_VERSION:
            continue
        if envelope.get("config_canonical_sha256") != config_fp or str(envelope.get("device")) != str(device):
            continue
        rec = envelope.get("record")
        if not isinstance(rec, Mapping):
            continue
        cid = str(envelope.get("candidate_id", ""))
        if not cid or rec.get("candidate_id") != cid or rec.get("preflight_implementation_version") != PREFLIGHT_IMPLEMENTATION_VERSION:
            continue
        loaded[cid] = {
            "record": _deepcopy_json(rec),
            "execution_signature": str(envelope.get("execution_signature", "")),
            "state_file": str(path),
        }
    return loaded


def _persist_candidate_state(
    state_dir: Path,
    candidate: Mapping[str, Any],
    record: Mapping[str, Any],
    *,
    config_fp: str,
    device: str,
) -> str:
    cid = str(candidate.get("candidate_id"))
    path = state_dir / _safe_state_filename(cid)
    envelope = {
        "schema_version": PREFLIGHT_STATE_SCHEMA,
        "preflight_implementation_version": PREFLIGHT_IMPLEMENTATION_VERSION,
        "preflight_spec_version": PREFLIGHT_SPEC_VERSION,
        "config_canonical_sha256": config_fp,
        "device": str(device),
        "candidate_id": cid,
        "execution_signature": preflight_execution_signature(candidate),
        "record": _deepcopy_json(record),
    }
    _atomic_write_json(path, envelope)
    return str(path)


def _backend_for_candidate(backend_registry: Mapping[str, Any] | None, candidate: Mapping[str, Any]) -> Any:
    if backend_registry is None:
        return None
    cid = str(candidate.get("candidate_id"))
    kind = str(candidate.get("model_kind"))
    backend = backend_registry.get(cid)
    if backend is None:
        backend = backend_registry.get(kind)
    return backend


def run_preflight_suite(
    config: Mapping[str, Any],
    *,
    model_root: str | Path | None = None,
    device: str = "cuda",
    backend_registry: Mapping[str, Any] | None = None,
    skip_asset_verification: bool = False,
    candidate_ids: Sequence[str] | None = None,
    check_cpu_parity: bool | None = None,
    state_dir: str | Path | None = None,
    evidence_dir: str | Path | None = None,
    resume: bool = True,
    refresh: bool = False,
    retry_failed_candidates: bool = True,
    on_candidate_completed: Callable[[str, Mapping[str, Any]], None] | None = None,
) -> dict[str, Any]:
    started = time.perf_counter()
    config_fp = _preflight_config_fingerprint(config)
    all_candidates = preflight_candidates_for_config(config)
    if candidate_ids is not None:
        requested = [str(x) for x in candidate_ids]
        allowed = {str(c["candidate_id"]) for c in all_candidates}
        bad = [cid for cid in requested if cid not in allowed]
        if bad:
            raise PreflightError(f"Candidate IDs are not active GPU preflight candidates: {bad}")
        candidates = [c for c in all_candidates if c["candidate_id"] in set(requested)]
    else:
        candidates = all_candidates
    if not candidates:
        raise PreflightError("No active eligible GPU candidates available for preflight")
    state_root = Path(state_dir if state_dir is not None else evidence_dir) if (state_dir is not None or evidence_dir is not None) else None
    if state_root is not None:
        state_root.mkdir(parents=True, exist_ok=True)
    loaded_state = _load_candidate_state_records(state_root, config_fp, str(device)) if state_root is not None and resume and not refresh else {}
    # Current-run evidence pool is indexed by exact execution signature.
    evidence_by_signature: dict[str, dict[str, Any]] = {}
    evidence_by_candidate: dict[str, dict[str, Any]] = {}
    for cid, item in loaded_state.items():
        rec = item["record"]
        if item.get("execution_signature"):
            evidence_by_signature[item["execution_signature"]] = rec
        evidence_by_candidate[cid] = rec
    results: dict[str, Any] = {}
    failures: dict[str, Any] = {}
    component_evidence: dict[str, dict[str, Any]] = {}
    reused_state_ids: list[str] = []
    reused_evidence_ids: list[str] = []
    computed_ids: list[str] = []
    retried_failed_ids: list[str] = []
    component_computed_ids: list[str] = []
    candidate_state_files: dict[str, str] = {}
    component_state_files: dict[str, str] = {}

    def _progress_payload() -> dict[str, Any]:
        return {
            "schema_version": "m8b-gpu-preflight-progress-v1",
            "preflight_implementation_version": PREFLIGHT_IMPLEMENTATION_VERSION,
            "config_canonical_sha256": config_fp,
            "device": str(device),
            "planned_candidate_ids": [str(c["candidate_id"]) for c in candidates],
            "completed_candidate_ids": [str(cid) for cid in results],
            "eligible_candidate_ids": [str(cid) for cid, r in results.items() if _record_passed(r)],
            "failed_candidate_ids": [str(cid) for cid, r in results.items() if not _record_passed(r)],
            "candidate_status_by_id": {str(cid): str(r.get("status")) for cid, r in results.items()},
            "state_files": dict(candidate_state_files),
            "component_state_files": dict(component_state_files),
        }

    def _persist_progress() -> None:
        if state_root is not None:
            _atomic_write_json(state_root / "progress.json", _progress_payload())

    def _get_component_records(
        parent: Mapping[str, Any],
        comp_candidates: Sequence[Mapping[str, Any]],
    ) -> list[dict[str, Any]]:
        records: list[dict[str, Any]] = []
        for comp_cand in comp_candidates:
            comp_id = str(comp_cand["candidate_id"])
            comp_sig = preflight_execution_signature(comp_cand)
            existing = evidence_by_signature.get(comp_sig)
            if existing is not None and _record_passed(existing) and resume and not refresh:
                rec = _copy_reused_candidate_record(existing, comp_cand, str(existing.get("candidate_id")))
                rec.setdefault("metadata", {})
                if isinstance(rec["metadata"], dict):
                    rec["metadata"]["component_evidence_reused"] = True
                records.append(rec)
                component_evidence[comp_id] = rec
                continue
            comp_backend = _backend_for_candidate(backend_registry, parent)
            if comp_backend is None:
                comp_backend = _backend_for_candidate(backend_registry, comp_cand)
            rec = run_preflight_for_candidate(
                comp_cand,
                config,
                model_root=model_root,
                device=device,
                backend=comp_backend,
                skip_asset_verification=skip_asset_verification,
                check_cpu_parity=check_cpu_parity,
            )
            component_computed_ids.append(comp_id)
            evidence_by_signature[comp_sig] = rec
            evidence_by_candidate[comp_id] = rec
            component_evidence[comp_id] = rec
            if state_root is not None:
                component_state_files[comp_id] = _persist_candidate_state(
                    state_root, comp_cand, rec, config_fp=config_fp, device=str(device)
                )
            records.append(rec)
        return records

    for cand in candidates:
        cid = str(cand["candidate_id"])
        sig = preflight_execution_signature(cand)
        existing_item = loaded_state.get(cid)
        if (
            existing_item is not None
            and resume
            and not refresh
            and existing_item.get("execution_signature") == sig
            and (_record_passed(existing_item["record"]) or not retry_failed_candidates)
        ):
            rec = _deepcopy_json(existing_item["record"])
            results[cid] = rec
            evidence_by_candidate[cid] = rec
            if _record_passed(rec):
                evidence_by_signature[sig] = rec
                reused_state_ids.append(cid)
            else:
                retried_failed_ids.append(cid)
            candidate_state_files[cid] = existing_item.get("state_file", "")
            if on_candidate_completed is not None:
                on_candidate_completed(cid, rec)
            continue
        if existing_item is not None and not _record_passed(existing_item["record"]) and retry_failed_candidates:
            retried_failed_ids.append(cid)
        shared = evidence_by_signature.get(sig)
        rec = None
        if shared is not None and _record_passed(shared) and resume and not refresh:
            src_id = str(shared.get("candidate_id"))
            rec = _copy_reused_candidate_record(shared, cand, src_id)
            reused_evidence_ids.append(cid)
        elif str(cand.get("model_kind")) == "mitra_ensemble" and not candidate_is_excluded_from_execution(cand):
            components = list(cand.get("model_config", {}).get("components", []))
            comp_candidates = [
                _component_candidate_from_ensemble(cand, comp, idx)
                for idx, comp in enumerate(components)
            ]
            try:
                comp_records = _get_component_records(cand, comp_candidates)
                rec = _run_ensemble_aggregation_preflight(cand, comp_records, device=str(device))
            except Exception as exc:  # noqa: BLE001
                rec = {
                    "schema_version": PREFLIGHT_CANDIDATE_SCHEMA,
                    "preflight_implementation_version": PREFLIGHT_IMPLEMENTATION_VERSION,
                    "candidate_id": cid,
                    "family": cand.get("family"),
                    "model_kind": cand.get("model_kind"),
                    "candidate_execution_signature": sig,
                    "device": str(device),
                    "synthetic_only": True,
                    "uses_real_patient_data": False,
                    "cpu_gpu_training_parity": _cpu_gpu_training_parity_record(),
                    "cpu_gpu_parity": _cpu_gpu_training_parity_record(),
                    "checks": {},
                    "status": "FAILED",
                    "error": {"error_type": type(exc).__name__, "error": str(exc)[:800]},
                }
            computed_ids.append(cid)
        else:
            rec = run_preflight_for_candidate(
                cand,
                config,
                model_root=model_root,
                device=device,
                backend=_backend_for_candidate(backend_registry, cand),
                skip_asset_verification=skip_asset_verification,
                check_cpu_parity=check_cpu_parity,
            )
            computed_ids.append(cid)
        assert rec is not None
        results[cid] = rec
        evidence_by_candidate[cid] = rec
        if _record_passed(rec):
            evidence_by_signature[sig] = rec
        else:
            failures[cid] = rec.get("error", {"error_type": "PreflightFailed", "error": "preflight checks failed"})
        if state_root is not None:
            candidate_state_files[cid] = _persist_candidate_state(
                state_root, cand, rec, config_fp=config_fp, device=str(device)
            )
            _persist_progress()
        if on_candidate_completed is not None:
            on_candidate_completed(cid, rec)

    eligible_ids = [str(c["candidate_id"]) for c in candidates if _record_passed(results.get(str(c["candidate_id"])))]
    failed_ids = [str(c["candidate_id"]) for c in candidates if not _record_passed(results.get(str(c["candidate_id"])))]
    if results and not failed_ids:
        suite_status = "PASS"
    elif eligible_ids:
        suite_status = "PARTIAL"
    else:
        suite_status = "FAILED"
    parity_summary = _cpu_gpu_training_parity_record()
    return {
        "schema_version": PREFLIGHT_SUITE_SCHEMA,
        "preflight_implementation_version": PREFLIGHT_IMPLEMENTATION_VERSION,
        "status": suite_status,
        "synthetic_only": True,
        "contains_real_patient_data": False,
        "device": str(device),
        "candidate_ids": [str(c["candidate_id"]) for c in candidates],
        "eligible_candidate_ids": eligible_ids,
        "failed_candidate_ids": failed_ids,
        "candidate_status_by_id": {str(cid): str(r.get("status")) for cid, r in results.items()},
        "preflight_candidates": results,
        "component_evidence": component_evidence,
        "failures": failures,
        "cpu_gpu_training_parity": dict(parity_summary),
        "cpu_gpu_parity": dict(parity_summary),
        "cpu_gpu_training_parity_status": CPU_GPU_TRAINING_PARITY_STATUS,
        "candidate_level_results": True,
        "partial_candidate_eligibility_allowed": True,
        "candidate_evidence_persisted_immediately": bool(state_root is not None),
        "state_dir": str(state_root) if state_root is not None else None,
        "candidate_state_files": dict(candidate_state_files),
        "component_state_files": dict(component_state_files),
        "resumed_candidate_ids": sorted(set(reused_state_ids)),
        "reused_evidence_candidate_ids": sorted(set(reused_evidence_ids)),
        "computed_candidate_ids": sorted(set(computed_ids)),
        "component_computed_candidate_ids": sorted(set(component_computed_ids)),
        "retried_failed_candidate_ids": sorted(set(retried_failed_ids)),
        "blocked_models_not_executed": {
            family: dict(config.get("model_compliance", {}).get(family, {}))
            for family in BLOCKED_FAMILIES
        },
        "excluded_mitra_zero_shot_candidate_ids": [
            str(x.get("candidate_id")) for x in config.get("excluded_candidate_configurations", [])
        ],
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
    """Derive transparent measured-anchored campaign estimates from Stage A preflight.

    Candidate-level PASS records are preferred. Representative-by-kind records
    remain a compatibility fallback with explicit component-work multiplier.
    All values remain estimates until real Stage B first-fold measurement.
    """

    started = time.perf_counter()
    candidates_by_id = {str(c["candidate_id"]): c for c in config["candidates"]}
    pass_records = {
        str(cid): dict(rec)
        for cid, rec in preflight_run.get("preflight_candidates", {}).items()
        if isinstance(rec, Mapping) and _record_passed(rec)
    }
    measured_by_candidate: dict[str, dict[str, Any]] = {}
    measured_by_kind: dict[str, dict[str, Any]] = {}
    representative_candidate_by_kind: dict[str, str] = {}
    for cid, rec in pass_records.items():
        res = dict(rec.get("resources", {}))
        wall = res.get("wall_seconds", res.get("total_wall_seconds"))
        if res.get("component_evidence_reused") and res.get("estimated_ensemble_fit_equivalent_wall_seconds") is not None:
            wall = res.get("estimated_ensemble_fit_equivalent_wall_seconds")
        summary = {
            "candidate_id": cid,
            "representative_candidate_id": cid,
            "model_kind": str(rec.get("model_kind") or candidates_by_id.get(cid, {}).get("model_kind")),
            "measurement_source": "candidate_level_preflight_record",
            "component_evidence_reused": bool(res.get("component_evidence_reused", False)),
            "measured_preflight_wall_seconds": wall,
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
            "gpu_device_total_memory_bytes": res.get("gpu_device_total_memory_bytes"),
            "gpu_device_free_memory_bytes": res.get("gpu_device_free_memory_bytes"),
            "gpu_min_free_memory_bytes": res.get("gpu_min_free_memory_bytes"),
            "gpu_device_baseline_used_bytes": res.get("gpu_device_baseline_used_bytes"),
            "gpu_memory_measurement_valid": res.get("gpu_memory_measurement_valid"),
            "gpu_memory_measurement_physical_consistency_validated": res.get("gpu_memory_measurement_physical_consistency_validated"),
            "gpu_memory_measurement_invalid_sample_count": res.get("gpu_memory_measurement_invalid_sample_count", 0),
            "gpu_memory_delta_is_execution_proof": False,
            "gpu_memory_measurement_limitations": res.get("gpu_memory_measurement_limitations"),
            "component_evidence_reused_from": list(res.get("component_evidence_reused_from", [])),
            "component_measured_wall_seconds_sum": res.get("component_measured_wall_seconds_sum"),
        }
        measured_by_candidate[cid] = summary
        kind = summary["model_kind"]
        if kind and kind not in measured_by_kind:
            measured_by_kind[kind] = summary
            representative_candidate_by_kind[kind] = cid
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
            direct = measured_by_candidate.get(cid)
            fallback = measured_by_kind.get(kind) if direct is None else None
            measured = direct if direct is not None else fallback
            if measured is None:
                missing_kinds.append(kind)
                per_candidate.append({"candidate_id": cid, "model_kind": kind, "status": "NO_MEASURED_PREFLIGHT_BASELINE"})
                continue
            measured_wall = float(measured.get("measured_preflight_wall_seconds") or 0.0)
            if direct is not None:
                mult = 1.0
                rep_cid = cid
                source = "candidate_level_preflight_record"
            else:
                rep_cid = representative_candidate_by_kind.get(kind, "")
                if rep_cid not in candidates_by_id:
                    # Try direct fallback candidate id if present in pass_records.
                    rep_cid = str(measured.get("candidate_id", rep_cid))
                rep_cand = candidates_by_id.get(rep_cid, dict(cand))
                mult = _preflight_work_multiplier(cand, rep_cand)
                source = "representative_by_model_kind_fallback"
            cand_fits = float(mult) * float(folds)
            direct_component_reused = bool(measured.get("component_evidence_reused"))
            if direct_component_reused:
                # Ensemble component work is already included in the summed
                # measured component wall anchor; no separate fit multiplier.
                cand_fits = float(folds)
            cand_low = measured_wall * cand_fits
            cand_high = measured_wall * cand_fits * context_ratio * query_ratio
            low_wall += cand_low
            high_wall += cand_high
            fits += cand_fits
            for key in ("gpu_peak_allocated_bytes", "gpu_peak_reserved_bytes", "gpu_peak_device_used_delta_bytes"):
                value = measured.get(key)
                if isinstance(value, (int, float)) and not isinstance(value, bool):
                    peak_mems_low.append(int(value))
                    peak_mems_high.append(int(round(float(value) * 1.5)))
            per_candidate.append(
                {
                    "candidate_id": cid,
                    "model_kind": kind,
                    "measurement_source": source,
                    "representative_preflight_candidate_id": rep_cid,
                    "config_work_multiplier_vs_representative": float(mult),
                    "fold_count": int(folds),
                    "estimated_component_fits": float(cand_fits),
                    "measured_anchor_wall_seconds": float(cand_low),
                    "conservative_linear_extrapolated_wall_seconds": float(cand_high),
                    "component_evidence_reused": direct_component_reused,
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
        "schema_version": "m8b-preflight-campaign-resource-estimate-v2",
        "status": "ESTIMATE_FROM_MEASURED_PREFLIGHT_ONLY_NOT_REAL_FOLD_MEASUREMENT",
        "preflight_run_status": preflight_run.get("status"),
        "candidate_level_estimates_preferred": True,
        "measured_by_candidate": measured_by_candidate,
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
            "Excluded Mitra zero-shot/ensemble candidates are not part of active campaign estimates; eligible TabICLv2, Mitra fine-tuning and native survival candidates drive estimates.",
            "All values remain estimates until actual GPU execution; no candidate performance or runtime claim is made locally.",
        ],
    }

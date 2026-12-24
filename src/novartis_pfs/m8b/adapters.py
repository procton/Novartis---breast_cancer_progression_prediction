"""Authoritative local model adapters for M8B.1/M8B.1a GPU research and CPU complements.

Lifecycle policy (M8B.1a):
- TabICLv2 official backend supports separate initialize -> fit -> predict-many
  -> release, so each component (seed/bag) is fitted exactly once and its fitted
  object is reused for all required query cases before CUDA resources are released.
- Mitra-v2's public upstream API (mitra_finetune.run_view / MitraFinetune)
  combines loading, fitting and prediction in one subprocess call and does not
  expose a persistent fitted object across multiple predict calls. We therefore
  use the scientifically valid single-upstream-call strategy: concatenate all
  required query cases into one query matrix, invoke the official fit/predict
  path exactly once per component, split predictions back by case, and release
  resources. This still yields one fit per component independent of the number
  of query cases and gives clean/stress/invariance cases the same fitted state.
- In-process CUDA peak allocated/reserved statistics are only reported for
  in-process components. For Mitra's upstream subprocess we never present
  parent-process torch statistics as worker memory; instead device-global
  free-memory polling via torch.cuda.mem_get_info is reported with explicit
  limitations.
- Eligibility/compliance gates, offline checkpoint verification, risk sign
  conventions and finite prediction contracts are enforced for every adapter.
"""

from __future__ import annotations

import contextlib
import gc
import inspect
import math
import os
import threading
import time
from pathlib import Path
from typing import Any, Mapping

import numpy as np
import pandas as pd

from novartis_pfs.m8b.config import (
    BLOCKED_FAMILIES,
    M8B_TARGET_GPU_HARDWARE,
    M8BConfigError,
    assert_candidate_executable,
)
from novartis_pfs.m8b.cpu_survival import CpuSurvivalError, predict_cpu_candidate
from novartis_pfs.m8b.native_survival import (
    NativeSurvivalError,
    fit_predict_native_torch,
    native_independent_cross_device_training_sensitivity_record,
)
from novartis_pfs.m8b.runtime import M8BRuntimeError, verify_checkpoint_file


class ModelAdapterError(RuntimeError):
    """Invalid adapter input, contract or prediction output."""


class BlockedModelError(ModelAdapterError):
    """A blocked/pending-approval model was requested for execution."""


class AdapterDependencyError(ModelAdapterError):
    """Required third-party research dependency is unavailable."""


MITRA_ZERO_SHOT_EXCLUSION_MESSAGE = (
    "Mitra-v2 zero-shot inference is excluded under M8B.1d: upstream mitra-finetune==0.3.0 "
    "non-stock ViewSpec hooks patch AutoGluon max_epochs to view.steps (50), overriding "
    "fine_tune=False, and default bagging creates eight child fits. True zero-shot inference "
    "is not established; use eligible Mitra fine-tuning candidates only."
)


def _reject_excluded_mitra_zero_shot(candidate: Mapping[str, Any]) -> None:
    kind = str(candidate.get("model_kind", ""))
    if kind == "mitra_zero_shot":
        raise BlockedModelError(MITRA_ZERO_SHOT_EXCLUSION_MESSAGE)
    if kind == "mitra_ensemble":
        mc = candidate.get("model_config", {})
        components = mc.get("components", []) if isinstance(mc, Mapping) else []
        if any(str(comp.get("model_kind")) == "mitra_zero_shot" for comp in components):
            raise BlockedModelError(MITRA_ZERO_SHOT_EXCLUSION_MESSAGE)


def _validate_risk_array(values: Any, expected_n: int, context: str) -> np.ndarray:
    arr = np.asarray(values, dtype=np.float64).reshape(-1)
    if len(arr) != int(expected_n):
        raise ModelAdapterError(f"{context}: prediction length {len(arr)} != expected {expected_n}")
    if not bool(np.isfinite(arr).all()):
        raise ModelAdapterError(f"{context}: non-finite predictions")
    return arr


def _as_frame(X: Any, prefix: str = "f") -> pd.DataFrame:
    if isinstance(X, pd.DataFrame):
        frame = X.copy(deep=True)
        frame.columns = [str(c) for c in frame.columns]
        return frame
    arr = np.asarray(X)
    if arr.ndim != 2:
        raise ModelAdapterError("Feature matrix must be two-dimensional")
    return pd.DataFrame(arr, columns=[f"{prefix}{i}" for i in range(arr.shape[1])])


def _torch_cuda_release() -> None:
    gc.collect()
    try:
        import torch

        if torch.cuda.is_available():
            torch.cuda.empty_cache()
    except ImportError:
        pass


def _reset_gpu_peak_memory(device: str) -> None:
    if not str(device).startswith("cuda"):
        return
    try:
        import torch

        if torch.cuda.is_available():
            torch.cuda.reset_peak_memory_stats()
    except ImportError:
        pass


def _in_process_gpu_peak_snapshot(device: str) -> dict[str, Any]:
    if not str(device).startswith("cuda"):
        return {
            "gpu_memory_measurement_status": "NOT_APPLICABLE_NON_CUDA_DEVICE",
            "gpu_memory_measurement_method": "not_applicable_non_cuda_device",
            "gpu_memory_measurement_scope": "calling_process_only",
            "gpu_peak_allocated_bytes": None,
            "gpu_peak_reserved_bytes": None,
            "gpu_memory_measurement_limitations": "Device is not CUDA; GPU memory telemetry is not applicable.",
        }
    try:
        import torch

        if not torch.cuda.is_available():
            return {
                "gpu_memory_measurement_status": "NOT_MEASURED_CUDA_UNAVAILABLE",
                "gpu_memory_measurement_method": "torch_cuda_unavailable",
                "gpu_memory_measurement_scope": "calling_process_only",
                "gpu_peak_allocated_bytes": None,
                "gpu_peak_reserved_bytes": None,
                "gpu_memory_measurement_limitations": "CUDA device configured but torch.cuda.is_available() is False.",
            }
        return {
            "gpu_memory_measurement_status": "MEASURED_IN_PROCESS",
            "gpu_memory_measurement_method": "in_process_torch_cuda_peak_stats",
            "gpu_memory_measurement_scope": "calling_process_only",
            "gpu_peak_allocated_bytes": int(torch.cuda.max_memory_allocated()),
            "gpu_peak_reserved_bytes": int(torch.cuda.max_memory_reserved()),
            "gpu_memory_measurement_limitations": "Peak allocated/reserved measured in this in-process caller via PyTorch CUDA peak statistics; not valid for separate subprocess workers.",
        }
    except Exception as exc:  # pragma: no cover - defensive telemetry guard
        return {
            "gpu_memory_measurement_status": "NOT_MEASURED_TELEMETRY_ERROR",
            "gpu_memory_measurement_method": "in_process_torch_cuda_peak_stats",
            "gpu_memory_measurement_scope": "calling_process_only",
            "gpu_peak_allocated_bytes": None,
            "gpu_peak_reserved_bytes": None,
            "gpu_memory_measurement_limitations": f"Telemetry error: {type(exc).__name__}: {exc}",
        }


TABICL_FALLBACK_REFERENCE_TOTAL_MEMORY_MB = float(
    M8B_TARGET_GPU_HARDWARE["typical_memory_bytes"]
) / (1024.0 * 1024.0)


def validate_cuda_memory_sample(free_bytes: Any, total_bytes: Any) -> tuple[int, int, int]:
    """Validate torch.cuda.mem_get_info order/physical consistency.

    ``torch.cuda.mem_get_info()`` returns ``(free, total)``. Returns validated
    integer ``(free, total, used)`` bytes; invalid readings raise ValueError and
    must never be treated as valid GPU profiling evidence.
    """

    def _to_nonnegative_int(value: Any, label: str) -> int:
        if isinstance(value, bool) or not isinstance(value, (int, float, np.integer, np.floating)):
            raise ValueError(f"Invalid CUDA memory reading: {label} must be numeric, got {type(value).__name__}")
        fvalue = float(value)
        if not math.isfinite(fvalue) or fvalue < 0.0:
            raise ValueError(f"Invalid CUDA memory reading: {label} must be finite non-negative, got {value!r}")
        ivalue = int(value)
        if float(ivalue) != fvalue:
            raise ValueError(f"Invalid CUDA memory reading: {label} must be an integer byte count, got {value!r}")
        return ivalue

    free = _to_nonnegative_int(free_bytes, "free memory")
    total = _to_nonnegative_int(total_bytes, "total memory")
    if total <= 0:
        raise ValueError(f"Invalid CUDA memory reading: total memory must be positive, got {total}")
    if free > total:
        raise ValueError(f"Invalid CUDA memory reading: free memory {free} exceeds total memory {total}")
    used = int(total - free)
    if used < 0 or used > total:
        raise ValueError(f"Invalid CUDA memory reading: used memory {used} outside [0, {total}]")
    return free, total, used


def _read_cuda_memory_sample() -> tuple[int, int, int]:
    import torch

    free, total = torch.cuda.mem_get_info()
    return validate_cuda_memory_sample(free, total)


def _validated_nonnegative_int(value: Any) -> int | None:
    if isinstance(value, bool) or not isinstance(value, (int, np.integer)):
        return None
    ivalue = int(value)
    return ivalue if ivalue >= 0 else None


def validate_gpu_memory_measurement_resources(resources: Mapping[str, Any], device: str) -> bool:
    """Return True only for physically consistent measured GPU telemetry."""

    if not str(device).startswith("cuda"):
        return True
    status = str(resources.get("gpu_memory_measurement_status", ""))
    if "MEASURED_IN_PROCESS" in status:
        if resources.get("gpu_memory_measurement_valid") is False:
            return False
        allocated = _validated_nonnegative_int(resources.get("gpu_peak_allocated_bytes"))
        reserved = _validated_nonnegative_int(resources.get("gpu_peak_reserved_bytes"))
        if allocated is None or reserved is None:
            return False
        return reserved >= allocated
    if "MEASURED_DEVICE_GLOBAL_POLLING" in status:
        if resources.get("gpu_memory_measurement_valid") is False:
            return False
        invalid_count = resources.get("gpu_memory_measurement_invalid_sample_count", 0)
        if not isinstance(invalid_count, int) or isinstance(invalid_count, bool) or invalid_count != 0:
            return False
        total = _validated_nonnegative_int(resources.get("gpu_device_total_memory_bytes"))
        baseline = _validated_nonnegative_int(resources.get("gpu_device_baseline_used_bytes"))
        peak = _validated_nonnegative_int(resources.get("gpu_peak_device_used_bytes"))
        delta = _validated_nonnegative_int(resources.get("gpu_peak_device_used_delta_bytes"))
        if total is None or total <= 0 or baseline is None or peak is None or delta is None:
            return False
        if baseline > total or peak > total or peak < baseline:
            return False
        if delta != int(peak - baseline):
            return False
        free = resources.get("gpu_device_free_memory_bytes")
        if free is not None:
            free_i = _validated_nonnegative_int(free)
            if free_i is None or free_i > total or int(free_i + baseline) != total:
                return False
        min_free = resources.get("gpu_min_free_memory_bytes")
        if min_free is not None:
            min_free_i = _validated_nonnegative_int(min_free)
            if min_free_i is None or min_free_i > total or int(min_free_i + peak) != total:
                return False
        samples = resources.get("gpu_poll_samples")
        if samples is not None:
            if not isinstance(samples, int) or isinstance(samples, bool) or samples <= 0:
                return False
        return True
    return False


class _SubprocessDeviceMemoryMonitor:
    """Device-global free-memory polling during an upstream subprocess call.

    Parent-process torch.cuda max_memory_allocated/reserved statistics are not
    worker statistics and are deliberately never used for Mitra's subprocess
    execution. Device-level polling is reported with explicit limitations.
    """

    def __init__(self, device: str, interval_seconds: float = 0.05) -> None:
        self.device = str(device)
        self.interval_seconds = float(interval_seconds)
        self.active = False
        self._stop: threading.Event | None = None
        self._thread: threading.Thread | None = None
        self.total_bytes: int | None = None
        self.baseline_used_bytes: int | None = None
        self.peak_used_bytes: int | None = None
        self.samples = 0
        self.invalid_samples = 0
        self.poll_error: str | None = None

    def __enter__(self) -> "_SubprocessDeviceMemoryMonitor":
        if not self.device.startswith("cuda"):
            return self
        try:
            import torch

            if not torch.cuda.is_available():
                return self
            try:
                free, total, used = _read_cuda_memory_sample()
            except Exception:
                self.invalid_samples += 1
                raise
            self.total_bytes = int(total)
            self.baseline_used_bytes = int(used)
            self.peak_used_bytes = int(used)
            self.active = True
            self._stop = threading.Event()
            self._thread = threading.Thread(target=self._poll_loop, daemon=True)
            self._thread.start()
        except Exception as exc:  # pragma: no cover - telemetry guard
            self.poll_error = f"{type(exc).__name__}: {exc}"
            self.active = False
        return self

    def _poll_once(self) -> None:
        try:
            free, total, used = _read_cuda_memory_sample()
            if self.total_bytes is not None and int(total) != int(self.total_bytes):
                raise ValueError(
                    f"Invalid CUDA memory sample: total memory changed from {self.total_bytes} to {total}"
                )
        except Exception:
            self.invalid_samples += 1
            raise
        self.total_bytes = int(total)
        if self.peak_used_bytes is None or used > self.peak_used_bytes:
            self.peak_used_bytes = used
        self.samples += 1

    def _poll_loop(self) -> None:
        assert self._stop is not None
        while not self._stop.wait(self.interval_seconds):
            try:
                self._poll_once()
            except Exception as exc:  # pragma: no cover - telemetry guard
                self.poll_error = f"{type(exc).__name__}: {exc}"
                break

    def __exit__(self, exc_type, exc, tb) -> None:
        if self.active and self._stop is not None:
            self._stop.set()
            if self._thread is not None:
                self._thread.join(timeout=2.0)
            try:
                self._poll_once()
            except Exception as exc:  # pragma: no cover
                self.poll_error = f"{type(exc).__name__}: {exc}"

    def report(self) -> dict[str, Any]:
        if not self.device.startswith("cuda"):
            return {
                "gpu_memory_measurement_status": "NOT_APPLICABLE_NON_CUDA_DEVICE",
                "gpu_memory_measurement_valid": False,
                "gpu_memory_measurement_method": "not_applicable_non_cuda_device",
                "gpu_memory_measurement_scope": "device_global_polling_not_run",
                "gpu_peak_allocated_bytes": None,
                "gpu_peak_reserved_bytes": None,
                "gpu_peak_device_used_delta_bytes": None,
                "gpu_memory_measurement_limitations": "Device is not CUDA; GPU memory telemetry is not applicable.",
                "gpu_memory_delta_is_execution_proof": False,
            }
        if self.invalid_samples > 0 or (self.poll_error is not None and self.samples == 0):
            return {
                "gpu_memory_measurement_status": "NOT_MEASURED_INVALID_DEVICE_MEMORY_SAMPLES",
                "gpu_memory_measurement_valid": False,
                "gpu_memory_measurement_physical_consistency_validated": True,
                "gpu_memory_measurement_invalid_sample_count": int(self.invalid_samples),
                "gpu_memory_measurement_method": "device_global_polling_torch_cuda_mem_get_info_during_upstream_subprocess",
                "gpu_memory_measurement_scope": "device_global_not_per_process",
                "gpu_peak_allocated_bytes": None,
                "gpu_peak_reserved_bytes": None,
                "gpu_peak_device_used_bytes": None,
                "gpu_peak_device_used_delta_bytes": None,
                "gpu_device_total_memory_bytes": None,
                "gpu_device_baseline_used_bytes": None,
                "gpu_poll_samples": int(self.samples),
                "gpu_poll_interval_seconds": self.interval_seconds,
                "gpu_memory_measurement_limitations": f"Invalid CUDA memory samples were rejected and not used as profiling evidence ({self.poll_error or 'failed consistency validation'}). Parent-process torch peak statistics are not worker telemetry.",
                "gpu_memory_delta_is_execution_proof": False,
            }
        if not self.active or self.samples == 0 or self.total_bytes is None or self.peak_used_bytes is None or self.baseline_used_bytes is None:
            return {
                "gpu_memory_measurement_status": "NOT_MEASURED_NO_DEVICE_POLL_SAMPLES",
                "gpu_memory_measurement_valid": False,
                "gpu_memory_measurement_physical_consistency_validated": True,
                "gpu_memory_measurement_invalid_sample_count": int(self.invalid_samples),
                "gpu_memory_measurement_method": "device_global_polling_torch_cuda_mem_get_info_during_upstream_subprocess",
                "gpu_memory_measurement_scope": "device_global_not_per_process",
                "gpu_peak_allocated_bytes": None,
                "gpu_peak_reserved_bytes": None,
                "gpu_peak_device_used_bytes": None,
                "gpu_peak_device_used_delta_bytes": None,
                "gpu_device_total_memory_bytes": None,
                "gpu_device_baseline_used_bytes": None,
                "gpu_poll_samples": int(self.samples),
                "gpu_poll_interval_seconds": self.interval_seconds,
                "gpu_memory_measurement_limitations": f"No valid device polling samples captured ({self.poll_error or 'subprocess completed before first poll'}). Parent-process torch peak statistics are not worker telemetry.",
                "gpu_memory_delta_is_execution_proof": False,
            }
        try:
            free, total, baseline_used, peak_used, delta = _validated_monitor_final_values(
                total=self.total_bytes,
                baseline_used=self.baseline_used_bytes,
                peak_used=self.peak_used_bytes,
            )
        except ValueError as exc:
            return {
                "gpu_memory_measurement_status": "NOT_MEASURED_INVALID_DEVICE_MEMORY_SAMPLES",
                "gpu_memory_measurement_valid": False,
                "gpu_memory_measurement_physical_consistency_validated": True,
                "gpu_memory_measurement_invalid_sample_count": int(self.invalid_samples),
                "gpu_memory_measurement_method": "device_global_polling_torch_cuda_mem_get_info_during_upstream_subprocess",
                "gpu_memory_measurement_scope": "device_global_not_per_process",
                "gpu_peak_allocated_bytes": None,
                "gpu_peak_reserved_bytes": None,
                "gpu_peak_device_used_bytes": None,
                "gpu_peak_device_used_delta_bytes": None,
                "gpu_device_total_memory_bytes": None,
                "gpu_device_baseline_used_bytes": None,
                "gpu_poll_samples": int(self.samples),
                "gpu_poll_interval_seconds": self.interval_seconds,
                "gpu_memory_measurement_limitations": f"Final CUDA memory consistency validation failed: {exc}. No invalid sample is treated as profiling evidence.",
                "gpu_memory_delta_is_execution_proof": False,
            }
        return {
            "gpu_memory_measurement_status": "MEASURED_DEVICE_GLOBAL_POLLING",
            "gpu_memory_measurement_valid": True,
            "gpu_memory_measurement_physical_consistency_validated": True,
            "gpu_memory_measurement_invalid_sample_count": int(self.invalid_samples),
            "gpu_memory_measurement_method": "device_global_polling_torch_cuda_mem_get_info_during_upstream_subprocess",
            "gpu_memory_measurement_scope": "device_global_not_per_process",
            "gpu_peak_allocated_bytes": None,
            "gpu_peak_reserved_bytes": None,
            "gpu_peak_device_used_bytes": int(peak_used),
            "gpu_peak_device_used_delta_bytes": int(delta),
            "gpu_device_total_memory_bytes": int(total),
            "gpu_device_free_memory_bytes": int(free),
            "gpu_min_free_memory_bytes": int(total - peak_used),
            "gpu_device_baseline_used_bytes": int(baseline_used),
            "gpu_poll_samples": int(self.samples),
            "gpu_poll_interval_seconds": self.interval_seconds,
            "gpu_memory_measurement_limitations": "Parent-process torch.cuda max_memory_allocated/reserved is NOT used as worker telemetry. Device-global free-memory polling while the upstream subprocess runs can miss short peaks and includes co-resident GPU activity; baseline is measured after parent CUDA context initialization before subprocess launch. A zero measured memory delta alone is NOT proof of actual model CUDA execution; CUDA execution is verified separately.",
            "gpu_memory_delta_is_execution_proof": False,
            "gpu_memory_delta_execution_proof_note": "A zero measured device-global memory delta alone is not proof of actual model CUDA execution; sampling can miss peaks and includes co-resident activity.",
        }


def _validated_monitor_final_values(
    *, total: int, baseline_used: int, peak_used: int
) -> tuple[int, int, int, int, int]:
    """Validate final monitor values before exposing them as GPU profiling evidence."""

    free, total_i, used = validate_cuda_memory_sample(total - baseline_used, total)
    if total_i != int(total) or used != int(baseline_used):
        raise ValueError("baseline device memory is inconsistent with total/free readings")
    if isinstance(peak_used, bool) or not isinstance(peak_used, (int, np.integer)):
        raise ValueError("peak device memory must be an integer byte count")
    peak = int(peak_used)
    if peak < 0 or peak > int(total_i):
        raise ValueError(f"peak used memory {peak} outside [0, {total_i}]")
    if peak < used:
        raise ValueError(f"peak used memory {peak} is below baseline used memory {used}")
    delta = int(peak - used)
    if delta < 0 or delta > int(total_i):
        raise ValueError(f"used memory delta {delta} outside [0, {total_i}]")
    return int(free), int(total_i), int(used), peak, delta

def _merge_gpu_reports(reports: list[Mapping[str, Any]], device: str) -> dict[str, Any]:
    if not reports:
        return _in_process_gpu_peak_snapshot(device) if not str(device).startswith("cuda") else _in_process_gpu_peak_snapshot(device)
    methods = sorted({str(r.get("gpu_memory_measurement_method")) for r in reports if r.get("gpu_memory_measurement_method")})
    statuses = sorted({str(r.get("gpu_memory_measurement_status")) for r in reports if r.get("gpu_memory_measurement_status")})
    scopes = sorted({str(r.get("gpu_memory_measurement_scope")) for r in reports if r.get("gpu_memory_measurement_scope")})
    limitations = sorted({str(r.get("gpu_memory_measurement_limitations")) for r in reports if r.get("gpu_memory_measurement_limitations")})

    def _max_int(key: str) -> int | None:
        vals = [int(r[key]) for r in reports if isinstance(r.get(key), (int, float)) and not isinstance(r.get(key), bool)]
        return max(vals) if vals else None

    samples = [int(r["gpu_poll_samples"]) for r in reports if isinstance(r.get("gpu_poll_samples"), (int, float))]
    valid_values = [r["gpu_memory_measurement_valid"] for r in reports if "gpu_memory_measurement_valid" in r]
    invalid_counts = [
        int(r["gpu_memory_measurement_invalid_sample_count"])
        for r in reports
        if isinstance(r.get("gpu_memory_measurement_invalid_sample_count"), (int, float))
    ]
    return {
        "gpu_memory_measurement_status": "+".join(statuses) if statuses else "NOT_MEASURED",
        "gpu_memory_measurement_valid": bool(all(valid_values)) if valid_values else None,
        "gpu_memory_measurement_physical_consistency_validated": True,
        "gpu_memory_measurement_invalid_sample_count": int(sum(invalid_counts)) if invalid_counts else 0,
        "gpu_memory_measurement_method": "+".join(methods) if methods else "not_available",
        "gpu_memory_measurement_scope": "+".join(scopes) if scopes else "unknown",
        "gpu_peak_allocated_bytes": _max_int("gpu_peak_allocated_bytes"),
        "gpu_peak_reserved_bytes": _max_int("gpu_peak_reserved_bytes"),
        "gpu_peak_device_used_bytes": _max_int("gpu_peak_device_used_bytes"),
        "gpu_peak_device_used_delta_bytes": _max_int("gpu_peak_device_used_delta_bytes"),
        "gpu_device_total_memory_bytes": _max_int("gpu_device_total_memory_bytes"),
        "gpu_device_baseline_used_bytes": _max_int("gpu_device_baseline_used_bytes"),
        "gpu_poll_samples": sum(samples) if samples else 0,
        "gpu_memory_delta_is_execution_proof": False,
        "gpu_memory_measurement_limitations": " | ".join(limitations) if limitations else "",
    }


@contextlib.contextmanager
def _temporary_env(updates: Mapping[str, str]):
    saved = {}
    for key, value in updates.items():
        saved[key] = os.environ.get(key)
        os.environ[str(key)] = str(value)
    try:
        yield
    finally:
        for key, old in saved.items():
            if old is None:
                os.environ.pop(key, None)
            else:
                os.environ[key] = old


def verify_candidate_asset_files(
    candidate: Mapping[str, Any],
    model_root: str | Path,
    *,
    config: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    """Verify attached checkpoint file(s) against locked SHA-256/size pins."""

    kind = str(candidate.get("model_kind", ""))
    mc = dict(candidate.get("model_config", {}))
    root = Path(model_root)
    _reject_excluded_mitra_zero_shot(candidate)
    if kind in {"mitra_finetune", "mitra_ensemble"}:
        asset_id = str(mc.get("checkpoint_asset_id", "mitra_v2"))
        if asset_id != "mitra_v2":
            raise ModelAdapterError(f"Unexpected Mitra asset id: {asset_id}")
        if kind == "mitra_ensemble":
            first_component = (mc.get("components") or [{}])[0]
            comp_mc = first_component.get("model_config", {})
            ckpt_sha, ckpt_size = comp_mc.get("checkpoint_sha256"), comp_mc.get("checkpoint_size_bytes")
            cfg_sha, cfg_size, cfg_name = comp_mc.get("config_sha256"), comp_mc.get("config_size_bytes"), comp_mc.get("config_filename", "config.json")
        else:
            ckpt_sha, ckpt_size = mc.get("checkpoint_sha256"), mc.get("checkpoint_size_bytes")
            cfg_sha, cfg_size, cfg_name = mc.get("config_sha256"), mc.get("config_size_bytes"), mc.get("config_filename", "config.json")
        asset_dir = root / "mitra-v2"
        if not ckpt_sha or not ckpt_size:
            raise ModelAdapterError("Mitra candidate missing pinned checkpoint SHA-256/size")
        verified_ckpt = verify_checkpoint_file(
            asset_dir / "model.safetensors",
            expected_sha256=str(ckpt_sha),
            expected_size_bytes=int(ckpt_size),
            label="mitra_v2 checkpoint",
        )
        verified_cfg = None
        if cfg_sha and cfg_size:
            verified_cfg = verify_checkpoint_file(
                asset_dir / str(cfg_name),
                expected_sha256=str(cfg_sha),
                expected_size_bytes=int(cfg_size),
                label="mitra_v2 config.json",
            )
        return {
            "asset_id": "mitra_v2",
            "asset_dir": str(asset_dir),
            "checkpoint": verified_ckpt,
            "config_json": verified_cfg,
            "license": "Apache-2.0",
            "offline_loading_enforced": True,
        }
    if kind in {"tabicl_zero_shot", "tabicl_finetune"}:
        asset_id = str(mc.get("checkpoint_asset_id", "tabicl_v2"))
        if asset_id != "tabicl_v2":
            raise ModelAdapterError(f"Unexpected TabICL asset id: {asset_id}")
        if mc.get("allow_auto_download") is not False:
            raise ModelAdapterError("TabICL adapter requires allow_auto_download=False")
        asset_dir = root / "tabicl-v2"
        filename = str(mc.get("checkpoint_filename", "tabicl-regressor-v2-20260212.ckpt"))
        ckpt_sha, ckpt_size = mc.get("checkpoint_sha256"), mc.get("checkpoint_size_bytes")
        if not ckpt_sha or not ckpt_size:
            raise ModelAdapterError("TabICL candidate missing pinned checkpoint SHA-256/size")
        verified = verify_checkpoint_file(
            asset_dir / filename,
            expected_sha256=str(ckpt_sha),
            expected_size_bytes=int(ckpt_size),
            label="tabicl_v2 checkpoint",
        )
        return {
            "asset_id": "tabicl_v2",
            "asset_dir": str(asset_dir),
            "checkpoint": verified,
            "license": "BSD-3-Clause",
            "offline_loading_enforced": True,
        }
    if kind in {"native_discrete_time", "catboost_cox", "catboost_survival_aft", "random_survival_forest", "extra_survival_trees"}:
        return {
            "asset_id": None,
            "external_pretrained_weights_used": False,
            "asset_verification": "not_applicable_original_local_code",
        }
    raise BlockedModelError(f"Model kind is blocked or unsupported for execution: {kind}")


class OfficialMitraBackend:
    """Official mitra-finetune/AutoGluon backend with single-call fit/predict-many.

    Upstream public API limitation: `mitra_finetune.run_view` and
    `MitraFinetune.predict` execute loading + fine-tuning + prediction inside
    one upstream call/subprocess and do not return a persistent fitted model
    object that can serve multiple independent predict calls. We therefore
    concatenate all required query cases into one query table, perform exactly
    one official fit/predict call per component, and split the returned row
    predictions back to cases. No fitted-state reuse is simulated.
    """

    execution_mode = "upstream_subprocess"
    supports_separate_fit_predict_api = False
    multi_query_strategy = "single_upstream_call_concatenated_queries_fit_once_predict_once"

    def fit_predict_zero_shot(self, checkpoint_dir: str, X_train: Any, y_train: np.ndarray, X_query_concat: Any, config: Mapping[str, Any], device: str, seed: int) -> np.ndarray:
        raise ModelAdapterError(MITRA_ZERO_SHOT_EXCLUSION_MESSAGE)

    def fit_predict_fine_tune(self, checkpoint_dir: str, X_train: Any, y_train: np.ndarray, X_inner_val: Any, y_inner_val: np.ndarray, X_query_concat: Any, config: Mapping[str, Any], device: str, seed: int) -> np.ndarray:
        try:
            from mitra_finetune import MitraFinetune
        except ImportError as exc:
            raise AdapterDependencyError(
                "Mitra-v2 fine-tuning adapter requires mitra-finetune==0.3.0 and autogluon.tabular[mitra]==1.6.4"
            ) from exc
        env_updates = {
            "HF_HUB_OFFLINE": "1",
            "TRANSFORMERS_OFFLINE": "1",
            "HF_DATASETS_OFFLINE": "1",
            "MITRA_HELDOUT_IN_SUPPORT": str(config.get("mitra_heldout_in_support_env", "0")),
            "MITRA_VAL_IN_SUPPORT": str(config.get("mitra_val_in_support_env", "0")),
        }
        if config.get("steps") is not None:
            env_updates["MITRA_FT_STEPS"] = str(int(config["steps"]))
        if config.get("learning_rate") is not None:
            env_updates["MITRA_FT_LR"] = str(float(config["learning_rate"]))
        if config.get("weight_decay") is not None:
            env_updates["MITRA_FT_WD"] = str(float(config["weight_decay"]))
        if config.get("warmup_steps") is not None:
            env_updates["MITRA_FT_WARMUP"] = str(int(config["warmup_steps"]))
        if config.get("validation_interval") is not None:
            env_updates["MITRA_FT_VALINT"] = str(int(config["validation_interval"]))
        with _temporary_env(env_updates):
            model = MitraFinetune(
                checkpoint_dir=checkpoint_dir,
                problem_type="regression",
                time_limit=int(config.get("time_limit_seconds", 900)),
                eval_metric="root_mean_squared_error",
                device=str(device),
                random_state=int(seed),
                num_bag_folds=int(config.get("num_bag_folds", 8)),
            )
            model.fit(
                _as_frame(X_train),
                np.asarray(y_train, dtype=float),
                X_val=_as_frame(X_inner_val),
                y_val=np.asarray(y_inner_val, dtype=float),
            )
            pred = model.predict(_as_frame(X_query_concat))
        return np.asarray(pred, dtype=float).reshape(-1)

    def release_fitted(self, fitted: Any = None) -> None:
        del fitted
        _torch_cuda_release()


class OfficialTabICLBackend:
    """Official TabICLv2 backend with separate initialize/fit/predict-many/release.

    Pinned TabICL 2.2.1 API compatibility (PyPI wheel):
    - ``TabICLRegressor(...)`` accepts ``batch_size``, ``kv_cache``, ``use_amp``,
      ``checkpoint_version`` and ``inference_config``; it does not accept
      ``memory_budget_mb``. Resource budget is translated transparently to the
      supported ``inference_config`` safety-factor fields and recorded in
      metadata, never silently dropped.
    - ``FinetunedTabICLRegressor(...)`` is keyword-only and accepts ``amp`` plus
      ``extra_regressor_kwargs`` forwarded to inner ``TabICLRegressor``; it does
      not accept ``batch_size``/``kv_cache``/``use_amp``/``memory_budget_mb``
      directly. Those inner inference/resource controls are routed through
      ``extra_regressor_kwargs`` and recorded.
    - ``fit``/``predict`` signatures are inspected and bound before execution.
    """

    execution_mode = "in_process"
    supports_separate_fit_predict_api = True
    multi_query_strategy = "explicit_initialize_fit_predict_many_release"

    def __init__(self) -> None:
        self.last_config_translation: dict[str, Any] = {}

    @staticmethod
    def _import_tabicl():
        try:
            from tabicl import TabICLRegressor
        except ImportError as exc:
            raise AdapterDependencyError("TabICL adapter requires tabicl==2.2.1") from exc
        try:
            from tabicl import FinetunedTabICLRegressor
        except ImportError:
            try:
                from tabicl._finetune import FinetunedTabICLRegressor
            except ImportError as exc:
                raise AdapterDependencyError(
                    "TabICL fine-tuning requires FinetunedTabICLRegressor available in tabicl==2.2.1"
                ) from exc
        return TabICLRegressor, FinetunedTabICLRegressor

    @staticmethod
    def _constructor_signature_info(cls: Any) -> tuple[inspect.Signature, set[str], bool]:
        try:
            sig = inspect.signature(cls.__init__)
        except (TypeError, ValueError) as exc:
            raise ModelAdapterError(f"Cannot inspect upstream constructor signature for {getattr(cls, '__name__', cls)}") from exc
        params = list(sig.parameters.values())[1:]
        names = {
            p.name for p in params
            if p.kind in (inspect.Parameter.POSITIONAL_OR_KEYWORD, inspect.Parameter.KEYWORD_ONLY)
        }
        has_var_kw = any(p.kind == inspect.Parameter.VAR_KEYWORD for p in params)
        return sig, names, has_var_kw

    @staticmethod
    def _validate_method_signatures(cls: Any, *, finetune: bool) -> dict[str, str]:
        for method_name in ("fit", "predict"):
            if not hasattr(cls, method_name):
                raise ModelAdapterError(f"Upstream {getattr(cls, '__name__', cls)} missing required method {method_name}")
        try:
            fit_sig = inspect.signature(getattr(cls, "fit"))
            predict_sig = inspect.signature(getattr(cls, "predict"))
        except (TypeError, ValueError) as exc:
            raise ModelAdapterError(f"Cannot inspect upstream fit/predict signatures for {getattr(cls, '__name__', cls)}") from exc
        dummy = object()
        try:
            if finetune:
                fit_sig.bind(dummy, dummy, dummy, X_val=None, y_val=None)
            else:
                fit_sig.bind(dummy, dummy, dummy)
            predict_sig.bind(dummy, dummy, output_type="mean")
        except TypeError as exc:
            raise ModelAdapterError(
                f"Pinned tabicl==2.2.1 method signature incompatible for {getattr(cls, '__name__', cls)}: {exc}"
            ) from exc
        return {
            "fit_signature": str(fit_sig),
            "predict_signature": str(predict_sig),
        }

    @staticmethod
    def _memory_budget_to_inference_config(memory_budget_mb: Any, device: str) -> tuple[dict[str, Any], dict[str, Any]]:
        if isinstance(memory_budget_mb, bool) or not isinstance(memory_budget_mb, (int, float, np.integer, np.floating)):
            raise ModelAdapterError(f"TabICL memory_budget_mb must be a positive number, got {memory_budget_mb!r}")
        budget = float(memory_budget_mb)
        if not math.isfinite(budget) or budget <= 0.0:
            raise ModelAdapterError(f"TabICL memory_budget_mb must be finite and positive, got {memory_budget_mb!r}")
        total_mb: float | None = None
        source = "locked_target_gpu_typical_memory_fallback"
        if str(device).startswith("cuda"):
            try:
                import torch

                if torch.cuda.is_available():
                    parsed = torch.device(str(device))
                    index = int(parsed.index) if parsed.index is not None else 0
                    props = torch.cuda.get_device_properties(index)
                    total_bytes = float(props.total_memory)
                    if math.isfinite(total_bytes) and total_bytes > 0.0:
                        total_mb = total_bytes / (1024.0 * 1024.0)
                        source = "runtime_cuda_device_total_memory"
            except Exception:
                total_mb = None
        if total_mb is None or total_mb <= 0.0:
            total_mb = float(TABICL_FALLBACK_REFERENCE_TOTAL_MEMORY_MB)
        safety_factor = max(1e-9, min(1.0, budget / total_mb))
        inference_config = {
            "COL_CONFIG": {"safety_factor": safety_factor},
            "ROW_CONFIG": {"safety_factor": safety_factor},
            "ICL_CONFIG": {"safety_factor": safety_factor},
        }
        translation = {
            "requested_memory_budget_mb": float(budget),
            "upstream_absolute_memory_budget_constructor_arg_supported": False,
            "effective_supported_mechanism": "TabICLRegressor(inference_config={COL_CONFIG,ROW_CONFIG,ICL_CONFIG}.safety_factor)",
            "reference_total_memory_mb": float(total_mb),
            "reference_total_memory_source": source,
            "mapped_safety_factor": float(safety_factor),
            "mapping_interpretation": "safety_factor = min(1.0, max(1e-9, requested_memory_budget_mb / device_total_memory_mb)); upstream target memory = available_device_memory * safety_factor, bounded above by requested budget when calculated from total device memory",
            "resource_control_silently_dropped": False,
        }
        return inference_config, translation

    @staticmethod
    def _regressor_resource_kwargs(
        regressor_cls: Any,
        config: Mapping[str, Any],
        device: str,
    ) -> tuple[dict[str, Any], dict[str, Any]]:
        sig, names, has_var_kw = OfficialTabICLBackend._constructor_signature_info(regressor_cls)
        accepts = lambda key: key in names or has_var_kw  # noqa: E731
        kwargs: dict[str, Any] = {}
        routing: dict[str, str] = {}
        unsupported: list[str] = []
        if "batch_size" in config:
            key = "batch_size"
            value = int(config["batch_size"])
            if not accepts(key):
                unsupported.append(key)
            else:
                kwargs[key] = value
                routing[key] = "direct_constructor_argument"
        if "kv_cache" in config:
            key = "kv_cache"
            value = config["kv_cache"]
            if not isinstance(value, (bool, str)):
                raise ModelAdapterError(f"TabICL kv_cache must be bool or str, got {value!r}")
            if not accepts(key):
                unsupported.append(key)
            else:
                kwargs[key] = value
                routing[key] = "direct_constructor_argument"
        if "use_amp" in config:
            key = "use_amp"
            value = config["use_amp"]
            if not isinstance(value, (bool, str)):
                raise ModelAdapterError(f"TabICL use_amp must be bool or str, got {value!r}")
            if not accepts(key):
                unsupported.append(key)
            else:
                kwargs[key] = value
                routing[key] = "direct_constructor_argument"
        translation: dict[str, Any] = {
            "regressor_constructor_signature": str(sig),
            "parameter_routing": routing,
            "memory_budget_translation": None,
        }
        if config.get("memory_budget_mb") is not None:
            if accepts("memory_budget_mb"):
                kwargs["memory_budget_mb"] = int(config["memory_budget_mb"])
                routing["memory_budget_mb"] = "direct_constructor_argument"
                translation["memory_budget_translation"] = {
                    "requested_memory_budget_mb": int(config["memory_budget_mb"]),
                    "upstream_absolute_memory_budget_constructor_arg_supported": True,
                    "effective_supported_mechanism": "direct memory_budget_mb constructor argument",
                    "resource_control_silently_dropped": False,
                }
            elif accepts("inference_config"):
                inf_cfg, inf_translation = OfficialTabICLBackend._memory_budget_to_inference_config(
                    config["memory_budget_mb"], device
                )
                kwargs["inference_config"] = inf_cfg
                routing["memory_budget_mb"] = "translated_to_supported_inference_config_safety_factor"
                translation["memory_budget_translation"] = inf_translation
            else:
                unsupported.append("memory_budget_mb")
        if unsupported:
            raise ModelAdapterError(
                "Pinned TabICL 2.2.1 API does not support required resource controls "
                f"{unsupported} on {getattr(regressor_cls, '__name__', regressor_cls)}; refusing to silently drop them. "
                f"Constructor signature: {sig}"
            )
        translation["parameter_routing"] = dict(routing)
        translation["scientific_or_resource_controls_silently_dropped"] = []
        return kwargs, translation

    @staticmethod
    def _zero_shot_kwargs(
        regressor_cls: Any,
        checkpoint_path: str,
        config: Mapping[str, Any],
        device: str,
        seed: int,
    ) -> tuple[dict[str, Any], dict[str, Any]]:
        sig, names, has_var_kw = OfficialTabICLBackend._constructor_signature_info(regressor_cls)
        accepts = lambda key: key in names or has_var_kw  # noqa: E731
        resource_kwargs, resource_translation = OfficialTabICLBackend._regressor_resource_kwargs(
            regressor_cls, config, device
        )
        routing = dict(resource_translation.get("parameter_routing", {}))
        required_direct = {
            "model_path": str(checkpoint_path),
            "allow_auto_download": False,
            "checkpoint_version": str(config.get("checkpoint_filename", "tabicl-regressor-v2-20260212.ckpt")),
            "device": str(device),
            "random_state": int(seed),
            "n_estimators": int(config.get("n_estimators", 8)),
            "outlier_threshold": float(config.get("outlier_threshold", 4.0)),
        }
        if config.get("norm_methods") is not None:
            required_direct["norm_methods"] = config["norm_methods"]
        if config.get("feat_shuffle_method") is not None:
            required_direct["feat_shuffle_method"] = str(config["feat_shuffle_method"])
        kwargs = dict(resource_kwargs)
        unsupported: list[str] = []
        for key, value in required_direct.items():
            if not accepts(key):
                unsupported.append(key)
                continue
            kwargs[key] = value
            routing[key] = "direct_constructor_argument"
        if unsupported:
            raise ModelAdapterError(
                "Pinned TabICL 2.2.1 TabICLRegressor does not support required constructor settings "
                f"{unsupported}; refusing to silently drop them. Constructor signature: {sig}"
            )
        method_sigs = OfficialTabICLBackend._validate_method_signatures(regressor_cls, finetune=False)
        translation = {
            "backend": "official_tabicl",
            "expected_package": "tabicl==2.2.1",
            "constructor_signature": str(sig),
            **method_sigs,
            "parameter_routing": routing,
            "memory_budget_translation": resource_translation.get("memory_budget_translation"),
            "resource_control_silently_dropped": False,
        }
        return kwargs, translation

    @staticmethod
    def _finetune_kwargs(
        finetune_cls: Any,
        inner_regressor_cls: Any,
        checkpoint_path: str,
        config: Mapping[str, Any],
        device: str,
        seed: int,
    ) -> tuple[dict[str, Any], dict[str, Any]]:
        sig, names, has_var_kw = OfficialTabICLBackend._constructor_signature_info(finetune_cls)
        accepts = lambda key: key in names or has_var_kw  # noqa: E731
        kwargs: dict[str, Any] = {}
        routing: dict[str, str] = {}
        direct_controls: dict[str, Any] = {
            "model_path": str(checkpoint_path),
            "allow_auto_download": False,
            "checkpoint_version": str(config.get("checkpoint_filename", "tabicl-regressor-v2-20260212.ckpt")),
            "device": str(device),
            "random_state": int(seed),
            "epochs": int(config.get("epochs", 10)),
            "learning_rate": float(config.get("learning_rate", 1e-5)),
            "weight_decay": float(config.get("weight_decay", 0.1)),
            "grad_clip": float(config.get("grad_clip", 1.0)),
            "amp": bool(config.get("amp", False)),
            "use_lr_scheduler": bool(config.get("use_lr_scheduler", True)),
            "warmup_proportion": float(config.get("warmup_proportion", 0.1)),
            "n_estimators_finetune": int(config.get("n_estimators_finetune", 2)),
            "n_estimators_validation": int(config.get("n_estimators_validation", 2)),
            "n_estimators_inference": int(config.get("n_estimators_inference", 8)),
            "max_data_size": int(config.get("max_data_size", 10000)),
            "finetune_ctx_query_ratio": float(config.get("finetune_ctx_query_ratio", 0.2)),
            "validation_split_ratio": float(config.get("validation_split_ratio", 0.1)),
            "early_stopping": bool(config.get("early_stopping", True)),
            "patience": int(config.get("patience", 4)),
            "min_delta": float(config.get("min_delta", 1e-4)),
            "feat_shuffle_method": str(config.get("feat_shuffle_method", "latin")),
            "outlier_threshold": float(config.get("outlier_threshold", 4.0)),
            "verbose": False,
        }
        if config.get("norm_methods") is not None:
            direct_controls["norm_methods"] = config["norm_methods"]
        if config.get("time_limit_seconds") is not None:
            direct_controls["time_limit"] = int(config["time_limit_seconds"])
        unsupported: list[str] = []
        for key, value in direct_controls.items():
            if not accepts(key):
                unsupported.append(key)
                continue
            kwargs[key] = value
            routing[key] = "direct_finetune_constructor_argument"
        inner_resource_kwargs, inner_translation = OfficialTabICLBackend._regressor_resource_kwargs(
            inner_regressor_cls, config, device
        )
        extra_regressor_kwargs: dict[str, Any] = {}
        for key, value in inner_resource_kwargs.items():
            if accepts(key):
                kwargs[key] = value
                routing[key] = "direct_finetune_constructor_argument"
            elif accepts("extra_regressor_kwargs"):
                extra_regressor_kwargs[key] = value
                routing[key] = "routed_via_extra_regressor_kwargs_to_inner_tabiclregressor"
            else:
                unsupported.append(key)
        if unsupported:
            raise ModelAdapterError(
                "Pinned TabICL 2.2.1 FinetunedTabICLRegressor cannot preserve required settings "
                f"{unsupported}; refusing to silently drop them. Constructor signature: {sig}"
            )
        if extra_regressor_kwargs:
            kwargs["extra_regressor_kwargs"] = dict(extra_regressor_kwargs)
        method_sigs = OfficialTabICLBackend._validate_method_signatures(finetune_cls, finetune=True)
        combined_routing = dict(routing)
        for inner_key, inner_route in dict(inner_translation.get("parameter_routing", {})).items():
            if inner_key == "inference_config" and inner_route == "direct_constructor_argument":
                continue
            combined_routing.setdefault(inner_key, inner_route)
        translation = {
            "backend": "official_tabicl",
            "expected_package": "tabicl==2.2.1",
            "constructor_signature": str(sig),
            "inner_regressor_constructor_signature": str(inner_translation.get("regressor_constructor_signature")),
            **method_sigs,
            "parameter_routing": combined_routing,
            "inner_regressor_resource_parameter_routing": dict(inner_translation.get("parameter_routing", {})),
            "extra_regressor_kwargs": dict(extra_regressor_kwargs),
            "memory_budget_translation": inner_translation.get("memory_budget_translation"),
            "resource_control_silently_dropped": False,
        }
        return kwargs, translation

    def initialize_zero_shot(self, checkpoint_path: str, config: Mapping[str, Any], device: str, seed: int) -> Any:
        TabICLRegressor, _ = self._import_tabicl()
        kwargs, translation = self._zero_shot_kwargs(TabICLRegressor, str(checkpoint_path), config, str(device), int(seed))
        with _temporary_env({"HF_HUB_OFFLINE": "1", "TRANSFORMERS_OFFLINE": "1", "HF_DATASETS_OFFLINE": "1"}):
            model = TabICLRegressor(**kwargs)
        self.last_config_translation = dict(translation)
        return model

    def fit_zero_shot(self, model: Any, X_train: Any, y_train: np.ndarray) -> Any:
        model.fit(np.asarray(X_train, dtype=np.float32), np.asarray(y_train, dtype=float))
        return model

    def predict_zero_shot(self, model: Any, X_query: Any) -> np.ndarray:
        return np.asarray(
            model.predict(np.asarray(X_query, dtype=np.float32), output_type="mean"),
            dtype=float,
        ).reshape(-1)

    def initialize_fine_tune(self, checkpoint_path: str, config: Mapping[str, Any], device: str, seed: int) -> Any:
        TabICLRegressor, FinetunedTabICLRegressor = self._import_tabicl()
        kwargs, translation = self._finetune_kwargs(
            FinetunedTabICLRegressor,
            TabICLRegressor,
            str(checkpoint_path),
            config,
            str(device),
            int(seed),
        )
        with _temporary_env({"HF_HUB_OFFLINE": "1", "TRANSFORMERS_OFFLINE": "1", "HF_DATASETS_OFFLINE": "1"}):
            model = FinetunedTabICLRegressor(**kwargs)
        self.last_config_translation = dict(translation)
        return model

    def fit_fine_tune(self, model: Any, X_train: Any, y_train: np.ndarray, X_inner_val: Any, y_inner_val: np.ndarray) -> Any:
        model.fit(
            np.asarray(X_train, dtype=np.float32),
            np.asarray(y_train, dtype=float),
            X_val=np.asarray(X_inner_val, dtype=np.float32),
            y_val=np.asarray(y_inner_val, dtype=float),
        )
        return model

    def predict_fine_tune(self, model: Any, X_query: Any) -> np.ndarray:
        return np.asarray(
            model.predict(np.asarray(X_query, dtype=np.float32), output_type="mean"),
            dtype=float,
        ).reshape(-1)

    def release_fitted(self, fitted: Any = None) -> None:
        del fitted
        _torch_cuda_release()


class MitraV2Adapter:
    kind = "mitra_v2"

    def __init__(
        self,
        candidate: Mapping[str, Any],
        *,
        config: Mapping[str, Any] | None = None,
        model_root: str | Path | None = None,
        device: str | None = None,
        backend: Any = None,
        skip_asset_verification: bool = False,
    ) -> None:
        if config is not None:
            try:
                assert_candidate_executable(candidate, config)
            except M8BConfigError as exc:
                raise BlockedModelError(str(exc)) from exc
        _reject_excluded_mitra_zero_shot(candidate)
        self.candidate = dict(candidate)
        self.model_config = dict(candidate.get("model_config", {}))
        self.model_root = model_root
        self.device = str(device or candidate.get("device") or "cuda")
        self.backend = backend if backend is not None else OfficialMitraBackend()
        self.skip_asset_verification = bool(skip_asset_verification)

    def _concat_queries(self, kind: str, queries: Mapping[str, Any]) -> tuple[np.ndarray, list[tuple[str, int]]]:
        arrays = []
        slices: list[tuple[str, int]] = []
        ncols: int | None = None
        for case_id, qinfo in queries.items():
            key = "X_inner" if kind == "mitra_finetune" else "X"
            arr = np.asarray(qinfo.get(key, qinfo["X"]), dtype=float)
            if arr.ndim != 2:
                raise ModelAdapterError(f"Mitra query case {case_id} matrix must be two-dimensional")
            if ncols is None:
                ncols = arr.shape[1]
            elif arr.shape[1] != ncols:
                raise ModelAdapterError("Mitra query cases have differing feature counts")
            arrays.append(arr)
            slices.append((str(case_id), int(len(arr))))
        if not arrays:
            raise ModelAdapterError("Mitra adapter requires at least one query case")
        return np.concatenate(arrays, axis=0).astype(np.float32), slices

    def _run_component(
        self,
        kind: str,
        cfg: Mapping[str, Any],
        context: Mapping[str, Any],
        asset_info: Mapping[str, Any],
        *,
        component_seed: int = 0,
        gpu_reports: list[Mapping[str, Any]] | None = None,
        timings: dict[str, float | None] | None = None,
    ) -> dict[str, Any]:
        queries = context["queries"]
        full = context["full_train"]
        inner_train = context.get("inner_train")
        inner_val = context.get("inner_val")
        query_concat, slices = self._concat_queries(kind, queries)
        if timings is not None:
            timings.setdefault("release_seconds", 0.0)
        if kind == "mitra_zero_shot":
            raise ModelAdapterError(MITRA_ZERO_SHOT_EXCLUSION_MESSAGE)
        elif kind == "mitra_finetune":
            if inner_train is None or inner_val is None:
                raise ModelAdapterError("Mitra fine-tuning requires strict inner-training partition and inner-validation split")
            if inner_train.get("y_pseudo") is None or inner_val.get("y_pseudo") is None:
                raise ModelAdapterError("Mitra fine-tuning requires partition-local inner/validation pseudo-targets")
            if not hasattr(self.backend, "fit_predict_fine_tune"):
                raise ModelAdapterError("Mitra backend missing fit_predict_fine_tune")
            if getattr(self.backend, "execution_mode", "upstream_subprocess") == "upstream_subprocess":
                with _SubprocessDeviceMemoryMonitor(self.device) as monitor:
                    pred_y_concat = self.backend.fit_predict_fine_tune(
                        asset_info["asset_dir"],
                        inner_train["X"],
                        inner_train["y_pseudo"],
                        inner_val["X"],
                        inner_val["y_pseudo"],
                        query_concat,
                        cfg,
                        self.device,
                        int(component_seed),
                    )
                if gpu_reports is not None:
                    gpu_reports.append(monitor.report())
            else:
                _reset_gpu_peak_memory(self.device)
                pred_y_concat = self.backend.fit_predict_fine_tune(
                    asset_info["asset_dir"],
                    inner_train["X"],
                    inner_train["y_pseudo"],
                    inner_val["X"],
                    inner_val["y_pseudo"],
                    query_concat,
                    cfg,
                    self.device,
                    int(component_seed),
                )
                if gpu_reports is not None:
                    gpu_reports.append(_in_process_gpu_peak_snapshot(self.device))
        else:
            raise ModelAdapterError(f"Unsupported Mitra component kind: {kind}")
        release_start = time.perf_counter()
        if hasattr(self.backend, "release_fitted"):
            self.backend.release_fitted()
        else:
            _torch_cuda_release()
        if timings is not None:
            timings["release_seconds"] = float((timings.get("release_seconds") or 0.0) + (time.perf_counter() - release_start))
        total_rows = sum(n for _case_id, n in slices)
        pred_y_concat = _validate_risk_array(pred_y_concat, total_rows, f"mitra component prediction total")
        predictions: dict[str, np.ndarray] = {}
        offset = 0
        for case_id, n_rows in slices:
            pred_y = pred_y_concat[offset : offset + n_rows]
            offset += n_rows
            predictions[case_id] = -pred_y
        return predictions

    def predict_cases(self, context: Mapping[str, Any]) -> dict[str, Any]:
        started = time.perf_counter()
        asset_info = None
        if not (self.skip_asset_verification or context.get("skip_asset_verification", False)):
            if self.model_root is None:
                raise ModelAdapterError("Mitra adapter requires model_root for attached checkpoint verification")
            try:
                asset_info = verify_candidate_asset_files(self.candidate, self.model_root)
            except M8BRuntimeError as exc:
                raise ModelAdapterError(str(exc)) from exc
        else:
            asset_info = {
                "asset_id": "mitra_v2",
                "asset_dir": str(Path(self.model_root) / "mitra-v2") if self.model_root else "synthetic_unattached",
                "verification_skipped_for_synthetic_test_only": True,
            }
        mode = str(self.model_config.get("inference_mode", "in_context_zero_shot"))
        kind = str(self.candidate.get("model_kind"))
        meta: dict[str, Any] = {
            "model_family": "mitra_v2",
            "model_kind": kind,
            "inference_mode": mode,
            "device": self.device,
            "external_pretrained_weights_used": True,
            "asset": {k: v for k, v in asset_info.items() if k != "checkpoint"} if isinstance(asset_info, Mapping) else asset_info,
            "offline_loading_required": True,
            "allow_auto_download": self.model_config.get("allow_auto_download", False),
            "fit_predict_lifecycle": {
                "upstream_persistent_fit_predict_api_supported": False,
                "multi_query_strategy": str(getattr(self.backend, "multi_query_strategy", "single_upstream_call_concatenated_queries_fit_once_predict_once")),
                "fit_count": 0,
                "query_case_count": len(context["queries"]),
                "prediction_mechanism": "all_query_cases_concatenated_into_one_upstream_call_per_component_then_split",
            },
        }
        gpu_reports: list[Mapping[str, Any]] = []
        timings: dict[str, float | None] = {
            "model_loading_seconds": None,
            "fit_seconds": None,
            "inference_seconds": None,
            "release_seconds": 0.0,
        }
        fit_count = 0
        if kind == "mitra_ensemble":
            if self.model_config.get("fit_weights_on_validation") is not False:
                raise ModelAdapterError("Mitra ensemble must use predeclared weights without validation fitting")
            components = self.model_config.get("components", [])
            weights = np.asarray([float(c.get("weight", 0.0)) for c in components], dtype=float)
            if len(components) != 2 or abs(float(weights.sum()) - 1.0) > 1e-12:
                raise ModelAdapterError("Mitra ensemble weights must be predeclared and sum to 1")
            total: dict[str, np.ndarray] | None = None
            component_meta = []
            for comp_idx, comp in enumerate(components):
                comp_kind = str(comp["model_kind"])
                comp_cfg = dict(comp.get("model_config", {}))
                if comp_cfg.get("allow_auto_download") is not False:
                    raise ModelAdapterError("Mitra ensemble component must disable auto-download")
                comp_pred = self._run_component(
                    comp_kind,
                    comp_cfg,
                    context,
                    asset_info,
                    component_seed=comp_idx,
                    gpu_reports=gpu_reports,
                    timings=timings,
                )
                fit_count += 1
                component_meta.append(
                    {
                        "model_kind": comp_kind,
                        "weight": float(weights[comp_idx]),
                        "inference_mode": comp_cfg.get("inference_mode"),
                        "num_bag_folds": comp_cfg.get("num_bag_folds"),
                    }
                )
                if total is None:
                    total = {k: float(weights[comp_idx]) * v for k, v in comp_pred.items()}
                else:
                    for case_id in total:
                        total[case_id] = total[case_id] + float(weights[comp_idx]) * comp_pred[case_id]
            assert total is not None
            case_predictions = total
            meta["ensemble_components"] = component_meta
        else:
            case_predictions = self._run_component(
                kind,
                self.model_config,
                context,
                asset_info,
                component_seed=0,
                gpu_reports=gpu_reports,
                timings=timings,
            )
            fit_count += 1
            meta["num_bag_folds"] = self.model_config.get("num_bag_folds")
        expected_query_lengths = {str(k): len(np.asarray(v["X"])) for k, v in context["queries"].items()}
        if set(case_predictions) != set(expected_query_lengths):
            raise ModelAdapterError("Mitra adapter case output keys differ from requested query cases")
        for key, arr in case_predictions.items():
            case_predictions[key] = _validate_risk_array(arr, expected_query_lengths[key], f"mitra risk {key}")
        wall = float(time.perf_counter() - started)
        gpu_summary = _merge_gpu_reports(gpu_reports, self.device)
        lifecycle = meta["fit_predict_lifecycle"]
        lifecycle["fit_count"] = int(fit_count)
        resources = {
            "wall_seconds": wall,
            "total_wall_seconds": wall,
            "model_loading_seconds": None,
            "fit_seconds": None,
            "inference_seconds": None,
            "release_seconds": float(timings.get("release_seconds") or 0.0),
            "timing_measurement_status": "TOTAL_WALL_AND_RELEASE_ONLY",
            "timing_limitations": "Upstream mitra-finetune public API combines model loading, fine-tuning and prediction inside one subprocess call; model-loading/fit/inference times are not separately exposed without modifying upstream and are reported as null.",
            "fit_count": int(fit_count),
            "predict_call_count": int(fit_count),
            "lifecycle": dict(lifecycle),
            **gpu_summary,
        }
        return {
            "case_predictions": case_predictions,
            "metadata": meta,
            "resources": resources,
        }


def _deterministic_bag_indices(n_rows: int, n_bags: int, fraction: float, seed: int, bag_index: int) -> np.ndarray:
    if n_rows < 4:
        raise ModelAdapterError("Bagging requires at least 4 inner-training rows")
    keep = max(2, int(np.floor(float(fraction) * float(n_rows))))
    keep = min(keep, n_rows)
    rng = np.random.default_rng(int(seed) * 1000 + int(bag_index))
    return np.sort(rng.permutation(n_rows)[:keep]).astype(int)


class TabICLV2Adapter:
    kind = "tabicl_v2"

    def __init__(
        self,
        candidate: Mapping[str, Any],
        *,
        config: Mapping[str, Any] | None = None,
        model_root: str | Path | None = None,
        device: str | None = None,
        backend: Any = None,
        skip_asset_verification: bool = False,
    ) -> None:
        if config is not None:
            try:
                assert_candidate_executable(candidate, config)
            except M8BConfigError as exc:
                raise BlockedModelError(str(exc)) from exc
        self.candidate = dict(candidate)
        self.model_config = dict(candidate.get("model_config", {}))
        self.model_root = model_root
        self.device = str(device or candidate.get("device") or "cuda")
        self.backend = backend if backend is not None else OfficialTabICLBackend()
        self.skip_asset_verification = bool(skip_asset_verification)

    def _initialize_fit_predict_release(
        self,
        *,
        is_finetune: bool,
        checkpoint_path: str,
        model_config: Mapping[str, Any],
        X_train: Any,
        y_train: np.ndarray,
        X_val: Any,
        y_val: np.ndarray,
        queries: Mapping[str, Any],
        seed: int,
        gpu_reports: list[Mapping[str, Any]],
        timings: dict[str, float],
        counters: dict[str, int],
    ) -> dict[str, np.ndarray]:
        load_start = time.perf_counter()
        if is_finetune:
            fitted = self.backend.initialize_fine_tune(checkpoint_path, model_config, self.device, seed)
        else:
            fitted = self.backend.initialize_zero_shot(checkpoint_path, model_config, self.device, seed)
        timings["model_loading_seconds"] += time.perf_counter() - load_start
        counters["initialize_count"] += 1
        fit_start = time.perf_counter()
        try:
            if is_finetune:
                fitted = self.backend.fit_fine_tune(fitted, X_train, y_train, X_val, y_val)
            else:
                fitted = self.backend.fit_zero_shot(fitted, X_train, y_train)
        finally:
            timings["fit_seconds"] += time.perf_counter() - fit_start
        counters["fit_count"] += 1
        case_preds: dict[str, np.ndarray] = {}
        try:
            for case_id, qinfo in queries.items():
                key = "X_inner" if is_finetune else "X"
                X_q = np.asarray(qinfo.get(key, qinfo["X"]), dtype=float)
                inf_start = time.perf_counter()
                if is_finetune:
                    pred_y = self.backend.predict_fine_tune(fitted, X_q)
                else:
                    pred_y = self.backend.predict_zero_shot(fitted, X_q)
                timings["inference_seconds"] += time.perf_counter() - inf_start
                counters["predict_call_count"] += 1
                case_preds[str(case_id)] = _validate_risk_array(pred_y, len(X_q), f"tabicl fitted prediction {case_id}")
            gpu_reports.append(_in_process_gpu_peak_snapshot(self.device))
        finally:
            release_start = time.perf_counter()
            try:
                self.backend.release_fitted(fitted)
            except TypeError:
                self.backend.release_fitted()
            finally:
                del fitted
                _torch_cuda_release()
                timings["release_seconds"] += time.perf_counter() - release_start
                counters["release_count"] += 1
        return case_preds

    def predict_cases(self, context: Mapping[str, Any]) -> dict[str, Any]:
        started = time.perf_counter()
        _reset_gpu_peak_memory(self.device)
        if not (self.skip_asset_verification or context.get("skip_asset_verification", False)):
            if self.model_root is None:
                raise ModelAdapterError("TabICL adapter requires model_root for checkpoint verification")
            try:
                asset_info = verify_candidate_asset_files(self.candidate, self.model_root)
            except M8BRuntimeError as exc:
                raise ModelAdapterError(str(exc)) from exc
        else:
            asset_info = {
                "asset_id": "tabicl_v2",
                "checkpoint": {"path": "synthetic_unattached"},
                "verification_skipped_for_synthetic_test_only": True,
            }
        checkpoint_path = asset_info["checkpoint"].get("path") or asset_info.get("asset_dir")
        if not checkpoint_path:
            raise ModelAdapterError("TabICL checkpoint path unavailable")
        full = context["full_train"]
        queries = context["queries"]
        kind = str(self.candidate.get("model_kind"))
        timings = {"model_loading_seconds": 0.0, "fit_seconds": 0.0, "inference_seconds": 0.0, "release_seconds": 0.0}
        counters = {"initialize_count": 0, "fit_count": 0, "predict_call_count": 0, "release_count": 0}
        gpu_reports: list[Mapping[str, Any]] = []
        meta: dict[str, Any] = {
            "model_family": "tabicl_v2",
            "model_kind": kind,
            "device": self.device,
            "external_pretrained_weights_used": True,
            "allow_auto_download": False,
            "offline_loading_required": True,
            "fit_predict_lifecycle": {
                "upstream_persistent_fit_predict_api_supported": True,
                "multi_query_strategy": "explicit_initialize_fit_predict_many_release",
                "query_case_count": len(queries),
            },
        }
        case_predictions: dict[str, np.ndarray] = {}
        if kind == "tabicl_zero_shot":
            if full.get("y_pseudo") is None:
                raise ModelAdapterError("TabICL zero-shot requires training pseudo-targets")
            case_preds = self._initialize_fit_predict_release(
                is_finetune=False,
                checkpoint_path=str(checkpoint_path),
                model_config=self.model_config,
                X_train=full["X"],
                y_train=full["y_pseudo"],
                X_val=None,
                y_val=None,
                queries=queries,
                seed=int(self.model_config.get("random_state", 0)),
                gpu_reports=gpu_reports,
                timings=timings,
                counters=counters,
            )
            case_predictions = {k: -v for k, v in case_preds.items()}
            meta["n_estimators"] = int(self.model_config.get("n_estimators", 8))
            meta["context_rows"] = int(len(np.asarray(full["X"])))
            meta["feature_count"] = int(np.asarray(full["X"]).shape[1])
        elif kind == "tabicl_finetune":
            inner_train = context.get("inner_train")
            inner_val = context.get("inner_val")
            if inner_train is None or inner_val is None:
                raise ModelAdapterError("TabICL fine-tuning requires inner-training partition and inner-validation split")
            if inner_train.get("y_pseudo") is None or inner_val.get("y_pseudo") is None:
                raise ModelAdapterError("TabICL fine-tuning requires partition-local inner/validation pseudo-targets")
            seeds = [int(s) for s in self.model_config.get("finetune_seeds", [0])]
            if not seeds:
                raise ModelAdapterError("TabICL fine-tuning requires at least one predeclared seed")
            n_bags = int(self.model_config.get("num_bag_folds", 1))
            if n_bags < 1:
                raise ModelAdapterError("num_bag_folds must be >= 1")
            Xtr_all = np.asarray(inner_train["X"])
            ytr_all = np.asarray(inner_train["y_pseudo"], dtype=float)
            Xval = np.asarray(inner_val["X"])
            yval = np.asarray(inner_val["y_pseudo"], dtype=float)
            per_case_sum = {str(case_id): np.zeros(len(np.asarray(qinfo.get("X_inner", qinfo["X"]))), dtype=float) for case_id, qinfo in queries.items()}
            combos = 0
            for seed in seeds:
                for bag_idx in range(n_bags):
                    if n_bags > 1:
                        idx = _deterministic_bag_indices(
                            len(Xtr_all), n_bags, float(self.model_config.get("bag_fraction", 0.8)), seed, bag_idx
                        )
                    else:
                        idx = np.arange(len(Xtr_all), dtype=int)
                    preds = self._initialize_fit_predict_release(
                        is_finetune=True,
                        checkpoint_path=str(checkpoint_path),
                        model_config=self.model_config,
                        X_train=Xtr_all[idx],
                        y_train=ytr_all[idx],
                        X_val=Xval,
                        y_val=yval,
                        queries=queries,
                        seed=seed,
                        gpu_reports=gpu_reports,
                        timings=timings,
                        counters=counters,
                    )
                    for key, arr in preds.items():
                        per_case_sum[key] += arr
                    combos += 1
            if combos == 0:
                raise ModelAdapterError("TabICL fine-tuning produced no fitted combinations")
            case_predictions = {k: -(v / float(combos)) for k, v in per_case_sum.items()}
            meta.update(
                {
                    "finetune_seeds": seeds,
                    "num_bag_folds": n_bags,
                    "predictive_fit_combinations": combos,
                    "inner_training_rows": int(len(Xtr_all)),
                    "inner_validation_rows": int(len(Xval)),
                    "early_stopping_uses_inner_validation_only": True,
                    "feature_count": int(Xtr_all.shape[1]),
                }
            )
        else:
            raise ModelAdapterError(f"Unsupported TabICL model kind: {kind}")
        expected_query_lengths = {str(k): len(np.asarray(v["X"])) for k, v in queries.items()}
        if set(case_predictions) != set(expected_query_lengths):
            raise ModelAdapterError("TabICL adapter case output keys differ from requested query cases")
        for key, arr in case_predictions.items():
            case_predictions[key] = _validate_risk_array(arr, expected_query_lengths[key], f"tabicl risk {key}")
        wall = float(time.perf_counter() - started)
        meta["fit_predict_lifecycle"].update(
            {
                "initialize_count": int(counters["initialize_count"]),
                "fit_count": int(counters["fit_count"]),
                "predict_call_count": int(counters["predict_call_count"]),
                "release_count": int(counters["release_count"]),
            }
        )
        translation = getattr(self.backend, "last_config_translation", None)
        if isinstance(translation, Mapping) and translation:
            meta["upstream_api_compatibility"] = dict(translation)
            meta["configuration_translation"] = dict(translation)
        gpu_summary = _merge_gpu_reports(gpu_reports, self.device)
        resources = {
            "wall_seconds": wall,
            "total_wall_seconds": wall,
            "model_loading_seconds": float(timings["model_loading_seconds"]),
            "fit_seconds": float(timings["fit_seconds"]),
            "inference_seconds": float(timings["inference_seconds"]),
            "release_seconds": float(timings["release_seconds"]),
            "timing_measurement_status": "SEPARATE_INIT_FIT_INFERENCE_RELEASE_MEASURED",
            "timing_limitations": "Model-loading time measured around upstream constructor/initialization; fit measured around upstream fit/early-stopping call; inference sums per-query-case upstream predict calls; total wall includes all overheads.",
            "fit_count": int(counters["fit_count"]),
            "predict_call_count": int(counters["predict_call_count"]),
            "lifecycle": dict(meta["fit_predict_lifecycle"]),
            **gpu_summary,
        }
        return {"case_predictions": case_predictions, "metadata": meta, "resources": resources}


class NativeSurvivalAdapter:
    kind = "native_survival"

    def __init__(
        self,
        candidate: Mapping[str, Any],
        *,
        config: Mapping[str, Any] | None = None,
        device: str | None = None,
        backend: Any = None,
    ) -> None:
        if config is not None:
            try:
                assert_candidate_executable(candidate, config)
            except M8BConfigError as exc:
                raise BlockedModelError(str(exc)) from exc
        self.candidate = dict(candidate)
        self.model_config = dict(candidate.get("model_config", {}))
        self.device = str(device or candidate.get("device") or "cuda")
        self.backend = backend

    def predict_cases(self, context: Mapping[str, Any]) -> dict[str, Any]:
        started = time.perf_counter()
        _reset_gpu_peak_memory(self.device)
        full = context["full_train"]
        queries = context["queries"]
        layout = context.get("feature_block_layout")
        if layout is None or "block_dims" not in layout:
            raise ModelAdapterError("Native survival adapter requires authoritative feature block layout")
        block_dims = [int(d) for d in layout["block_dims"]]
        X_train = np.asarray(full["X"], dtype=np.float32)
        presence_train = full.get("presence")
        if presence_train is None:
            raise ModelAdapterError("Native survival adapter requires explicit training block-presence mask")
        if full.get("time") is None or full.get("event") is None:
            raise ModelAdapterError("Native survival adapter requires observed training times/events")
        query_matrices = {}
        for case_id, qinfo in queries.items():
            if qinfo.get("presence") is None:
                raise ModelAdapterError(f"Native survival adapter case {case_id} missing presence mask")
            query_matrices[str(case_id)] = (
                np.asarray(qinfo["X"], dtype=np.float32),
                np.asarray(qinfo["presence"], dtype=np.float32),
            )
        if self.backend is not None:
            result = self.backend(
                X_train=X_train,
                presence_train=np.asarray(presence_train, dtype=np.float32),
                time_train=np.asarray(full["time"], dtype=float),
                event_train=np.asarray(full["event"], dtype=int),
                query_matrices=query_matrices,
                block_dims=block_dims,
                config=self.model_config,
                device=self.device,
            )
        else:
            try:
                result = fit_predict_native_torch(
                    X_train=X_train,
                    presence_train=np.asarray(presence_train, dtype=np.float32),
                    time_train=np.asarray(full["time"], dtype=float),
                    event_train=np.asarray(full["event"], dtype=int),
                    query_matrices=query_matrices,
                    block_dims=block_dims,
                    config=self.model_config,
                    device=self.device,
                )
            except NativeSurvivalError as exc:
                raise ModelAdapterError(str(exc)) from exc
        case_predictions = {}
        for case_id, pred in result["case_predictions"].items():
            case_predictions[str(case_id)] = _validate_risk_array(
                pred, len(np.asarray(queries[case_id]["X"])), f"native risk {case_id}"
            )
        wall = float(time.perf_counter() - started)
        internal_meta = dict(result.get("metadata", {}))
        metadata = dict(internal_meta)
        seeds_for_lifecycle = [int(s) for s in self.model_config.get("seeds", [])]
        default_fit_count = len(seeds_for_lifecycle) if seeds_for_lifecycle else 1
        raw_lifecycle = internal_meta.get("fit_predict_lifecycle")
        if not isinstance(raw_lifecycle, Mapping):
            raw_lifecycle = internal_meta.get("lifecycle")
        lifecycle = dict(raw_lifecycle) if isinstance(raw_lifecycle, Mapping) else {}
        default_predict_calls = max(1, default_fit_count) * len(query_matrices)
        lifecycle_fit_count = int(lifecycle.get("fit_count", internal_meta.get("fit_count", default_fit_count)))
        lifecycle_predict_count = int(lifecycle.get("predict_call_count", internal_meta.get("predict_call_count", default_predict_calls)))
        lifecycle.update(
            {
                "initialized": True,
                "upstream_persistent_fit_predict_api_supported": bool(lifecycle.get("upstream_persistent_fit_predict_api_supported", True)),
                "multi_query_strategy": str(lifecycle.get("multi_query_strategy", "one_fitted_seed_model_predicts_all_query_cases_then_released")),
                "initialize_count": int(lifecycle.get("initialize_count", lifecycle_fit_count)),
                "fit_count": lifecycle_fit_count,
                "predict_call_count": lifecycle_predict_count,
                "release_count": int(lifecycle.get("release_count", lifecycle_fit_count)),
                "query_case_count": int(lifecycle.get("query_case_count", len(query_matrices))),
                "prediction_mechanism": str(
                    lifecycle.get(
                        "prediction_mechanism",
                        "each_fitted_seed_model_predicts_all_query_cases_before_release_then_hazards_averaged",
                    )
                ),
            }
        )
        same_state_parity = internal_meta.get("native_same_fitted_state_cpu_gpu_inference_parity")
        if not isinstance(same_state_parity, Mapping):
            same_state_parity = {
                "status": "NOT_EVALUATED_GPU_ONLY",
                "comparison": "same_fitted_state_identical_learned_parameters_cpu_gpu_inference",
                "device_trained_on": str(self.device),
                "reason": "Native backend did not return same-fitted-state CPU/GPU inference parity evidence.",
            }
        independent_sensitivity = internal_meta.get("native_independent_cross_device_training_sensitivity")
        if not isinstance(independent_sensitivity, Mapping):
            independent_sensitivity = native_independent_cross_device_training_sensitivity_record()
        gpu_summary = _in_process_gpu_peak_snapshot(self.device)
        if internal_meta.get("gpu_peak_allocated_bytes") is not None:
            gpu_summary["gpu_peak_allocated_bytes"] = int(internal_meta["gpu_peak_allocated_bytes"])
        if internal_meta.get("gpu_peak_reserved_bytes") is not None:
            gpu_summary["gpu_peak_reserved_bytes"] = int(internal_meta["gpu_peak_reserved_bytes"])
        resources = {
            "wall_seconds": wall,
            "total_wall_seconds": wall,
            "model_loading_seconds": internal_meta.get("model_loading_seconds"),
            "fit_seconds": internal_meta.get("fit_seconds"),
            "inference_seconds": internal_meta.get("inference_seconds"),
            "release_seconds": internal_meta.get("release_seconds"),
            "timing_measurement_status": internal_meta.get("timing_measurement_status", "SEPARATE_MODEL_BUILD_FIT_INFERENCE_RELEASE_MEASURED"),
            "fit_count": int(lifecycle_fit_count),
            "predict_call_count": int(lifecycle_predict_count),
            "fit_predict_lifecycle": dict(lifecycle),
            "lifecycle": dict(lifecycle),
            "native_same_fitted_state_cpu_gpu_inference_parity": dict(same_state_parity),
            "native_cpu_gpu_inference_parity": dict(same_state_parity),
            "cpu_gpu_inference_parity": dict(same_state_parity),
            "native_independent_cross_device_training_sensitivity": dict(independent_sensitivity),
            "independent_cross_device_training_sensitivity": dict(independent_sensitivity),
            **gpu_summary,
        }
        metadata.update(
            {
                "model_family": "native_censoring_survival",
                "model_kind": "native_discrete_time",
                "external_pretrained_weights_used": False,
                "feature_block_names": list(layout.get("block_names", [])),
                "feature_block_dims": block_dims,
                "device": self.device,
                "fit_predict_lifecycle": dict(lifecycle),
                "lifecycle": dict(lifecycle),
                "native_same_fitted_state_cpu_gpu_inference_parity": dict(same_state_parity),
                "native_cpu_gpu_inference_parity": dict(same_state_parity),
                "cpu_gpu_inference_parity": dict(same_state_parity),
                "native_independent_cross_device_training_sensitivity": dict(independent_sensitivity),
                "independent_cross_device_training_sensitivity": dict(independent_sensitivity),
            }
        )
        return {"case_predictions": case_predictions, "metadata": metadata, "resources": resources}


class CpuCandidateAdapter:
    kind = "cpu_complementary"

    def __init__(self, candidate: Mapping[str, Any], *, config: Mapping[str, Any] | None = None) -> None:
        if config is not None:
            try:
                assert_candidate_executable(candidate, config)
            except M8BConfigError as exc:
                raise BlockedModelError(str(exc)) from exc
        self.candidate = dict(candidate)

    def predict_cases(self, context: Mapping[str, Any]) -> dict[str, Any]:
        started = time.perf_counter()
        full = context["full_train"]
        queries = context["queries"]
        if full.get("time") is None or full.get("event") is None:
            raise ModelAdapterError("CPU survival adapter requires observed training times/events")
        case_predictions: dict[str, np.ndarray] = {}
        metadata = None
        for case_id, qinfo in queries.items():
            try:
                result = predict_cpu_candidate(
                    self.candidate,
                    np.asarray(full["X"], dtype=np.float32),
                    np.asarray(full["time"], dtype=float),
                    np.asarray(full["event"], dtype=int),
                    np.asarray(qinfo["X"], dtype=np.float32),
                )
            except CpuSurvivalError as exc:
                raise ModelAdapterError(str(exc)) from exc
            case_predictions[str(case_id)] = _validate_risk_array(
                result["predictions"], len(np.asarray(qinfo["X"])), f"cpu risk {case_id}"
            )
            metadata = dict(result.get("metadata", {}))
        wall = float(time.perf_counter() - started)
        return {
            "case_predictions": case_predictions,
            "metadata": {**(metadata or {}), "model_family": self.candidate.get("family"), "external_pretrained_weights_used": False},
            "resources": {
                "wall_seconds": wall,
                "total_wall_seconds": wall,
                "model_loading_seconds": None,
                "fit_seconds": None,
                "inference_seconds": None,
                "release_seconds": None,
                "gpu_memory_measurement_status": "NOT_APPLICABLE_CPU",
                "gpu_memory_measurement_method": "not_applicable_cpu",
                "gpu_memory_measurement_scope": "cpu_only",
                "gpu_peak_allocated_bytes": None,
                "gpu_peak_reserved_bytes": None,
                "gpu_memory_measurement_limitations": "CPU complementary adapter; GPU telemetry not applicable.",
                "fit_count": int(len(queries)),
                "predict_call_count": int(len(queries)),
            },
        }


def build_candidate_adapter(
    candidate: Mapping[str, Any],
    *,
    config: Mapping[str, Any] | None = None,
    model_root: str | Path | None = None,
    device: str | None = None,
    backend: Any = None,
    skip_asset_verification: bool = False,
) -> Any:
    family = str(candidate.get("family", ""))
    if family in BLOCKED_FAMILIES:
        raise BlockedModelError(f"Blocked model family cannot be instantiated: {family}")
    _reject_excluded_mitra_zero_shot(candidate)
    if config is not None and candidate.get("execution_enabled", True) is False:
        raise BlockedModelError(f"Disabled candidate cannot be instantiated: {candidate.get('candidate_id')}")
    kind = str(candidate.get("model_kind", ""))
    if family == "mitra_v2" or kind in {"mitra_zero_shot", "mitra_finetune", "mitra_ensemble"}:
        return MitraV2Adapter(
            candidate,
            config=config,
            model_root=model_root,
            device=device,
            backend=backend,
            skip_asset_verification=skip_asset_verification,
        )
    if family == "tabicl_v2" or kind in {"tabicl_zero_shot", "tabicl_finetune"}:
        return TabICLV2Adapter(
            candidate,
            config=config,
            model_root=model_root,
            device=device,
            backend=backend,
            skip_asset_verification=skip_asset_verification,
        )
    if family == "native_censoring_survival" or kind == "native_discrete_time":
        return NativeSurvivalAdapter(candidate, config=config, device=device, backend=backend)
    if kind in {"catboost_cox", "catboost_survival_aft", "random_survival_forest", "extra_survival_trees"}:
        return CpuCandidateAdapter(candidate, config=config)
    raise BlockedModelError(f"Unsupported or blocked candidate model kind: {kind}")

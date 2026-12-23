"""Authoritative local model adapters for M8B.1 GPU research and CPU complements.

Adapters enforce eligibility/compliance gates, offline checkpoint SHA-256
verification before model construction, training-only fitting, inner-training
validation for fine-tuning/early stopping, risk sign conventions and finite
prediction contracts. Expensive third-party imports are lazy so the local
main environment remains untouched; tests inject deterministic fake backends to
verify contracts without requiring a GPU or downloading weights.
"""

from __future__ import annotations

import contextlib
import os
import time
from pathlib import Path
from typing import Any, Mapping, Sequence

import numpy as np
import pandas as pd

from novartis_pfs.m8b.config import (
    BLOCKED_FAMILIES,
    M8BConfigError,
    assert_candidate_executable,
)
from novartis_pfs.m8b.cpu_survival import CpuSurvivalError, predict_cpu_candidate
from novartis_pfs.m8b.native_survival import (
    NativeSurvivalError,
    fit_predict_native_torch,
)
from novartis_pfs.m8b.runtime import (
    M8BRuntimeError,
    verify_checkpoint_file,
)


class ModelAdapterError(RuntimeError):
    """Invalid adapter input, contract or prediction output."""


class BlockedModelError(ModelAdapterError):
    """A blocked/pending-approval model was requested for execution."""


class AdapterDependencyError(ModelAdapterError):
    """Required third-party research dependency is unavailable."""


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


def _gpu_memory_snapshot(device: str) -> tuple[int | None, int | None, bool | None]:
    if not str(device).startswith("cuda"):
        return None, None, None
    try:
        import torch
    except ImportError:
        return None, None, None
    if not torch.cuda.is_available():
        return None, None, False
    return (
        int(torch.cuda.max_memory_allocated()),
        int(torch.cuda.max_memory_reserved()),
        True,
    )


def _reset_gpu_peak_memory(device: str) -> None:
    if not str(device).startswith("cuda"):
        return
    try:
        import torch
    except ImportError:
        return
    if torch.cuda.is_available():
        torch.cuda.reset_peak_memory_stats()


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
    if kind in {"mitra_zero_shot", "mitra_finetune", "mitra_ensemble"}:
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
    """Official mitra-finetune/AutoGluon backend used only on Kaggle GPU runs."""

    def zero_shot(self, checkpoint_dir: str, X_train: Any, y_train: np.ndarray, X_query: Any, config: Mapping[str, Any], device: str, seed: int) -> np.ndarray:
        try:
            from mitra_finetune import ViewSpec
            from mitra_finetune.runner import run_view
        except ImportError as exc:
            raise AdapterDependencyError(
                "Mitra-v2 zero-shot adapter requires mitra-finetune==0.3.0 and autogluon.tabular[mitra]==1.6.4"
            ) from exc
        env_updates = {
            "HF_HUB_OFFLINE": "1",
            "TRANSFORMERS_OFFLINE": "1",
            "HF_DATASETS_OFFLINE": "1",
            "MITRA_HELDOUT_IN_SUPPORT": str(config.get("mitra_heldout_in_support_env", "0")),
            "MITRA_VAL_IN_SUPPORT": str(config.get("mitra_val_in_support_env", "0")),
        }
        with _temporary_env(env_updates):
            _val, test_pred = run_view(
                ViewSpec(name="m8b_zero_shot_in_context"),
                checkpoint_dir,
                _as_frame(X_train),
                np.asarray(y_train, dtype=float),
                _as_frame(X_query),
                int(config.get("time_limit_seconds", 900)),
                str(device),
                fine_tune=False,
                in_process=False,
                seed=int(seed),
                problem_type="regression",
            )
        return np.asarray(test_pred, dtype=float).reshape(-1)

    def fine_tune(self, checkpoint_dir: str, X_train: Any, y_train: np.ndarray, X_inner_val: Any, y_inner_val: np.ndarray, X_query: Any, config: Mapping[str, Any], device: str, seed: int) -> np.ndarray:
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
            pred = model.predict(_as_frame(X_query))
        return np.asarray(pred, dtype=float).reshape(-1)


class OfficialTabICLBackend:
    """Official TabICLv2 zero-shot and FinetunedTabICLRegressor backend."""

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

    def zero_shot(self, checkpoint_path: str, X_train: Any, y_train: np.ndarray, X_query: Any, config: Mapping[str, Any], device: str, seed: int) -> np.ndarray:
        TabICLRegressor, _ = self._import_tabicl()
        with _temporary_env({"HF_HUB_OFFLINE": "1", "TRANSFORMERS_OFFLINE": "1", "HF_DATASETS_OFFLINE": "1"}):
            model = TabICLRegressor(
                model_path=str(checkpoint_path),
                allow_auto_download=False,
                device=str(device),
                random_state=int(seed),
                n_estimators=int(config.get("n_estimators", 8)),
                batch_size=int(config.get("batch_size", 8)),
                kv_cache=bool(config.get("kv_cache", False)),
                use_amp=bool(config.get("use_amp", False)),
                outlier_threshold=float(config.get("outlier_threshold", 4.0)),
                memory_budget_mb=int(config.get("memory_budget_mb", 1024)),
            )
            model.fit(_as_frame(X_train), np.asarray(y_train, dtype=float))
            pred = model.predict(_as_frame(X_query))
        return np.asarray(pred, dtype=float).reshape(-1)

    def fine_tune(self, checkpoint_path: str, X_train: Any, y_train: np.ndarray, X_inner_val: Any, y_inner_val: np.ndarray, X_query: Any, config: Mapping[str, Any], device: str, seed: int) -> np.ndarray:
        _, FinetunedTabICLRegressor = self._import_tabicl()
        kwargs: dict[str, Any] = {
            "model_path": str(checkpoint_path),
            "allow_auto_download": False,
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
            "batch_size": int(config.get("batch_size", 8)),
            "kv_cache": bool(config.get("kv_cache", False)),
            "verbose": False,
        }
        if config.get("norm_methods") is not None:
            kwargs["norm_methods"] = config["norm_methods"]
        if config.get("time_limit_seconds") is not None:
            kwargs["time_limit"] = int(config["time_limit_seconds"])
        with _temporary_env({"HF_HUB_OFFLINE": "1", "TRANSFORMERS_OFFLINE": "1", "HF_DATASETS_OFFLINE": "1"}):
            model = FinetunedTabICLRegressor(**kwargs)
            model.fit(
                _as_frame(X_train),
                np.asarray(y_train, dtype=float),
                X_val=_as_frame(X_inner_val),
                y_val=np.asarray(y_inner_val, dtype=float),
            )
            pred = model.predict(_as_frame(X_query), output_type="mean")
        return np.asarray(pred, dtype=float).reshape(-1)


def _empty_fake_backend():
    return None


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
        self.candidate = dict(candidate)
        self.model_config = dict(candidate.get("model_config", {}))
        self.model_root = model_root
        self.device = str(device or candidate.get("device") or "cuda")
        self.backend = backend if backend is not None else OfficialMitraBackend()
        self.skip_asset_verification = bool(skip_asset_verification)

    def _inner_mode_backend(self, mode: str) -> Any:
        return self.backend

    def _run_component(
        self,
        kind: str,
        cfg: Mapping[str, Any],
        context: Mapping[str, Any],
        asset_info: Mapping[str, Any],
        *,
        component_seed: int = 0,
    ) -> dict[str, np.ndarray]:
        queries = context["queries"]
        full = context["full_train"]
        inner_train = context.get("inner_train")
        inner_val = context.get("inner_val")
        predictions: dict[str, np.ndarray] = {}
        if kind == "mitra_zero_shot":
            if full.get("y_pseudo") is None:
                raise ModelAdapterError("Mitra zero-shot requires training pseudo-targets")
            for case_id, qinfo in queries.items():
                pred_y = self.backend.zero_shot(
                    asset_info["asset_dir"], full["X"], full["y_pseudo"], qinfo["X"], cfg, self.device, int(component_seed)
                )
                pred_y = _validate_risk_array(pred_y, len(np.asarray(qinfo["X"])), f"mitra zero-shot {case_id}")
                predictions[str(case_id)] = -pred_y
            return predictions
        if kind == "mitra_finetune":
            if inner_train is None or inner_val is None:
                raise ModelAdapterError("Mitra fine-tuning requires strict inner-training partition and inner-validation split")
            if inner_train.get("y_pseudo") is None or inner_val.get("y_pseudo") is None:
                raise ModelAdapterError("Mitra fine-tuning requires inner/validation pseudo-targets")
            for case_id, qinfo in queries.items():
                pred_y = self.backend.fine_tune(
                    asset_info["asset_dir"],
                    inner_train["X"],
                    inner_train["y_pseudo"],
                    inner_val["X"],
                    inner_val["y_pseudo"],
                    qinfo.get("X_inner", qinfo["X"]),
                    cfg,
                    self.device,
                    int(component_seed),
                )
                pred_y = _validate_risk_array(pred_y, len(np.asarray(qinfo["X"])), f"mitra fine-tune {case_id}")
                predictions[str(case_id)] = -pred_y
            return predictions
        raise ModelAdapterError(f"Unsupported Mitra component kind: {kind}")

    def predict_cases(self, context: Mapping[str, Any]) -> dict[str, Any]:
        started = time.perf_counter()
        _reset_gpu_peak_memory(self.device)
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
        }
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
                comp_pred = self._run_component(comp_kind, comp_cfg, context, asset_info, component_seed=comp_idx)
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
            case_predictions = self._run_component(kind, self.model_config, context, asset_info)
            meta["num_bag_folds"] = self.model_config.get("num_bag_folds")
        expected_query_lengths = {str(k): len(np.asarray(v["X"])) for k, v in context["queries"].items()}
        if set(case_predictions) != set(expected_query_lengths):
            raise ModelAdapterError("Mitra adapter case output keys differ from requested query cases")
        for key, arr in case_predictions.items():
            case_predictions[key] = _validate_risk_array(arr, expected_query_lengths[key], f"mitra risk {key}")
        allocated, reserved, cuda_available = _gpu_memory_snapshot(self.device)
        return {
            "case_predictions": case_predictions,
            "metadata": meta,
            "resources": {
                "wall_seconds": float(time.perf_counter() - started),
                "gpu_peak_allocated_bytes": allocated,
                "gpu_peak_reserved_bytes": reserved,
                "torch_cuda_available": cuda_available,
            },
        }


def _deterministic_bag_indices(n_rows: int, n_bags: int, fraction: float, seed: int, bag_index: int) -> np.ndarray:
    if n_rows < 4:
        raise ModelAdapterError("Bagging requires at least 4 inner-training rows")
    keep = max(2, int(np.floor(float(fraction) * float(n_rows))))
    keep = min(keep, n_rows)
    rng = np.random.default_rng(int(seed) * 1000 + int(bag_index))
    selected = np.sort(rng.permutation(n_rows)[:keep])
    return selected.astype(int)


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
        meta: dict[str, Any] = {
            "model_family": "tabicl_v2",
            "model_kind": kind,
            "device": self.device,
            "external_pretrained_weights_used": True,
            "allow_auto_download": False,
            "offline_loading_required": True,
        }
        case_predictions: dict[str, np.ndarray] = {}
        if kind == "tabicl_zero_shot":
            if full.get("y_pseudo") is None:
                raise ModelAdapterError("TabICL zero-shot requires training pseudo-targets")
            for case_id, qinfo in queries.items():
                pred_y = self.backend.zero_shot(
                    checkpoint_path,
                    full["X"],
                    full["y_pseudo"],
                    qinfo["X"],
                    self.model_config,
                    self.device,
                    int(self.model_config.get("random_state", 0)),
                )
                pred_y = _validate_risk_array(pred_y, len(np.asarray(qinfo["X"])), f"tabicl zero-shot {case_id}")
                case_predictions[str(case_id)] = -pred_y
            meta["n_estimators"] = int(self.model_config.get("n_estimators", 8))
            meta["context_rows"] = int(len(np.asarray(full["X"])))
            meta["feature_count"] = int(np.asarray(full["X"]).shape[1])
        elif kind == "tabicl_finetune":
            inner_train = context.get("inner_train")
            inner_val = context.get("inner_val")
            if inner_train is None or inner_val is None:
                raise ModelAdapterError("TabICL fine-tuning requires inner-training partition and inner-validation split")
            if inner_train.get("y_pseudo") is None or inner_val.get("y_pseudo") is None:
                raise ModelAdapterError("TabICL fine-tuning requires inner/validation pseudo-targets")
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
            per_case_sum: dict[str, np.ndarray] = {}
            combinations = 0
            for seed in seeds:
                for bag_idx in range(n_bags):
                    if n_bags > 1:
                        idx = _deterministic_bag_indices(
                            len(Xtr_all),
                            n_bags,
                            float(self.model_config.get("bag_fraction", 0.8)),
                            seed,
                            bag_idx,
                        )
                    else:
                        idx = np.arange(len(Xtr_all), dtype=int)
                    Xtr_bag = Xtr_all[idx]
                    ytr_bag = ytr_all[idx]
                    for case_id, qinfo in queries.items():
                        pred_y = self.backend.fine_tune(
                            checkpoint_path,
                            Xtr_bag,
                            ytr_bag,
                            Xval,
                            yval,
                            qinfo.get("X_inner", qinfo["X"]),
                            self.model_config,
                            self.device,
                            seed,
                        )
                        pred_y = _validate_risk_array(pred_y, len(np.asarray(qinfo["X"])), f"tabicl fine-tune {case_id}")
                        key = str(case_id)
                        if key not in per_case_sum:
                            per_case_sum[key] = np.zeros_like(pred_y, dtype=float)
                        per_case_sum[key] += pred_y
                    combinations += 1
            if combinations == 0:
                raise ModelAdapterError("TabICL fine-tuning produced no fitted combinations")
            case_predictions = {k: -(v / float(combinations)) for k, v in per_case_sum.items()}
            meta.update(
                {
                    "finetune_seeds": seeds,
                    "num_bag_folds": n_bags,
                    "predictive_fit_combinations": combinations,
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
        allocated, reserved, cuda_available = _gpu_memory_snapshot(self.device)
        return {
            "case_predictions": case_predictions,
            "metadata": meta,
            "resources": {
                "wall_seconds": float(time.perf_counter() - started),
                "gpu_peak_allocated_bytes": allocated,
                "gpu_peak_reserved_bytes": reserved,
                "torch_cuda_available": cuda_available,
            },
        }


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
        metadata = dict(result.get("metadata", {}))
        metadata.update(
            {
                "model_family": "native_censoring_survival",
                "model_kind": "native_discrete_time",
                "external_pretrained_weights_used": False,
                "feature_block_names": list(layout.get("block_names", [])),
                "feature_block_dims": block_dims,
                "device": self.device,
            }
        )
        allocated, reserved, cuda_available = _gpu_memory_snapshot(self.device)
        resources = {
            "wall_seconds": float(time.perf_counter() - started),
            "gpu_peak_allocated_bytes": metadata.get("gpu_peak_allocated_bytes", allocated),
            "gpu_peak_reserved_bytes": metadata.get("gpu_peak_reserved_bytes", reserved),
            "torch_cuda_available": cuda_available,
        }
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
        return {
            "case_predictions": case_predictions,
            "metadata": {**(metadata or {}), "model_family": self.candidate.get("family"), "external_pretrained_weights_used": False},
            "resources": {
                "wall_seconds": float(time.perf_counter() - started),
                "gpu_peak_allocated_bytes": None,
                "gpu_peak_reserved_bytes": None,
                "torch_cuda_available": None,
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

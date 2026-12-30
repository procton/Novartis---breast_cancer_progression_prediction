"""Isolated sklearn worker for M30 RMST12 fitting and prediction.

Runs in an existing CPU-compatible interpreter that provides scikit-learn.
It imports only numpy/pandas/scipy/sklearn and the pure M30 rmst module; it
never imports torch/tensorflow/cuda. All state is passed explicitly; no
patient-level data is written outside the private job output path.
"""

from __future__ import annotations

import json
import sys
import time
from pathlib import Path
from typing import Any, Mapping

import numpy as np

# Make the repository source importable when launched as a script.
ROOT = Path(__file__).resolve().parents[3]
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))

from novartis_pfs.m30.rmst import (  # noqa: E402
    HORIZON_LABELS,
    PROBIT_EPSILON,
    REGRESSOR_NAMES,
    RMSTError,
    RMSTPreprocessor,
    aggregate_arithmetic,
    aggregate_probit,
    ecdf_fit,
    ecdf_transform,
    probit_percentile_to_z,
    target_matrix,
)


class M30WorkerError(RuntimeError):
    """Invalid worker request, estimator availability or finite-output failure."""


def _sklearn_available() -> dict[str, Any]:
    import importlib
    import importlib.metadata as metadata

    info: dict[str, Any] = {"sklearn_available": False}
    try:
        import sklearn  # type: ignore

        info["sklearn_available"] = True
        info["sklearn_version"] = str(sklearn.__version__)
        info["sklearn_module_path"] = str(Path(sklearn.__file__).resolve())
    except Exception as exc:  # pragma: no cover - reported not silently substituted
        info["sklearn_import_error"] = f"{type(exc).__name__}: {exc}"
    for name in ("numpy", "pandas", "scipy"):
        try:
            info[f"{name}_version"] = str(importlib.import_module(name).__version__)
        except Exception:
            info[f"{name}_version"] = None
    try:
        info["scikit_learn_distribution_version"] = metadata.version("scikit-learn")
    except Exception:
        info["scikit_learn_distribution_version"] = None
    info["torch_imported"] = "torch" in sys.modules
    info["tensorflow_imported"] = "tensorflow" in sys.modules
    info["xgboost_imported"] = "xgboost" in sys.modules
    info["python_version"] = sys.version.split()[0]
    info["executable"] = sys.executable
    return info


def _fit_estimators(X: np.ndarray, y_targets: list[np.ndarray]) -> tuple[list[Any], float]:
    from sklearn.ensemble import ExtraTreesRegressor, HistGradientBoostingRegressor
    from sklearn.linear_model import Ridge
    from sklearn.svm import SVR

    models: list[Any] = []
    t0 = time.perf_counter()
    for j, target in enumerate(y_targets):
        seed = 19 + j
        models.append(Ridge(alpha=25.0).fit(X, target))
        models.append(
            ExtraTreesRegressor(
                n_estimators=160,
                min_samples_leaf=10,
                max_features=0.7,
                random_state=seed,
                n_jobs=1,
            ).fit(X, target)
        )
        models.append(
            HistGradientBoostingRegressor(
                max_iter=130,
                max_leaf_nodes=7,
                min_samples_leaf=25,
                learning_rate=0.04,
                l2_regularization=7.0,
                random_state=seed,
            ).fit(X, target)
        )
        models.append(SVR(C=0.35, epsilon=0.12).fit(X, target))
    fit_seconds = float(time.perf_counter() - t0)
    if len(models) != 12:
        raise M30WorkerError("Expected 12 fitted regressors")
    return models, fit_seconds


def _predict_models(models: list[Any], X: np.ndarray, label: str) -> np.ndarray:
    if X.ndim != 2 or X.shape[0] == 0:
        raise M30WorkerError(f"Empty prediction matrix: {label}")
    cols = []
    for m in models:
        p = np.asarray(m.predict(X), dtype=float).reshape(-1)
        if len(p) != X.shape[0] or not bool(np.isfinite(p).all()):
            raise M30WorkerError(f"Non-finite estimator prediction: {label}")
        cols.append(p)
    return np.column_stack(cols)


def _normalize_matrix(raw_pred: np.ndarray, ref_sorted_list: list[np.ndarray]) -> np.ndarray:
    """Convert predicted progression-free time to normalized risk percentiles."""
    if raw_pred.ndim != 2 or raw_pred.shape[1] != 12:
        raise M30WorkerError("Expected 12 regressor predictions")
    out = np.empty_like(raw_pred, dtype=float)
    for j in range(12):
        # Higher predicted progression-free time => lower risk =>
        # ECDF of negative predicted time.
        out[:, j] = ecdf_transform(ref_sorted_list[j], -raw_pred[:, j])
    return out


def _run_representation(
    rep_name: str,
    req: Mapping[str, Any],
    *,
    inner_splits: list[dict[str, Any]],
) -> dict[str, Any]:
    feature_names = [str(c) for c in req["feature_names"]]
    outer_train = np.asarray(req["outer_train"], dtype=float)
    outer_train_times = np.asarray(req["outer_train_times"], dtype=float)
    outer_train_events = np.asarray(req["outer_train_events"], dtype=int)
    n_train = len(outer_train)
    if outer_train.shape[1] != len(feature_names) or len(outer_train_times) != n_train or len(outer_train_events) != n_train:
        raise M30WorkerError(f"{rep_name}: outer training shape mismatch")
    # Inner cross-fitting: complete one-to-one OOF raw prediction matrix.
    oof_raw = np.full((n_train, 12), np.nan, dtype=float)
    seen = np.zeros(n_train, dtype=int)
    timings = {
        "rmst_target_seconds": 0.0,
        "preprocessing_seconds": 0.0,
        "inner_estimator_fit_seconds": 0.0,
        "inner_estimator_predict_seconds": 0.0,
        "outer_preprocessing_seconds": 0.0,
        "outer_estimator_fit_seconds": 0.0,
        "stress_inference_seconds": 0.0,
        "inner_cross_fitting_seconds": 0.0,
    }
    inner_start = time.perf_counter()
    inner_records = []
    for item in inner_splits:
        itr = np.asarray(item["train_index"], dtype=int)
        iva = np.asarray(item["val_index"], dtype=int)
        if len(itr) == 0 or len(iva) == 0 or len(np.intersect1d(itr, iva)) != 0:
            raise M30WorkerError(f"{rep_name}: invalid inner split")
        if len(np.union1d(itr, iva)) != n_train:
            raise M30WorkerError(f"{rep_name}: inner split is not a disjoint cover")
        t0 = time.perf_counter()
        targets = target_matrix(outer_train_times[itr], outer_train_events[itr])
        target_list = [targets[:, j] for j in range(targets.shape[1])]
        timings["rmst_target_seconds"] += time.perf_counter() - t0
        t0 = time.perf_counter()
        pre = RMSTPreprocessor().fit(outer_train[itr], feature_names)
        Xtr = pre.transform(outer_train[itr])
        Xva = pre.transform(outer_train[iva])
        timings["preprocessing_seconds"] += time.perf_counter() - t0
        models, fit_s = _fit_estimators(Xtr, target_list)
        timings["inner_estimator_fit_seconds"] += fit_s
        t0 = time.perf_counter()
        pred = _predict_models(models, Xva, f"{rep_name}:inner")
        timings["inner_estimator_predict_seconds"] += time.perf_counter() - t0
        for local_idx, global_idx in enumerate(iva):
            if seen[global_idx] != 0:
                raise M30WorkerError(f"{rep_name}: duplicate inner OOF assignment")
            oof_raw[global_idx] = pred[local_idx]
            seen[global_idx] += 1
        inner_records.append(
            {
                "inner_fold": int(item.get("inner_fold", len(inner_records))),
                "n_inner_train": int(len(itr)),
                "n_inner_validation": int(len(iva)),
                "n_features_used": int(len(pre.kept_names)),
                "n_dropped_support_or_constant": int(pre.n_dropped_support_or_constant),
            }
        )
    if not bool(np.isfinite(oof_raw).all()) or not bool((seen == 1).all()):
        raise M30WorkerError(f"{rep_name}: incomplete inner OOF coverage")
    timings["inner_cross_fitting_seconds"] = float(time.perf_counter() - inner_start)
    # Training-reference ECDF per regressor, on inner cross-fitted OOF predictions.
    regressor_refs = [ecdf_fit(-oof_raw[:, j]) for j in range(12)]
    if any(len(r) != n_train for r in regressor_refs):
        raise M30WorkerError("Regressor reference size mismatch")
    oof_norm = _normalize_matrix(oof_raw, regressor_refs)
    oof_arithmetic = aggregate_arithmetic(oof_norm)
    oof_probit = aggregate_probit(oof_norm, epsilon=PROBIT_EPSILON)
    arithmetic_ref = ecdf_fit(oof_arithmetic)
    probit_ref = ecdf_fit(oof_probit)
    # Outer fit on complete outer-training partition only.
    t0 = time.perf_counter()
    outer_targets = target_matrix(outer_train_times, outer_train_events)
    outer_target_list = [outer_targets[:, j] for j in range(outer_targets.shape[1])]
    timings["rmst_target_seconds"] += time.perf_counter() - t0
    t0 = time.perf_counter()
    outer_pre = RMSTPreprocessor().fit(outer_train, feature_names)
    X_outer_train = outer_pre.transform(outer_train)
    timings["outer_preprocessing_seconds"] = float(time.perf_counter() - t0)
    outer_models, outer_fit_s = _fit_estimators(X_outer_train, outer_target_list)
    timings["outer_estimator_fit_seconds"] = float(outer_fit_s)
    # Validation scenario predictions using explicit scenario matrices.
    scenario_names = list(req["scenario_names"])
    scenario_outputs: dict[str, Any] = {}
    t0 = time.perf_counter()
    for sid in scenario_names:
        X_val = np.asarray(req["scenario_matrices"][sid], dtype=float)
        if X_val.ndim != 2 or X_val.shape[1] != len(feature_names) or X_val.shape[0] == 0:
            raise M30WorkerError(f"{rep_name}:{sid}: invalid scenario matrix")
        Xv = outer_pre.transform(X_val)
        raw_pred = _predict_models(outer_models, Xv, f"{rep_name}:{sid}")
        norm_per_reg = _normalize_matrix(raw_pred, regressor_refs)
        arithmetic_raw = aggregate_arithmetic(norm_per_reg)
        probit_raw = aggregate_probit(norm_per_reg, epsilon=PROBIT_EPSILON)
        arithmetic_ecdf = ecdf_transform(arithmetic_ref, arithmetic_raw)
        probit_ecdf = ecdf_transform(probit_ref, probit_raw)
        scenario_outputs[sid] = {
            "arithmetic_mean_rank_risk": arithmetic_raw,
            "arithmetic_ecdf_risk": arithmetic_ecdf,
            "probit_risk": probit_raw,
            "probit_ecdf_risk": probit_ecdf,
            "regressor_norm_matrix": norm_per_reg if sid == "clean" else None,
        }
    timings["stress_inference_seconds"] = float(time.perf_counter() - t0)
    return {
        "representation": rep_name,
        "scenario_names": scenario_names,
        "scenarios": scenario_outputs,
        "training_reference": {
            "regressor_reference_sizes": [int(len(r)) for r in regressor_refs],
            "regressor_reference_sorted_sha256": [
                __import__("hashlib").sha256(np.ascontiguousarray(r, dtype="<f8").tobytes()).hexdigest()
                for r in regressor_refs
            ],
            "arithmetic_component_reference_sorted_sha256": __import__("hashlib").sha256(
                np.ascontiguousarray(arithmetic_ref, dtype="<f8").tobytes()
            ).hexdigest(),
            "probit_component_reference_sorted_sha256": __import__("hashlib").sha256(
                np.ascontiguousarray(probit_ref, dtype="<f8").tobytes()
            ).hexdigest(),
            "oof_arithmetic_risk_sha256": __import__("hashlib").sha256(
                np.ascontiguousarray(oof_arithmetic, dtype="<f8").tobytes()
            ).hexdigest(),
            "oof_probit_risk_sha256": __import__("hashlib").sha256(
                np.ascontiguousarray(oof_probit, dtype="<f8").tobytes()
            ).hexdigest(),
        },
        "preprocessing": {
            "input_feature_count": int(outer_pre.n_input_features),
            "kept_feature_count": int(len(outer_pre.kept_names)),
            "dropped_feature_count": int(outer_pre.n_dropped_support_or_constant),
            "kept_feature_names": list(outer_pre.kept_names),
            "support_threshold": float(outer_pre.support_threshold),
            "clip_quantiles": list(outer_pre.clip_quantiles),
            "finite_protection": "inf_to_nan_before_training_stats_and_post_transform_finite_check",
        },
        "inner_records": inner_records,
        "timings": timings,
        "regressor_names": list(REGRESSOR_NAMES),
        "horizon_labels": list(HORIZON_LABELS),
    }


def run_job(request_path: str | Path, output_path: str | Path) -> dict[str, Any]:
    t_start = time.perf_counter()
    env_info = _sklearn_available()
    if not env_info.get("sklearn_available"):
        raise M30WorkerError(
            "scikit-learn unavailable in worker environment; no estimator substituted: "
            + str(env_info.get("sklearn_import_error"))
        )
    req = json.loads(Path(request_path).read_text(encoding="utf-8"))
    if req.get("schema_version") != "m30-rmst-worker-request-v1":
        raise M30WorkerError("Invalid worker request schema")
    # Inputs are passed as .npz arrays to keep JSON compact.
    arrays_path = Path(request_path).with_suffix(".npz")
    with np.load(arrays_path, allow_pickle=False) as z:
        payload: dict[str, Any] = {k: np.asarray(z[k]) for k in z.files}
    # Decode JSON structure referencing array keys.
    reps_out: dict[str, Any] = {}
    for rep_spec in req["representations"]:
        rep_name = str(rep_spec["name"])
        inner_splits = list(rep_spec["inner_splits"])
        for item in inner_splits:
            item["train_index"] = np.asarray(item["train_index"], dtype=int)
            item["val_index"] = np.asarray(item["val_index"], dtype=int)
        rep_req = {
            "feature_names": list(rep_spec["feature_names"]),
            "outer_train": payload[f"{rep_name}__outer_train"],
            "outer_train_times": payload[f"{rep_name}__outer_train_times"],
            "outer_train_events": payload[f"{rep_name}__outer_train_events"],
            "scenario_names": list(rep_spec["scenario_names"]),
            "scenario_matrices": {
                sid: payload[f"{rep_name}__scenario__{sid}"]
                for sid in rep_spec["scenario_names"]
            },
        }
        out = _run_representation(rep_name, rep_req, inner_splits=inner_splits)
        # Strip private patient-level matrices? Keep clean regressor matrix in npz only.
        clean_norm = out["scenarios"]["clean"].pop("regressor_norm_matrix")
        for sid in out["scenarios"]:
            out["scenarios"][sid].pop("regressor_norm_matrix", None)
        out["clean_regressor_norm_array_key"] = f"{rep_name}__clean_regressor_norm"
        payload[f"{rep_name}__clean_regressor_norm"] = clean_norm
        reps_out[rep_name] = out
    env_end = _sklearn_available()
    if env_end.get("torch_imported") or env_end.get("tensorflow_imported"):
        raise M30WorkerError("Prohibited torch/tensorflow import detected in worker")
    # Save arrays (prediction curves and clean regressor matrices) and metadata JSON.
    out_arrays_path = Path(output_path).with_suffix(".npz")
    out_arrays: dict[str, np.ndarray] = {}
    for rep_name, rep_out in reps_out.items():
        for sid, rec in rep_out["scenarios"].items():
            summary = {}
            for key in ("arithmetic_mean_rank_risk", "arithmetic_ecdf_risk", "probit_risk", "probit_ecdf_risk"):
                arr = np.asarray(rec[key], dtype=float)
                out_arrays[f"{rep_name}__{sid}__{key}"] = arr
                summary[key] = {
                    "n": int(len(arr)),
                    "min": float(arr.min()),
                    "max": float(arr.max()),
                    "mean": float(arr.mean()),
                    "sha256": __import__("hashlib").sha256(np.ascontiguousarray(arr, dtype="<f8").tobytes()).hexdigest(),
                }
            rep_out["scenarios"][sid] = summary
        out_arrays[f"{rep_name}__clean_regressor_norm"] = np.asarray(payload[f"{rep_name}__clean_regressor_norm"], dtype=float)
        rep_out.pop("clean_regressor_norm_array_key", None)
    np.savez_compressed(out_arrays_path, **out_arrays)
    import resource as _resource
    meta = {
        "schema_version": "m30-rmst-worker-result-v1",
        "environment": env_info,
        "environment_after": env_end,
        "representations": reps_out,
        "worker_internal_wall_seconds": float(time.perf_counter() - t_start),
        "worker_peak_rss_kib": int(_resource.getrusage(_resource.RUSAGE_SELF).ru_maxrss),
        "arrays_npz": str(out_arrays_path),
        "arrays_keys": sorted(out_arrays.keys()),
        "prohibited_torch_tensorflow_imported": False,
    }
    Path(output_path).write_text(json.dumps(meta, indent=2, sort_keys=True, allow_nan=False) + "\n", encoding="utf-8")
    return meta


def main(argv: list[str] | None = None) -> int:
    args = list(sys.argv[1:] if argv is None else argv)
    if len(args) != 2:
        print("usage: rmst_worker.py REQUEST_JSON OUTPUT_JSON", file=sys.stderr)
        return 2
    try:
        meta = run_job(args[0], args[1])
    except Exception as exc:
        print(json.dumps({"status": "FAIL", "error": f"{type(exc).__name__}: {exc}"}), file=sys.stderr)
        return 1
    print(json.dumps({"status": "PASS", "worker_wall_seconds": meta["worker_internal_wall_seconds"]}))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

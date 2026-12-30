"""Isolated sklearn worker for M31B ExtraTrees and multi-horizon RMST components.

Runs in the existing unchanged local CPU Python interpreter with scikit-learn.
Imports only numpy/pandas/scipy/sklearn and pure project modules; never torch/
tensorflow/CUDA. State is passed explicitly; patient-level outputs stay in
ignored private artifact job paths.
"""

from __future__ import annotations

import hashlib
import json
import resource
import sys
import time
from pathlib import Path
from typing import Any, Mapping

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[3]
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))

from novartis_pfs.modeling.preprocessing_m5 import M5ClinicalPreprocessor, M5PreprocessingConfig  # noqa: E402
from novartis_pfs.m30.rmst import RMSTPreprocessor, target_matrix  # noqa: E402
from novartis_pfs.m31b.normalization import apply_risk_alignment, train_risk_alignment  # noqa: E402


class M31BWorkerError(RuntimeError):
    """Invalid worker request, environment or model output."""


def _env_info() -> dict[str, Any]:
    import importlib
    import importlib.metadata as metadata

    info: dict[str, Any] = {"sklearn_available": False}
    try:
        import sklearn  # type: ignore

        info["sklearn_available"] = True
        info["sklearn_version"] = str(sklearn.__version__)
        info["sklearn_module_path"] = str(Path(sklearn.__file__).resolve())
    except Exception as exc:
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
    for forbidden in ("torch", "tensorflow", "xgboost"):
        info[f"{forbidden}_imported"] = forbidden in sys.modules
    info["python_version"] = sys.version.split()[0]
    info["executable"] = sys.executable
    return info


def _m5_preprocessor(schema: Mapping[str, Any]) -> M5ClinicalPreprocessor:
    return M5ClinicalPreprocessor(
        dict(schema["kinds"]), list(schema["columns"]),
        config=M5PreprocessingConfig(
            policy="clinical_value_focused", min_raw_support=5, min_encoded_support=5,
            constant_tolerance=1e-12, scale=True, winsorize_quantiles=None,
        ),
        feature_blocks=dict(schema["blocks"]),
        acquisition_sensitive_raw_features=[], acquisition_restricted=True,
    )


def martingale_target(times: np.ndarray, events: np.ndarray) -> np.ndarray:
    """Nelson-Aalen marginal martingale residual E - expected events at time; higher = greater risk."""
    t = np.asarray(times, dtype=float).reshape(-1)
    e = np.asarray(events, dtype=float).reshape(-1)
    if len(t) == 0 or len(t) != len(e) or not bool(np.isfinite(t).all()):
        raise M31BWorkerError("Invalid martingale target input")
    ut, idx, counts = np.unique(t, return_inverse=True, return_counts=True)
    events_at = np.bincount(idx, weights=e, minlength=len(ut)).astype(float)
    at_risk = (len(e) - np.cumsum(counts) + counts).astype(float)
    if bool((at_risk <= 0).any()):
        raise M31BWorkerError("Invalid martingale risk set")
    cum_hazard = np.cumsum(events_at / at_risk)
    out = e - cum_hazard[idx]
    if not bool(np.isfinite(out).all()):
        raise M31BWorkerError("Non-finite martingale target")
    return out.astype(float)


def _df_from_array(arr: np.ndarray, cols: list[str], label: str) -> pd.DataFrame:
    a = np.asarray(arr, dtype=float)
    if a.ndim != 2 or a.shape[1] != len(cols):
        raise M31BWorkerError(f"Invalid array shape for {label}: {a.shape}")
    if bool(np.isinf(a).any()):
        raise M31BWorkerError(f"Infinite value in {label}")
    return pd.DataFrame(a.copy(), columns=cols)


def _fit_extra_trees(X: pd.DataFrame, targets: np.ndarray, params: Mapping[str, Any], split_idx: int) -> Any:
    from sklearn.ensemble import ExtraTreesRegressor
    model = ExtraTreesRegressor(
        n_estimators=int(params["n_estimators"]),
        min_samples_leaf=int(params["min_samples_leaf"]),
        max_features=float(params["max_features"]),
        random_state=int(params["random_state"]),
        n_jobs=1,
    )
    model.fit(X.to_numpy(dtype=float), targets)
    return model


def _fit_rmst_model(X: pd.DataFrame, target: np.ndarray, kind: str, params: Mapping[str, Any], horizon: int) -> Any:
    if kind == "histgb_rmst":
        from sklearn.ensemble import HistGradientBoostingRegressor
        model = HistGradientBoostingRegressor(
            max_iter=int(params["max_iter"]),
            max_leaf_nodes=int(params["max_leaf_nodes"]),
            min_samples_leaf=int(params["min_samples_leaf"]),
            learning_rate=float(params["learning_rate"]),
            l2_regularization=float(params["l2_regularization"]),
            random_state=int(params.get("random_state", int(params["random_state_base"]) + int(horizon))),
        )
    elif kind == "svr_rmst":
        from sklearn.svm import SVR
        model = SVR(C=float(params["C"]), epsilon=float(params["epsilon"]))
    else:
        raise M31BWorkerError(f"Unknown worker model kind: {kind}")
    model.fit(X.to_numpy(dtype=float), target)
    return model


def _run_worker(request_path: str | Path, output_path: str | Path) -> dict[str, Any]:
    t_start = time.perf_counter()
    env = _env_info()
    if not env.get("sklearn_available"):
        raise M31BWorkerError(f"scikit-learn unavailable in worker: {env.get('sklearn_import_error')}")
    if env.get("torch_imported") or env.get("tensorflow_imported"):
        raise M31BWorkerError("Prohibited torch/tensorflow already imported in worker")
    req = json.loads(Path(request_path).read_text(encoding="utf-8"))
    if req.get("schema_version") != "m31b-worker-request-v1":
        raise M31BWorkerError("Invalid M31B worker request schema")
    arrays_path = Path(output_path).with_suffix(".req.npz")
    with np.load(arrays_path, allow_pickle=False) as z:
        payload = {k: np.asarray(z[k], dtype=float) for k in z.files}
    events = np.asarray(payload["outer_train_events"], dtype=int)
    times = np.asarray(payload["outer_train_times"], dtype=float)
    n_train = len(events)
    if len(times) != n_train:
        raise M31BWorkerError("Outer training events/times length mismatch")
    scenario_names = list(req["scenario_names"])
    inner_splits = list(req["inner_splits"])
    schemas = dict(req["schema_by_rep"])
    components = list(req["components"])
    # Matrices by rep from payload.
    matric = {}
    for comp in components:
        rep = str(comp["representation"])
        if rep in matric:
            continue
        schemas.get(rep)
        if rep not in schemas:
            raise M31BWorkerError(f"Missing schema for representation {rep}")
        train_arr = payload[f"{rep}__outer_train"]
        scens = {}
        for sid in scenario_names:
            key = f"{rep}__{sid}"
            if key not in payload:
                raise M31BWorkerError(f"Missing scenario matrix {key}")
            scens[sid] = payload[key]
        if train_arr.ndim != 2 or train_arr.shape[0] != n_train or train_arr.shape[1] != len(schemas[rep]["columns"]):
            raise M31BWorkerError(f"Invalid outer train matrix for {rep}")
        for sid, arr in scens.items():
            if arr.ndim != 2 or arr.shape[1] != len(schemas[rep]["columns"]):
                raise M31BWorkerError(f"Invalid scenario matrix {rep}:{sid}")
        matric[rep] = {"train": train_arr, "scenarios": scens}
    # Precompute RMST target matrices once per fold.
    outer_target_matrix = target_matrix(times, events)
    inner_target_matrices = {}
    for sp in inner_splits:
        itr = np.asarray(sp["train_index"], dtype=int)
        inner_target_matrices[int(sp["inner_fold"])] = target_matrix(times[itr], events[itr])
    # Caches for preprocessed matrices/targets by (rep, split_key).
    et_cache: dict[tuple[str, Any], dict[str, Any]] = {}
    rmst_cache: dict[tuple[str, Any], dict[str, Any]] = {}
    out_arrays: dict[str, np.ndarray] = {}
    component_meta: dict[str, Any] = {}
    timings_total = {"preprocessing": 0.0, "fitting": 0.0, "prediction": 0.0, "inner_oof": 0.0, "outer": 0.0}

    def get_et_split(rep: str, split: Any) -> dict[str, Any]:
        key = (rep, split)
        if key in et_cache:
            return et_cache[key]
        schema = schemas[rep]
        cols = list(schema["columns"])
        train_raw = matric[rep]["train"]
        if split == "outer":
            train_idx = np.arange(n_train, dtype=int)
            val_idx = None
        else:
            sp = inner_splits[int(split)]
            train_idx = np.asarray(sp["train_index"], dtype=int)
            val_idx = np.asarray(sp["val_index"], dtype=int)
        t0 = time.perf_counter()
        pre = _m5_preprocessor(schema)
        pre.fit(_df_from_array(train_raw[train_idx], cols, f"{rep}:et:{split}:train"))
        X_train = pre.transform(_df_from_array(train_raw[train_idx], cols, f"{rep}:et:{split}:train")).reset_index(drop=True)
        t1 = time.perf_counter()
        timings_total["preprocessing"] += t1 - t0
        rec: dict[str, Any] = {
            "pre": pre, "X_train": X_train, "train_idx": train_idx,
            "encoded_feature_count": int(X_train.shape[1]),
            "raw_feature_count": len(cols),
            "preprocessor_fingerprint": hashlib.sha256(json.dumps(pre.describe(), sort_keys=True, separators=(",", ":")).encode()).hexdigest(),
            "transformed_sha256": hashlib.sha256(np.ascontiguousarray(X_train.to_numpy(dtype="<f8")).tobytes()).hexdigest(),
        }
        if split != "outer":
            X_val = pre.transform(_df_from_array(train_raw[val_idx], cols, f"{rep}:et:{split}:val")).reset_index(drop=True)
            rec["X_val"] = X_val
            rec["val_idx"] = val_idx
        else:
            rec["X_scenarios"] = {
                sid: pre.transform(_df_from_array(matric[rep]["scenarios"][sid], cols, f"{rep}:et:outer:{sid}")).reset_index(drop=True)
                for sid in scenario_names
            }
        et_cache[key] = rec
        return rec

    def get_rmst_split(rep: str, split: Any) -> dict[str, Any]:
        key = (rep, split)
        if key in rmst_cache:
            return rmst_cache[key]
        schema = schemas[rep]
        cols = list(schema["columns"])
        train_raw = matric[rep]["train"]
        if split == "outer":
            train_idx = np.arange(n_train, dtype=int)
            val_idx = None
        else:
            sp = inner_splits[int(split)]
            train_idx = np.asarray(sp["train_index"], dtype=int)
            val_idx = np.asarray(sp["val_index"], dtype=int)
        t0 = time.perf_counter()
        pre = RMSTPreprocessor().fit(train_raw[train_idx], cols)
        X_train = pre.transform(train_raw[train_idx])
        t1 = time.perf_counter()
        timings_total["preprocessing"] += t1 - t0
        rec: dict[str, Any] = {
            "pre": pre, "X_train": X_train, "train_idx": train_idx,
            "kept_feature_count": int(len(pre.kept_names)),
            "raw_feature_count": len(cols),
            "dropped_feature_count": int(pre.n_dropped_support_or_constant),
            "preprocessor_fingerprint": hashlib.sha256(
                json.dumps({
                    "kept": list(pre.kept_names), "median": pre.median.tolist(),
                    "mean": pre.mean.tolist(), "std": pre.std.tolist(),
                    "low": pre.low.tolist(), "high": pre.high.tolist(),
                }, sort_keys=True, separators=(",", ":")).encode()
            ).hexdigest(),
            "transformed_sha256": hashlib.sha256(np.ascontiguousarray(X_train, dtype="<f8").tobytes()).hexdigest(),
        }
        if split != "outer":
            rec["X_val"] = pre.transform(train_raw[val_idx])
            rec["val_idx"] = val_idx
        else:
            rec["X_scenarios"] = {
                sid: pre.transform(matric[rep]["scenarios"][sid])
                for sid in scenario_names
            }
        rmst_cache[key] = rec
        return rec

    for comp in components:
        cid = str(comp["component_id"])
        rep = str(comp["representation"])
        kind = str(comp["model_kind"])
        params = dict(comp["params"])
        horizon = int(comp.get("horizon_index", 0))
        t_comp = time.perf_counter()
        oof = np.full(n_train, np.nan, dtype=float)
        seen = np.zeros(n_train, dtype=int)
        inner_records = []
        if kind == "extra_trees_martingale":
            for sp in inner_splits:
                ifold = int(sp["inner_fold"])
                t_split = time.perf_counter()
                rec = get_et_split(rep, ifold)
                itr, iva = rec["train_idx"], rec["val_idx"]
                target = martingale_target(times[itr], events[itr])
                t_fit0 = time.perf_counter()
                model = _fit_extra_trees(rec["X_train"], target, params, ifold)
                t_fit = time.perf_counter() - t_fit0
                timings_total["fitting"] += t_fit
                t_pred0 = time.perf_counter()
                raw_tr = np.asarray(model.predict(rec["X_train"].to_numpy(dtype=float)), dtype=float).reshape(-1)
                raw_va = np.asarray(model.predict(rec["X_val"].to_numpy(dtype=float)), dtype=float).reshape(-1)
                timings_total["prediction"] += time.perf_counter() - t_pred0
                stats = train_risk_alignment(raw_tr)
                aligned_va = apply_risk_alignment(raw_va, stats)
                if bool(seen[iva].any()):
                    raise M31BWorkerError(f"Duplicate inner OOF assignment {cid}:{ifold}")
                oof[iva] = aligned_va
                seen[iva] += 1
                timings_total["inner_oof"] += time.perf_counter() - t_split
                inner_records.append({
                    "inner_fold": ifold, "n_inner_train": int(len(itr)), "n_inner_validation": int(len(iva)),
                    "encoded_feature_count": rec["encoded_feature_count"],
                    "preprocessor_fingerprint": rec["preprocessor_fingerprint"],
                    "alignment_mean": stats["mean"], "alignment_sd": stats["sd_ddof0"],
                    "prediction_finite": True,
                    "split_seconds": float(time.perf_counter() - t_split),
                })
            t_outer = time.perf_counter()
            rec = get_et_split(rep, "outer")
            target_outer = martingale_target(times, events)
            model_outer = _fit_extra_trees(rec["X_train"], target_outer, params, 99)
            raw_train = np.asarray(model_outer.predict(rec["X_train"].to_numpy(dtype=float)), dtype=float).reshape(-1)
            stats_outer = train_risk_alignment(raw_train)
            preds = {}
            for sid in scenario_names:
                Xq = rec["X_scenarios"][sid].to_numpy(dtype=float)
                rq = np.asarray(model_outer.predict(Xq), dtype=float).reshape(-1)
                preds[sid] = apply_risk_alignment(rq, stats_outer)
                out_arrays[f"{cid}__{sid}__outer_aligned"] = preds[sid]
            timings_total["outer"] += time.perf_counter() - t_outer
            outer_meta = {
                "encoded_feature_count": rec["encoded_feature_count"],
                "raw_feature_count": rec["raw_feature_count"],
                "preprocessor_fingerprint": rec["preprocessor_fingerprint"],
                "alignment_mean": stats_outer["mean"], "alignment_sd": stats_outer["sd_ddof0"],
                "outer_train_prediction_finite": True,
            }
        elif kind in ("histgb_rmst", "svr_rmst"):
            for sp in inner_splits:
                ifold = int(sp["inner_fold"])
                t_split = time.perf_counter()
                rec = get_rmst_split(rep, ifold)
                itr, iva = rec["train_idx"], rec["val_idx"]
                y_all = inner_target_matrices[ifold]
                target = y_all[:, horizon]
                t_fit0 = time.perf_counter()
                model = _fit_rmst_model(
                    pd.DataFrame(rec["X_train"], columns=rec["pre"].kept_names), target, kind, params, horizon
                )
                timings_total["fitting"] += time.perf_counter() - t_fit0
                t_pred0 = time.perf_counter()
                raw_tr = -np.asarray(model.predict(rec["X_train"]), dtype=float).reshape(-1)
                raw_va = -np.asarray(model.predict(rec["X_val"]), dtype=float).reshape(-1)
                timings_total["prediction"] += time.perf_counter() - t_pred0
                stats = train_risk_alignment(raw_tr)
                aligned_va = apply_risk_alignment(raw_va, stats)
                if bool(seen[iva].any()):
                    raise M31BWorkerError(f"Duplicate inner OOF assignment {cid}:{ifold}")
                oof[iva] = aligned_va
                seen[iva] += 1
                timings_total["inner_oof"] += time.perf_counter() - t_split
                inner_records.append({
                    "inner_fold": ifold, "n_inner_train": int(len(itr)), "n_inner_validation": int(len(iva)),
                    "kept_feature_count": rec["kept_feature_count"],
                    "preprocessor_fingerprint": rec["preprocessor_fingerprint"],
                    "alignment_mean": stats["mean"], "alignment_sd": stats["sd_ddof0"],
                    "split_seconds": float(time.perf_counter() - t_split),
                })
            t_outer = time.perf_counter()
            rec = get_rmst_split(rep, "outer")
            target_outer = outer_target_matrix[:, horizon]
            model_outer = _fit_rmst_model(
                pd.DataFrame(rec["X_train"], columns=rec["pre"].kept_names), target_outer, kind, params, horizon
            )
            raw_train = -np.asarray(model_outer.predict(rec["X_train"]), dtype=float).reshape(-1)
            stats_outer = train_risk_alignment(raw_train)
            for sid in scenario_names:
                rq = -np.asarray(model_outer.predict(rec["X_scenarios"][sid]), dtype=float).reshape(-1)
                out_arrays[f"{cid}__{sid}__outer_aligned"] = apply_risk_alignment(rq, stats_outer)
            timings_total["outer"] += time.perf_counter() - t_outer
            outer_meta = {
                "kept_feature_count": rec["kept_feature_count"],
                "raw_feature_count": rec["raw_feature_count"],
                "dropped_feature_count": rec["dropped_feature_count"],
                "preprocessor_fingerprint": rec["preprocessor_fingerprint"],
                "alignment_mean": stats_outer["mean"], "alignment_sd": stats_outer["sd_ddof0"],
                "horizon_index": horizon,
            }
        else:
            raise M31BWorkerError(f"Unsupported worker component kind: {kind}")
        if not bool(np.isfinite(oof).all()) or not bool((seen == 1).all()):
            raise M31BWorkerError(f"Incomplete inner OOF coverage: {cid}")
        out_arrays[f"{cid}__inner_oof"] = oof
        component_meta[cid] = {
            "component_id": cid, "representation": rep, "model_kind": kind,
            "horizon_index": horizon,
            "inner_oof_coverage_count": int((seen == 1).sum()),
            "inner_oof_n": int(n_train),
            "inner_oof_unique_non_nan": int(len(np.unique(oof))),
            "inner_oof_sha256": hashlib.sha256(np.ascontiguousarray(oof, dtype="<f8").tobytes()).hexdigest(),
            "inner_records": inner_records,
            "outer": outer_meta,
            "component_seconds": float(time.perf_counter() - t_comp),
        }
        print(f"[M31B-worker] {cid} done in {time.perf_counter()-t_comp:.2f}s", flush=True)
    # Environment at end and forbidden import check.
    env_after = _env_info()
    if env_after.get("torch_imported") or env_after.get("tensorflow_imported") or env_after.get("xgboost_imported"):
        raise M31BWorkerError("Prohibited module imported in M31B worker")
    out_npz = Path(output_path).with_suffix(".out.npz")
    np.savez_compressed(out_npz, **out_arrays)
    meta = {
        "schema_version": "m31b-worker-result-v1",
        "environment": env,
        "environment_after": env_after,
        "components": component_meta,
        "timings_seconds": timings_total,
        "worker_internal_wall_seconds": float(time.perf_counter() - t_start),
        "worker_peak_rss_kib": int(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss),
        "arrays_npz": str(out_npz),
        "arrays_keys": sorted(out_arrays.keys()),
        "prohibited_torch_tensorflow_imported": False,
    }
    Path(output_path).write_text(json.dumps(meta, indent=2, sort_keys=True, allow_nan=False) + "\n", encoding="utf-8")
    return meta


if __name__ == "__main__":
    if len(sys.argv) != 3:
        raise SystemExit("Usage: worker.py REQUEST_JSON OUTPUT_JSON")
    _run_worker(sys.argv[1], sys.argv[2])

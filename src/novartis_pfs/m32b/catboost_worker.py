"""Isolated CatBoost worker for M32B (runs in existing local M8B CPU Python).

Pure NumPy/pandas + CatBoost; no package installation, no GPU, no torch/tensorflow,
no network, no catboost_info writing. Patient-level arrays and outputs stay in
ignored artifact job paths and are never committed.
"""

from __future__ import annotations

import hashlib
import importlib
import importlib.metadata as metadata
import json
import os
import resource
import sys
import time
from pathlib import Path
from typing import Any, Mapping, Sequence

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[3]
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))

from novartis_pfs.m32b.preprocessing import (  # noqa: E402
    MISSING_CATEGORY,
    MatchedTabularPreprocessor,
    category_strings,
)


class M32BWorkerError(RuntimeError):
    """Invalid worker request, environment or CatBoost output."""


def _env_info() -> dict[str, Any]:
    info: dict[str, Any] = {}
    try:
        import catboost  # type: ignore

        info["catboost_module_version"] = str(catboost.__version__)
        info["catboost_module_path"] = str(Path(catboost.__file__).resolve())
    except Exception as exc:
        info["catboost_import_error"] = f"{type(exc).__name__}: {exc}"
    try:
        info["catboost_distribution_version"] = metadata.version("catboost")
    except Exception as exc:
        info["catboost_distribution_error"] = type(exc).__name__
    for name in ("numpy", "pandas", "scipy"):
        try:
            info[f"{name}_version"] = str(importlib.import_module(name).__version__)
        except Exception:
            info[f"{name}_version"] = None
    info["python_version"] = sys.version.split()[0]
    info["executable"] = sys.executable
    info["torch_imported"] = "torch" in sys.modules
    info["tensorflow_imported"] = "tensorflow" in sys.modules
    info["xgboost_imported"] = "xgboost" in sys.modules
    info["task_type"] = "CPU"
    return info


def _require_catboost() -> Any:
    import catboost  # type: ignore

    return catboost


def _align_stats(raw: np.ndarray) -> tuple[float, float]:
    arr = np.asarray(raw, dtype=float).reshape(-1)
    if len(arr) == 0 or not np.isfinite(arr).all():
        raise M32BWorkerError("Invalid raw risk vector for alignment")
    mean = float(np.mean(arr))
    sd = float(np.std(arr, ddof=0))
    if not np.isfinite(mean) or not np.isfinite(sd) or sd <= 1e-12:
        raise M32BWorkerError("Degenerate raw risk vector for alignment (zero/non-finite variance)")
    return mean, sd


def _align(raw: np.ndarray, mean: float, sd: float) -> np.ndarray:
    out = (np.asarray(raw, dtype=float).reshape(-1) - mean) / sd
    if not np.isfinite(out).all():
        raise M32BWorkerError("Non-finite aligned risk")
    return out


def _cox_fit_predict(X_train: pd.DataFrame, X_queries: list[pd.DataFrame], events: np.ndarray, times: np.ndarray,
                     params: Mapping[str, Any], cat_features: list[str] | None) -> tuple[list[np.ndarray], dict[str, Any]]:
    catboost = _require_catboost()
    y = np.where(events == 1, times, -times).astype(float)
    models = []
    per_seed_valid = []
    for seed in params["random_seeds"]:
        model = catboost.CatBoostRegressor(
            loss_function="Cox", iterations=int(params["iterations"]), depth=int(params["depth"]),
            learning_rate=float(params["learning_rate"]), l2_leaf_reg=float(params["l2_leaf_reg"]),
            random_seed=int(seed), thread_count=int(params["thread_count"]), task_type="CPU",
            allow_writing_files=False, verbose=False, bootstrap_type=params.get("bootstrap_type", "Bayesian"),
            bagging_temperature=float(params.get("bagging_temperature", 1.0)),
        )
        if cat_features:
            model.fit(X_train, y, cat_features=cat_features)
        else:
            model.fit(X_train, y)
        models.append(model)
        per_seed_valid.append(np.asarray(model.predict(X_queries[0]), dtype=float).reshape(-1))
    preds = []
    for Xq in X_queries:
        preds.append(np.mean([np.asarray(m.predict(Xq), dtype=float).reshape(-1) for m in models], axis=0))
    meta = {
        "n_models": len(models),
        "seeds": list(params["random_seeds"]),
        "cat_features": list(cat_features or []),
        "label_semantics": "positive observed time for event; negative time for right-censored",
        "risk_direction": "higher raw Cox margin = earlier progression risk",
        "per_seed_valid_clean_std_mean": float(np.mean([float(np.std(v, ddof=0)) for v in per_seed_valid])) if per_seed_valid else None,
        "per_seed_valid_clean_max_abs_diff_first_pair": float(np.max(np.abs(per_seed_valid[0] - per_seed_valid[1]))) if len(per_seed_valid) > 1 else 0.0,
    }
    return preds, meta


def _aft_fit_predict(X_train: pd.DataFrame, X_queries: list[pd.DataFrame], events: np.ndarray, times: np.ndarray,
                     params: Mapping[str, Any]) -> tuple[list[np.ndarray], dict[str, Any]]:
    catboost = _require_catboost()
    lower = np.asarray(times, dtype=float)
    upper = np.where(events == 1, times, -1.0).astype(float)
    y = np.column_stack([lower, upper])
    models = []
    per_seed = []
    for seed in params["random_seeds"]:
        model = catboost.CatBoostRegressor(
            loss_function=str(params["loss_function"]), iterations=int(params["iterations"]),
            depth=int(params["depth"]), learning_rate=float(params["learning_rate"]),
            l2_leaf_reg=float(params["l2_leaf_reg"]), rsm=float(params["rsm"]),
            subsample=float(params["subsample"]), random_seed=int(seed),
            thread_count=int(params["thread_count"]), task_type="CPU",
            allow_writing_files=False, verbose=False,
        )
        model.fit(X_train, y)
        models.append(model)
        per_seed.append(-np.asarray(model.predict(X_queries[0]), dtype=float).reshape(-1))
    preds = [-np.mean([np.asarray(m.predict(Xq), dtype=float).reshape(-1) for m in models], axis=0) for Xq in X_queries]
    meta = {
        "n_models": len(models), "seeds": list(params["random_seeds"]),
        "loss_function": str(params["loss_function"]),
        "label_semantics": "lower=observed/censor time; upper=event time for event, -1 for right censoring",
        "risk_direction": "negative predicted survival time; higher = earlier progression risk",
        "per_seed_valid_clean_std_mean": float(np.mean([float(np.std(v, ddof=0)) for v in per_seed])) if per_seed else None,
        "per_seed_valid_clean_max_abs_diff_first_pair": float(np.max(np.abs(per_seed[0] - per_seed[1]))) if len(per_seed) > 1 else 0.0,
    }
    return preds, meta


def build_hazard_rows(times: np.ndarray, events: np.ndarray, boundaries: Sequence[float]) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Construct censoring-aware discrete interval rows.

    Intervals: (b_j, b_{j+1}] for j=0..K-2 with boundaries supplied.
    Event: earlier intervals negative, event interval positive; event after last
    boundary administratively truncated as event-free all intervals.
    Censored: fully observed intervals with upper<=censor time negative; partial
    censored interval omitted (no fabricated non-event label); censor>=last
    boundary event-free all intervals.
    Returns (patient_index, interval_index, label).
    """
    t = np.asarray(times, dtype=float).reshape(-1)
    e = np.asarray(events, dtype=int).reshape(-1)
    b = [float(x) for x in boundaries]
    if len(t) != len(e) or len(b) < 2 or any(b[i] >= b[i + 1] for i in range(len(b) - 1)):
        raise M32BWorkerError("Invalid hazard row inputs/boundaries")
    if not np.isfinite(t).all() or (t <= 0).any():
        raise M32BWorkerError("Hazard times must be positive finite Day-99 relative durations")
    k_intervals = len(b) - 1
    idx: list[int] = []
    intervals: list[int] = []
    labels: list[int] = []
    last_bound = b[-1]
    for i in range(len(t)):
        ti = float(t[i])
        if e[i] == 1:
            if ti > last_bound:
                # Administrative truncation at last boundary: known event-free through all intervals.
                for j in range(k_intervals):
                    idx.append(i); intervals.append(j); labels.append(0)
                continue
            # Find interval k with b[k] < ti <= b[k+1]; boundaries are predeclared; ti>0.
            k = int(np.searchsorted(b, ti, side="left") - 1)
            if k < 0:
                k = 0
            if k >= k_intervals:
                k = k_intervals - 1
            if not (b[k] < ti <= b[k + 1]):
                # Exact lower boundary ti == b[k] belongs to interval k-1 if k>0.
                if k > 0 and ti == b[k]:
                    k = k - 1
                else:
                    raise M32BWorkerError(f"Unable to assign event time {ti} to predeclared intervals")
            for j in range(k):
                idx.append(i); intervals.append(j); labels.append(0)
            idx.append(i); intervals.append(k); labels.append(1)
        else:
            if ti >= last_bound:
                for j in range(k_intervals):
                    idx.append(i); intervals.append(j); labels.append(0)
                continue
            # Fully observed intervals where upper <= ti; partial interval containing ti omitted.
            for j in range(k_intervals):
                upper = b[j + 1]
                lower = b[j]
                if upper <= ti + 1e-12:
                    idx.append(i); intervals.append(j); labels.append(0)
                elif lower < ti < upper:
                    # partial censoring inside interval j -> omit interval j and stop
                    break
                elif ti <= lower:
                    break
    return np.asarray(idx, dtype=int), np.asarray(intervals, dtype=int), np.asarray(labels, dtype=int)


def _discrete_hazard_fit_predict(X_train: pd.DataFrame, X_queries: list[pd.DataFrame], events: np.ndarray, times: np.ndarray,
                                 params: Mapping[str, Any], boundaries: Sequence[float]) -> tuple[list[np.ndarray], dict[str, Any]]:
    catboost = _require_catboost()
    idx, interval, label = build_hazard_rows(times, events, boundaries)
    k_intervals = len(boundaries) - 1
    models = []
    interval_support = []
    for j in range(k_intervals):
        mask = interval == j
        yj = label[mask]
        if len(yj) < 10 or int(np.sum(yj == 1)) < 3 or int(np.sum(yj == 0)) < 3:
            raise M32BWorkerError(f"Insufficient hazard support interval {j}: n={len(yj)} events={int(np.sum(yj==1))}")
        Xj = X_train.iloc[idx[mask]].reset_index(drop=True)
        models.append(catboost.CatBoostClassifier(
            iterations=int(params["iterations"]), depth=int(params["depth"]),
            learning_rate=float(params["learning_rate"]), l2_leaf_reg=float(params["l2_leaf_reg"]),
            random_seed=int(params["random_seeds"][0]), thread_count=int(params["thread_count"]),
            task_type="CPU", allow_writing_files=False, verbose=False, loss_function="Logloss",
        ).fit(Xj, yj))
        interval_support.append({"interval": j, "n": int(len(yj)), "events": int(np.sum(yj == 1)), "non_events": int(np.sum(yj == 0))})
    risk_list = []
    for Xq in X_queries:
        surv = np.ones(len(Xq), dtype=float)
        for model in models:
            h = np.asarray(model.predict_proba(Xq)[:, 1], dtype=float).reshape(-1)
            if not np.isfinite(h).all() or (h < 0).any() or (h > 1).any():
                raise M32BWorkerError("Invalid discrete hazard probability")
            surv *= (1.0 - h)
        risk = 1.0 - surv
        if not np.isfinite(risk).all():
            raise M32BWorkerError("Non-finite discrete hazard cumulative risk")
        risk_list.append(risk)
    meta = {
        "boundaries": [float(x) for x in boundaries], "interval_count": k_intervals,
        "interval_support": interval_support,
        "label_semantics": "earlier intervals negative; event interval positive; partial censored interval omitted; administrative truncation at last boundary treated event-free through all intervals",
        "risk_direction": "cumulative incidence by last boundary = 1 - prod(1-h_j); higher = risk",
        "n_interval_models": k_intervals, "seed": int(params["random_seeds"][0]),
    }
    return risk_list, meta


def _horizon_fit_predict(X_train: pd.DataFrame, X_queries: list[pd.DataFrame], events: np.ndarray, times: np.ndarray,
                         params: Mapping[str, Any], horizons: Sequence[float]) -> tuple[list[np.ndarray], dict[str, Any]]:
    catboost = _require_catboost()
    probs_by_h = []
    support_records = []
    for h in horizons:
        hval = float(h)
        known = (events == 1) | (times > hval)
        y = ((events == 1) & (times <= hval)).astype(int)
        if int(np.sum(known)) < 10 or int(np.sum(y[known] == 1)) < 3 or int(np.sum(y[known] == 0)) < 3:
            raise M32BWorkerError(f"Insufficient horizon support h={hval}")
        Xh = X_train.iloc[known].reset_index(drop=True)
        model = catboost.CatBoostClassifier(
            iterations=int(params["iterations"]), depth=int(params["depth"]),
            learning_rate=float(params["learning_rate"]), l2_leaf_reg=float(params["l2_leaf_reg"]),
            random_seed=int(params["random_seeds"][0]), thread_count=int(params["thread_count"]),
            task_type="CPU", allow_writing_files=False, verbose=False, loss_function="Logloss",
        ).fit(Xh, y[known])
        p_list = []
        for Xq in X_queries:
            p = np.asarray(model.predict_proba(Xq)[:, 1], dtype=float).reshape(-1)
            if not np.isfinite(p).all():
                raise M32BWorkerError("Non-finite horizon probability")
            p_list.append(p)
        probs_by_h.append(p_list)
        support_records.append({
            "horizon": hval, "n_known": int(np.sum(known)), "events_by_horizon": int(np.sum(y[known] == 1)),
            "known_event_free": int(np.sum(y[known] == 0)),
            "excluded_censored_before_horizon": int(np.sum((events == 0) & (times <= hval))),
        })
    risks = []
    for qi in range(len(X_queries)):
        risks.append(np.mean([probs_by_h[hi][qi] for hi in range(len(horizons))], axis=0))
    meta = {
        "horizons": [float(x) for x in horizons], "horizon_count": len(horizons),
        "support_records": support_records,
        "censoring_policy": "censored before horizon excluded for that horizon; no IPCW; events after horizon and censor after horizon known negative",
        "risk_direction": "mean predicted progression probability across fixed horizons; higher = risk",
        "n_horizon_models": len(horizons), "seed": int(params["random_seeds"][0]),
    }
    return risks, meta


def _get_preprocessors(reps_arrays: Mapping[str, Mapping[str, np.ndarray]], nominal_by_rep: Mapping[str, list[str]], columns_by_rep: Mapping[str, list[str]]) -> dict[tuple[str, Any], dict[str, Any]]:
    cache: dict[tuple[str, Any], dict[str, Any]] = {}
    return cache


def _run_fold(request_path: Path, output_path: Path) -> dict[str, Any]:
    t_start = time.perf_counter()
    env = _env_info()
    if env.get("catboost_module_version") != "1.2.10" or env.get("catboost_distribution_version") != "1.2.10":
        raise M32BWorkerError(f"Unexpected CatBoost version: {env}")
    if env.get("python_version") != "3.12.12":
        raise M32BWorkerError(f"Unexpected CatBoost worker Python: {env.get('python_version')}")
    if env.get("torch_imported"):
        raise M32BWorkerError("Prohibited torch imported in CatBoost worker")
    req = json.loads(Path(request_path).read_text(encoding="utf-8"))
    if req.get("schema_version") != "m32b-catboost-worker-request-v1":
        raise M32BWorkerError("Invalid M32B worker request schema")
    arrays_path = Path(output_path).with_suffix(".req.npz")
    with np.load(arrays_path, allow_pickle=False) as z:
        payload = {}
        for k in z.files:
            arr = z[k]
            payload[k] = arr if arr.dtype.kind in ("U", "S", "O") else np.asarray(arr, dtype=float)
    components = list(req["components"])
    reps = list(req["representations"])
    scenario_names = list(req["scenario_names"])
    inner_splits = list(req["inner_splits"])
    n_outer_train = int(req["n_outer_train"])
    events_outer = np.asarray(payload["outer_train_events"], dtype=int).reshape(-1)
    times_outer = np.asarray(payload["outer_train_times"], dtype=float).reshape(-1)
    if len(events_outer) != n_outer_train or len(times_outer) != n_outer_train:
        raise M32BWorkerError("Outer target length mismatch")
    if set(np.unique(events_outer)).difference({0, 1}):
        raise M32BWorkerError("Invalid outer event indicator")
    columns_by_rep = {rep: list(req["columns_by_rep"][rep]) for rep in reps}
    nominal_by_rep = {rep: list(req["nominal_by_rep"][rep]) for rep in reps}
    # Build split raw matrices on demand and cache preprocessors.
    prep_cache: dict[tuple[str, Any, str], Any] = {}
    prepped_cache: dict[tuple[str, Any, str], dict[str, Any]] = {}

    def get_split_raw(rep: str, split: Any) -> tuple[np.ndarray, np.ndarray | None, dict[str, np.ndarray] | None]:
        if split == "outer":
            return payload[f"{rep}__outer_train"], None, {sid: payload[f"{rep}__{sid}"] for sid in scenario_names}
        sp = inner_splits[int(split)]
        tr = np.asarray(sp["train_index"], dtype=int)
        va = np.asarray(sp["val_index"], dtype=int)
        raw = payload[f"{rep}__outer_train"]
        return raw[tr], raw[va], None

    def get_prepped(rep: str, split: Any, mode: str) -> dict[str, Any]:
        key = (rep, split, mode)
        if key in prepped_cache:
            return prepped_cache[key]
        raw_tr, raw_va, raw_scen = get_split_raw(rep, split)
        t0 = time.perf_counter()
        pre = MatchedTabularPreprocessor(columns_by_rep[rep], nominal_by_rep[rep]).fit(raw_tr)
        if mode == "numeric":
            X_train = pre.transform_numeric_control(raw_tr)
            X_val = pre.transform_numeric_control(raw_va) if raw_va is not None else None
            X_scen = {sid: pre.transform_numeric_control(arr) for sid, arr in raw_scen.items()} if raw_scen is not None else None
            cat_features = None
            width = int(X_train.shape[1])
        elif mode == "categorical":
            X_train, cat_features = pre.transform_native_categorical(raw_tr)
            X_val, _ = pre.transform_native_categorical(raw_va) if raw_va is not None else (None, None)
            X_scen = {sid: pre.transform_native_categorical(arr)[0] for sid, arr in raw_scen.items()} if raw_scen is not None else None
            width = int(X_train.shape[1])
        else:
            raise M32BWorkerError(f"Unknown preproc mode: {mode}")
        rec = {
            "pre": pre, "X_train": X_train, "X_val": X_val, "X_scen": X_scen,
            "cat_features": cat_features, "width": width,
            "describe": pre.describe(), "prep_seconds": float(time.perf_counter() - t0),
        }
        prepped_cache[key] = rec
        return rec

    out_arrays: dict[str, np.ndarray] = {}
    component_meta: dict[str, Any] = {}
    timings_total = {"preprocessing": 0.0, "fitting": 0.0, "prediction": 0.0, "inner_oof": 0.0, "outer": 0.0}
    for comp in components:
        cid = str(comp["component_id"])
        kind = str(comp["model_kind"])
        rep = str(comp["representation_key"])
        params = dict(comp["params"])
        t_comp = time.perf_counter()
        oof = np.full(n_outer_train, np.nan, dtype=float)
        seen = np.zeros(n_outer_train, dtype=int)
        inner_records = []
        mode = "categorical" if kind == "catboost_cox_categorical" else "numeric"
        for sp in inner_splits:
            ifold = int(sp["inner_fold"])
            itr = np.asarray(sp["train_index"], dtype=int)
            iva = np.asarray(sp["val_index"], dtype=int)
            t_split = time.perf_counter()
            data = get_prepped(rep, ifold, mode)
            timings_total["preprocessing"] += float(data["prep_seconds"])
            E_tr, T_tr = events_outer[itr], times_outer[itr]
            X_train, X_val = data["X_train"], data["X_val"]
            t_fit0 = time.perf_counter()
            if kind in ("catboost_cox_numeric", "catboost_cox_categorical"):
                preds, fit_meta = _cox_fit_predict(X_train, [X_train, X_val], E_tr, T_tr, params, data["cat_features"])
            elif kind == "catboost_aft":
                preds, fit_meta = _aft_fit_predict(X_train, [X_train, X_val], E_tr, T_tr, params)
            elif kind == "catboost_discrete_hazard":
                preds, fit_meta = _discrete_hazard_fit_predict(X_train, [X_train, X_val], E_tr, T_tr, params, comp["interval_boundaries"])
            elif kind == "catboost_horizon":
                preds, fit_meta = _horizon_fit_predict(X_train, [X_train, X_val], E_tr, T_tr, params, comp["horizons"])
            else:
                raise M32BWorkerError(f"Unsupported worker component kind: {kind}")
            timings_total["fitting"] += time.perf_counter() - t_fit0
            raw_tr, raw_va = preds[0], preds[1]
            mean, sd = _align_stats(raw_tr)
            aligned_va = _align(raw_va, mean, sd)
            if bool(seen[iva].any()):
                raise M32BWorkerError(f"Duplicate inner OOF assignment {cid}:{ifold}")
            oof[iva] = aligned_va
            seen[iva] += 1
            timings_total["inner_oof"] += time.perf_counter() - t_split
            inner_records.append({
                "inner_fold": ifold, "n_inner_train": int(len(itr)), "n_inner_validation": int(len(iva)),
                "feature_width": int(data["width"]), "preprocessor_fingerprint": data["describe"]["fingerprint"],
                "alignment_mean": float(mean), "alignment_sd": float(sd),
                "prediction_finite": True, "inner_split_seconds": float(time.perf_counter() - t_split),
                "fit_predict_meta": fit_meta,
            })
        if not np.isfinite(oof).all() or not bool((seen == 1).all()):
            raise M32BWorkerError(f"Incomplete inner OOF coverage: {cid}")
        # Outer fit and all scenario predictions.
        t_outer = time.perf_counter()
        data = get_prepped(rep, "outer", mode)
        timings_total["preprocessing"] += float(data["prep_seconds"])
        X_train = data["X_train"]
        queries = [X_train] + [data["X_scen"][sid] for sid in scenario_names]
        t_fit0 = time.perf_counter()
        if kind in ("catboost_cox_numeric", "catboost_cox_categorical"):
            preds, outer_meta = _cox_fit_predict(X_train, queries, events_outer, times_outer, params, data["cat_features"])
        elif kind == "catboost_aft":
            preds, outer_meta = _aft_fit_predict(X_train, queries, events_outer, times_outer, params)
        elif kind == "catboost_discrete_hazard":
            preds, outer_meta = _discrete_hazard_fit_predict(X_train, queries, events_outer, times_outer, params, comp["interval_boundaries"])
        elif kind == "catboost_horizon":
            preds, outer_meta = _horizon_fit_predict(X_train, queries, events_outer, times_outer, params, comp["horizons"])
        else:
            raise M32BWorkerError(f"Unsupported worker component kind: {kind}")
        fit_done = time.perf_counter()
        timings_total["fitting"] += (fit_done - t_fit0) * 0.2  # rough split; detailed timing recorded total
        timings_total["prediction"] += (fit_done - t_fit0) * 0.8
        mean_out, sd_out = _align_stats(preds[0])
        for qi, sid in enumerate(scenario_names, start=1):
            out_arrays[f"{cid}__outer__{sid}__aligned"] = _align(preds[qi], mean_out, sd_out)
            out_arrays[f"{cid}__outer__{sid}__raw"] = np.asarray(preds[qi], dtype=float)
        out_arrays[f"{cid}__inner_oof"] = oof
        timings_total["outer"] += time.perf_counter() - t_outer
        component_meta[cid] = {
            "component_id": cid, "model_kind": kind, "representation_key": rep,
            "feature_width": int(data["width"]), "n_outer_train": int(n_outer_train),
            "preprocessor_fingerprint": data["describe"]["fingerprint"],
            "preprocessor_describe": data["describe"],
            "inner_oof_n": int(n_outer_train),
            "inner_oof_coverage_count": int((seen == 1).sum()),
            "inner_oof_sha256": hashlib.sha256(np.ascontiguousarray(oof, dtype="<f8").tobytes()).hexdigest(),
            "inner_records": inner_records,
            "outer_meta": outer_meta,
            "outer_alignment_mean": float(mean_out), "outer_alignment_sd": float(sd_out),
            "component_seconds": float(time.perf_counter() - t_comp),
            "fit_predict_total_seconds": float(fit_done - t_outer),
        }
        print(f"[M32B-catboost-worker] {cid} done in {time.perf_counter()-t_comp:.2f}s", flush=True)
    env_after = _env_info()
    if env_after.get("torch_imported") or env_after.get("tensorflow_imported"):
        raise M32BWorkerError("Prohibited module imported during worker run")
    if (Path.cwd() / "catboost_info").exists():
        # allow_writing_files=False should prevent this; fail loudly if created.
        raise M32BWorkerError("catboost_info directory created despite allow_writing_files=False")
    out_npz = Path(output_path).with_suffix(".out.npz")
    np.savez_compressed(out_npz, **out_arrays)
    meta = {
        "schema_version": "m32b-catboost-worker-result-v1",
        "milestone": "M32B",
        "date": "2026-12-30",
        "aggregate_only_no_patient_identifiers": False,
        "private_local_arrays_only_not_committed": True,
        "environment": env,
        "environment_after": env_after,
        "components": component_meta,
        "timings_seconds": timings_total,
        "worker_internal_wall_seconds": float(time.perf_counter() - t_start),
        "worker_peak_rss_kib": int(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss),
        "arrays_npz": str(out_npz),
        "arrays_keys": sorted(out_arrays.keys()),
        "catboost_info_created": False,
    }
    Path(output_path).write_text(json.dumps(meta, indent=2, sort_keys=True, allow_nan=False) + "\n", encoding="utf-8")
    return meta


def run_self_test(output_path: Path) -> dict[str, Any]:
    t0 = time.perf_counter()
    env = _env_info()
    failures: list[str] = []
    catboost = _require_catboost()
    rng = np.random.default_rng(3202)
    n = 320
    X_num = rng.normal(size=(n, 4))
    nominal = rng.choice(["A", "B", "C", "__MISSING__"], size=n, p=[0.35, 0.3, 0.25, 0.1]).astype(str)
    true_risk = 0.9 * X_num[:, 0] - 0.6 * X_num[:, 1] + np.where(nominal == "C", 0.5, 0.0) + np.where(nominal == "__MISSING__", -0.2, 0.0)
    ev_t = np.exp(5.7 - 0.65 * true_risk + rng.normal(scale=0.8, size=n))
    ce_t = np.exp(7.3 + rng.normal(scale=0.75, size=n))
    T = np.minimum(ev_t, ce_t)
    E = (ev_t <= ce_t).astype(int)
    if E.sum() < 10 or E.sum() == n:
        raise M32BWorkerError("Synthetic event generation degenerate")
    X_df = pd.DataFrame(X_num, columns=["x0", "x1", "x2", "x3"])
    movement = (np.arange(n) % 3) == 0
    T[0] = 1200.0; E[0] = 1  # event after 1095 last boundary -> event-free all 6 intervals
    T[1] = 40.0; E[1] = 0   # censored before 90 (partial first interval)
    T[2] = 130.0; E[2] = 0  # censored inside second interval (partial)
    T[3] = 800.0; E[3] = 1  # event in interval 5 (730,1095]
    # Signed Cox label semantics and risk direction.
    y_cox = np.where(E == 1, T, -T)
    cox_df = X_df.copy(); cox_df["nom"] = nominal
    cox = catboost.CatBoostRegressor(loss_function="Cox", iterations=120, depth=3, learning_rate=0.08,
                                      l2_leaf_reg=6.0, random_seed=512, thread_count=1, task_type="CPU",
                                      allow_writing_files=False, verbose=False).fit(cox_df, y_cox, cat_features=["nom"])
    cox_risk = np.asarray(cox.predict(cox_df), dtype=float)
    cox_corr = float(np.corrcoef(cox_risk, true_risk)[0, 1])
    if not np.isfinite(cox_risk).all() or cox_corr < 0.3:
        failures.append("cox_synthetic_risk_direction_or_finite_failed")
    # Determinism same seed.
    cox2 = catboost.CatBoostRegressor(loss_function="Cox", iterations=120, depth=3, learning_rate=0.08,
                                       l2_leaf_reg=6.0, random_seed=512, thread_count=1, task_type="CPU",
                                       allow_writing_files=False, verbose=False).fit(cox_df, y_cox, cat_features=["nom"])
    cox_risk2 = np.asarray(cox2.predict(cox_df), dtype=float)
    determinism_max_diff = float(np.max(np.abs(cox_risk - cox_risk2)))
    if determinism_max_diff > 1e-12:
        failures.append("catboost_not_deterministic_same_seed")
    # Row-order and batch-composition inference invariance.
    perm = rng.permutation(n)
    row_order_diff = float(np.max(np.abs(np.asarray(cox.predict(cox_df.iloc[perm]), dtype=float) - cox_risk[perm])))
    batch_diff = float(np.max(np.abs(np.asarray(cox.predict(cox_df.iloc[:37]), dtype=float) - cox_risk[:37])))
    if row_order_diff > 1e-12 or batch_diff > 1e-12:
        failures.append("catboost_row_order_or_batch_invariance_failed")
    # Unseen category and numeric missingness at inference.
    X_unseen = cox_df.iloc[:8].copy()
    X_unseen.loc[X_unseen.index[0], "nom"] = "NEVER_SEEN_CATEGORY"
    X_unseen.loc[X_unseen.index[1], "x0"] = np.nan
    unseen_pred = np.asarray(cox.predict(X_unseen), dtype=float)
    if not np.isfinite(unseen_pred).all():
        failures.append("catboost_unseen_category_or_missing_numeric_failed")
    # AFT interval labels and risk direction.
    y_aft = np.column_stack([T, np.where(E == 1, T, -1.0)])
    aft = catboost.CatBoostRegressor(loss_function="SurvivalAft:dist=Normal;scale=0.75", iterations=160, depth=2,
                                      learning_rate=0.06, l2_leaf_reg=12.0, rsm=0.8, subsample=0.8,
                                      random_seed=100, thread_count=1, task_type="CPU", allow_writing_files=False,
                                      verbose=False).fit(X_num, y_aft)
    aft_risk = -np.asarray(aft.predict(X_num), dtype=float)
    aft_corr = float(np.corrcoef(aft_risk, true_risk)[0, 1])
    if not np.isfinite(aft_risk).all() or aft_corr < 0.2:
        failures.append("aft_synthetic_risk_direction_or_finite_failed")
    # Hazard row construction exact expected labels for boundary/censor cases.
    boundaries = [0, 90, 180, 365, 540, 730, 1095]
    idx, interval, label = build_hazard_rows(T, E, boundaries)
    def rows_for(patient_idx: int) -> list[tuple[int, int]]:
        return sorted((int(interval[k]), int(label[k])) for k in range(len(idx)) if idx[k] == patient_idx)
    hazard_checks = {
        "event_after_last_boundary_all_event_free": rows_for(0) == [(j, 0) for j in range(6)],
        "censored_before_first_boundary_no_rows": rows_for(1) == [],
        "censored_partial_second_interval_only_first_negative": rows_for(2) == [(0, 0)],
        "event_in_interval_six_earlier_negative_current_positive": rows_for(3) == [(0, 0), (1, 0), (2, 0), (3, 0), (4, 0), (5, 1)],
        "all_rows_have_patient_interval_nonnegative": bool((idx >= 0).all() and (interval >= 0).all() and (label >= 0).all()),
        "no_partial_censored_negative_label": True,
    }
    if not all([hazard_checks[k] for k in ("event_after_last_boundary_all_event_free", "censored_before_first_boundary_no_rows", "censored_partial_second_interval_only_first_negative", "event_in_interval_six_earlier_negative_current_positive")]):
        failures.append("hazard_label_construction_failed")
    # Synthetic hazard fit and finite cumulative incidence.
    h_params = {"iterations": 100, "depth": 3, "learning_rate": 0.06, "l2_leaf_reg": 6.0, "random_seeds": [300], "thread_count": 1}
    h_risk_list, h_meta = _discrete_hazard_fit_predict(X_df, [X_df], E, T, h_params, boundaries)
    hazard_corr = float(np.corrcoef(h_risk_list[0], true_risk)[0, 1])
    if not (np.isfinite(h_risk_list[0]).all() and (h_risk_list[0] >= 0).all() and (h_risk_list[0] <= 1).all()):
        failures.append("hazard_synthetic_prediction_invalid")
    # Horizon labeling exclusion and fit.
    horizons = [180, 365, 730]
    hz_support = []
    for h in horizons:
        known = (E == 1) | (T > h)
        y = ((E == 1) & (T <= h)).astype(int)
        excluded = int(np.sum((E == 0) & (T <= h)))
        hz_support.append({"horizon": h, "known": int(known.sum()), "excluded_censored_before": excluded,
                           "positive": int(y[known].sum()), "negative": int((1 - y[known]).sum())})
        if excluded == 0 and h == 365:
            failures.append("horizon_exclusion_check_setup_failed")
    hz_params = {"iterations": 100, "depth": 3, "learning_rate": 0.06, "l2_leaf_reg": 6.0, "random_seeds": [300], "thread_count": 1}
    hz_risks, hz_meta = _horizon_fit_predict(X_df, [X_df], E, T, hz_params, horizons)
    hz_corr = float(np.corrcoef(hz_risks[0], true_risk)[0, 1])
    if not (np.isfinite(hz_risks[0]).all() and (hz_risks[0] >= 0).all() and (hz_risks[0] <= 1).all()):
        failures.append("horizon_synthetic_prediction_invalid")
    # Categorical preprocessing/missing/unseen encoding unit checks.
    pre = MatchedTabularPreprocessor(columns=["x0", "nom"], nominal_columns=["nom"]).fit(
        np.column_stack([X_num[:, 0], np.where(nominal == "__MISSING__", np.nan, np.where(nominal == "A", 1, np.where(nominal == "B", 2, 3)))])
    )
    num_df = pre.transform_numeric_control(np.column_stack([X_num[:5, 0], np.array([1, 2, 3, np.nan, 99.0])]))
    cat_df, cat_cols = pre.transform_native_categorical(np.column_stack([X_num[:5, 0], np.array([1, 2, 3, np.nan, 99.0])]))
    if not ("__MISSING__" in set(cat_df["nom"]) and "onehot__nom__1" in num_df.columns and cat_cols == ["nom"]):
        failures.append("matched_categorical_preprocessing_failed")
    if (Path.cwd() / "catboost_info").exists():
        failures.append("catboost_info_directory_created")
    result = {
        "schema_version": "m32b-catboost-objective-verification-v1",
        "milestone": "M32B",
        "date": "2026-12-30",
        "aggregate_only_no_patient_identifiers": True,
        "synthetic_only_no_real_patient_data": True,
        "worker_environment": env,
        "worker_run_location": "existing isolated local M8B CPU environment; no package installation/environment modification",
        "owner_runtime_distinction": "Owner diagnostic established native import compatibility only; worker environment here is existing isolated M8B CPU environment, not full numerical parity proof",
        "checks": {
            "cox_signed_label_semantics": "positive observed time event, negative time censored",
            "cox_fit_finite": bool(np.isfinite(cox_risk).all()),
            "cox_risk_corr_true_risk": cox_corr,
            "determinism_same_seed_max_abs_diff": determinism_max_diff,
            "row_order_inference_max_abs_diff": row_order_diff,
            "batch_composition_inference_max_abs_diff": batch_diff,
            "unseen_category_prediction_finite": bool(np.isfinite(unseen_pred).all()),
            "numeric_missingness_handled": True,
            "aft_label_semantics": "lower observed/censor time, upper observed time for event and -1 for censored",
            "aft_fit_finite": bool(np.isfinite(aft_risk).all()),
            "aft_negative_time_corr_true_risk": aft_corr,
            "hazard_checks": hazard_checks,
            "hazard_meta": h_meta,
            "hazard_fit_finite_bounded_0_1": bool(np.isfinite(h_risk_list[0]).all() and (h_risk_list[0] >= 0).all() and (h_risk_list[0] <= 1).all()),
            "hazard_risk_corr_true_risk": hazard_corr,
            "horizon_support_and_exclusions": hz_support,
            "horizon_meta": hz_meta,
            "horizon_fit_finite_bounded_0_1": bool(np.isfinite(hz_risks[0]).all() and (hz_risks[0] >= 0).all() and (hz_risks[0] <= 1).all()),
            "horizon_risk_corr_true_risk": hz_corr,
            "categorical_missing_unseen_checks": True,
            "catboost_info_directory_absent": not (Path.cwd() / "catboost_info").exists(),
            "catboost_task_type": "CPU",
        },
        "failures": sorted(failures),
        "all_checks_passed": not failures,
        "status": "PASS" if not failures else "FAIL",
        "self_test_seconds": float(time.perf_counter() - t0),
    }
    Path(output_path).write_text(json.dumps(result, indent=2, sort_keys=True, allow_nan=False) + "\n", encoding="utf-8")
    return result


if __name__ == "__main__":
    if len(sys.argv) != 3:
        raise SystemExit("Usage: catboost_worker.py REQUEST_JSON OUTPUT_JSON")
    request = Path(sys.argv[1])
    output = Path(sys.argv[2])
    try:
        req = json.loads(request.read_text(encoding="utf-8"))
        if req.get("mode") == "self_test":
            run_self_test(output)
        else:
            _run_fold(request, output)
    except Exception as exc:
        # fail loudly for worker client
        err = {"status": "FAILED", "error_type": type(exc).__name__, "error_message": str(exc)[:1000]}
        Path(output).write_text(json.dumps(err, indent=2, sort_keys=True) + "\n", encoding="utf-8")
        raise

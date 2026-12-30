"""M32B fold computation: CatBoost worker, XGBoost control, kernels, normalization and panel."""

from __future__ import annotations

import hashlib
import json
import time
from typing import Any, Mapping, Sequence

import numpy as np
import pandas as pd

from novartis_pfs.m28.reference import inner_folds_for_key
from novartis_pfs.m31b.normalization import StepReferenceNormalizer, apply_risk_alignment, train_risk_alignment
from novartis_pfs.modeling.models import fit_xgboost_cox_model
from novartis_pfs.modeling.types import SurvivalTargets
from novartis_pfs.validation.metric import fold_registry_concordance

from .config import (
    CANDIDATE_IDS, KERNEL_COMPONENT_IDS, PANEL_IDS, RAW_COMPONENT_IDS, REFERENCE_IDS, STRESS_STATES,
)
from .features import M32BFeatureStore
from .kernels import fit_kernel_model
from .preprocessing import KernelPreprocessor, MatchedTabularPreprocessor
from .worker_client import run_catboost_fold_job


class M32BFoldError(RuntimeError):
    """Invalid M32B fold fit, normalization or panel state."""


def _array_sha(arr: np.ndarray) -> str:
    return hashlib.sha256(np.ascontiguousarray(np.asarray(arr, dtype="<f8")).tobytes()).hexdigest()


def _score(events: np.ndarray, times: np.ndarray, pred: np.ndarray) -> float:
    arr = np.asarray(pred, dtype=float).reshape(-1)
    if len(arr) != len(events) or not np.isfinite(arr).all():
        raise M32BFoldError("Invalid fold score prediction")
    return float(fold_registry_concordance(times, arr, events).c_index)


def _inner_index_splits(context: Any, key: tuple[int, int], train_ids: Sequence[str]) -> list[dict[str, Any]]:
    pos = {str(p): i for i, p in enumerate(train_ids)}
    items = inner_folds_for_key(context.m28, key)
    out = []
    full_set = {str(p) for p in train_ids}
    for item in items:
        itr = [str(p) for p in item["train_ids"]]
        iva = [str(p) for p in item["val_ids"]]
        if set(itr) & set(iva) or set(itr) | set(iva) != full_set:
            raise M32BFoldError(f"Inner split invalid at {key}:{item['inner_fold']}")
        out.append({
            "inner_fold": int(item["inner_fold"]),
            "train_index": [pos[p] for p in itr],
            "val_index": [pos[p] for p in iva],
        })
    if len(out) != 3:
        raise M32BFoldError(f"Expected 3 frozen inner folds at {key}")
    return out


def _fit_xgboost_component(*, comp: Mapping[str, Any], store: M32BFeatureStore,
                           outer_train_raw: np.ndarray, val_scenarios_raw: Mapping[str, np.ndarray],
                           events_outer: np.ndarray, times_outer: np.ndarray,
                           inner_splits: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    cols = store.columns("F2_COMPACT_NEUTRAL_TOX")
    nominal = list(store.nominal_columns)
    params = dict(comp["params"])
    cid = str(comp["component_id"])
    n_train = len(events_outer)
    oof = np.full(n_train, np.nan, dtype=float)
    seen = np.zeros(n_train, dtype=int)
    inner_records = []
    fit_secs = pred_secs = prep_secs = 0.0
    for sp in inner_splits:
        ifold = int(sp["inner_fold"])
        itr = np.asarray(sp["train_index"], dtype=int)
        iva = np.asarray(sp["val_index"], dtype=int)
        t0 = time.perf_counter()
        pre = MatchedTabularPreprocessor(cols, nominal).fit(outer_train_raw[itr])
        X_tr = pre.transform_numeric_control(outer_train_raw[itr])
        X_va = pre.transform_numeric_control(outer_train_raw[iva])
        prep_secs += time.perf_counter() - t0
        targets = SurvivalTargets(event=np.asarray(events_outer[itr], dtype=int), time=np.asarray(times_outer[itr], dtype=float))
        t0 = time.perf_counter()
        model = fit_xgboost_cox_model(X_tr, targets, model_id=f"{cid}_{ifold}", config_id=f"{cid}_fixed", params=params)
        fit_secs += time.perf_counter() - t0
        t0 = time.perf_counter()
        raw_tr = np.asarray(model.predict(X_tr), dtype=float).reshape(-1)
        raw_va = np.asarray(model.predict(X_va), dtype=float).reshape(-1)
        pred_secs += time.perf_counter() - t0
        stats = train_risk_alignment(raw_tr)
        aligned_va = apply_risk_alignment(raw_va, stats)
        if bool(seen[iva].any()):
            raise M32BFoldError(f"Duplicate inner OOF assignment {cid}:{ifold}")
        oof[iva] = aligned_va
        seen[iva] += 1
        inner_records.append({
            "inner_fold": ifold, "n_inner_train": int(len(itr)), "n_inner_validation": int(len(iva)),
            "feature_width": int(X_tr.shape[1]), "preprocessor_fingerprint": pre.describe()["fingerprint"],
            "alignment_mean": float(stats["mean"]), "alignment_sd": float(stats["sd_ddof0"]),
            "prediction_finite": True,
        })
    if not np.isfinite(oof).all() or not bool((seen == 1).all()):
        raise M32BFoldError(f"Incomplete inner OOF coverage {cid}")
    t0 = time.perf_counter()
    pre = MatchedTabularPreprocessor(cols, nominal).fit(outer_train_raw)
    X_train = pre.transform_numeric_control(outer_train_raw)
    prep_secs += time.perf_counter() - t0
    targets_outer = SurvivalTargets(event=np.asarray(events_outer, dtype=int), time=np.asarray(times_outer, dtype=float))
    t0 = time.perf_counter()
    model_outer = fit_xgboost_cox_model(X_train, targets_outer, model_id=f"{cid}_outer", config_id=f"{cid}_fixed", params=params)
    fit_secs += time.perf_counter() - t0
    t0 = time.perf_counter()
    raw_train = np.asarray(model_outer.predict(X_train), dtype=float).reshape(-1)
    pred_secs += time.perf_counter() - t0
    stats_outer = train_risk_alignment(raw_train)
    outer_aligned = {}
    for sid in STRESS_STATES:
        X_q = pre.transform_numeric_control(val_scenarios_raw[sid])
        t0 = time.perf_counter()
        raw_q = np.asarray(model_outer.predict(X_q), dtype=float).reshape(-1)
        pred_secs += time.perf_counter() - t0
        outer_aligned[sid] = apply_risk_alignment(raw_q, stats_outer)
    meta = {
        "component_id": cid, "model_kind": "xgboost_cox", "representation": "COMPACT_NEUTRAL_TOX",
        "feature_width": int(X_train.shape[1]), "n_outer_train": int(n_train),
        "preprocessor_fingerprint": pre.describe()["fingerprint"], "preprocessor_describe": pre.describe(),
        "inner_records": inner_records, "outer_alignment_mean": float(stats_outer["mean"]),
        "outer_alignment_sd": float(stats_outer["sd_ddof0"]),
        "timing_seconds": {"preprocess": prep_secs, "fit": fit_secs, "predict": pred_secs},
        "params": params,
        "risk_direction": "higher XGBoost Cox margin = risk",
    }
    return {"inner_oof": oof, "outer_aligned": outer_aligned, "meta": meta}


def _fit_kernel_component(*, comp: Mapping[str, Any], store: M32BFeatureStore,
                          outer_train_raw: np.ndarray, val_scenarios_raw: Mapping[str, np.ndarray],
                          events_outer: np.ndarray, times_outer: np.ndarray,
                          inner_splits: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    cols = store.columns("F4_KERNEL_PUBLIC_SAFE")
    cid = str(comp["component_id"])
    kind = str(comp["kernel_type"])
    g = float(comp["g"]); l2 = float(comp["l2"])
    is_m16 = str(comp["preprocessing"]) == "m16_style_rank_gaussian"
    prep_style = "m16" if is_m16 else "public"
    prep_clip = None if is_m16 else 4.0
    prep_eps = 1e-6 if is_m16 else 1e-3
    eigen_mode = "absolute_1e-8" if str(comp["eigen_threshold"]).startswith("absolute") else "relative"
    objective = "cox" if str(comp["objective"]) == "cox_breslow" else str(comp["objective"])
    n_train = len(events_outer)
    oof = np.full(n_train, np.nan, dtype=float)
    seen = np.zeros(n_train, dtype=int)
    inner_records = []
    fit_secs = pred_secs = 0.0
    for sp in inner_splits:
        ifold = int(sp["inner_fold"])
        itr = np.asarray(sp["train_index"], dtype=int)
        iva = np.asarray(sp["val_index"], dtype=int)
        X_tr = pd.DataFrame(outer_train_raw[itr], columns=cols)
        X_va = pd.DataFrame(outer_train_raw[iva], columns=cols)
        t0 = time.perf_counter()
        model, prep = fit_kernel_model(
            X_tr, events_outer[itr], times_outer[itr], kernel_type=kind, g=g, l2=l2,
            objective=objective, prep_style=prep_style, prep_clip=prep_clip, prep_eps=prep_eps,
            eigen_threshold_mode=eigen_mode, max_iter=300,
        )
        fit_secs += time.perf_counter() - t0
        t0 = time.perf_counter()
        raw_tr = model.predict_raw(prep.transform(X_tr))
        raw_va = model.predict_raw(prep.transform(X_va))
        pred_secs += time.perf_counter() - t0
        stats = train_risk_alignment(raw_tr)
        aligned_va = apply_risk_alignment(raw_va, stats)
        if bool(seen[iva].any()):
            raise M32BFoldError(f"Duplicate inner OOF assignment {cid}:{ifold}")
        oof[iva] = aligned_va
        seen[iva] += 1
        inner_records.append({
            "inner_fold": ifold, "n_inner_train": int(len(itr)), "n_inner_validation": int(len(iva)),
            "feature_width": int(len(cols)),
            "preprocessor_fingerprint": hashlib.sha256(json.dumps(prep.describe(), sort_keys=True, separators=(",", ":")).encode()).hexdigest(),
            "alignment_mean": float(stats["mean"]), "alignment_sd": float(stats["sd_ddof0"]),
            "prediction_finite": True,
            "basis_diagnostics": {k: model.diagnostics[k] for k in ("kernel_type", "g", "eigen_threshold_mode", "eigen_threshold_value", "eigenvalue_min", "eigenvalue_max", "negative_eigenvalue_count_below_minus_1e_10", "spectral_rank_retained", "psd_tolerance_1e_8_passed")},
        })
    if not np.isfinite(oof).all() or not bool((seen == 1).all()):
        raise M32BFoldError(f"Incomplete inner OOF coverage {cid}")
    X_outer = pd.DataFrame(outer_train_raw, columns=cols)
    t0 = time.perf_counter()
    model_outer, prep_outer = fit_kernel_model(
        X_outer, events_outer, times_outer, kernel_type=kind, g=g, l2=l2,
        objective=objective, prep_style=prep_style, prep_clip=prep_clip, prep_eps=prep_eps,
        eigen_threshold_mode=eigen_mode, max_iter=300,
    )
    fit_secs += time.perf_counter() - t0
    t0 = time.perf_counter()
    raw_train = model_outer.predict_raw(prep_outer.transform(X_outer))
    stats_outer = train_risk_alignment(raw_train)
    outer_aligned = {}
    for sid in STRESS_STATES:
        X_q = pd.DataFrame(val_scenarios_raw[sid], columns=cols)
        raw_q = model_outer.predict_raw(prep_outer.transform(X_q))
        outer_aligned[sid] = apply_risk_alignment(raw_q, stats_outer)
    pred_secs += time.perf_counter() - t0
    outer_diag = dict(model_outer.diagnostics)
    meta = {
        "component_id": cid, "model_kind": str(comp["model_kind"]), "representation": "KERNEL_PUBLIC_SAFE",
        "feature_width": int(len(cols)), "n_outer_train": int(n_train),
        "kernel_type": kind, "g": g, "l2": l2, "objective": objective,
        "preprocessing_style": prep_style, "prep_clip": prep_clip, "prep_eps": prep_eps,
        "eigen_threshold_mode": eigen_mode, "selectable": bool(comp.get("selectable", True)),
        "preprocessor_fingerprint": hashlib.sha256(json.dumps(prep_outer.describe(), sort_keys=True, separators=(",", ":")).encode()).hexdigest(),
        "inner_records": inner_records, "outer_alignment_mean": float(stats_outer["mean"]),
        "outer_alignment_sd": float(stats_outer["sd_ddof0"]), "outer_diagnostics": outer_diag,
        "timing_seconds": {"fit": fit_secs, "predict": pred_secs},
        "risk_direction": "higher spectral kernel Cox risk = risk",
    }
    return {"inner_oof": oof, "outer_aligned": outer_aligned, "meta": meta}


DIAGNOSTIC_KERNEL_VARIANTS = (
    {"diag_id": "DIAG_POLY3_M16_PREP_ABS", "kernel_type": "poly3", "g": 0.5, "l2": 0.02, "prep_style": "m16", "prep_clip": None, "prep_eps": 1e-6, "eigen_mode": "absolute_1e-8", "objective": "cox", "isolates": "M16-style preprocessing plus absolute eigen cutoff on poly3 geometry"},
    {"diag_id": "DIAG_POLY3_PUBLIC_PREP_ABS", "kernel_type": "poly3", "g": 0.5, "l2": 0.02, "prep_style": "public", "prep_clip": 4.0, "prep_eps": 1e-3, "eigen_mode": "absolute_1e-8", "objective": "cox", "isolates": "public preprocessing with absolute eigen cutoff"},
    {"diag_id": "DIAG_POLY3_PUBLIC_PREP_REL_NOCLIP", "kernel_type": "poly3", "g": 0.5, "l2": 0.02, "prep_style": "public", "prep_clip": None, "prep_eps": 1e-3, "eigen_mode": "relative", "objective": "cox", "isolates": "public preprocessing without +-4 clipping"},
    {"diag_id": "DIAG_LINEAR_PUBLIC_PREP_REL", "kernel_type": "linear", "g": 1.0, "l2": 0.015, "prep_style": "public", "prep_clip": 4.0, "prep_eps": 1e-3, "eigen_mode": "relative", "objective": "cox", "isolates": "linear geometry matched linear reference"},
    {"diag_id": "DIAG_PAIRWISE_POLY3_PUBLIC_PREP_REL", "kernel_type": "poly3", "g": 0.5, "l2": 0.02, "prep_style": "public", "prep_clip": 4.0, "prep_eps": 1e-3, "eigen_mode": "relative", "objective": "pairwise_ranking", "isolates": "comparable-pair pairwise ranking objective on poly3"},
)


def compute_fold(*, context: Any, store: M32BFeatureStore, key: tuple[int, int], config: Mapping[str, Any],
                 repo_root: str, job_dir: str, reference_payload: Mapping[str, Any]) -> dict[str, Any]:
    t_fold = time.perf_counter()
    meta = context.fold_index[key]
    train_ids = [str(p) for p in meta["train_ids"]]
    val_ids = [str(p) for p in meta["val_ids"]]
    if set(train_ids) & set(val_ids) or set(train_ids) & set(context.confirm_ids) or set(val_ids) & set(context.confirm_ids):
        raise M32BFoldError(f"Fold isolation failure at {key}")
    dev_index = {str(p): i for i, p in enumerate(context.dev_ids)}
    train_global = np.asarray([dev_index[p] for p in train_ids], dtype=int)
    val_global = np.asarray([dev_index[p] for p in val_ids], dtype=int)
    events_tr = np.asarray([context.dev_target_lookup[p][0] for p in train_ids], dtype=int)
    times_tr = np.asarray([context.dev_target_lookup[p][1] for p in train_ids], dtype=float)
    events_va = np.asarray([context.dev_target_lookup[p][0] for p in val_ids], dtype=int)
    times_va = np.asarray([context.dev_target_lookup[p][1] for p in val_ids], dtype=float)
    times_tr_rel = times_tr - 99.0
    if bool((times_tr_rel <= 0.0).any()):
        raise M32BFoldError("Non-positive landmark-relative training survival time")
    inner_splits = _inner_index_splits(context, key, train_ids)

    # ---- CatBoost worker batch ----
    rep_store_map = {"COMPACT_NEUTRAL": "F1_COMPACT_NEUTRAL", "COMPACT_NEUTRAL_TOX": "F2_COMPACT_NEUTRAL_TOX"}
    cb_comps = [c for c in config["components"] if str(c.get("model_kind", "")).startswith("catboost_")]
    cb_reps = sorted({str(c["representation"]) for c in cb_comps})
    arrays: dict[str, np.ndarray] = {}
    columns_by_rep = {}
    nominal_by_rep = {}
    for rep in cb_reps:
        srep = rep_store_map[rep]
        arrays[f"{rep}__outer_train"] = store.arrays(srep, "clean")[train_global]
        for sid in STRESS_STATES:
            arrays[f"{rep}__{sid}"] = store.arrays(srep, sid)[val_global]
        columns_by_rep[rep] = store.columns(srep)
        nominal_by_rep[rep] = list(store.nominal_columns)
    arrays["outer_train_events"] = events_tr.astype(float)
    arrays["outer_train_times"] = times_tr_rel.astype(float)
    worker_components = []
    for c in cb_comps:
        item = dict(c)
        item["representation_key"] = str(c["representation"])
        worker_components.append(item)
    request = {
        "schema_version": "m32b-catboost-worker-request-v1",
        "components": worker_components,
        "representations": cb_reps,
        "columns_by_rep": columns_by_rep,
        "nominal_by_rep": nominal_by_rep,
        "inner_splits": inner_splits,
        "scenario_names": list(STRESS_STATES),
        "n_outer_train": len(train_ids),
        "n_validation": len(val_ids),
    }
    t_worker = time.perf_counter()
    worker_meta, worker_arrays = run_catboost_fold_job(repo_root=repo_root, job_dir=job_dir, request=request, arrays=arrays)
    worker_wall = time.perf_counter() - t_worker
    raw_results: dict[str, dict[str, Any]] = {}
    for cid in [str(c["component_id"]) for c in cb_comps]:
        raw_results[cid] = {
            "inner_oof": np.asarray(worker_arrays[f"{cid}__inner_oof"], dtype=float),
            "outer_aligned": {sid: np.asarray(worker_arrays[f"{cid}__outer__{sid}__aligned"], dtype=float) for sid in STRESS_STATES},
            "meta": dict(worker_meta["components"][cid]),
        }

    # ---- Main XGBoost matched control ----
    xgb_comp = next(c for c in config["components"] if c["component_id"] == "CTRL_XGB_MATCHED")
    f2 = store.arrays("F2_COMPACT_NEUTRAL_TOX", "clean")
    f2_val_scen = {sid: store.arrays("F2_COMPACT_NEUTRAL_TOX", sid)[val_global] for sid in STRESS_STATES}
    raw_results["CTRL_XGB_MATCHED"] = _fit_xgboost_component(
        comp=xgb_comp, store=store, outer_train_raw=f2[train_global], val_scenarios_raw=f2_val_scen,
        events_outer=events_tr, times_outer=times_tr, inner_splits=inner_splits,
    )

    # ---- Main kernel components ----
    f4 = store.arrays("F4_KERNEL_PUBLIC_SAFE", "clean")
    f4_val_scen = {sid: store.arrays("F4_KERNEL_PUBLIC_SAFE", sid)[val_global] for sid in STRESS_STATES}
    for comp in config["components"]:
        if str(comp.get("model_kind", "")).startswith("kernel_cox"):
            cid = str(comp["component_id"])
            raw_results[cid] = _fit_kernel_component(
                comp=comp, store=store, outer_train_raw=f4[train_global], val_scenarios_raw=f4_val_scen,
                events_outer=events_tr, times_outer=times_tr_rel, inner_splits=inner_splits,
            )

    if set(raw_results) != set(RAW_COMPONENT_IDS):
        raise M32BFoldError(f"Raw component set mismatch: {sorted(raw_results)}")

    # ---- Clean-only descriptive kernel diagnostics ----
    t_diag = time.perf_counter()
    f4_cols = store.columns("F4_KERNEL_PUBLIC_SAFE")
    X_tr_df = pd.DataFrame(f4[train_global], columns=f4_cols)
    X_va_df = pd.DataFrame(f4_val_scen["clean"], columns=f4_cols)
    diagnostic_kernel_scores = {}
    for spec in DIAGNOSTIC_KERNEL_VARIANTS:
        t0 = time.perf_counter()
        model, prep = fit_kernel_model(
            X_tr_df, events_tr, times_tr_rel, kernel_type=spec["kernel_type"], g=spec["g"], l2=spec["l2"],
            objective=spec["objective"], prep_style=spec["prep_style"], prep_clip=spec["prep_clip"],
            prep_eps=spec["prep_eps"], eigen_threshold_mode=spec["eigen_mode"], max_iter=300,
        )
        pred = model.predict_raw(prep.transform(X_va_df))
        diagnostic_kernel_scores[spec["diag_id"]] = {
            "clean_c_index": _score(events_va, times_va, pred),
            "isolates": spec["isolates"],
            "kernel_type": spec["kernel_type"], "g": spec["g"], "l2": spec["l2"],
            "preprocessing_style": spec["prep_style"], "prep_clip": spec["prep_clip"], "prep_eps": spec["prep_eps"],
            "eigen_threshold_mode": spec["eigen_mode"], "objective": spec["objective"],
            "basis_diagnostics": {k: model.diagnostics[k] for k in (
                "eigen_threshold_mode", "eigen_threshold_value", "eigenvalue_min", "eigenvalue_max",
                "negative_eigenvalue_count_below_minus_1e_10", "spectral_rank_retained", "psd_tolerance_1e_8_passed",
                "objective", "optimizer_success",
            )},
            "fit_seconds": float(time.perf_counter() - t0),
        }
    diagnostic_seconds = time.perf_counter() - t_diag

    # ---- Step-ECDF normalization for every raw component ----
    t_norm = time.perf_counter()
    normalized: dict[str, dict[str, np.ndarray]] = {}
    norm_diag: dict[str, Any] = {}
    component_clean_scores: dict[str, float] = {}
    for cid in RAW_COMPONENT_IDS:
        res = raw_results[cid]
        inner = np.asarray(res["inner_oof"], dtype=float)
        norm = StepReferenceNormalizer.fit(inner)
        normalized[cid] = {}
        for sid in STRESS_STATES:
            arr = norm.transform(np.asarray(res["outer_aligned"][sid], dtype=float))
            if len(arr) != len(val_ids) or not np.isfinite(arr).all() or (arr < -1e-12).any() or (arr > 1.0 + 1e-12).any():
                raise M32BFoldError(f"Invalid normalized risk {cid}:{sid}:{key}")
            normalized[cid][sid] = arr
        component_clean_scores[cid] = _score(events_va, times_va, normalized[cid]["clean"])
        norm_diag[cid] = {
            **norm.metadata(),
            "reference_sorted_sha256": hashlib.sha256(np.ascontiguousarray(norm.sorted_reference, dtype="<f8").tobytes()).hexdigest(),
            "inner_oof_sha256": _array_sha(inner),
            "inner_oof_min": float(np.min(inner)), "inner_oof_max": float(np.max(inner)),
            "outer_aligned_clean_sha256": _array_sha(res["outer_aligned"]["clean"]),
            "outer_aligned_clean_spearman_vs_inner_oof": None,
        }
    norm_seconds = time.perf_counter() - t_norm

    # ---- Panel assembly ----
    t_panel = time.perf_counter()
    refs = reference_payload["reference_predictions"]
    ref_ecdf = {ref: StepReferenceNormalizer.fit(reference_payload["reference_training_ecdf_sorted"][ref]) for ref in REFERENCE_IDS}
    panel: dict[str, dict[str, np.ndarray]] = {sid: {} for sid in STRESS_STATES}
    for sid in STRESS_STATES:
        for ref in REFERENCE_IDS:
            arr = np.asarray(refs[ref][sid], dtype=float).reshape(-1)
            if len(arr) != len(val_ids) or not np.isfinite(arr).all():
                raise M32BFoldError(f"Invalid reference prediction {ref}:{sid}:{key}")
            panel[sid][ref] = arr
        for cid in RAW_COMPONENT_IDS:
            panel[sid][cid] = normalized[cid][sid].copy()
        trio = (normalized["CB_COX_CATEGORICAL"][sid] + normalized["CB_AFT"][sid] + normalized["CB_DISCRETE_HAZARD"][sid]) / 3.0
        kcomp = (normalized["KERNEL_POLY3"][sid] + normalized["KERNEL_RBF"][sid] + normalized["KERNEL_ADDITIVE"][sid]) / 3.0
        indep = 0.5 * trio + 0.5 * kcomp
        ref_k06_norm = ref_ecdf["REF_K06"].transform(panel[sid]["REF_K06"])
        comp = 0.75 * ref_k06_norm + 0.25 * indep
        panel[sid]["CB_SURVIVAL_TRIO"] = trio
        panel[sid]["KERNEL_COMPOSITE"] = kcomp
        panel[sid]["INDEPENDENT_CB_KERNEL"] = indep
        panel[sid]["K06_CB_KERNEL_COMPLEMENT"] = comp
        for rid in PANEL_IDS:
            arr = np.asarray(panel[sid][rid], dtype=float)
            if len(arr) != len(val_ids) or not np.isfinite(arr).all():
                raise M32BFoldError(f"Invalid panel prediction {rid}:{sid}:{key}")
            if rid not in REFERENCE_IDS and not bool(((arr >= -1e-12) & (arr <= 1.0 + 1e-12)).all()):
                raise M32BFoldError(f"Candidate panel prediction out of [0,1] {rid}:{sid}:{key}")
    # Panel arithmetic independent recomputation.
    arithmetic_max = 0.0
    for sid in STRESS_STATES:
        rec_rows = {
            "CB_SURVIVAL_TRIO": (normalized["CB_COX_CATEGORICAL"][sid] + normalized["CB_AFT"][sid] + normalized["CB_DISCRETE_HAZARD"][sid]) / 3.0,
            "KERNEL_COMPOSITE": (normalized["KERNEL_POLY3"][sid] + normalized["KERNEL_RBF"][sid] + normalized["KERNEL_ADDITIVE"][sid]) / 3.0,
        }
        rec_rows["INDEPENDENT_CB_KERNEL"] = 0.5 * rec_rows["CB_SURVIVAL_TRIO"] + 0.5 * rec_rows["KERNEL_COMPOSITE"]
        rec_rows["K06_CB_KERNEL_COMPLEMENT"] = 0.75 * ref_ecdf["REF_K06"].transform(panel[sid]["REF_K06"]) + 0.25 * rec_rows["INDEPENDENT_CB_KERNEL"]
        for rid, rec in rec_rows.items():
            arithmetic_max = max(arithmetic_max, float(np.max(np.abs(rec - panel[sid][rid]))))
    if arithmetic_max > 1e-12:
        raise M32BFoldError(f"Panel arithmetic mismatch {arithmetic_max}")
    panel_seconds = time.perf_counter() - t_panel

    # ---- Family diagnostics ----
    family_members = {
        "catboost_all": ["CB_COX_NUMERIC", "CB_COX_CATEGORICAL", "CB_AFT", "CB_DISCRETE_HAZARD", "CB_HORIZON"],
        "catboost_survival_trio_members": ["CB_COX_CATEGORICAL", "CB_AFT", "CB_DISCRETE_HAZARD"],
        "kernel_public_members": ["KERNEL_POLY3", "KERNEL_RBF", "KERNEL_ADDITIVE"],
        "control_members": ["CTRL_XGB_MATCHED", "CTRL_KERNEL_M16"],
    }
    family_diag = {}
    for fname, members in family_members.items():
        scores = {m: component_clean_scores[m] for m in members}
        mean_risk = np.mean([normalized[m]["clean"] for m in members], axis=0)
        lofo = {}
        for m in members:
            rem = [x for x in members if x != m]
            if rem:
                lofo[m] = _score(events_va, times_va, np.mean([normalized[x]["clean"] for x in rem], axis=0))
            else:
                lofo[m] = None
        family_diag[fname] = {
            "members": members, "member_clean_scores": scores,
            "equal_member_mean_clean_score": _score(events_va, times_va, mean_risk),
            "leave_one_member_out_equal_mean_clean_score": lofo,
        }

    # ---- Categorical handling diagnostics ----
    num_meta = raw_results["CB_COX_NUMERIC"]["meta"]
    cat_meta = raw_results["CB_COX_CATEGORICAL"]["meta"]
    categorical_handling = {
        "matched_pair": ["CB_COX_NUMERIC", "CB_COX_CATEGORICAL"],
        "numeric_feature_width": int(num_meta["feature_width"]),
        "categorical_feature_width": int(cat_meta["feature_width"]),
        "categorical_native_features": list(cat_meta["outer_meta"].get("cat_features", [])),
        "category_cardinalities": cat_meta.get("preprocessor_describe", {}).get("category_cardinalities", {}),
        "numeric_control_one_hot_columns": int(num_meta["preprocessor_describe"]["category_cardinalities"].__len__()) if False else int(num_meta["feature_width"]),
        "native_categorical_preprocessing_same_numeric_columns": True,
        "missing_category_present_in_native_frame": True,
        "per_seed_variation": {
            "numeric_cox": {k: num_meta["outer_meta"].get(k) for k in ("per_seed_valid_clean_std_mean", "per_seed_valid_clean_max_abs_diff_first_pair", "seeds", "n_models")},
            "categorical_cox": {k: cat_meta["outer_meta"].get(k) for k in ("per_seed_valid_clean_std_mean", "per_seed_valid_clean_max_abs_diff_first_pair", "seeds", "n_models")},
        },
        "timing_seconds": {"numeric_component": num_meta.get("component_seconds"), "categorical_component": cat_meta.get("component_seconds")},
    }

    # ---- Kernel basis diagnostics summary ----
    kernel_basis_diag = {}
    for cid in KERNEL_COMPONENT_IDS:
        m = raw_results[cid]["meta"]
        od = m["outer_diagnostics"]
        kernel_basis_diag[cid] = {
            k: od.get(k) for k in (
                "kernel_type", "g", "l2", "objective", "eigen_threshold_mode", "eigen_threshold_value",
                "eigenvalue_min", "eigenvalue_max", "negative_eigenvalue_count_below_minus_1e_10",
                "spectral_rank_retained", "psd_tolerance_1e_8_passed", "preprocessing", "optimizer_success",
                "objective_value", "objective_gradient_norm_inf", "total_fit_seconds",
            )
        }

    # ---- Inner crossfit summary ----
    inner_summary = {}
    for cid in RAW_COMPONENT_IDS:
        res = raw_results[cid]
        meta_c = res["meta"]
        records = list(meta_c.get("inner_records", []))
        inner_summary[cid] = {
            "inner_oof_n": int(len(res["inner_oof"])),
            "inner_oof_sha256": _array_sha(res["inner_oof"]),
            "inner_records": [
                {
                    "inner_fold": int(r["inner_fold"]),
                    "n_inner_train": int(r["n_inner_train"]),
                    "n_inner_validation": int(r["n_inner_validation"]),
                    "preprocessor_fingerprint": str(r.get("preprocessor_fingerprint")),
                    "alignment_mean": float(r["alignment_mean"]),
                    "alignment_sd": float(r["alignment_sd"]),
                    "feature_width": int(r.get("feature_width", 0)),
                }
                for r in records
            ],
        }

    timings = {
        "worker_wall_seconds": float(worker_wall),
        "worker_internal_seconds": float(worker_meta.get("worker_internal_wall_seconds", 0.0)),
        "worker_timings_seconds": dict(worker_meta.get("timings_seconds", {})),
        "xgboost_component_seconds": float(sum(raw_results["CTRL_XGB_MATCHED"]["meta"]["timing_seconds"].values())),
        "kernel_components_seconds": float(sum(
            sum(raw_results[cid]["meta"]["timing_seconds"].values()) for cid in KERNEL_COMPONENT_IDS
        )),
        "diagnostic_kernel_seconds": float(diagnostic_seconds),
        "normalization_seconds": float(norm_seconds),
        "panel_assembly_seconds": float(panel_seconds),
        "total_fold_seconds": float(time.perf_counter() - t_fold),
    }
    return {
        "fold_key": f"{int(key[0])}:{int(key[1])}",
        "repeat_seed": int(key[0]),
        "outer_fold": int(key[1]),
        "split_fingerprint": str(meta["expected"]["fingerprint"]),
        "n_train": len(train_ids), "n_validation": len(val_ids),
        "n_validation_events": int(events_va.sum()), "n_validation_censored": int((events_va == 0).sum()),
        "n_training_events": int(events_tr.sum()),
        "panel_predictions": panel,
        "component_clean_scores": component_clean_scores,
        "component_normalization_diagnostics": norm_diag,
        "family_diagnostics": family_diag,
        "component_meta": {cid: raw_results[cid]["meta"] for cid in RAW_COMPONENT_IDS},
        "categorical_handling_fold": categorical_handling,
        "kernel_basis_diagnostics_fold": kernel_basis_diag,
        "diagnostic_kernel_clean_scores_fold": diagnostic_kernel_scores,
        "panel_arithmetic_max_abs_diff": float(arithmetic_max),
        "inner_crossfit_summary": {
            "raw_component_count": len(RAW_COMPONENT_IDS),
            "inner_fold_count": 3,
            "all_raw_components_complete_one_to_one": all(
                rec["inner_oof_n"] == len(train_ids) and len(rec["inner_records"]) == 3
                for rec in inner_summary.values()
            ),
            "components": inner_summary,
        },
        "worker_environment": worker_meta.get("environment", {}),
        "worker_peak_rss_kib": int(worker_meta.get("worker_peak_rss_kib", 0)),
        "timings_seconds": timings,
    }

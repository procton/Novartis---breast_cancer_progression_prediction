"""M31B component fitting, preprocessing, inner cross-fitting and fold assembly."""

from __future__ import annotations

import hashlib
import json
import time
from typing import Any, Mapping, Sequence

import numpy as np
import pandas as pd
from scipy.stats import spearmanr

from novartis_pfs.m21.categorical import RareCategoricalEncoder
from novartis_pfs.m21.common import StandardizedAppendedBlock
from novartis_pfs.m21_1.math_core import build_projection_transform
from novartis_pfs.m28.reference import inner_folds_for_key
from novartis_pfs.m30.rmst import target_matrix
from novartis_pfs.modeling.cox_numpy import fit_ridge_cox_numpy
from novartis_pfs.modeling.m6_models import fit_pairwise_ranking_linear, fit_xgboost_aft_model
from novartis_pfs.modeling.models import fit_xgboost_cox_model
from novartis_pfs.modeling.preprocessing_m5 import M5ClinicalPreprocessor, M5PreprocessingConfig
from novartis_pfs.modeling.types import SurvivalTargets

from .config import PANEL_IDS, STRESS_STATES
from .features import M31BFeatureError, RepresentationStore, validate_no_prohibited
from .normalization import (
    ContinuousReferenceNormalizer,
    StepReferenceNormalizer,
    apply_risk_alignment,
    train_risk_alignment,
)
from .worker_client import M31BWorkerError, run_worker_job
from novartis_pfs.validation.metric import fold_registry_concordance


class M31BFoldError(RuntimeError):
    """Invalid M31B component fit, preprocessing, cross-fit or panel assembly."""


def _sha_text(s: str) -> str:
    return hashlib.sha256(s.encode("utf-8")).hexdigest()


def _array_sha(arr: np.ndarray) -> str:
    return hashlib.sha256(np.ascontiguousarray(np.asarray(arr, dtype="<f8")).tobytes()).hexdigest()


def _score(events: np.ndarray, times: np.ndarray, pred: np.ndarray) -> float:
    arr = np.asarray(pred, dtype=float).reshape(-1)
    if len(arr) != len(events) or not bool(np.isfinite(arr).all()):
        raise M31BFoldError("Invalid fold score prediction")
    return float(fold_registry_concordance(times, arr, events).c_index)


def _safe_spearman(a: np.ndarray, b: np.ndarray) -> float | None:
    aa = np.asarray(a, dtype=float)
    bb = np.asarray(b, dtype=float)
    if len(aa) < 2 or float(np.std(aa)) == 0.0 or float(np.std(bb)) == 0.0:
        return None
    v = float(spearmanr(aa, bb).statistic)
    return v if np.isfinite(v) else None


def _inner_index_splits(context: Any, key: tuple[int, int], train_ids: Sequence[str]) -> list[dict[str, Any]]:
    pos = {str(p): i for i, p in enumerate(train_ids)}
    inner = inner_folds_for_key(context.m28, key)
    out = []
    full_set = {str(p) for p in train_ids}
    for item in inner:
        itr = [str(p) for p in item["train_ids"]]
        iva = [str(p) for p in item["val_ids"]]
        if set(itr) & set(iva) or set(itr) | set(iva) != full_set:
            raise M31BFoldError(f"Inner split invalid at {key}:{item['inner_fold']}")
        out.append({
            "inner_fold": int(item["inner_fold"]),
            "train_index": [pos[p] for p in itr],
            "val_index": [pos[p] for p in iva],
        })
    if len(out) != 3:
        raise M31BFoldError(f"Expected 3 frozen inner folds at {key}")
    return out


class MainPreprocCache:
    """Training-only M5 preprocessing cache per representation and split."""

    def __init__(self, store: RepresentationStore) -> None:
        self.store = store
        self._cache: dict[tuple[str, Any], dict[str, Any]] = {}

    def _pre(self, rep: str) -> M5ClinicalPreprocessor:
        schema = self.store.schema(rep)
        return M5ClinicalPreprocessor(
            dict(schema["kinds"]), list(schema["columns"]),
            config=M5PreprocessingConfig(
                policy="clinical_value_focused", min_raw_support=5, min_encoded_support=5,
                constant_tolerance=1e-12, scale=True, winsorize_quantiles=None,
            ),
            feature_blocks=dict(schema["blocks"]),
            acquisition_sensitive_raw_features=[], acquisition_restricted=True,
        )

    def get_outer(self, rep: str, train_rows: np.ndarray, val_arrays_by_sid: Mapping[str, np.ndarray]) -> dict[str, Any]:
        key = (rep, "outer")
        if key in self._cache:
            return self._cache[key]
        cols = self.store.representation_columns(rep)
        t0 = time.perf_counter()
        pre = self._pre(rep)
        train_df = self.store.frame_from_rows(rep, train_rows)
        pre.fit(train_df)
        X_train = pre.transform(train_df).reset_index(drop=True)
        queries = {}
        for sid, arr in val_arrays_by_sid.items():
            queries[sid] = pre.transform(self.store.frame_from_rows(rep, arr)).reset_index(drop=True)
        rec = {
            "pre": pre, "X_train": X_train, "queries": queries,
            "encoded_feature_count": int(X_train.shape[1]),
            "raw_feature_count": len(cols),
            "preprocessor_fingerprint": _sha_text(json.dumps(pre.describe(), sort_keys=True, separators=(",", ":"))),
            "fit_transform_seconds": float(time.perf_counter() - t0),
        }
        self._cache[key] = rec
        return rec

    def get_inner(self, rep: str, inner_fold: int, train_rows: np.ndarray, val_rows: np.ndarray) -> dict[str, Any]:
        key = (rep, ("inner", int(inner_fold)))
        if key in self._cache:
            return self._cache[key]
        cols = self.store.representation_columns(rep)
        t0 = time.perf_counter()
        pre = self._pre(rep)
        train_df = self.store.frame_from_rows(rep, train_rows)
        pre.fit(train_df)
        X_train = pre.transform(train_df).reset_index(drop=True)
        X_val = pre.transform(self.store.frame_from_rows(rep, val_rows)).reset_index(drop=True)
        rec = {
            "pre": pre, "X_train": X_train, "X_val": X_val,
            "encoded_feature_count": int(X_train.shape[1]),
            "raw_feature_count": len(cols),
            "preprocessor_fingerprint": _sha_text(json.dumps(pre.describe(), sort_keys=True, separators=(",", ":"))),
            "fit_transform_seconds": float(time.perf_counter() - t0),
        }
        self._cache[key] = rec
        return rec


def _fit_model(kind: str, params: Mapping[str, Any], X_train: pd.DataFrame, targets: SurvivalTargets,
               *, model_id: str) -> Any:
    if kind == "xgboost_aft":
        return fit_xgboost_aft_model(
            X_train, targets, model_id=model_id, config_id=model_id + "_fixed",
            params=dict(params), offset_days=99.0,
        )
    if kind == "xgboost_cox":
        return fit_xgboost_cox_model(
            X_train, targets, model_id=model_id, config_id=model_id + "_fixed", params=dict(params),
        )
    if kind == "ridge_cox":
        return fit_ridge_cox_numpy(
            X_train, targets, model_id=model_id, config_id=model_id + "_fixed",
            penalizer=float(params["penalizer"]), l1_ratio=0.0,
        )
    raise M31BFoldError(f"Unsupported main model kind: {kind}")


def _predict_model(kind: str, model: Any, X: pd.DataFrame) -> np.ndarray:
    if kind in ("xgboost_aft", "xgboost_cox", "ridge_cox"):
        out = np.asarray(model.predict(X), dtype=float).reshape(-1)
        if len(out) != len(X) or not bool(np.isfinite(out).all()):
            raise M31BFoldError(f"Non-finite prediction for {kind}")
        return out
    raise M31BFoldError(f"Unsupported main predict kind: {kind}")


def _fit_projected_pairwise(
    X_train: pd.DataFrame,
    targets: SurvivalTargets,
    *,
    l2: float,
    max_iter: int,
    model_id: str,
    categorical_train: pd.DataFrame,
) -> tuple[Any, np.ndarray, dict[str, Any]]:
    X_arr = X_train.to_numpy(dtype=np.float64)
    rare = RareCategoricalEncoder(support_min=20, field_names=tuple(str(c) for c in categorical_train.columns)).fit(categorical_train)
    rare_df = rare.transform(categorical_train)
    scaler = StandardizedAppendedBlock().fit(rare_df)
    Z = scaler.transform(rare_df).reset_index(drop=True).to_numpy(dtype=np.float64)
    projection, proj_stats = build_projection_transform(
        X_arr, Z, rank_abs_tol=1e-10, rank_rel_tol=1e-10, near_thresholds=(0.95, 0.999, 0.9999)
    )
    B = np.asarray(projection.B, dtype=np.float64)
    if B.ndim != 2 or B.shape[0] != X_arr.shape[1]:
        raise M31BFoldError(f"Invalid projection matrix shape: {B.shape}")
    design_names = [str(c) for c in X_train.columns] + [
        f"x_projected_geometry_{j:02d}" for j in range(B.shape[1])
    ]
    D_train = np.concatenate([X_arr, X_arr @ B], axis=1)
    model = fit_pairwise_ranking_linear(
        pd.DataFrame(D_train, columns=design_names), targets,
        model_id=model_id, config_id=model_id + "_fixed", l2=float(l2), max_iter=int(max_iter),
    )
    if model.diagnostics.get("convergence_status") != "converged":
        raise M31BFoldError(f"Projected pairwise model did not converge: {model_id}")
    meta = {
        "encoded_feature_count": int(X_arr.shape[1]),
        "design_feature_count": int(D_train.shape[1]),
        "projection_shape": [int(B.shape[0]), int(B.shape[1])],
        "projection_sha256": _array_sha(B),
        "coefficient_sha256": _array_sha(model.coef_.to_numpy()),
        "preprocessing_design_sha256": _array_sha(D_train),
        "iterations": int(model.diagnostics.get("iterations", 0)),
    }
    return model, B, meta


def _pairwise_predict(model: Any, B: np.ndarray, X: pd.DataFrame) -> np.ndarray:
    X_arr = X.to_numpy(dtype=np.float64)
    if X_arr.shape[1] != B.shape[0] or not bool(np.isfinite(X_arr).all()):
        raise M31BFoldError("Pairwise prediction feature shape/finite mismatch")
    D = np.concatenate([X_arr, X_arr @ B], axis=1)
    coef = np.asarray(model.coef_.to_numpy(), dtype=float).reshape(-1)
    if D.shape[1] != len(coef):
        raise M31BFoldError("Pairwise design width mismatch")
    out = D @ coef
    if len(out) != len(X) or not bool(np.isfinite(out).all()):
        raise M31BFoldError("Non-finite pairwise prediction")
    return out.astype(float)


def fit_main_component(
    *,
    comp: Mapping[str, Any],
    store: RepresentationStore,
    context: Any,
    key: tuple[int, int],
    outer_train_ids: Sequence[str],
    val_ids: Sequence[str],
    inner_splits: Sequence[Mapping[str, Any]],
    outer_train_rows: np.ndarray,
    scenarios_by_sid: Mapping[str, np.ndarray],
    targets_outer: SurvivalTargets,
    proc_cache: MainPreprocCache,
) -> dict[str, Any]:
    cid = str(comp["component_id"])
    rep = str(comp["representation"])
    kind = str(comp["model_kind"])
    params = dict(comp["params"])
    n_train = len(outer_train_ids)
    oof = np.full(n_train, np.nan, dtype=float)
    seen = np.zeros(n_train, dtype=int)
    inner_records = []
    fit_secs = 0.0
    pred_secs = 0.0
    prep_secs = 0.0
    mode = params.get("categorical_mode", "neutral")
    cat_mode = "treatment" if mode == "treatment" else "neutral"
    if kind not in ("xgboost_aft", "xgboost_cox", "ridge_cox", "projected_pairwise"):
        raise M31BFoldError(f"Main component kind mismatch: {cid}:{kind}")
    for sp in inner_splits:
        ifold = int(sp["inner_fold"])
        itr = np.asarray(sp["train_index"], dtype=int)
        iva = np.asarray(sp["val_index"], dtype=int)
        prep = proc_cache.get_inner(rep, ifold, outer_train_rows[itr], outer_train_rows[iva])
        prep_secs += float(prep["fit_transform_seconds"])
        t_sub_train_ids = [str(outer_train_ids[i]) for i in itr]
        t_sub_events = targets_outer.event[itr]
        t_sub_times = targets_outer.time[itr]
        t_sub = SurvivalTargets(event=np.asarray(t_sub_events, dtype=int), time=np.asarray(t_sub_times, dtype=float))
        if kind == "projected_pairwise":
            cat_train = store.categorical_frame("clean", t_sub_train_ids, mode=cat_mode)
            t0 = time.perf_counter()
            model, B, meta = _fit_projected_pairwise(
                prep["X_train"], t_sub, l2=float(params["l2"]), max_iter=int(params["max_iter"]),
                model_id=f"{cid}_{key[0]}_{key[1]}_inner{ifold}", categorical_train=cat_train,
            )
            fit_secs += time.perf_counter() - t0
            t0 = time.perf_counter()
            raw_tr = _pairwise_predict(model, B, prep["X_train"])
            raw_va = _pairwise_predict(model, B, prep["X_val"])
            pred_secs += time.perf_counter() - t0
        else:
            t0 = time.perf_counter()
            model = _fit_model(kind, params, prep["X_train"], t_sub, model_id=f"{cid}_{key[0]}_{key[1]}_inner{ifold}")
            fit_secs += time.perf_counter() - t0
            t0 = time.perf_counter()
            raw_tr = _predict_model(kind, model, prep["X_train"])
            raw_va = _predict_model(kind, model, prep["X_val"])
            pred_secs += time.perf_counter() - t0
        stats = train_risk_alignment(raw_tr)
        aligned_va = apply_risk_alignment(raw_va, stats)
        if bool(seen[iva].any()):
            raise M31BFoldError(f"Duplicate inner OOF assignment {cid}:{ifold}")
        oof[iva] = aligned_va
        seen[iva] += 1
        inner_records.append({
            "inner_fold": ifold, "n_inner_train": int(len(itr)), "n_inner_validation": int(len(iva)),
            "encoded_feature_count": int(prep["encoded_feature_count"]),
            "preprocessor_fingerprint": prep["preprocessor_fingerprint"],
            "alignment_mean": float(stats["mean"]), "alignment_sd": float(stats["sd_ddof0"]),
            "raw_risk_sd_ddof0": float(stats["sd_ddof0"]),
        })
    if not bool(np.isfinite(oof).all()) or not bool((seen == 1).all()):
        raise M31BFoldError(f"Incomplete inner OOF coverage: {cid}")
    # Outer fit.
    prep_outer = proc_cache.get_outer(
        rep, outer_train_rows[::1], scenarios_by_sid
    )
    prep_secs += float(prep_outer["fit_transform_seconds"])
    if kind == "projected_pairwise":
        cat_train = store.categorical_frame("clean", list(outer_train_ids), mode=cat_mode)
        t0 = time.perf_counter()
        model_outer, B_outer, meta_outer = _fit_projected_pairwise(
            prep_outer["X_train"], targets_outer, l2=float(params["l2"]), max_iter=int(params["max_iter"]),
            model_id=f"{cid}_{key[0]}_{key[1]}_outer", categorical_train=cat_train,
        )
        fit_secs += time.perf_counter() - t0
        t0 = time.perf_counter()
        raw_train = _pairwise_predict(model_outer, B_outer, prep_outer["X_train"])
        pred_secs += time.perf_counter() - t0
    else:
        t0 = time.perf_counter()
        model_outer = _fit_model(kind, params, prep_outer["X_train"], targets_outer, model_id=f"{cid}_{key[0]}_{key[1]}_outer")
        fit_secs += time.perf_counter() - t0
        t0 = time.perf_counter()
        raw_train = _predict_model(kind, model_outer, prep_outer["X_train"])
        pred_secs += time.perf_counter() - t0
        meta_outer = {"encoded_feature_count": int(prep_outer["encoded_feature_count"])}
    stats_outer = train_risk_alignment(raw_train)
    outer_aligned = {}
    for sid in STRESS_STATES:
        t0 = time.perf_counter()
        if kind == "projected_pairwise":
            raw_q = _pairwise_predict(model_outer, B_outer, prep_outer["queries"][sid])
        else:
            raw_q = _predict_model(kind, model_outer, prep_outer["queries"][sid])
        pred_secs += time.perf_counter() - t0
        outer_aligned[sid] = apply_risk_alignment(raw_q, stats_outer)
    meta = {
        "component_id": cid, "representation": rep, "model_kind": kind,
        "encoded_feature_count": int(prep_outer["encoded_feature_count"]),
        "raw_feature_count": int(prep_outer["raw_feature_count"]),
        "preprocessor_fingerprint": prep_outer["preprocessor_fingerprint"],
        "outer_alignment_mean": float(stats_outer["mean"]),
        "outer_alignment_sd_ddof0": float(stats_outer["sd_ddof0"]),
        "inner_records": inner_records,
        "inner_oof_coverage_count": int((seen == 1).sum()),
        "inner_oof_n": int(n_train),
        "inner_oof_sha256": _array_sha(oof),
        "outer_meta": meta_outer,
        "timing_seconds": {"fit": fit_secs, "predict": pred_secs, "preprocess": prep_secs},
    }
    return {"inner_oof": oof, "outer_aligned": outer_aligned, "meta": meta}


def normalize_component(
    inner_oof: np.ndarray,
    outer_aligned: Mapping[str, np.ndarray],
) -> dict[str, Any]:
    cont = ContinuousReferenceNormalizer.fit(inner_oof)
    step = StepReferenceNormalizer.fit(inner_oof)
    if not np.array_equal(cont.sorted_reference, step.sorted_reference):
        raise M31BFoldError("Continuous and step references differ")
    if not cont.knot_ordering_ok():
        raise M31BFoldError("Continuous reference knot ordering failure")
    norm: dict[str, Any] = {"continuous": {}, "step": {}}
    for sid in STRESS_STATES:
        arr = np.asarray(outer_aligned[sid], dtype=float)
        norm["continuous"][sid] = cont.transform(arr)
        norm["step"][sid] = step.transform(arr)
    return {
        "normalized": norm,
        "meta": {
            "continuous_metadata": cont.metadata(),
            "step_metadata": step.metadata(),
            "reference_sorted_sha256": _array_sha(cont.sorted_reference),
            "reference_identical_continuous_step": True,
            "tied_fraction_reference": float(cont.tied_fraction),
            "unique_knot_count": int(cont.unique_knot_count),
            "reference_size": int(cont.reference_size),
            "knot_ordering_ok": bool(cont.knot_ordering_ok()),
        },
    }


def run_worker_for_fold(
    *,
    repo_root: str,
    job_dir: str,
    store: RepresentationStore,
    worker_components: Sequence[Mapping[str, Any]],
    outer_train_ids: Sequence[str],
    val_ids: Sequence[str],
    inner_splits: Sequence[Mapping[str, Any]],
    context: Any,
    train_global_idx: np.ndarray,
    val_global_idx: np.ndarray,
) -> tuple[dict[str, Any], dict[str, np.ndarray]]:
    if not worker_components:
        return {}, {}
    reps = sorted({str(c["representation"]) for c in worker_components})
    arrays: dict[str, np.ndarray] = {}
    schema_by_rep = {}
    for rep in reps:
        full = store.build_rep_arrays(rep)
        arrays[f"{rep}__outer_train"] = full["clean"][train_global_idx]
        for sid in STRESS_STATES:
            arrays[f"{rep}__{sid}"] = full[sid][val_global_idx]
        schema_by_rep[rep] = store.schema(rep)
    arrays["outer_train_events"] = np.asarray([context.dev_target_lookup[p][0] for p in outer_train_ids], dtype=float)
    arrays["outer_train_times"] = np.asarray([context.dev_target_lookup[p][1] for p in outer_train_ids], dtype=float)
    request = {
        "schema_version": "m31b-worker-request-v1",
        "components": [dict(c) for c in worker_components],
        "schema_by_rep": schema_by_rep,
        "inner_splits": [dict(s) for s in inner_splits],
        "scenario_names": list(STRESS_STATES),
        "n_outer_train": len(outer_train_ids),
        "n_validation": len(val_ids),
    }
    return run_worker_job(repo_root=repo_root, job_dir=job_dir, request=request, arrays=arrays)


def assemble_panel_and_diagnostics(
    *,
    context: Any,
    key: tuple[int, int],
    panel_ids: Sequence[str],
    component_norm: Mapping[str, Mapping[str, Any]],
    outer_aligned: Mapping[str, Mapping[str, np.ndarray]],
    component_metas: Mapping[str, Mapping[str, Any]],
    aggregation: Mapping[str, Mapping[str, float]],
    normalization_modes: Mapping[str, str],
    reference_predictions: Mapping[str, Mapping[str, np.ndarray]],
    val_ids: Sequence[str],
) -> dict[str, Any]:
    events = np.asarray([context.dev_target_lookup[p][0] for p in val_ids], dtype=int)
    times = np.asarray([context.dev_target_lookup[p][1] for p in val_ids], dtype=float)
    panel: dict[str, dict[str, np.ndarray]] = {sid: {} for sid in STRESS_STATES}
    for sid in STRESS_STATES:
        for ref in ("REF_K05_P3", "REF_K06"):
            arr = np.asarray(reference_predictions[ref][sid], dtype=float)
            if len(arr) != len(val_ids) or not bool(np.isfinite(arr).all()):
                raise M31BFoldError(f"Invalid reference prediction {ref}:{sid}:{key}")
            panel[sid][ref] = arr
        for rid in panel_ids:
            if rid in ("REF_K05_P3", "REF_K06"):
                continue
            weights = aggregation.get(rid)
            if not weights:
                raise M31BFoldError(f"Missing aggregation weights: {rid}")
            if abs(sum(float(v) for v in weights.values()) - 1.0) > 1e-12:
                raise M31BFoldError(f"Aggregation weights do not sum to one: {rid}")
            mode = normalization_modes[rid]
            out = np.zeros(len(val_ids), dtype=float)
            for cid, w in weights.items():
                if cid not in component_norm:
                    raise M31BFoldError(f"Missing normalized component {cid} for {rid}")
                arr = component_norm[cid]["normalized"][mode][sid]
                if len(arr) != len(val_ids) or not bool(np.isfinite(arr).all()):
                    raise M31BFoldError(f"Invalid component prediction {cid}:{sid}")
                out += float(w) * arr
            if len(out) != len(val_ids) or not bool(np.isfinite(out).all()):
                raise M31BFoldError(f"Invalid panel prediction {rid}:{sid}:{key}")
            panel[sid][rid] = out
    # Component clean scores and normalization diagnostics.
    component_clean_scores: dict[str, dict[str, float]] = {}
    component_norm_diag: dict[str, Any] = {}
    for cid, norm_rec in component_norm.items():
        clean_cont = norm_rec["normalized"]["continuous"]["clean"]
        clean_step = norm_rec["normalized"]["step"]["clean"]
        out_cont = outer_aligned[cid]["clean"]
        component_clean_scores[cid] = {
            "continuous": _score(events, times, clean_cont),
            "step": _score(events, times, clean_step),
        }
        component_norm_diag[cid] = {
            **norm_rec["meta"],
            "continuous_vs_step_clean_spearman": _safe_spearman(clean_cont, clean_step),
            "continuous_vs_step_clean_max_abs_diff": float(np.max(np.abs(clean_cont - clean_step))),
            "continuous_vs_step_clean_mean_abs_diff": float(np.mean(np.abs(clean_cont - clean_step))),
            "outer_aligned_clean_spearman_vs_continuous": _safe_spearman(out_cont, clean_cont),
            "outer_aligned_clean_sha256": _array_sha(out_cont),
        }
    # Family diagnostics for core branches using their given normalization mode.
    family_defs = {
        "R1_REGISTRY_RICH_NEUTRAL": ("continuous", "R1_"),
        "R2_REGISTRY_RICH_TREATMENT": ("continuous", "R2_"),
        "T1_TRIAL_PORTABLE_NEUTRAL": ("continuous", "T1_"),
        "T2_TRIAL_PORTABLE_TREATMENT": ("continuous", "T2_"),
        "C1_INDEPENDENT_CONTINUOUS": ("continuous", None),
    }
    family_diag: dict[str, Any] = {}
    for row, (mode, prefix) in family_defs.items():
        weights = {cid: float(w) for cid, w in aggregation[row].items()}
        families: dict[str, list[str]] = {}
        for comp_spec in []:
            pass
        # Derive family memberships from fixed names/prefixes.
        if prefix is not None:
            for cid in weights:
                if cid.endswith("_AFT") or cid.endswith("_COX"):
                    fam = "R_A" if prefix == "R1_" or prefix == "R2_" else "T_A"
                elif "_RIDGE_" in cid or "_PAIRWISE_" in cid:
                    fam = "R_B" if prefix in ("R1_", "R2_") else "T_B"
                elif "_ET_" in cid:
                    fam = "R_C"
                elif "_RMST_" in cid:
                    fam = "R_D" if prefix in ("R1_", "R2_") else "T_C"
                else:
                    raise M31BFoldError(f"Unknown family for {cid}")
                families.setdefault(fam, []).append(cid)
        else:
            families = {
                "C_A": ["R1_AFT", "R2_AFT", "R1_COX"],
                "C_B": ["R1_RIDGE_EXT", "C1_PAIRWISE_P3_NEUTRAL"],
                "C_C": ["R1_ET_EXT"],
                "C_D": [c for c in weights if c.startswith("R1_RMST_")],
            }
        fam_scores = {}
        for fam, members in families.items():
            arr = np.mean([component_norm[c]["normalized"][mode]["clean"] for c in members], axis=0)
            fam_scores[fam] = _score(events, times, arr)
        lofo_scores = {}
        for fam, members in families.items():
            rem = [c for c in weights if c not in set(members)]
            if not rem:
                lofo_scores[fam] = None
                continue
            wsum = sum(weights[c] for c in rem)
            arr = sum((weights[c] / wsum) * component_norm[c]["normalized"][mode]["clean"] for c in rem)
            lofo_scores[fam] = _score(events, times, arr)
        fam_scores["full_reweighted"] = _score(events, times, panel["clean"][row])
        family_diag[row] = {
            "normalization_mode": mode,
            "family_clean_scores": fam_scores,
            "leave_one_family_out_clean_scores": lofo_scores,
        }
    return {
        "panel_predictions": panel,
        "component_clean_scores": component_clean_scores,
        "component_normalization_diagnostics": component_norm_diag,
        "family_diagnostics": family_diag,
        "fold_diagnostics": {
            "component_meta": component_metas,
            "panel_row_weights": {r: dict(aggregation[r]) for r in panel_ids if r in aggregation},
            "normalization_modes": {r: normalization_modes[r] for r in panel_ids if r in normalization_modes},
        },
    }


def compute_fold(
    *,
    context: Any,
    store: RepresentationStore,
    key: tuple[int, int],
    config: Mapping[str, Any],
    repo_root: str,
    job_dir: str,
    reference_predictions: Mapping[str, Mapping[str, np.ndarray]],
) -> dict[str, Any]:
    t0 = time.perf_counter()
    meta = context.fold_index[key]
    train_ids = [str(p) for p in meta["train_ids"]]
    val_ids = [str(p) for p in meta["val_ids"]]
    if set(train_ids) & set(val_ids) or set(train_ids) & set(context.confirm_ids) or set(val_ids) & set(context.confirm_ids):
        raise M31BFoldError(f"Fold isolation failure at {key}")
    dev_index = {str(p): i for i, p in enumerate(context.dev_ids)}
    train_global = np.asarray([dev_index[p] for p in train_ids], dtype=int)
    val_global = np.asarray([dev_index[p] for p in val_ids], dtype=int)
    events_tr = np.asarray([context.dev_target_lookup[p][0] for p in train_ids], dtype=int)
    times_tr = np.asarray([context.dev_target_lookup[p][1] for p in train_ids], dtype=float)
    events_va = np.asarray([context.dev_target_lookup[p][0] for p in val_ids], dtype=int)
    times_va = np.asarray([context.dev_target_lookup[p][1] for p in val_ids], dtype=float)
    targets_outer = SurvivalTargets(event=events_tr, time=times_tr)
    inner_splits = _inner_index_splits(context, key, train_ids)
    comps = list(config["components"])
    worker_comps = [c for c in comps if bool(c.get("worker"))]
    main_comps = [c for c in comps if not bool(c.get("worker"))]
    # Worker batch (sklearn features).
    t_worker = time.perf_counter()
    worker_meta, worker_arrays = run_worker_for_fold(
        repo_root=repo_root, job_dir=job_dir, store=store,
        worker_components=worker_comps, outer_train_ids=train_ids, val_ids=val_ids,
        inner_splits=inner_splits, context=context,
        train_global_idx=train_global, val_global_idx=val_global,
    )
    worker_seconds = float(time.perf_counter() - t_worker)
    # Main-side components grouped by representation to limit memory.
    proc_cache = MainPreprocCache(store)
    component_raw: dict[str, dict[str, Any]] = {}
    main_fit_seconds = 0.0
    # Process main components grouped by rep; pre-cache rep slices per group lazily.
    by_rep: dict[str, list[Mapping[str, Any]]] = {}
    for c in main_comps:
        by_rep.setdefault(str(c["representation"]), []).append(c)
    for rep, group in by_rep.items():
        full = store.build_rep_arrays(rep)
        outer_train_rows = full["clean"][train_global]
        scenarios_by_sid = {sid: full[sid][val_global] for sid in STRESS_STATES}
        for c in group:
            t_c = time.perf_counter()
            res = fit_main_component(
                comp=c, store=store, context=context, key=key,
                outer_train_ids=train_ids, val_ids=val_ids, inner_splits=inner_splits,
                outer_train_rows=outer_train_rows, scenarios_by_sid=scenarios_by_sid,
                targets_outer=targets_outer, proc_cache=proc_cache,
            )
            component_raw[str(c["component_id"])] = res
            main_fit_seconds += float(time.perf_counter() - t_c)
    # Worker outputs into same structure.
    for c in worker_comps:
        cid = str(c["component_id"])
        oof = np.asarray(worker_arrays[f"{cid}__inner_oof"], dtype=float)
        outer_aligned = {sid: np.asarray(worker_arrays[f"{cid}__{sid}__outer_aligned"], dtype=float) for sid in STRESS_STATES}
        component_raw[cid] = {
            "inner_oof": oof,
            "outer_aligned": outer_aligned,
            "meta": dict(worker_meta["components"][cid]),
        }
    if set(component_raw) != {str(c["component_id"]) for c in comps}:
        raise M31BFoldError("Component coverage mismatch after fitting")
    # Normalization for each component (continuous and step from same inner OOF).
    t_norm = time.perf_counter()
    component_norm: dict[str, dict[str, Any]] = {}
    outer_aligned_all: dict[str, dict[str, np.ndarray]] = {}
    component_metas: dict[str, dict[str, Any]] = {}
    for c in comps:
        cid = str(c["component_id"])
        inner_oof = np.asarray(component_raw[cid]["inner_oof"], dtype=float)
        outer_aligned = component_raw[cid]["outer_aligned"]
        norm = normalize_component(inner_oof, outer_aligned)
        component_norm[cid] = norm
        outer_aligned_all[cid] = outer_aligned
        component_metas[cid] = {
            "component_id": cid,
            "representation": str(c["representation"]),
            "model_kind": str(c["model_kind"]),
            "family": str(c.get("family", "")),
            "worker": bool(c.get("worker", False)),
            "inner_oof_n": int(len(inner_oof)),
            "inner_oof_sha256": _array_sha(inner_oof),
            "outer_aligned_clean_sha256": _array_sha(outer_aligned["clean"]),
            "normalization_reference_sha256": norm["meta"]["reference_sorted_sha256"],
            "tied_fraction_reference": norm["meta"]["tied_fraction_reference"],
            "unique_knot_count": norm["meta"]["unique_knot_count"],
            "model_meta": dict(component_raw[cid]["meta"]),
        }
    normalization_seconds = float(time.perf_counter() - t_norm)
    # Reference predictions from checksum-verified M30 checkpoints passed explicitly.
    ref_predictions = {}
    for ref in ("REF_K05_P3", "REF_K06"):
        ref_predictions[ref] = {}
        for sid in STRESS_STATES:
            arr = np.asarray(reference_predictions[ref][sid], dtype=float)
            if len(arr) != len(val_ids) or not bool(np.isfinite(arr).all()):
                raise M31BFoldError(f"Reference prediction invalid {ref}:{sid}:{key}")
            ref_predictions[ref][sid] = arr
    t_panel = time.perf_counter()
    assembled = assemble_panel_and_diagnostics(
        context=context, key=key, panel_ids=PANEL_IDS,
        component_norm=component_norm, outer_aligned=outer_aligned_all,
        component_metas=component_metas,
        aggregation=config["candidate_aggregation"],
        normalization_modes=config["normalization_modes"],
        reference_predictions=ref_predictions, val_ids=val_ids,
    )
    panel_seconds = float(time.perf_counter() - t_panel)
    # Panel arithmetic verification: recompute candidate rows vs stored.
    arithmetic_max = 0.0
    for sid in STRESS_STATES:
        for rid in PANEL_IDS:
            if rid in ("REF_K05_P3", "REF_K06"):
                continue
            mode = config["normalization_modes"][rid]
            w = config["candidate_aggregation"][rid]
            rec = np.zeros(len(val_ids), dtype=float)
            for cid, wt in w.items():
                rec += float(wt) * component_norm[cid]["normalized"][mode][sid]
            arithmetic_max = max(arithmetic_max, float(np.max(np.abs(rec - assembled["panel_predictions"][sid][rid]))))
    if arithmetic_max > 1e-12:
        raise M31BFoldError(f"Panel arithmetic mismatch: {arithmetic_max}")
    timings = {
        "worker_wall_seconds": worker_seconds,
        "main_component_total_seconds": main_fit_seconds,
        "normalization_seconds": normalization_seconds,
        "panel_assembly_seconds": panel_seconds,
        "total_fold_seconds": float(time.perf_counter() - t0),
        "worker_internal_seconds": float(worker_meta.get("worker_internal_wall_seconds", 0.0)),
        "worker_timings_seconds": dict(worker_meta.get("timings_seconds", {})),
    }
    return {
        "fold_key": f"{int(key[0])}:{int(key[1])}",
        "repeat_seed": int(key[0]),
        "outer_fold": int(key[1]),
        "repeat_index": int(meta.get("repeat_index", 0)),
        "split_fingerprint": str(meta["expected"]["fingerprint"]),
        "n_train": len(train_ids),
        "n_validation": len(val_ids),
        "n_validation_events": int(events_va.sum()),
        "n_validation_censored": int((events_va == 0).sum()),
        "n_training_events": int(events_tr.sum()),
        "panel_predictions": assembled["panel_predictions"],
        "component_clean_scores": assembled["component_clean_scores"],
        "component_normalization_diagnostics": assembled["component_normalization_diagnostics"],
        "family_diagnostics": assembled["family_diagnostics"],
        "component_meta": component_metas,
        "panel_arithmetic_max_abs_diff": float(arithmetic_max),
        "inner_crossfit_summary": {
            "component_count": len(comps),
            "inner_fold_count": 3,
            "all_components_complete_one_to_one": True,
            "components": {
                cid: {
                    "inner_oof_n": int(m["inner_oof_n"]),
                    "inner_oof_sha256": m["inner_oof_sha256"],
                    "inner_records": m["model_meta"].get("inner_records", []),
                }
                for cid, m in component_metas.items()
            },
        },
        "timings_seconds": timings,
        "worker_environment": worker_meta.get("environment", {}),
        "worker_peak_rss_kib": int(worker_meta.get("worker_peak_rss_kib", 0)),
        "private_local_checkpoint_only": True,
        "aggregate_only_no_patient_identifiers": False,
    }

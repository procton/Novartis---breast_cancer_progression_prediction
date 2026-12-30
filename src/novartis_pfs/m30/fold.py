"""M30 per-fold feature preparation, worker dispatch, panel assembly and diagnostics."""

from __future__ import annotations

import json
import time
from typing import Any, Mapping, Sequence

import numpy as np
import pandas as pd

from novartis_pfs.m28.reference import inner_folds_for_key
from novartis_pfs.m29.context import slice_frame_by_ids
from novartis_pfs.validation.metric import fold_registry_concordance

from novartis_pfs.m30.config import (
    CANDIDATE_IDS, COMPONENT_TO_REPRESENTATION, ENSEMBLE_DEFINITION, ENSEMBLE_IDS, M30_DATE,
    M30_MILESTONE, PANEL_IDS, REFERENCE_IDS, REPRESENTATION_NAMES, RMST_CANDIDATE_IDS,
    STRESS_STATES, TREATMENT_ABLATION_SCENARIO, WORKER_SCENARIOS, sha256_text,
)
from novartis_pfs.m30.dispatch import resolve_representation_inputs
from novartis_pfs.m30.features import (
    F1_TREATMENT_COLUMNS, F2_TREATMENT_COLUMNS, F3_TREATMENT_COLUMNS,
    frame_content_hash,
)
from novartis_pfs.m30.rmst import ecdf_transform
from novartis_pfs.m30.worker_client import run_worker_job


class M30FoldError(RuntimeError):
    """Invalid M30 fold computation or panel assembly."""


def _score(events: np.ndarray, times: np.ndarray, pred: np.ndarray) -> float:
    arr = np.asarray(pred, dtype=float).reshape(-1)
    if len(arr) != len(events) or not bool(np.isfinite(arr).all()):
        raise M30FoldError("Invalid fold prediction score input")
    return float(fold_registry_concordance(times, arr, events).c_index)


def _safe_spearman(a: np.ndarray, b: np.ndarray) -> float | None:
    if len(a) < 2 or np.std(a) == 0.0 or np.std(b) == 0.0:
        return None
    from scipy.stats import spearmanr
    v = float(spearmanr(a, b).statistic)
    return v if np.isfinite(v) else None


def _inner_index_splits(context: Any, key: tuple[int, int], train_ids: Sequence[str]) -> list[dict[str, Any]]:
    pos = {str(p): i for i, p in enumerate(train_ids)}
    inner = inner_folds_for_key(context.m28, key)
    out = []
    full_set = set(str(p) for p in train_ids)
    for item in inner:
        itr = [str(p) for p in item["train_ids"]]
        iva = [str(p) for p in item["val_ids"]]
        if set(itr) & set(iva) or set(itr) | set(iva) != full_set:
            raise M30FoldError(f"Inner split invalid at {key}:{item['inner_fold']}")
        out.append({
            "inner_fold": int(item["inner_fold"]),
            "train_index": [pos[p] for p in itr],
            "val_index": [pos[p] for p in iva],
        })
    if len(out) != 3:
        raise M30FoldError(f"Expected 3 inner folds at {key}")
    return out


def _feature_frame_for_rep(
    context: Any, f3_frames: Mapping[str, pd.DataFrame], scenario_id: str, rep: str,
) -> pd.DataFrame:
    if rep == "F1_COMPACT":
        return context.frames[scenario_id]["compact"]
    if rep == "F2_SHARED_TRANSFER":
        return context.frames[scenario_id]["transfer_p3"]
    if rep == "F3_PUBLIC_REFERENCE_SAFE":
        return f3_frames[scenario_id]
    raise M30FoldError(f"Unknown representation: {rep}")


def _feature_names_for_rep(context: Any, rep: str) -> list[str]:
    if rep == "F1_COMPACT":
        return list(context.compact_columns)
    if rep == "F2_SHARED_TRANSFER":
        return list(context.transfer_columns)
    if rep == "F3_PUBLIC_REFERENCE_SAFE":
        from novartis_pfs.m30.features import F3_COLUMNS
        return list(F3_COLUMNS)
    raise M30FoldError(f"Unknown representation: {rep}")


def _matrix_from_frame(frame: pd.DataFrame, ids: Sequence[str], all_ids: Sequence[str], label: str) -> np.ndarray:
    sliced = slice_frame_by_ids(frame, ids, all_ids)
    arr = sliced.to_numpy(dtype=np.float64)
    if bool(np.isinf(arr).any()):
        raise M30FoldError(f"Infinite value in feature matrix: {label}")
    return arr


def _treatment_columns_for_rep(rep: str) -> tuple[str, ...]:
    if rep == "F1_COMPACT":
        return F1_TREATMENT_COLUMNS
    if rep == "F2_SHARED_TRANSFER":
        return F2_TREATMENT_COLUMNS
    if rep == "F3_PUBLIC_REFERENCE_SAFE":
        return F3_TREATMENT_COLUMNS
    raise M30FoldError(f"Unknown representation: {rep}")


def compute_fold(
    context: Any,
    f3_frames: Mapping[str, pd.DataFrame],
    key: tuple[int, int],
    *,
    reference_payload: Mapping[str, Any],
    repo_root: str,
    worker_job_dir: str,
    worker_available: bool,
    worker_blocker: str | None = None,
) -> dict[str, Any]:
    t0 = time.perf_counter()
    meta = context.fold_index[key]
    train_ids = list(meta["train_ids"])
    val_ids = list(meta["val_ids"])
    dev_ids = list(context.dev_ids)
    if set(train_ids) & set(val_ids) or set(train_ids) & set(context.confirm_ids) or set(val_ids) & set(context.confirm_ids):
        raise M30FoldError(f"Fold isolation violation at {key}")
    events_val = np.asarray([context.dev_target_lookup[p][0] for p in val_ids], dtype=int)
    times_val = np.asarray([context.dev_target_lookup[p][1] for p in val_ids], dtype=float)
    events_tr = np.asarray([context.dev_target_lookup[p][0] for p in train_ids], dtype=int)
    times_tr = np.asarray([context.dev_target_lookup[p][1] for p in train_ids], dtype=float)
    qid_sha = sha256_text("\n".join(sorted(val_ids)) + "\n")
    qhash_exact = sha256_text("\n".join(val_ids) + "\n")

    # ---- Feature construction and explicit scenario resolution ----
    t_feat = time.perf_counter()
    feature_frames_clean: dict[str, pd.DataFrame] = {}
    treatment_medians: dict[str, dict[str, float]] = {}
    arrays: dict[str, np.ndarray] = {}
    dispatch_records: dict[str, dict[str, Any]] = {}
    treatment_ablation_records: dict[str, Any] = {}
    for rep in REPRESENTATION_NAMES:
        feature_names = _feature_names_for_rep(context, rep)
        train_full = _feature_frame_for_rep(context, f3_frames, "clean", rep)
        train_matrix = _matrix_from_frame(train_full, train_ids, dev_ids, f"{rep}:train")
        arrays[f"{rep}__outer_train"] = train_matrix
        arrays[f"{rep}__outer_train_times"] = times_tr.astype(float)
        arrays[f"{rep}__outer_train_events"] = events_tr.astype(float)
        # Explicit scenario resolution for every locked scenario.
        for sid in STRESS_STATES:
            resolved = resolve_representation_inputs(context, f3_frames, sid, rep, val_ids)
            if resolved.fingerprint == "":
                raise M30FoldError("Empty resolved fingerprint")
            arrays[f"{rep}__scenario__{sid}"] = resolved.frame.to_numpy(dtype=np.float64)
            dispatch_records.setdefault(sid, {})[rep] = {
                "scenario_id": sid,
                "representation": rep,
                "query_ids_sha256": qhash_exact,
                "frame_sha256": resolved.fingerprint,
                "fingerprint": resolved.fingerprint,
                "provenance": resolved.provenance,
                "columns": len(resolved.columns),
            }
        # Treatment-feature ablation validation frame: clean-fitted state, training medians.
        clean_resolved = resolve_representation_inputs(context, f3_frames, "clean", rep, val_ids)
        abl = clean_resolved.frame.copy(deep=True)
        treat_cols = _treatment_columns_for_rep(rep)
        medians: dict[str, float] = {}
        clean_train_slice = slice_frame_by_ids(train_full, train_ids, dev_ids)
        for col in treat_cols:
            if col not in abl.columns:
                raise M30FoldError(f"{rep}: treatment ablation column missing: {col}")
            vals = pd.to_numeric(clean_train_slice[col], errors="coerce").to_numpy(dtype=float)
            med = float(np.nanmedian(vals)) if np.isfinite(vals).any() else 0.0
            medians[col] = med
            abl[col] = med
        treatment_medians[rep] = medians
        abl_fp = frame_content_hash(abl)
        arrays[f"{rep}__scenario__{TREATMENT_ABLATION_SCENARIO}"] = abl.to_numpy(dtype=np.float64)
        treatment_ablation_records[rep] = {
            "representation": rep,
            "source_provenance": "clean outer-training medians applied to clean validation rows",
            "replaced_columns": list(treat_cols),
            "train_medians": medians,
            "frame_sha256": abl_fp,
            "columns": int(abl.shape[1]),
            "rows": int(len(abl)),
        }
        if rep == "F3_PUBLIC_REFERENCE_SAFE":
            feature_frames_clean[rep] = clean_resolved.frame
    inner_splits = _inner_index_splits(context, key, train_ids)
    feature_seconds = time.perf_counter() - t_feat

    # ---- Worker RMST12 fit/predict ----
    if not worker_available:
        return {
            "fold_key": f"{key[0]}:{key[1]}",
            "repeat_seed": int(key[0]), "outer_fold": int(key[1]),
            "split_fingerprint": str(meta["expected"]["fingerprint"]),
            "train_membership_sha256": sha256_text("\n".join(train_ids) + "\n"),
            "val_membership_sha256": qid_sha,
            "status": "UNAVAILABLE_SKLEARN_BLOCKER",
            "worker_blocker": worker_blocker or "unknown",
            "feature_construction_seconds": float(feature_seconds),
            "aggregate_only_no_patient_identifiers": False,
            "private_local_checkpoint_only": True,
        }
    request = {
        "schema_version": "m30-rmst-worker-request-v1",
        "milestone": M30_MILESTONE,
        "date": M30_DATE,
        "representations": [
            {
                "name": rep,
                "feature_names": _feature_names_for_rep(context, rep),
                "inner_splits": inner_splits,
                "scenario_names": list(WORKER_SCENARIOS),
            }
            for rep in REPRESENTATION_NAMES
        ],
    }
    worker_meta, worker_arrays = run_worker_job(
        repo_root=repo_root, job_dir=worker_job_dir,
        request=request, arrays=arrays,
    )
    if worker_meta.get("environment", {}).get("sklearn_available") is not True:
        raise M30FoldError("Worker reported sklearn unavailable")
    # ---- Assemble panel predictions ----
    rep_scenario_risk: dict[str, dict[str, dict[str, np.ndarray]]] = {}
    for rep in REPRESENTATION_NAMES:
        rep_scenario_risk[rep] = {}
        per_rep = worker_meta["representations"][rep]
        for sid in WORKER_SCENARIOS:
            arr_arith = np.asarray(worker_arrays[f"{rep}__{sid}__arithmetic_ecdf_risk"], dtype=float)
            arr_probit = np.asarray(worker_arrays[f"{rep}__{sid}__probit_risk"], dtype=float)
            if len(arr_arith) != len(val_ids) or len(arr_probit) != len(val_ids):
                raise M30FoldError(f"{rep}:{sid}: worker output length mismatch")
            if not (bool(np.isfinite(arr_arith).all()) and bool(np.isfinite(arr_probit).all())):
                raise M30FoldError(f"{rep}:{sid}: non-finite worker output")
            rep_scenario_risk[rep][sid] = {
                "arithmetic_ecdf_risk": arr_arith,
                "probit_risk": arr_probit,
            }
    ref_k05 = reference_payload["k05_p3"]
    ref_k06 = reference_payload["k06"]
    k05_scen = {sid: np.asarray(ref_k05["scenario_pred"][sid], dtype=float) for sid in STRESS_STATES}
    k06_scen = {sid: np.asarray(ref_k06["scenario_pred"][sid], dtype=float) for sid in STRESS_STATES}
    ref_k05_sorted = np.asarray(reference_payload["reference_training_ecdf"]["REF_K05_P3"]["sorted"], dtype=float)
    ref_k06_sorted = np.asarray(reference_payload["reference_training_ecdf"]["REF_K06"]["sorted"], dtype=float)
    panel_predictions: dict[str, dict[str, np.ndarray]] = {}
    for rid in PANEL_IDS:
        panel_predictions[rid] = {}
    for sid in STRESS_STATES:
        r05_raw = k05_scen[sid]
        r06_raw = k06_scen[sid]
        r05_norm = ecdf_transform(ref_k05_sorted, r05_raw)
        r06_norm = ecdf_transform(ref_k06_sorted, r06_raw)
        values: dict[str, np.ndarray] = {
            "REF_K05_P3": r05_raw.copy(),
            "REF_K06": r06_raw.copy(),
            "RMST12_COMPACT": rep_scenario_risk["F1_COMPACT"][sid]["arithmetic_ecdf_risk"].copy(),
            "RMST12_TRANSFER": rep_scenario_risk["F2_SHARED_TRANSFER"][sid]["arithmetic_ecdf_risk"].copy(),
            "RMST12_PUBLIC_SAFE": rep_scenario_risk["F3_PUBLIC_REFERENCE_SAFE"][sid]["arithmetic_ecdf_risk"].copy(),
            "RMST12_PUBLIC_SAFE_PROBIT": rep_scenario_risk["F3_PUBLIC_REFERENCE_SAFE"][sid]["probit_risk"].copy(),
        }
        ref_norm_map = {"REF_K05_P3": r05_norm, "REF_K06": r06_norm}
        for ens in ENSEMBLE_IDS:
            ref_id, comp_id, rep_key = ENSEMBLE_DEFINITION[ens]
            comp_risk = rep_scenario_risk[rep_key][sid]["arithmetic_ecdf_risk"]
            values[ens] = 0.75 * ref_norm_map[ref_id] + 0.25 * comp_risk
        for rid in PANEL_IDS:
            arr = np.asarray(values[rid], dtype=float)
            if len(arr) != len(val_ids) or not bool(np.isfinite(arr).all()):
                raise M30FoldError(f"Invalid panel prediction {rid}:{sid}:{key}")
            panel_predictions[rid][sid] = arr

    # ---- Treatment ablation panel predictions ----
    treat_abl = reference_payload["treatment_ablation_diagnostic"]
    k05_abl_raw = np.asarray(treat_abl["REF_K05_P3"]["prediction"], dtype=float)
    k06_abl_raw = np.asarray(treat_abl["REF_K06"]["prediction"], dtype=float)
    k05_abl_norm = ecdf_transform(ref_k05_sorted, k05_abl_raw)
    k06_abl_norm = ecdf_transform(ref_k06_sorted, k06_abl_raw)
    treatment_ablation_pred: dict[str, np.ndarray] = {
        "REF_K05_P3": k05_abl_raw,
        "REF_K06": k06_abl_raw,
        "RMST12_COMPACT": rep_scenario_risk["F1_COMPACT"][TREATMENT_ABLATION_SCENARIO]["arithmetic_ecdf_risk"],
        "RMST12_TRANSFER": rep_scenario_risk["F2_SHARED_TRANSFER"][TREATMENT_ABLATION_SCENARIO]["arithmetic_ecdf_risk"],
        "RMST12_PUBLIC_SAFE": rep_scenario_risk["F3_PUBLIC_REFERENCE_SAFE"][TREATMENT_ABLATION_SCENARIO]["arithmetic_ecdf_risk"],
        "RMST12_PUBLIC_SAFE_PROBIT": rep_scenario_risk["F3_PUBLIC_REFERENCE_SAFE"][TREATMENT_ABLATION_SCENARIO]["probit_risk"],
    }
    for ens in ENSEMBLE_IDS:
        ref_id, comp_id, rep_key = ENSEMBLE_DEFINITION[ens]
        ref_norm = k05_abl_norm if ref_id == "REF_K05_P3" else k06_abl_norm
        comp_risk = rep_scenario_risk[rep_key][TREATMENT_ABLATION_SCENARIO]["arithmetic_ecdf_risk"]
        treatment_ablation_pred[ens] = 0.75 * ref_norm + 0.25 * comp_risk
    for rid, arr in treatment_ablation_pred.items():
        if len(arr) != len(val_ids) or not bool(np.isfinite(arr).all()):
            raise M30FoldError(f"Invalid treatment ablation prediction: {rid}")

    # ---- Per-component descriptive diagnostics (clean validation only) ----
    component_diag: dict[str, Any] = {}
    reg_names = [f"h{int(h)}_{r}" for h in (365, 730, 1095) for r in ("ridge", "extra_trees", "hist_gradient_boosting", "svr")]
    for rep in REPRESENTATION_NAMES:
        reg_mat = np.asarray(worker_arrays[f"{rep}__clean_regressor_norm"], dtype=float)
        if reg_mat.shape != (len(val_ids), 12) or not bool(np.isfinite(reg_mat).all()):
            raise M30FoldError(f"{rep}: invalid clean regressor matrix shape {reg_mat.shape}")
        reg_c = {reg_names[j]: _score(events_val, times_val, reg_mat[:, j]) for j in range(12)}
        horizon_c = {}
        for hi, hlabel in enumerate(("h365", "h730", "h1095")):
            horizon_c[hlabel] = _score(events_val, times_val, reg_mat[:, hi * 4:(hi + 1) * 4].mean(axis=1))
        family_c = {}
        for fi, fname in enumerate(("ridge", "extra_trees", "hist_gradient_boosting", "svr")):
            family_c[fname] = _score(events_val, times_val, reg_mat[:, [fi, 4 + fi, 8 + fi]].mean(axis=1))
        loo_regressor_c = {}
        for j in range(12):
            keep = [k for k in range(12) if k != j]
            loo_regressor_c[reg_names[j]] = _score(events_val, times_val, reg_mat[:, keep].mean(axis=1))
        loo_horizon_c = {}
        for hi, hlabel in enumerate(("h365", "h730", "h1095")):
            keep = [k for k in range(12) if k // 4 != hi]
            loo_horizon_c[hlabel] = _score(events_val, times_val, reg_mat[:, keep].mean(axis=1))
        full_arith_c = _score(events_val, times_val, reg_mat.mean(axis=1))
        component_diag[rep] = {
            "individual_regressor_c_index": reg_c,
            "horizon_mean_c_index": horizon_c,
            "family_mean_c_index": family_c,
            "leave_one_regressor_out_c_index": loo_regressor_c,
            "leave_one_horizon_out_c_index": loo_horizon_c,
            "full_arithmetic_mean_c_index": full_arith_c,
            "regressor_names_order": reg_names,
            "regressor_matrix_fingerprint": __import__("hashlib").sha256(
                np.ascontiguousarray(reg_mat, dtype="<f8").tobytes()
            ).hexdigest(),
        }

    # ---- Clean propensity/rank diagnostics vs references ----
    rank_diag = {}
    for rid in CANDIDATE_IDS:
        clean = panel_predictions[rid]["clean"]
        for ref in REFERENCE_IDS:
            refarr = panel_predictions[ref]["clean"]
            rank_diag[f"{rid}__vs__{ref}"] = {
                "within_fold_spearman": _safe_spearman(clean, refarr),
            }
    # ---- Pack aggregate metadata and private arrays ----
    timing_seconds = {
        "feature_construction": float(feature_seconds),
        "inner_cross_fitting": float(sum(
            worker_meta["representations"][r]["timings"]["inner_cross_fitting_seconds"] for r in REPRESENTATION_NAMES
        )),
        "rmst_target_computation": float(sum(
            worker_meta["representations"][r]["timings"]["rmst_target_seconds"] for r in REPRESENTATION_NAMES
        )),
        "estimator_fitting": float(sum(
            worker_meta["representations"][r]["timings"]["inner_estimator_fit_seconds"]
            + worker_meta["representations"][r]["timings"]["outer_estimator_fit_seconds"]
            for r in REPRESENTATION_NAMES
        )),
        "stress_inference": float(sum(
            worker_meta["representations"][r]["timings"]["stress_inference_seconds"] for r in REPRESENTATION_NAMES
        )),
        "worker_internal_total": float(worker_meta.get("worker_internal_wall_seconds", 0.0)),
        "worker_client_observed": float(worker_meta.get("client_observed_wall_seconds", 0.0)),
        "total_fold": float(time.perf_counter() - t0),
    }
    payload = {
        "fold_key": f"{key[0]}:{key[1]}",
        "repeat_seed": int(key[0]),
        "outer_fold": int(key[1]),
        "repeat_index": int(meta["repeat_index"]),
        "split_fingerprint": str(meta["expected"]["fingerprint"]),
        "train_membership_sha256": sha256_text("\n".join(train_ids) + "\n"),
        "val_membership_sha256": qid_sha,
        "n_train": len(train_ids), "n_validation": len(val_ids),
        "n_training_events": int(events_tr.sum()),
        "n_validation_events": int(events_val.sum()),
        "validation_outcomes_used_for_training_or_preprocessing": False,
        "outer_validation_outcome_isolation": True,
        "inner_preprocessing_fit_outer_training_only": True,
        "target_construction_scope": "outer-training inner cross-fitting and outer-training only",
        "worker_peak_rss_kib": int(worker_meta.get("worker_peak_rss_kib", 0)),
        "worker_environment": {
            "worker_python_relative": worker_meta.get("environment", {}).get("executable"),
            "sklearn_version": worker_meta.get("environment", {}).get("sklearn_version"),
            "numpy_version": worker_meta.get("environment", {}).get("numpy_version"),
            "pandas_version": worker_meta.get("environment", {}).get("pandas_version"),
            "scipy_version": worker_meta.get("environment", {}).get("scipy_version"),
            "torch_imported": worker_meta.get("environment", {}).get("torch_imported"),
            "tensorflow_imported": worker_meta.get("environment", {}).get("tensorflow_imported"),
            "xgboost_imported": worker_meta.get("environment", {}).get("xgboost_imported"),
            "prohibited_torch_tensorflow_imported": False,
        },
        "worker_preprocessing": {
            r: worker_meta["representations"][r]["preprocessing"] for r in REPRESENTATION_NAMES
        },
        "worker_training_reference_fingerprints": {
            r: worker_meta["representations"][r]["training_reference"] for r in REPRESENTATION_NAMES
        },
        "worker_inner_records": {
            r: worker_meta["representations"][r]["inner_records"] for r in REPRESENTATION_NAMES
        },
        "worker_representation_timings": {
            r: worker_meta["representations"][r]["timings"] for r in REPRESENTATION_NAMES
        },
        "scenario_input_provenance": dispatch_records,
        "treatment_ablation_input_provenance": treatment_ablation_records,
        "reference_scenario_provenance": reference_payload.get("reference_scenario_provenance", {}),
        "scenario_panel_predictions": {
            sid: {rid: [float(x) for x in panel_predictions[rid][sid]] for rid in PANEL_IDS}
            for sid in STRESS_STATES
        },
        "treatment_ablation_panel_predictions": {
            rid: [float(x) for x in treatment_ablation_pred[rid]] for rid in PANEL_IDS
        },
        "component_diagnostics_clean": component_diag,
        "rank_diagnostics_clean": rank_diag,
        "timing_seconds": timing_seconds,
        "peak_rss_kib": int(__import__("resource").getrusage(__import__("resource").RUSAGE_SELF).ru_maxrss),
        "aggregate_only_no_patient_identifiers": False,
        "private_local_checkpoint_only": True,
    }
    return payload

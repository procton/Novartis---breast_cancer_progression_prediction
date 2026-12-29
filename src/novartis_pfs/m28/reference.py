"""Template teacher REF_K05_P3 reconstruction and cross-fitted teacher targets for M28."""

from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Any, Mapping, Sequence

import numpy as np
import pandas as pd

from novartis_pfs.m22.config import (
    B02, REQUIRED_RAW_COLUMNS as M22_REQUIRED_RAW_COLUMNS,
    T05_SCENARIO as M22_T05_SCENARIO, VIEW_COLUMNS as M22_VIEW_COLUMNS,
)
from novartis_pfs.m22.features import assemble_candidate_raw
from novartis_pfs.m22.toxicity import parse_toxicity_raw_main
from novartis_pfs.m25r_2.context import slice_frame_by_ids
from novartis_pfs.m27b.reference import fit_k05_p3, FittedK05P3, locate_m26_reference_cache
from novartis_pfs.validation.metric import fold_registry_concordance

from .config import (
    ALL_44, ALL_VS_REF, DEV_MEMBERSHIP_SHA256, DEV_N, EXPECTED_REF_PRIMARY,
    M28_CONFIG_FILE_SHA256, REF_FOLD_TOL, REF_PRED_TOL, REF_PRIMARY_TOL,
    STRESS_STATES, sha256_text,
)
from .store import array_fingerprint, sorted_reference_fingerprint
from .context import M28Context, _frame_hash


class M28ReferenceError(RuntimeError):
    """Teacher reference reconstruction or cross-fitting verification failure."""


def inner_folds_for_key(context: M28Context, key: tuple[int, int]) -> list[dict[str, Any]]:
    for repeat in context.bundle.repeats:
        if int(repeat.repeat_seed) != int(key[0]):
            continue
        for fold in repeat.folds:
            if int(fold.outer_fold) != int(key[1]):
                continue
            out = []
            for inner in sorted(fold.inner_folds, key=lambda x: int(x.inner_fold)):
                out.append({
                    "inner_fold": int(inner.inner_fold),
                    "inner_seed": int(inner.summary["inner_seed"]),
                    "fingerprint": str(inner.fingerprint),
                    "train_ids": sorted(str(v) for v in inner.training_ids),
                    "val_ids": sorted(str(v) for v in inner.validation_ids),
                })
            if len(out) != 3:
                raise M28ReferenceError(f"Expected 3 inner folds for {key}")
            return out
    raise M28ReferenceError(f"Outer fold missing in frozen M3 bundle: {key}")


def _pre_fingerprint(pre: Any) -> str:
    return sha256_text(json.dumps(pre.describe(), sort_keys=True, separators=(",", ":")))


def predict_teacher_scenario(
    fitted: FittedK05P3,
    context: M28Context,
    scenario: str,
    query_ids: Sequence[str],
) -> tuple[np.ndarray, dict[str, Any]]:
    """Apply clean-fitted REF_K05_P3 teacher state to any locked scenario.

    Identical to M27B reference prediction on clean; for S03_input_ablation
    accepted M25R2 semantics ablate B2 encoded validation inputs only.
    """
    if scenario not in context.frames:
        raise M28ReferenceError(f"Unknown scenario for teacher prediction: {scenario}")
    ids = [str(p) for p in query_ids]
    if len(ids) != len(set(ids)) or not set(ids).issubset(set(context.dev_ids)):
        raise M28ReferenceError("Teacher query IDs invalid or outside development partition")
    frame = context.frames[scenario]
    compact_val = slice_frame_by_ids(frame["compact"], ids, context.dev_ids)
    X_compact = fitted.pre_compact.transform(compact_val).reset_index(drop=True)
    raw_a = np.asarray(fitted.model_a.predict(X_compact), dtype=np.float64).reshape(-1)
    a_norm = np.asarray(fitted.norm_a.transform(raw_a), dtype=np.float64).reshape(-1)

    raw_main_va = slice_frame_by_ids(frame["raw_main"], ids, context.dev_ids)
    if scenario == M22_T05_SCENARIO:
        raw_main_va = raw_main_va.copy(deep=True)
        for g, rare_idx in fitted.tox_factory.rare_indices.items():
            for j in rare_idx:
                col = M22_VIEW_COLUMNS[g][int(j)]
                if col not in raw_main_va.columns:
                    raise M28ReferenceError(f"T05 rare toxicity column missing: {col}")
                raw_main_va[col] = ""
    table_va = parse_toxicity_raw_main(raw_main_va, ids)
    blocks_va = fitted.tox_factory.compute_blocks(table_va)
    raw_b2_va = assemble_candidate_raw(B02, compact_val, blocks_va)
    X_b2_va = fitted.pre_b2.transform(raw_b2_va).reset_index(drop=True)
    if scenario == "S03_input_ablation":
        X_b2_va = fitted.pre_b2.ablate_acquisition_inputs(X_b2_va).reset_index(drop=True)
    raw_b2 = np.asarray(fitted.model_b2.predict(X_b2_va), dtype=np.float64).reshape(-1)
    b2_norm = np.asarray(fitted.norm_b2.transform(raw_b2), dtype=np.float64).reshape(-1)

    transfer_val = slice_frame_by_ids(frame["transfer_p3"], ids, context.dev_ids)
    X_p3_va = fitted.pre_c_p3.transform(transfer_val).reset_index(drop=True)
    if list(X_p3_va.columns) != [str(c) for c in fitted.pre_c_p3.describe()["encoded_feature_names"]]:
        raise M28ReferenceError("C7 encoded feature schema mismatch")
    X_p3_arr = X_p3_va.to_numpy(dtype=np.float64)
    D_va = np.concatenate([X_p3_arr, X_p3_arr @ fitted.projection_B], axis=1)
    raw_c7 = D_va @ fitted.coef_c7
    pred = (a_norm + b2_norm + raw_c7) / 3.0
    if len(pred) != len(ids) or not bool(np.isfinite(pred).all()):
        raise M28ReferenceError(f"Non-finite teacher prediction for scenario {scenario}")
    return pred, {
        "component_a_raw_sha256": array_fingerprint(raw_a),
        "component_a_norm_sha256": array_fingerprint(a_norm),
        "component_b2_raw_sha256": array_fingerprint(raw_b2),
        "component_b2_norm_sha256": array_fingerprint(b2_norm),
        "component_c7_raw_sha256": array_fingerprint(raw_c7),
        "prediction_sha256": array_fingerprint(pred),
        "min": float(pred.min()), "max": float(pred.max()),
        "mean": float(pred.mean()), "sd_ddof0": float(pred.std(ddof=0)),
    }


def scenario_input_signatures(context: M28Context) -> dict[str, dict[str, str]]:
    """Precompute deterministic input content signatures for prediction caching."""
    out: dict[str, dict[str, str]] = {}
    tox_cols = [c for c in M22_REQUIRED_RAW_COLUMNS]
    for sid in STRESS_STATES:
        f = context.frames[sid]
        raw = f["raw_main"].loc[:, tox_cols].copy()
        # Parse-independent canonical string/numeric signature of raw main toxicity fields.
        raw_sig = sha256_text(
            "\n".join(str(c) for c in raw.columns) + "\n"
            + "\n".join("|".join(str(v) for v in row) for row in raw.astype(str).itertuples(index=False, name=None))
        )
        out[sid] = {
            "compact": _frame_hash(f["compact"]),
            "transfer_p3": _frame_hash(f["transfer_p3"]),
            "raw_main_toxicity": (f"T05_FOLD_SPECIFIC|{raw_sig}" if sid == M22_T05_SCENARIO else raw_sig),
        }
    return out


def predict_teacher_scenarios_cached(
    fitted: FittedK05P3,
    context: M28Context,
    scenario_signatures: Mapping[str, Mapping[str, str]],
    *,
    scenarios: Sequence[str],
    query_ids: Sequence[str],
) -> tuple[dict[str, np.ndarray], dict[str, Any]]:
    """Predict teacher across scenarios, reusing identical input content safely."""
    cache: dict[tuple[str, str, str], tuple[np.ndarray, dict[str, Any]]] = {}
    preds: dict[str, np.ndarray] = {}
    meta: dict[str, Any] = {"unique_input_states": 0, "scenario_count": len(scenarios), "scenarios": {}}
    for sid in scenarios:
        sig = scenario_signatures[sid]
        key = (sig["compact"], sig["transfer_p3"], sig["raw_main_toxicity"])
        if key not in cache:
            arr, comp = predict_teacher_scenario(fitted, context, sid, query_ids)
            cache[key] = (arr, comp)
            meta["unique_input_states"] += 1
        else:
            arr, comp = cache[key]
        preds[sid] = arr
        meta["scenarios"][sid] = {"input_signature_reused": key in cache and len(cache) < len(meta["scenarios"]) + 1, "prediction_sha256": comp["prediction_sha256"], "min": comp["min"], "max": comp["max"]}
    return preds, meta


def load_m27b_inner_oof_fingerprints(root: Path) -> dict[tuple[int, int], str]:
    """Optionally load verified M27B inner OOF fingerprints for cache-identity validation."""
    candidates = sorted((root / "artifacts/m27b").glob("m27b-*/fold_*.json"))
    out: dict[tuple[int, int], str] = {}
    for p in candidates:
        try:
            raw = json.loads(p.read_text(encoding="utf-8"))
            if raw.get("schema_version") != "m27b-fold-checkpoint-v1":
                continue
            base = {k: v for k, v in raw.items() if k != "checkpoint_sha256"}
            actual = sha256_text(json.dumps(base, sort_keys=True, separators=(",", ":"), allow_nan=False))
            if actual != raw.get("checkpoint_sha256"):
                raise M28ReferenceError(f"M27B cache checksum failure: {p.name}")
            if raw.get("config_sha256") != "6b3416a5e01ce9988eaa29ad3fbc4fae33b3df02e2977a9949d28364dc16a1e0":
                raise M28ReferenceError(f"M27B cache config identity mismatch: {p.name}")
            key = (int(raw["repeat_seed"]), int(raw["outer_fold"]))
            fp = raw.get("inner_crossfit_oof_fingerprint")
            if fp:
                out[key] = str(fp)
        except M28ReferenceError:
            raise
        except Exception:
            continue
    return out


def run_teacher_reference_reconstruction(
    context: M28Context,
    *,
    include_all_scenarios: bool = True,
) -> tuple[dict[str, Any], dict[tuple[int, int], dict[str, Any]]]:
    """Fit outer teacher per fold, verify exact REF_K05_P3, predict clean+44 scenarios.

    Returns report and per-fold payload containing outer teacher predictions
    (clean + all scenarios), outer teacher in-sample clean training predictions
    (for ECDF reference fitting), component metadata/fingerprints and timings.
    """
    root = context.repo_root
    keys = sorted(context.fold_index)
    scenarios = list(STRESS_STATES) if include_all_scenarios else ["clean"]
    sigs = scenario_input_signatures(context) if include_all_scenarios else {s: {"compact": "", "transfer_p3": "", "raw_main_toxicity": ""} for s in scenarios}
    m27b_report_path = root / "reports/m27b_reference_verification.json"
    m27b_fold_scores = {}
    if m27b_report_path.is_file():
        mr = json.loads(m27b_report_path.read_text(encoding="utf-8"))
        m27b_fold_scores = {tuple(int(v) for v in k.split(":")): float(v) for k, v in mr.get("fold_scores", {}).items()}
    m26_path, m26_cache = locate_m26_reference_cache(root)
    max_fold_diff_m27b = 0.0
    max_m26_diff = 0.0
    m26_compared_folds = 0
    fold_records = []
    per_fold_payload: dict[tuple[int, int], dict[str, Any]] = {}
    for key in keys:
        t0 = time.perf_counter()
        meta = context.fold_index[key]
        train_ids = list(meta["train_ids"])
        val_ids = list(meta["val_ids"])
        if set(train_ids) & set(val_ids) or set(train_ids) & set(context.confirm_ids) or set(val_ids) & set(context.confirm_ids):
            raise M28ReferenceError(f"Fold isolation violation at {key}")
        t_fit = time.perf_counter()
        fitted = fit_k05_p3(context, train_ids)
        fit_s = time.perf_counter() - t_fit
        # Outer teacher validation predictions across scenarios.
        t_pred = time.perf_counter()
        preds_val, pred_meta = predict_teacher_scenarios_cached(
            fitted, context, sigs, scenarios=scenarios, query_ids=val_ids
        )
        pred_s = time.perf_counter() - t_pred
        # Outer teacher in-sample clean training predictions for normalization reference.
        t_trainpred = time.perf_counter()
        train_pred_clean, train_comp = predict_teacher_scenario(fitted, context, "clean", train_ids)
        trainpred_s = time.perf_counter() - t_trainpred
        sc = fold_registry_concordance(
            np.asarray([context.dev_target_lookup[p][1] for p in val_ids], dtype=float),
            preds_val["clean"],
            np.asarray([context.dev_target_lookup[p][0] for p in val_ids], dtype=int),
        )
        exp = meta["expected"]
        for field, actual in (("n_patients", sc.n), ("events", sc.events), ("censored", sc.censored), ("comparable_pairs", sc.comparable_pairs)):
            if int(actual) != int(exp[field]):
                raise M28ReferenceError(f"Fold count mismatch {field} at {key}: {actual} vs {exp[field]}")
        fk = f"{key[0]}:{key[1]}"
        diff_m27b = abs(float(sc.c_index) - m27b_fold_scores[key]) if key in m27b_fold_scores else None
        if diff_m27b is not None:
            max_fold_diff_m27b = max(max_fold_diff_m27b, diff_m27b)
        cache_diff = None
        if m26_cache is not None:
            try:
                cached = np.asarray(m26_cache["folds"][fk]["REF_K05_P3"]["clean"], dtype=np.float64).reshape(-1)
                cache_diff = float(np.max(np.abs(cached - preds_val["clean"])))
                max_m26_diff = max(max_m26_diff, cache_diff)
                m26_compared_folds += 1
            except Exception as exc:
                raise M28ReferenceError(f"M26 reference cache structure mismatch at {key}: {exc}") from exc
        meta_comp = {
            "component_a": fitted.metadata["component_a"],
            "component_b2": fitted.metadata["component_b2"],
            "component_c7": fitted.metadata["component_c7"],
            "compact_preprocessor_fingerprint": _pre_fingerprint(fitted.pre_compact),
            "transfer_preprocessor_fingerprint": _pre_fingerprint(fitted.pre_c_p3),
        }
        fold_records.append({
            "fold_key": fk, "repeat_seed": int(key[0]), "outer_fold": int(key[1]),
            "split_fingerprint": str(exp["fingerprint"]),
            "train_membership_sha256": sha256_text("\n".join(train_ids) + "\n"),
            "val_membership_sha256": sha256_text("\n".join(val_ids) + "\n"),
            "n_train": len(train_ids), "n_validation": len(val_ids),
            "n_events_validation": int(sc.events), "comparable_pairs": int(sc.comparable_pairs),
            "clean_c_index": float(sc.c_index),
            "expected_clean_primary": EXPECTED_REF_PRIMARY,
            "abs_diff_vs_m27b_fold_score": diff_m27b,
            "m26_cache_prediction_max_abs_diff": cache_diff,
            "teacher_training_in_sample_prediction_stats": {
                "n": len(train_pred_clean), "mean": float(train_pred_clean.mean()),
                "sd_ddof0": float(train_pred_clean.std(ddof=0)),
                "min": float(train_pred_clean.min()), "max": float(train_pred_clean.max()),
                "fingerprint": array_fingerprint(train_pred_clean),
            },
            "scenario_prediction_meta": pred_meta,
            "component_metadata": meta_comp,
            "timing_seconds": {
                "outer_teacher_fit": float(fit_s),
                "outer_teacher_scenario_prediction": float(pred_s),
                "outer_teacher_training_prediction": float(trainpred_s),
                "total": float(time.perf_counter() - t0),
            },
        })
        per_fold_payload[key] = {
            "train_ids": train_ids, "val_ids": val_ids,
            "predictions": {sid: [float(x) for x in arr] for sid, arr in preds_val.items()},
            "prediction_fingerprints": {sid: array_fingerprint(arr) for sid, arr in preds_val.items()},
            "teacher_training_predictions": [float(x) for x in train_pred_clean],
            "teacher_training_prediction_fingerprint": array_fingerprint(train_pred_clean),
            "component_metadata": meta_comp,
            "clean_c_index": float(sc.c_index),
        }
    per_repeat: dict[str, list[float]] = {}
    for r in fold_records:
        per_repeat.setdefault(str(r["repeat_seed"]), []).append(float(r["clean_c_index"]))
    repeat_means = {k: float(np.mean(v)) for k, v in sorted(per_repeat.items())}
    primary = float(np.mean(list(repeat_means.values())))
    primary_diff = abs(primary - EXPECTED_REF_PRIMARY)
    passed = bool(
        primary_diff <= REF_PRIMARY_TOL
        and (max_fold_diff_m27b <= REF_FOLD_TOL if m27b_fold_scores else True)
        and (m26_compared_folds == 0 or max_m26_diff <= REF_PRED_TOL)
        and len(fold_records) == 15
    )
    report = {
        "schema_version": "m28-reference-verification-v1",
        "milestone": "M28",
        "date": "2026-12-29",
        "config_file_sha256": M28_CONFIG_FILE_SHA256,
        "aggregate_only_no_patient_identifiers": True,
        "teacher_id": "REF_K05_P3",
        "expected_clean_primary": EXPECTED_REF_PRIMARY,
        "reconstructed_clean_primary": primary,
        "primary_abs_diff": float(primary_diff),
        "primary_tolerance": REF_PRIMARY_TOL,
        "repeat_means": repeat_means,
        "fold_scores": {r["fold_key"]: r["clean_c_index"] for r in fold_records},
        "max_abs_fold_score_diff_vs_m27b_verified": float(max_fold_diff_m27b) if m27b_fold_scores else None,
        "m27b_fold_scores_compared": int(len(m27b_fold_scores)),
        "m26_reference_cache_path": str(m26_path.relative_to(root)) if m26_path is not None else None,
        "m26_cache_folds_compared": int(m26_compared_folds),
        "m26_cache_prediction_max_abs_diff": float(max_m26_diff) if m26_compared_folds else None,
        "prediction_tolerance": REF_PRED_TOL,
        "context_build_wall_seconds_in_context": float(context.build_wall_seconds),
        "outer_reference_total_seconds": float(sum(r["timing_seconds"]["total"] for r in fold_records)),
        "scenario_prediction_total_seconds": float(sum(r["timing_seconds"]["outer_teacher_scenario_prediction"] for r in fold_records)),
        "outer_fold_count": len(fold_records),
        "all_44_scenarios_predicted": all(len(per_fold_payload[k]["predictions"]) == 45 for k in keys) if include_all_scenarios else False,
        "per_fold": fold_records,
        "all_checks_passed": passed,
        "status": "PASS" if passed else "FAIL",
    }
    if not passed:
        raise M28ReferenceError(f"Teacher reference verification failed: primary={primary:.16f} diff={primary_diff:.3e} fold_diff_m27b={max_fold_diff_m27b:.3e} m26={max_m26_diff:.3e}")
    return report, per_fold_payload

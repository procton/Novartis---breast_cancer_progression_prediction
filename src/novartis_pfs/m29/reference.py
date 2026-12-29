"""M29 exact REF_K05_P3 reconstruction across 45 states and treatment components."""

from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Any, Mapping, Sequence

import numpy as np
import pandas as pd

from novartis_pfs.m22.config import (
    B02, T05_SCENARIO as M22_T05_SCENARIO,
    VIEW_COLUMNS as M22_VIEW_COLUMNS,
)
from novartis_pfs.m22.features import assemble_candidate_raw
from novartis_pfs.m22.toxicity import parse_toxicity_raw_main
from novartis_pfs.m27b.reference import FittedK05P3, fit_k05_p3, locate_m26_reference_cache
from novartis_pfs.validation.metric import fold_registry_concordance

from .config import (
    EXPECTED_REF_PRIMARY, M29_CONFIG_FILE_SHA256, REF_FOLD_TOL,
    REF_PRED_TOL, REF_PRIMARY_TOL, STRESS_STATES, sha256_text,
)
from .context import M29Context, slice_frame_by_ids


class M29ReferenceError(RuntimeError):
    """REF_K05_P3 reconstruction or parity failure."""


def array_fingerprint(values: Any) -> str:
    import hashlib
    arr = np.ascontiguousarray(np.asarray(values, dtype="<f8"))
    if not bool(np.isfinite(arr).all()):
        raise M29ReferenceError("Cannot fingerprint non-finite array")
    return hashlib.sha256(arr.tobytes()).hexdigest()


def _pre_fingerprint(pre: Any) -> str:
    return sha256_text(json.dumps(pre.describe(), sort_keys=True, separators=(",", ":")))


def predict_ref_custom(
    fitted: FittedK05P3,
    context: M29Context,
    *,
    compact: pd.DataFrame,
    transfer: pd.DataFrame,
    raw_main: pd.DataFrame,
    ids: Sequence[str],
    scenario_tag: str = "clean",
) -> tuple[np.ndarray, dict[str, np.ndarray]]:
    """Predict REF_K05_P3 from explicit aligned frame inputs (used for perturbations)."""
    qids = [str(p) for p in ids]
    if len(compact) != len(qids) or len(transfer) != len(qids) or len(raw_main) != len(qids):
        raise M29ReferenceError("REF custom prediction frame length mismatch")
    X_compact = fitted.pre_compact.transform(compact.reset_index(drop=True)).reset_index(drop=True)
    raw_a = np.asarray(fitted.model_a.predict(X_compact), dtype=np.float64).reshape(-1)
    a_norm = np.asarray(fitted.norm_a.transform(raw_a), dtype=np.float64).reshape(-1)
    raw_main_va = raw_main.reset_index(drop=True).copy(deep=True)
    if scenario_tag == M22_T05_SCENARIO:
        for g, rare_idx in fitted.tox_factory.rare_indices.items():
            for j in rare_idx:
                col = M22_VIEW_COLUMNS[g][int(j)]
                raw_main_va[col] = ""
    table_va = parse_toxicity_raw_main(raw_main_va, qids)
    blocks_va = fitted.tox_factory.compute_blocks(table_va)
    raw_b2_va = assemble_candidate_raw(B02, compact.reset_index(drop=True), blocks_va)
    X_b2_va = fitted.pre_b2.transform(raw_b2_va).reset_index(drop=True)
    if scenario_tag == "S03_input_ablation":
        X_b2_va = fitted.pre_b2.ablate_acquisition_inputs(X_b2_va).reset_index(drop=True)
    raw_b2 = np.asarray(fitted.model_b2.predict(X_b2_va), dtype=np.float64).reshape(-1)
    b2_norm = np.asarray(fitted.norm_b2.transform(raw_b2), dtype=np.float64).reshape(-1)
    X_p3 = fitted.pre_c_p3.transform(transfer.reset_index(drop=True)).reset_index(drop=True)
    if list(X_p3.columns) != [str(c) for c in fitted.pre_c_p3.describe()["encoded_feature_names"]]:
        raise M29ReferenceError("REF C7 encoded schema mismatch")
    X_arr = X_p3.to_numpy(dtype=np.float64)
    D = np.concatenate([X_arr, X_arr @ fitted.projection_B], axis=1)
    raw_c7 = D @ fitted.coef_c7
    pred = (a_norm + b2_norm + raw_c7) / 3.0
    for name, arr in (("a_raw", raw_a), ("a_norm", a_norm), ("b2_raw", raw_b2), ("b2_norm", b2_norm), ("c7_raw", raw_c7), ("ref", pred)):
        if len(arr) != len(qids) or not bool(np.isfinite(arr).all()):
            raise M29ReferenceError(f"Non-finite REF custom component: {name}")
    return pred, {
        "A0_raw": raw_a, "A0_norm": a_norm, "B2_raw": raw_b2, "B2_norm": b2_norm,
        "C7_raw": raw_c7, "REF": pred,
    }


def _score(context: M29Context, key: tuple[int, int], pred: np.ndarray) -> dict[str, Any]:
    meta = context.fold_index[key]
    val_ids = list(meta["val_ids"])
    arr = np.asarray(pred, dtype=float).reshape(-1)
    if len(arr) != len(val_ids) or not bool(np.isfinite(arr).all()):
        raise M29ReferenceError(f"Invalid REF prediction at {key}")
    events = np.asarray([context.dev_target_lookup[p][0] for p in val_ids], dtype=int)
    times = np.asarray([context.dev_target_lookup[p][1] for p in val_ids], dtype=float)
    sc = fold_registry_concordance(times, arr, events)
    exp = meta["expected"]
    for field, actual in (("n_patients", sc.n), ("events", sc.events), ("censored", sc.censored), ("comparable_pairs", sc.comparable_pairs)):
        if int(actual) != int(exp[field]):
            raise M29ReferenceError(f"Fold count mismatch {field} at {key}")
    return {
        "c_index": float(sc.c_index), "n_patients": int(sc.n), "events": int(sc.events),
        "censored": int(sc.censored), "comparable_pairs": int(sc.comparable_pairs),
    }


def _load_fold_scores(path: Path) -> dict[tuple[int, int], float]:
    if not path.is_file():
        return {}
    try:
        d = json.loads(path.read_text(encoding="utf-8"))
        return {tuple(int(x) for x in k.split(":")): float(v) for k, v in d.get("fold_scores", {}).items()}
    except Exception:
        return {}


def run_reference_reconstruction(context: M29Context) -> dict[str, Any]:
    root = context.repo_root
    keys = sorted(context.fold_index)
    if len(keys) != 15:
        raise M29ReferenceError("Expected 15 outer folds")
    m27b_scores = _load_fold_scores(root / "reports/m27b_reference_verification.json")
    m28_scores = _load_fold_scores(root / "reports/m28_reference_verification.json")
    m26_path, m26_cache = locate_m26_reference_cache(root)
    fold_scores: dict[tuple[int, int], float] = {}
    fold_records: list[dict[str, Any]] = []
    outer_payloads: dict[tuple[int, int], dict[str, Any]] = {}
    clean_components: dict[tuple[int, int], dict[str, np.ndarray]] = {}
    fitted_by_fold: dict[tuple[int, int], FittedK05P3] = {}
    max_diff_m27b = 0.0
    max_diff_m28 = 0.0
    max_m26_diff = 0.0
    m26_compared = 0
    for key in keys:
        t0 = time.perf_counter()
        meta = context.fold_index[key]
        train_ids = list(meta["train_ids"])
        val_ids = list(meta["val_ids"])
        if set(train_ids) & set(val_ids) or set(train_ids) & set(context.confirm_ids) or set(val_ids) & set(context.confirm_ids):
            raise M29ReferenceError(f"Fold isolation failure at {key}")
        fitted = fit_k05_p3(context.m28, train_ids)
        fitted_by_fold[key] = fitted
        # Outer validation predictions on all 45 states.
        preds: dict[str, np.ndarray] = {}
        comp_clean: dict[str, np.ndarray] = {}
        pred_fp: dict[str, str] = {}
        for sid in STRESS_STATES:
            fr = context.frames[sid]
            compact_va = slice_frame_by_ids(fr["compact"], val_ids, context.dev_ids)
            transfer_va = slice_frame_by_ids(fr["transfer_p3"], val_ids, context.dev_ids)
            raw_main_va = slice_frame_by_ids(fr["raw_main"], val_ids, context.dev_ids)
            p, comp = predict_ref_custom(
                fitted, context, compact=compact_va, transfer=transfer_va,
                raw_main=raw_main_va, ids=val_ids, scenario_tag=sid,
            )
            preds[sid] = p
            pred_fp[sid] = array_fingerprint(p)
            if sid == "clean":
                comp_clean = comp
        # Training clean predictions and components.
        fr_train = context.frames["clean"]
        compact_tr = slice_frame_by_ids(fr_train["compact"], train_ids, context.dev_ids)
        transfer_tr = slice_frame_by_ids(fr_train["transfer_p3"], train_ids, context.dev_ids)
        raw_tr = slice_frame_by_ids(fr_train["raw_main"], train_ids, context.dev_ids)
        train_pred, train_comp = predict_ref_custom(
            fitted, context, compact=compact_tr, transfer=transfer_tr,
            raw_main=raw_tr, ids=train_ids, scenario_tag="clean",
        )
        sc = _score(context, key, preds["clean"])
        fold_scores[key] = float(sc["c_index"])
        diff27 = abs(float(sc["c_index"]) - m27b_scores[key]) if key in m27b_scores else None
        diff28 = abs(float(sc["c_index"]) - m28_scores[key]) if key in m28_scores else None
        if diff27 is not None: max_diff_m27b = max(max_diff_m27b, diff27)
        if diff28 is not None: max_diff_m28 = max(max_diff_m28, diff28)
        cache_diff = None
        if m26_cache is not None:
            try:
                cached = np.asarray(m26_cache["folds"][f"{key[0]}:{key[1]}"]["REF_K05_P3"]["clean"], dtype=float).reshape(-1)
                cache_diff = float(np.max(np.abs(cached - preds["clean"])))
                max_m26_diff = max(max_m26_diff, cache_diff)
                m26_compared += 1
            except Exception as exc:
                raise M29ReferenceError(f"M26 cache mismatch at {key}: {exc}") from exc
        comp_meta = {
            "component_a": fitted.metadata["component_a"],
            "component_b2": fitted.metadata["component_b2"],
            "component_c7": fitted.metadata["component_c7"],
            "compact_preprocessor_fingerprint": _pre_fingerprint(fitted.pre_compact),
            "transfer_preprocessor_fingerprint": _pre_fingerprint(fitted.pre_c_p3),
        }
        fold_records.append({
            "fold_key": f"{key[0]}:{key[1]}", "repeat_seed": int(key[0]), "outer_fold": int(key[1]),
            "split_fingerprint": str(meta["expected"]["fingerprint"]),
            "train_membership_sha256": sha256_text("\n".join(train_ids) + "\n"),
            "val_membership_sha256": sha256_text("\n".join(val_ids) + "\n"),
            "n_train": len(train_ids), "n_validation": len(val_ids),
            "clean_c_index": float(sc["c_index"]), "counts": {k: sc[k] for k in ("n_patients", "events", "censored", "comparable_pairs")},
            "abs_diff_vs_m27b_fold_score": diff27, "abs_diff_vs_m28_fold_score": diff28,
            "m26_cache_prediction_max_abs_diff": cache_diff,
            "component_metadata": comp_meta,
            "scenario_prediction_fingerprints": pred_fp,
            "clean_component_fingerprints": {
                k: array_fingerprint(v) for k, v in comp_clean.items()
            },
            "training_prediction_fingerprint": array_fingerprint(train_pred),
            "timing_seconds": float(time.perf_counter() - t0),
        })
        outer_payloads[key] = {
            "predictions": {sid: [float(x) for x in arr] for sid, arr in preds.items()},
            "prediction_fingerprints": pred_fp,
            "training_predictions": [float(x) for x in train_pred],
            "training_prediction_fingerprint": array_fingerprint(train_pred),
            "component_metadata": comp_meta,
        }
        clean_components[key] = comp_clean
    per_repeat: dict[str, list[float]] = {}
    for (seed, _fold), v in sorted(fold_scores.items()):
        per_repeat.setdefault(str(seed), []).append(float(v))
    repeat_means = {k: float(np.mean(v)) for k, v in sorted(per_repeat.items())}
    primary = float(np.mean(list(repeat_means.values())))
    primary_diff = abs(primary - EXPECTED_REF_PRIMARY)
    passed = bool(
        primary_diff <= REF_PRIMARY_TOL
        and (not m27b_scores or max_diff_m27b <= REF_FOLD_TOL)
        and (not m28_scores or max_diff_m28 <= REF_FOLD_TOL)
        and (m26_compared == 0 or max_m26_diff <= REF_PRED_TOL)
        and len(fold_records) == 15
    )
    report = {
        "schema_version": "m29-reference-verification-v1", "milestone": "M29", "date": "2026-12-29",
        "config_file_sha256": M29_CONFIG_FILE_SHA256, "aggregate_only_no_patient_identifiers": True,
        "reference_id": "REF_K05_P3", "expected_clean_primary": EXPECTED_REF_PRIMARY,
        "reconstructed_clean_primary": primary, "primary_abs_diff": float(primary_diff),
        "primary_tolerance": REF_PRIMARY_TOL, "repeat_means": repeat_means,
        "fold_scores": {f"{k[0]}:{k[1]}": float(v) for k, v in sorted(fold_scores.items())},
        "max_abs_fold_score_diff_vs_m27b": float(max_diff_m27b) if m27b_scores else None,
        "max_abs_fold_score_diff_vs_m28": float(max_diff_m28) if m28_scores else None,
        "m26_reference_cache_path": str(m26_path.relative_to(root)) if m26_path is not None else None,
        "m26_cache_folds_compared": int(m26_compared),
        "m26_cache_prediction_max_abs_diff": float(max_m26_diff) if m26_compared else None,
        "all_45_states_predicted": True, "outer_fold_count": len(fold_records),
        "context_build_wall_seconds": float(context.build_wall_seconds),
        "outer_reference_total_seconds": float(sum(r["timing_seconds"] for r in fold_records)),
        "per_fold": fold_records, "all_checks_passed": passed,
        "status": "PASS" if passed else "FAIL",
    }
    if not passed:
        raise M29ReferenceError(f"REF_K05_P3 reconstruction failed: primary={primary} diff={primary_diff} m27b={max_diff_m27b} m28={max_diff_m28} m26={max_m26_diff}")
    return {
        "report": report, "outer_payloads": outer_payloads,
        "clean_components": clean_components, "fitted_by_fold": fitted_by_fold,
    }

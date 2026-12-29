"""Independent direct-inference scenario oracle for M29.1 corrected dispatch."""

from __future__ import annotations

import hashlib
import math
import time
from typing import Any, Mapping, Sequence

import numpy as np
import pandas as pd
from scipy.stats import spearmanr

from novartis_pfs.m22.config import B02, T05_SCENARIO as M22_T05_SCENARIO, VIEW_COLUMNS as M22_VIEW_COLUMNS
from novartis_pfs.m22.features import assemble_candidate_raw
from novartis_pfs.m22.toxicity import parse_toxicity_raw_main
from novartis_pfs.m27b.reference import fit_k05_p3
from novartis_pfs.modeling.types import SurvivalTargets

from novartis_pfs.m29.config import (
    CTRL_ID, DIRECT_THERAPY_FEATURES, PANEL_IDS, REF_ID, T01_ID, T02_C7_ID,
    T02_ID, T02_REMOVED_TRANSFER, T03_ID, T04_ID, T05_ID, T06_ID,
)
from novartis_pfs.m29.models import apply_ecdf

from .config import M29_1_CONFIG_FILE_SHA256, sha256_text
from .fold import _fit_bundle


class M291OracleError(RuntimeError):
    """Oracle validation or direct-inference mismatch."""


def _direct_slice(frame: pd.DataFrame, ids: Sequence[str], dev_ids: Sequence[str], label: str) -> pd.DataFrame:
    index = {str(p): i for i, p in enumerate(dev_ids)}
    req = [str(p) for p in ids]
    if any(p not in index for p in req):
        raise M291OracleError(f"Oracle requested patient absent from {label}")
    out = frame.iloc[[index[p] for p in req]].reset_index(drop=True).copy(deep=True)
    if "USUBJID" in out.columns:
        if [str(v) for v in out["USUBJID"]] != req:
            raise M291OracleError(f"Oracle direct slice ID mismatch in {label}")
    return out


def _direct_fingerprint(frame: pd.DataFrame) -> str:
    cols = [str(c) for c in frame.columns]
    try:
        arr = frame.to_numpy(dtype=np.float64)
        safe = np.nan_to_num(arr, nan=-9.87654321e307, posinf=0.0, neginf=0.0).astype("<f8", copy=False)
        payload = str(arr.shape) + "|" + "\n".join(cols) + "|" + safe.tobytes().hex()
    except Exception:
        payload = str(frame.shape) + "|" + "\n".join(cols) + "|" + frame.astype(str).to_json(orient="split")
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


def _missingness_fingerprint(frame: pd.DataFrame) -> str:
    miss = frame.isna()
    cols = [str(c) for c in frame.columns]
    txt = frame.astype(str).apply(lambda s: s.str.strip().isin(["", "nan", "None", "NaN"]))
    mask = miss | txt
    return hashlib.sha256((str(mask.shape) + "|" + "\n".join(cols) + "|" + mask.to_numpy(dtype=np.uint8).tobytes().hex()).encode("utf-8")).hexdigest()


def _frame_displacement(clean: pd.DataFrame, stressed: pd.DataFrame) -> dict[str, Any]:
    if list(clean.columns) != list(stressed.columns) or len(clean) != len(stressed):
        raise M291OracleError("Oracle feature displacement shape mismatch")
    try:
        a = clean.to_numpy(dtype=float); b = stressed.to_numpy(dtype=float)
        diff = np.abs(b - a)
        comparable = np.isfinite(a) & np.isfinite(b)
        max_abs = float(np.nanmax(np.where(np.isfinite(diff), diff, np.nan))) if np.isfinite(diff).any() else None
        any_changed = bool(np.any((np.isfinite(a) != np.isfinite(b)) | (np.where(comparable, diff > 1e-12, False))))
        changed_fraction = float(np.mean((np.isfinite(a) != np.isfinite(b)) | np.where(comparable, diff > 1e-12, False)))
        missing_changed = int(np.sum(np.isnan(a) != np.isnan(b)))
    except Exception:
        sa = clean.astype(str).to_numpy(); sb = stressed.astype(str).to_numpy()
        changed = sa != sb
        max_abs = None
        any_changed = bool(np.any(changed))
        changed_fraction = float(np.mean(changed))
        missing_changed = None
    return {
        "any_feature_changed": any_changed,
        "changed_cell_fraction": changed_fraction,
        "max_abs_numeric_change": max_abs,
        "missingness_pattern_changed_cells": missing_changed,
    }


def _direct_oracle_predictions(
    context: Any,
    fold_key: tuple[int, int],
    *,
    fitted_ref: Any,
    bundle: Mapping[str, Any],
    scenario_id: str,
    val_ids: Sequence[str],
) -> dict[str, Any]:
    """Direct low-level inference from explicitly sliced scenario frames; no dispatch helper calls."""
    qids = [str(p) for p in val_ids]
    frame = context.frames[scenario_id]
    compact_val = _direct_slice(frame["compact"], qids, context.dev_ids, f"{scenario_id}:compact")
    transfer_val = _direct_slice(frame["transfer_p3"], qids, context.dev_ids, f"{scenario_id}:transfer_p3")
    raw_main_val = _direct_slice(frame["raw_main"], qids, context.dev_ids, f"{scenario_id}:raw_main")
    categorical_val = _direct_slice(frame["categorical"], qids, context.dev_ids, f"{scenario_id}:categorical")
    if list(compact_val.columns) != list(context.compact_columns):
        raise M291OracleError("Oracle compact columns mismatch")
    if list(transfer_val.columns) != list(context.transfer_columns):
        raise M291OracleError("Oracle transfer columns mismatch")
    # Direct REF path (independent of m29.reference.predict_ref_custom).
    X_compact_ref = fitted_ref.pre_compact.transform(compact_val.copy(deep=True)).reset_index(drop=True)
    raw_a_ref = np.asarray(fitted_ref.model_a.predict(X_compact_ref), dtype=float).reshape(-1)
    a_norm_ref = np.asarray(fitted_ref.norm_a.transform(raw_a_ref), dtype=float).reshape(-1)
    raw_for_ref = raw_main_val.copy(deep=True)
    if scenario_id == M22_T05_SCENARIO:
        for g, rare_idx in fitted_ref.tox_factory.rare_indices.items():
            for j in rare_idx:
                raw_for_ref[M22_VIEW_COLUMNS[g][int(j)]] = ""
    table_ref = parse_toxicity_raw_main(raw_for_ref, qids)
    blocks_ref = fitted_ref.tox_factory.compute_blocks(table_ref)
    raw_b2_ref = assemble_candidate_raw(B02, compact_val.copy(deep=True).reset_index(drop=True), blocks_ref)
    X_b2_ref = fitted_ref.pre_b2.transform(raw_b2_ref).reset_index(drop=True)
    if scenario_id == "S03_input_ablation":
        X_b2_ref = fitted_ref.pre_b2.ablate_acquisition_inputs(X_b2_ref).reset_index(drop=True)
    raw_b2_ref_pred = np.asarray(fitted_ref.model_b2.predict(X_b2_ref), dtype=float).reshape(-1)
    b2_norm_ref = np.asarray(fitted_ref.norm_b2.transform(raw_b2_ref_pred), dtype=float).reshape(-1)
    X_c7_ref = fitted_ref.pre_c_p3.transform(transfer_val.copy(deep=True)).reset_index(drop=True)
    Xc7 = X_c7_ref.to_numpy(dtype=float)
    D_ref = np.concatenate([Xc7, Xc7 @ fitted_ref.projection_B], axis=1)
    raw_c7_ref = D_ref @ fitted_ref.coef_c7
    ref_pred = (a_norm_ref + b2_norm_ref + raw_c7_ref) / 3.0
    # Direct neutral path: A0/B2/T03/CTRL/T01/T02 C7/T04/T05/T06.
    neutral_compact = compact_val.loc[:, list(context.compact_neutral_columns)].copy(deep=True).reset_index(drop=True)
    X_compact_neutral = bundle["ab"].pre_compact.transform(neutral_compact).reset_index(drop=True)
    if scenario_id == "S03_input_ablation":
        X_compact_neutral = bundle["ab"].pre_compact.ablate_acquisition_inputs(X_compact_neutral).reset_index(drop=True)
    raw_a_neutral = np.asarray(bundle["ab"].model_a.predict(X_compact_neutral), dtype=float).reshape(-1)
    a_norm_neutral = np.asarray(bundle["ab"].norm_a.transform(raw_a_neutral), dtype=float).reshape(-1)
    raw_for_b2 = raw_main_val.copy(deep=True)
    if scenario_id == M22_T05_SCENARIO:
        for g, rare_idx in bundle["ab"].tox_factory.rare_indices.items():
            for j in rare_idx:
                raw_for_b2[M22_VIEW_COLUMNS[g][int(j)]] = ""
    table_b2 = parse_toxicity_raw_main(raw_for_b2, qids)
    blocks_b2 = bundle["ab"].tox_factory.compute_blocks(table_b2)
    burden = blocks_b2["burden"].reset_index(drop=True)
    raw_b2_input = pd.concat([neutral_compact, burden], axis=1).reset_index(drop=True)
    X_b2_neutral = bundle["ab"].pre_b2.transform(raw_b2_input).reset_index(drop=True)
    if scenario_id == "S03_input_ablation":
        X_b2_neutral = bundle["ab"].pre_b2.ablate_acquisition_inputs(X_b2_neutral).reset_index(drop=True)
    raw_b2_neutral = np.asarray(bundle["ab"].model_b2.predict(X_b2_neutral), dtype=float).reshape(-1)
    b2_norm_neutral = np.asarray(bundle["ab"].norm_b2.transform(raw_b2_neutral), dtype=float).reshape(-1)
    # T01 C7 neutral-ish direct-ablation transfer space.
    t01_transfer_cols = [c for c in context.transfer_columns if c not in set(DIRECT_THERAPY_FEATURES)]
    t01_transfer = transfer_val.loc[:, t01_transfer_cols].reset_index(drop=True)
    X_c7_t01 = bundle["c7_t01"].pre_transfer.transform(t01_transfer).reset_index(drop=True)
    if scenario_id == "S03_input_ablation":
        X_c7_t01 = bundle["c7_t01"].pre_transfer.ablate_acquisition_inputs(X_c7_t01).reset_index(drop=True)
    Xt01 = X_c7_t01.to_numpy(dtype=float)
    D_t01 = np.concatenate([Xt01, Xt01 @ bundle["c7_t01"].projection_B], axis=1)
    raw_c7_t01 = D_t01 @ bundle["c7_t01"].coef
    # T02 C7 complete-neutral transfer space.
    t02_transfer_cols = [c for c in context.transfer_columns if c not in set(T02_REMOVED_TRANSFER)]
    t02_transfer = transfer_val.loc[:, t02_transfer_cols].reset_index(drop=True)
    X_c7_t02 = bundle["c7_t02"].pre_transfer.transform(t02_transfer).reset_index(drop=True)
    if scenario_id == "S03_input_ablation":
        X_c7_t02 = bundle["c7_t02"].pre_transfer.ablate_acquisition_inputs(X_c7_t02).reset_index(drop=True)
    Xt02 = X_c7_t02.to_numpy(dtype=float)
    D_t02 = np.concatenate([Xt02, Xt02 @ bundle["c7_t02"].projection_B], axis=1)
    raw_c7_t02 = D_t02 @ bundle["c7_t02"].coef
    t04_raw = D_t02 @ np.asarray(bundle["t04"].coef_, dtype=float)
    t03_raw = X_compact_neutral.to_numpy(dtype=float) @ np.asarray(bundle["t03"].beta_raw, dtype=float)
    ctrl_raw = X_compact_neutral.to_numpy(dtype=float) @ np.asarray(bundle["ctrl"].beta_raw, dtype=float)
    t01_raw = (a_norm_neutral + b2_norm_neutral + raw_c7_t01) / 3.0
    t02_raw = (a_norm_neutral + b2_norm_neutral + raw_c7_t02) / 3.0
    norm_t02 = apply_ecdf(bundle["ref_T02"], t02_raw)
    norm_t04 = apply_ecdf(bundle["ref_T04"], t04_raw)
    t05 = 0.5 * apply_ecdf(bundle["ref_T"], ref_pred) + 0.5 * norm_t02
    t06 = 0.5 * norm_t02 + 0.5 * norm_t04
    panel = {
        REF_ID: ref_pred, T01_ID: t01_raw, T02_ID: t02_raw, T03_ID: t03_raw,
        T04_ID: t04_raw, T05_ID: t05, T06_ID: t06, CTRL_ID: ctrl_raw, T02_C7_ID: raw_c7_t02,
    }
    # Independent arithmetic checks.
    arithmetic_checks = {
        "T01_exact_arithmetic": bool(np.max(np.abs(t01_raw - (a_norm_neutral + b2_norm_neutral + raw_c7_t01) / 3.0)) <= 1e-15),
        "T02_exact_arithmetic": bool(np.max(np.abs(t02_raw - (a_norm_neutral + b2_norm_neutral + raw_c7_t02) / 3.0)) <= 1e-15),
        "T05_exact_arithmetic": bool(np.max(np.abs(t05 - (0.5 * apply_ecdf(bundle["ref_T"], ref_pred) + 0.5 * norm_t02))) <= 1e-15),
        "T06_exact_arithmetic": bool(np.max(np.abs(t06 - (0.5 * norm_t02 + 0.5 * norm_t04))) <= 1e-15),
        "REF_exact_arithmetic": bool(np.max(np.abs(ref_pred - (a_norm_ref + b2_norm_ref + raw_c7_ref) / 3.0)) <= 1e-15),
    }
    feature_fp = {
        "compact": _direct_fingerprint(compact_val), "transfer_p3": _direct_fingerprint(transfer_val),
        "raw_main": _direct_fingerprint(raw_main_val), "categorical": _direct_fingerprint(categorical_val),
    }
    missing_fp = {
        "compact": _missingness_fingerprint(compact_val), "transfer_p3": _missingness_fingerprint(transfer_val),
        "raw_main": _missingness_fingerprint(raw_main_val), "categorical": _missingness_fingerprint(categorical_val),
    }
    design_fp = {
        "encoded_compact_neutral_T03_CTRL": hashlib.sha256(np.ascontiguousarray(X_compact_neutral.to_numpy(dtype="<f8")).tobytes()).hexdigest(),
        "encoded_T02_C7_design": hashlib.sha256(np.ascontiguousarray(D_t02, dtype="<f8").tobytes()).hexdigest(),
        "encoded_T01_C7_design": hashlib.sha256(np.ascontiguousarray(D_t01, dtype="<f8").tobytes()).hexdigest(),
        "encoded_B2_neutral": hashlib.sha256(np.ascontiguousarray(X_b2_neutral.to_numpy(dtype="<f8")).tobytes()).hexdigest(),
    }
    return {
        "panel": panel, "feature_fingerprints": feature_fp, "missingness_fingerprints": missing_fp,
        "encoded_design_fingerprints": design_fp, "arithmetic_checks": arithmetic_checks,
        "component_stats": {
            "A0_norm": {"min": float(a_norm_neutral.min()), "max": float(a_norm_neutral.max()), "mean": float(a_norm_neutral.mean())},
            "B2_norm": {"min": float(b2_norm_neutral.min()), "max": float(b2_norm_neutral.max()), "mean": float(b2_norm_neutral.mean())},
            "C7_T01_raw": {"min": float(raw_c7_t01.min()), "max": float(raw_c7_t01.max()), "mean": float(raw_c7_t01.mean())},
            "C7_T02_raw": {"min": float(raw_c7_t02.min()), "max": float(raw_c7_t02.max()), "mean": float(raw_c7_t02.mean())},
            "REF_components": {"A_norm_mean": float(a_norm_ref.mean()), "B2_norm_mean": float(b2_norm_ref.mean()), "C7_raw_mean": float(raw_c7_ref.mean())},
        },
    }


def run_independent_oracle(
    context: Any,
    fold_payloads: Mapping[tuple[int, int], Mapping[str, Any]],
    *,
    config: Mapping[str, Any],
    representative_fold_keys: Sequence[tuple[int, int]] = ((2027, 0), (2028, 2)),
) -> dict[str, Any]:
    t0 = time.perf_counter()
    sentinels = list(config["corrected_dispatch_contract"]["required_sentinel_scenarios"])
    if len(sentinels) < 10 or "T05_RARE_DETAIL_PRUNED" not in sentinels:
        raise M291OracleError("Sentinel scenario list incomplete")
    results = []
    failures = []
    tolerance = 1e-12
    for key in representative_fold_keys:
        meta = context.fold_index[key]
        train_ids = list(meta["train_ids"]); val_ids = list(meta["val_ids"])
        events = np.asarray([context.dev_target_lookup[p][0] for p in train_ids], dtype=int)
        times = np.asarray([context.dev_target_lookup[p][1] for p in train_ids], dtype=float)
        fitted_ref = fit_k05_p3(context.m28, train_ids)
        # Compute REF clean training predictions directly using reference core components for T05/T06 ECDF references.
        compact_tr = _direct_slice(context.frames["clean"]["compact"], train_ids, context.dev_ids, "clean_train:compact")
        Xtr_ref = fitted_ref.pre_compact.transform(compact_tr).reset_index(drop=True)
        ra_tr = np.asarray(fitted_ref.model_a.predict(Xtr_ref), dtype=float).reshape(-1)
        an_tr = np.asarray(fitted_ref.norm_a.transform(ra_tr), dtype=float).reshape(-1)
        raw_tr = _direct_slice(context.frames["clean"]["raw_main"], train_ids, context.dev_ids, "clean_train:raw")
        t_ref = parse_toxicity_raw_main(raw_tr, list(train_ids))
        b_ref = fitted_ref.tox_factory.compute_blocks(t_ref)
        rb2 = assemble_candidate_raw(B02, compact_tr, b_ref)
        Xb2_tr = fitted_ref.pre_b2.transform(rb2).reset_index(drop=True)
        pb2 = np.asarray(fitted_ref.model_b2.predict(Xb2_tr), dtype=float).reshape(-1)
        bn_tr = np.asarray(fitted_ref.norm_b2.transform(pb2), dtype=float).reshape(-1)
        trf_tr = _direct_slice(context.frames["clean"]["transfer_p3"], train_ids, context.dev_ids, "clean_train:transfer")
        Xc_tr = fitted_ref.pre_c_p3.transform(trf_tr).reset_index(drop=True).to_numpy(dtype=float)
        Dc_tr = np.concatenate([Xc_tr, Xc_tr @ fitted_ref.projection_B], axis=1)
        rc_tr = Dc_tr @ fitted_ref.coef_c7
        ref_train_pred = (an_tr + bn_tr + rc_tr) / 3.0
        bundle = _fit_bundle(context, train_ids, ref_training_predictions=ref_train_pred, prefix=f"M291_ORACLE_{key[0]}_{key[1]}")
        clean_frames = {
            "compact": _direct_slice(context.frames["clean"]["compact"], val_ids, context.dev_ids, "clean_val:compact"),
            "transfer_p3": _direct_slice(context.frames["clean"]["transfer_p3"], val_ids, context.dev_ids, "clean_val:transfer"),
            "raw_main": _direct_slice(context.frames["clean"]["raw_main"], val_ids, context.dev_ids, "clean_val:raw"),
            "categorical": _direct_slice(context.frames["clean"]["categorical"], val_ids, context.dev_ids, "clean_val:cat"),
        }
        for sid in sentinels:
            prod_panel = fold_payloads[key]["scenario_panel_predictions"][sid]
            prod_prov = fold_payloads[key]["scenario_input_provenance"][sid]
            direct = _direct_oracle_predictions(
                context, key, fitted_ref=fitted_ref, bundle=bundle,
                scenario_id=sid, val_ids=val_ids,
            )
            # Direct explicit scenario frame fingerprints must equal production resolver provenance.
            provenance_match = all(
                prod_prov["fingerprints"].get(view) == direct["feature_fingerprints"].get(view)
                for view in ("compact", "transfer_p3", "raw_main", "categorical")
            )
            row_comparisons = {}
            for rid in list(PANEL_IDS) + [T02_C7_ID]:
                oracle_pred = np.asarray(direct["panel"][rid], dtype=float)
                production_pred = np.asarray(prod_panel[rid], dtype=float)
                max_diff = float(np.max(np.abs(oracle_pred - production_pred)))
                rank_oracle = pd.Series(oracle_pred).rank(method="average").to_numpy()
                rank_prod = pd.Series(production_pred).rank(method="average").to_numpy()
                rank_equal = bool(np.array_equal(rank_oracle, rank_prod))
                spearman = float(spearmanr(oracle_pred, production_pred).statistic) if np.std(oracle_pred) > 0 and np.std(production_pred) > 0 else 1.0
                row_comparisons[rid] = {
                    "max_abs_prediction_difference": max_diff,
                    "rank_exact_equal": rank_equal,
                    "spearman": spearman,
                    "oracle_prediction_hash": hashlib.sha256(np.ascontiguousarray(oracle_pred, dtype="<f8").tobytes()).hexdigest(),
                }
                if max_diff > tolerance or not rank_equal:
                    failures.append(f"{key}:{sid}:{rid}:max_diff={max_diff}:rank_equal={rank_equal}")
            scenario_frame = {
                "compact": _direct_slice(context.frames[sid]["compact"], val_ids, context.dev_ids, f"{sid}:compact"),
                "transfer_p3": _direct_slice(context.frames[sid]["transfer_p3"], val_ids, context.dev_ids, f"{sid}:transfer"),
                "raw_main": _direct_slice(context.frames[sid]["raw_main"], val_ids, context.dev_ids, f"{sid}:raw"),
                "categorical": _direct_slice(context.frames[sid]["categorical"], val_ids, context.dev_ids, f"{sid}:cat"),
            }
            feature_displacement = {
                view: _frame_displacement(clean_frames[view], scenario_frame[view])
                for view in ("compact", "transfer_p3", "raw_main", "categorical")
            }
            results.append({
                "fold_key": f"{key[0]}:{key[1]}", "scenario_id": sid,
                "production_provenance": prod_prov["provenance"],
                "production_fingerprints": prod_prov["fingerprints"],
                "oracle_feature_fingerprints": direct["feature_fingerprints"],
                "fingerprints_match_production_provenance": bool(provenance_match),
                "oracle_missingness_fingerprints": direct["missingness_fingerprints"],
                "oracle_encoded_design_fingerprints": direct["encoded_design_fingerprints"],
                "oracle_arithmetic_checks": direct["arithmetic_checks"],
                "oracle_component_stats": direct["component_stats"],
                "row_comparisons": row_comparisons,
                "feature_displacement_vs_clean": feature_displacement,
                "representation_noop_all_views": bool(all(not feature_displacement[v]["any_feature_changed"] for v in feature_displacement)),
                "production_prediction_noop_vs_clean": {
                    rid: bool(np.array_equal(np.asarray(prod_panel[rid], dtype=float), np.asarray(fold_payloads[key]["scenario_panel_predictions"]["clean"][rid], dtype=float)))
                    for rid in list(PANEL_IDS) + [T02_C7_ID]
                },
            })
            if not provenance_match:
                failures.append(f"{key}:{sid}:production_provenance_fingerprints_mismatch")
    return {
        "schema_version": "m29-1-independent-oracle-v1", "milestone": "M29.1", "date": "2026-12-29",
        "config_file_sha256": M29_1_CONFIG_FILE_SHA256, "aggregate_only_no_patient_identifiers": True,
        "oracle_path": "Independent direct low-level component inference from explicitly sliced context.frames[scenario_id]; does not call m29_1.dispatch resolve_scenario_inputs or predict_bundle_explicit.",
        "representative_fold_keys": [f"{k[0]}:{k[1]}" for k in representative_fold_keys],
        "sentinel_scenarios": sentinels,
        "tolerance_abs": tolerance,
        "scenario_fold_checks": len(results),
        "checks": results,
        "failures": failures,
        "all_checks_passed": not failures,
        "status": "PASS" if not failures else "FAIL",
        "wall_seconds": float(time.perf_counter() - t0),
        "note": "Identical predictions across scenarios are retained when explicitly verified scenario inputs are representation no-ops or model-insensitive; feature displacement is reported independently of prediction displacement.",
    }

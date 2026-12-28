"""M24A per-fold candidate fitting, normalization, stress prediction and checkpointing."""

from __future__ import annotations

import hashlib
import json
import math
import time
from pathlib import Path
from typing import Any, Mapping, Sequence

import numpy as np
import pandas as pd
from scipy.stats import spearmanr

from novartis_pfs.m14b.k03 import fit_component_a, fit_component_b
from novartis_pfs.m19.features import make_compact_preprocessor
from novartis_pfs.m21_1.fold_utils import reconstruct_fold_matrices
from novartis_pfs.m21_1.math_core import build_projection_transform, fingerprint_array
from novartis_pfs.m23.config import ALL_SCENARIOS as M23_ALL_SCENARIOS, TOXICITY_SPECIFIC_SCENARIOS
from novartis_pfs.m23.normalization import fit_normalization_state, StepECDF
from novartis_pfs.m24a.config import compact_canonical_json, sha256_text
from novartis_pfs.m24a.ecg import ECGBlockScaler, M24AECGError
from novartis_pfs.m24a.store import M24AStore
from novartis_pfs.modeling.m6_models import fit_pairwise_ranking_linear
from novartis_pfs.modeling.types import SurvivalTargets
from novartis_pfs.validation.isolation import FoldIsolationGuard
from novartis_pfs.validation.metric import fold_registry_concordance

from .context import ALL_M24A_SCENARIO_ORDER, ALL_M24A_SCENARIOS, M24AContext, NEW_ECG_STRESSES


class M24AFoldError(RuntimeError):
    """M24A fold fit, parity, leakage or integrity failure."""


def _select_rows(df: pd.DataFrame, ids: Sequence[str], all_ids: Sequence[str]) -> pd.DataFrame:
    pos = {str(p): i for i, p in enumerate(all_ids)}
    idx = []
    for p in ids:
        if str(p) not in pos:
            raise M24AFoldError(f"Patient identifier absent from context alignment: {p}")
        idx.append(pos[str(p)])
    out = df.iloc[idx].reset_index(drop=True).copy()
    return out


def _finite(vals: Sequence[float] | np.ndarray, label: str) -> np.ndarray:
    arr = np.asarray(vals, dtype=np.float64).reshape(-1)
    if not bool(np.isfinite(arr).all()):
        raise M24AFoldError(f"Non-finite predictions for {label}")
    return arr


def _c_index(times: np.ndarray, events: np.ndarray, pred: np.ndarray, label: str) -> float:
    arr = _finite(pred, label)
    sc = fold_registry_concordance(times, arr, events)
    return float(sc.c_index)


def _array_stats(arr: np.ndarray) -> dict[str, Any]:
    a = np.asarray(arr, dtype=np.float64).reshape(-1)
    if not bool(np.isfinite(a).all()):
        raise M24AFoldError("Non-finite array in stats")
    vals, counts = np.unique(a, return_counts=True)
    n = len(a)
    total_pairs = n * (n - 1) // 2
    ties = int(sum(int(c) * (int(c) - 1) // 2 for c in counts))
    return {
        "n": int(n), "min": float(np.min(a)), "max": float(np.max(a)),
        "mean": float(np.mean(a)), "std_ddof0": float(np.std(a, ddof=0)),
        "quantiles_05_25_50_75_95": [float(v) for v in np.quantile(a, [0.05, 0.25, 0.50, 0.75, 0.95])],
        "unique_count": int(len(vals)), "tie_pair_count": int(ties),
        "tie_pair_fraction": float(ties / total_pairs) if total_pairs > 0 else None,
    }


def _block_sha256(frame: pd.DataFrame) -> str:
    cols = list(frame.columns)
    vals = frame.to_numpy(dtype=object)
    payload = []
    for row in vals:
        payload.append([None if (isinstance(v, float) and not np.isfinite(v)) or pd.isna(v) else float(v) for v in row])
    return sha256_text(compact_canonical_json({"columns": cols, "values": payload}))


def _load_m21_1_ckpt(context: M24AContext, key: tuple[int, int]) -> dict[str, Any]:
    p = context.m21_1_checkpoint_root / f"fold_{key[0]}_{key[1]}.json"
    if not p.is_file():
        raise M24AFoldError(f"M21.1 checkpoint missing: {p}")
    data = json.loads(p.read_text(encoding="utf-8"))
    base = {k: v for k, v in data.items() if k != "checkpoint_sha256"}
    if sha256_text(compact_canonical_json(base)) != data.get("checkpoint_sha256"):
        raise M24AFoldError(f"M21.1 checkpoint checksum mismatch: {p.name}")
    ref = context.m23_config["reference_contract"]
    expected = {
        "schema_version": "m21-1-fold-checkpoint-v1",
        "config_sha256": ref["m21_1_config_sha256"],
        "experiment_fingerprint": ref["m21_1_experiment_fingerprint"],
        "repeat_seed": int(key[0]),
        "outer_fold": int(key[1]),
    }
    for k, v in expected.items():
        if data.get(k) != v:
            raise M24AFoldError(f"M21.1 checkpoint identity mismatch {k}")
    return data


def _linear_fit_predict(
    *,
    design_train: np.ndarray,
    design_cols: Sequence[str],
    targets: SurvivalTargets,
    model_id: str,
    block_names: Sequence[str],
    base_predictor,  # callable sid -> base matrix (val) or None for train
    scenario_order: Sequence[str],
    block_scaler: ECGBlockScaler,
    raw_block_by_sid: Mapping[str, pd.DataFrame],
    t_scenarios: set[str],
) -> dict[str, Any]:
    block_names = list(block_names)
    # raw_block_by_sid["__train__"] is set by caller
    train_raw_block = raw_block_by_sid["__train__"]
    Etr = block_scaler.transform(train_raw_block)
    Dtr = np.concatenate([design_train, Etr], axis=1)
    df_tr = pd.DataFrame(Dtr, columns=list(design_cols) + block_names)
    model = fit_pairwise_ranking_linear(
        df_tr, targets, model_id=model_id, config_id=f"{model_id}_fixed",
        l2=1.0, max_iter=400,
    )
    if model.diagnostics.get("convergence_status") != "converged":
        raise M24AFoldError(f"Linear ranker did not converge: {model_id}")
    train_raw = np.asarray(model.predict(df_tr), dtype=np.float64)
    coef = model.coef_.to_numpy(dtype=np.float64)
    block_coefs = {name: float(coef[len(design_cols) + j]) for j, name in enumerate(block_names)}
    preds: dict[str, np.ndarray] = {}
    clean_pred = None
    for sid in scenario_order:
        if sid != "clean" and sid in t_scenarios:
            if clean_pred is None:
                raise M24AFoldError("clean scenario must precede T scenarios")
            preds[sid] = clean_pred.copy()
            continue
        base = base_predictor(sid)
        if base is None:
            base = design_train if sid == "clean" else None
        E = block_scaler.transform(raw_block_by_sid[sid])
        D = np.concatenate([base, E], axis=1)
        df = pd.DataFrame(D, columns=list(design_cols) + block_names)
        p = np.asarray(model.predict(df), dtype=np.float64)
        if sid == "clean":
            clean_pred = p.copy()
        preds[sid] = p
    return {
        "model": model,
        "train_raw": train_raw,
        "preds": preds,
        "block_squared_l2": float(np.sum(coef[len(design_cols):] ** 2)),
        "base_squared_l2": float(np.sum(coef[:len(design_cols)] ** 2)),
        "block_coefficients": block_coefs,
        "n_features": int(len(coef)),
        "n_design_columns": int(len(design_cols)),
        "diagnostics": dict(model.diagnostics),
    }


def ensure_m24a_fold(
    *,
    context: M24AContext,
    cfg: Mapping[str, Any],
    config_sha: str,
    fingerprint: str,
    store: M24AStore,
    key: tuple[int, int],
    active_qrspr: Sequence[str],
    active_control: Sequence[str],
    control_source_key: str,
    qualification: Mapping[str, Any],
) -> dict[str, Any]:
    t_start = time.perf_counter()
    meta = context.fold_index[key]
    split_fp = str(meta["expected"]["fingerprint"])
    cached = store.load_fold(key, split_fp) if store is not None else None
    if cached is not None:
        return cached
    train_ids = [str(p) for p in meta["train_ids"]]
    val_ids = [str(p) for p in meta["val_ids"]]
    if set(train_ids) & set(val_ids) or not set(train_ids).isdisjoint(context.confirm_ids) or not set(val_ids).isdisjoint(context.confirm_ids):
        raise M24AFoldError(f"Fold isolation violation at {key}")
    guard = FoldIsolationGuard(train_ids, protected_ids=context.confirm_ids + val_ids, stage=f"m24a_fold:{key[0]}:{key[1]}")
    guard.assert_fit_ids(train_ids)
    targets_train = SurvivalTargets(
        event=np.asarray([context.dev_target_lookup[p][0] for p in train_ids], dtype=int),
        time=np.asarray([context.dev_target_lookup[p][1] for p in train_ids], dtype=float),
    )
    val_times = np.asarray([context.dev_target_lookup[p][1] for p in val_ids], dtype=float)
    val_events = np.asarray([context.dev_target_lookup[p][0] for p in val_ids], dtype=int)
    ck = context.m23_checkpoints[key]
    # Accepted raw component predictions for all M23 scenarios + extended new ECG stresses.
    def _accepted_comp(comp: str) -> dict[str, Any]:
        raw_ck = ck["raw_validation_predictions"][comp]
        tr_ck = np.asarray(ck["training_raw_predictions"][comp], dtype=np.float64)
        if len(tr_ck) != len(train_ids) or not bool(np.isfinite(tr_ck).all()):
            raise M24AFoldError(f"Accepted {comp} training raw invalid at {key}")
        by_sid: dict[str, np.ndarray] = {}
        for sid in ALL_M24A_SCENARIO_ORDER:
            if sid == "clean":
                arr = raw_ck["clean"]
            elif sid in M23_ALL_SCENARIOS:
                arr = raw_ck[sid]
            elif sid == "E06_ALL_ECG_UNAVAILABLE":
                arr = raw_ck["S05a_ecg_absent"]
            else:
                arr = raw_ck["clean"]
            a = np.asarray(arr, dtype=np.float64)
            if len(a) != len(val_ids) or not bool(np.isfinite(a).all()):
                raise M24AFoldError(f"Accepted component {comp} invalid at {key}:{sid}")
            by_sid[sid] = a
        return {"train_raw": tr_ck, "preds": by_sid}

    accepted = {comp: _accepted_comp(comp) for comp in ("A0", "B0", "B2", "C0", "C7", "C8")}
    # Reconstruct accepted M21.1/M21 transfer fold matrices and verify projection integrity.
    matrices = reconstruct_fold_matrices(context.m21, key, context.m21_config)
    if matrices["train_ids"] != train_ids or matrices["val_ids"] != val_ids:
        raise M24AFoldError(f"Reconstructed M21 fold alignment mismatch at {key}")
    m21_1_ck = _load_m21_1_ckpt(context, key)
    x_names = [str(c) for c in matrices["x_names"]]
    if list(m21_1_ck["feature_ordering"]["X_feature_names"]) != x_names:
        raise M24AFoldError(f"X feature ordering mismatch vs M21.1 at {key}")
    Xtr = np.asarray(matrices["Xtr"], dtype=np.float64)
    Ztr = np.asarray(matrices["Ztr"], dtype=np.float64)
    X_val = {sid: np.asarray(matrices["X_val_by_sid"][sid], dtype=np.float64) for sid in matrices["X_val_by_sid"]}
    tol = context.m21_1_config["numerical_tolerances"]
    proj_transform, proj_stats = build_projection_transform(
        Xtr, Ztr, rank_abs_tol=float(tol["rank_abs_tol"]), rank_rel_tol=float(tol["rank_rel_tol"]),
        near_thresholds=tol["near_duplicate_corr_thresholds"],
    )
    transform_fp = fingerprint_array(proj_transform.B) + ":" + fingerprint_array(proj_transform.V_res)
    recorded_tf_fp = m21_1_ck["projection_diagnostics"]["transform_fingerprint"]
    rec_ps = m21_1_ck["projection_diagnostics"]["projection_stats"]
    stat_keys = ("rank_x", "rank_z", "rank_w", "rank_z_parallel", "rank_z_residual", "z_frobenius_squared", "parallel_frobenius_squared", "residual_frobenius_squared", "B_max_abs_entry", "x_rank_cutoff", "residual_rank_cutoff")
    projection_stat_diffs = {k: float(abs(float(proj_stats[k]) - float(rec_ps[k]))) for k in stat_keys if isinstance(proj_stats.get(k), (int, float)) and isinstance(rec_ps.get(k), (int, float))}
    max_stat_diff = max(projection_stat_diffs.values()) if projection_stat_diffs else 0.0
    if max_stat_diff > 1e-9:
        raise M24AFoldError(f"Projection numeric fingerprint metrics differ beyond tolerance at {key}: {max_stat_diff}")
    B = proj_transform.B
    D7_tr = np.concatenate([Xtr, Xtr @ B], axis=1)
    r07_fit = m21_1_ck["ranker_fits"]["R07_PROJECTED_GEOMETRY_ONLY"]
    coef07 = np.asarray(r07_fit["raw_parameter_coefficients"], dtype=np.float64)
    if len(coef07) != D7_tr.shape[1]:
        raise M24AFoldError(f"R07 coefficient dimension mismatch at {key}: {len(coef07)} vs {D7_tr.shape[1]}")
    r07_train_recon = D7_tr @ coef07
    r07_val_recon = np.concatenate([X_val["clean"], X_val["clean"] @ B], axis=1) @ coef07
    c7_train_ck = accepted["C7"]["train_raw"]
    c7_val_clean_ck = accepted["C7"]["preds"]["clean"]
    r07_train_diff = float(np.max(np.abs(r07_train_recon - c7_train_ck)))
    r07_val_diff = float(np.max(np.abs(r07_val_recon - c7_val_clean_ck)))
    if max(r07_train_diff, r07_val_diff) > 1e-9:
        raise M24AFoldError(f"Original C7 prediction parity failed at {key}: train={r07_train_diff}, val={r07_val_diff}")
    projection_integrity = {
        "fold": f"{key[0]}:{key[1]}",
        "X_feature_count": int(Xtr.shape[1]),
        "projection_B_shape": list(B.shape),
        "reconstructed_transform_fingerprint": transform_fp,
        "recorded_m21_1_transform_fingerprint": recorded_tf_fp,
        "byte_fingerprint_exact_match": bool(transform_fp == recorded_tf_fp),
        "byte_fingerprint_note": "Tiny BLAS/SVD floating-point roundoff may alter raw byte fingerprints; numeric projection-stat differences and exact stored-coefficient C7 prediction parity are verified explicitly.",
        "projection_stats_abs_diffs": projection_stat_diffs,
        "projection_stats_max_abs_diff": max_stat_diff,
        "r07_stored_coefficient_count_matches_reconstructed_design": bool(len(coef07) == D7_tr.shape[1]),
        "original_c7_training_prediction_parity_max_abs_diff": r07_train_diff,
        "original_c7_clean_validation_prediction_parity_max_abs_diff": r07_val_diff,
        "original_c7_prediction_parity_pass_1e_9": bool(max(r07_train_diff, r07_val_diff) <= 1e-9),
        "original_projection_geometry_unchanged_for_expanded_c7": True,
        "new_block_integration": "appended independent ordinary-Ridge features not used as projection targets; joint pairwise fit",
    }
    # Raw feature frames for new ECG blocks.
    qrspr_raw_all = {sid: _select_rows(context.qrspr_features[sid][list(active_qrspr)], val_ids, context.dev_ids) for sid in ALL_M24A_SCENARIO_ORDER}
    control_source_dict = context.control_fallback_features if control_source_key == "FALLBACK_QTCFTIME_EGHEARTRAT" else context.control_preferred_features
    control_raw_all = {sid: _select_rows(control_source_dict[sid][list(active_control)], val_ids, context.dev_ids) for sid in ALL_M24A_SCENARIO_ORDER}
    train_pos = {pid: i for i, pid in enumerate(context.dev_ids)}
    train_idx = [train_pos[p] for p in train_ids]
    qrspr_train_raw = context.qrspr_features["clean"][list(active_qrspr)].iloc[train_idx].reset_index(drop=True)
    control_train_raw = control_source_dict["clean"][list(active_control)].iloc[train_idx].reset_index(drop=True)
    scaler_qrs = ECGBlockScaler.fit(qrspr_train_raw, active_qrspr)
    scaler_ctrl = ECGBlockScaler.fit(control_train_raw, active_control)
    # Training permutation (DT/negative control) shared by K03 and V03.
    perm_seed = int(cfg["negative_control"]["training_permutation_seed"])
    rng = np.random.default_rng(perm_seed)
    perm_idx = rng.permutation(len(train_ids))
    qrspr_perm_train_raw = qrspr_train_raw.iloc[perm_idx].reset_index(drop=True)
    scaler_qrs_perm = ECGBlockScaler.fit(qrspr_perm_train_raw, active_qrspr)
    perm_index_sha = sha256_text(compact_canonical_json({"seed": perm_seed, "n": len(train_ids), "permutation": [int(x) for x in perm_idx.tolist()]}))
    perm_block_fp = _block_sha256(qrspr_perm_train_raw)
    # Raw block dicts for fitter.
    qrspr_fit_raw = dict(qrspr_raw_all); qrspr_fit_raw["__train__"] = qrspr_train_raw
    ctrl_fit_raw = dict(control_raw_all); ctrl_fit_raw["__train__"] = control_train_raw
    perm_fit_raw = dict(qrspr_raw_all); perm_fit_raw["__train__"] = qrspr_perm_train_raw
    # Scenario base selectors for X transfer and compact.
    def _x_scenario_base(sid: str) -> np.ndarray:
        if sid == "clean":
            return X_val["clean"]
        if sid in M23_ALL_SCENARIOS:
            if sid in TOXICITY_SPECIFIC_SCENARIOS:
                return X_val["clean"]
            return X_val[sid]
        if sid == "E06_ALL_ECG_UNAVAILABLE":
            return X_val["S05a_ecg_absent"]
        return X_val["clean"]

    def _x7_scenario_base(sid: str) -> np.ndarray:
        xb = _x_scenario_base(sid)
        return np.concatenate([xb, xb @ B], axis=1)

    # Component C0/C7 expansions.
    c0_cols = x_names
    c7_cols = x_names + [f"x_projected_geometry_{k:02d}" for k in range(B.shape[1])]
    C_fits: dict[str, dict[str, Any]] = {}
    for cid, design_train, design_cols, base_predictor, scaler, raw_dict, model_id in (
        ("K01_C_ECG_CONTROL", Xtr, c0_cols, _x_scenario_base, scaler_ctrl, ctrl_fit_raw, "M24A_K01_C0_CTRL"),
        ("K02_C_QRS_PR", Xtr, c0_cols, _x_scenario_base, scaler_qrs, qrspr_fit_raw, "M24A_K02_C0_QRS_PR"),
        ("K03_C_QRS_PR_PERMUTED", Xtr, c0_cols, _x_scenario_base, scaler_qrs_perm, perm_fit_raw, "M24A_K03_C0_PERM"),
        ("V01_C_ECG_CONTROL", D7_tr, c7_cols, _x7_scenario_base, scaler_ctrl, ctrl_fit_raw, "M24A_V01_C7_CTRL"),
        ("V02_C_QRS_PR", D7_tr, c7_cols, _x7_scenario_base, scaler_qrs, qrspr_fit_raw, "M24A_V02_C7_QRS_PR"),
        ("V03_C_QRS_PR_PERMUTED", D7_tr, c7_cols, _x7_scenario_base, scaler_qrs_perm, perm_fit_raw, "M24A_V03_C7_PERM"),
    ):
        res = _linear_fit_predict(
            design_train=design_train, design_cols=design_cols, targets=targets_train, model_id=model_id,
            block_names=list(active_qrspr if scaler is not scaler_ctrl else active_control),
            base_predictor=base_predictor, scenario_order=ALL_M24A_SCENARIO_ORDER,
            block_scaler=scaler, raw_block_by_sid=raw_dict, t_scenarios=set(TOXICITY_SPECIFIC_SCENARIOS),
        )
        C_fits[cid] = res
    # T group: compact preprocessor + XGBoost AFT/Cox expanded.
    compact_pre = make_compact_preprocessor(context.m21.compact_blocks)
    compact_train_raw = _select_rows(context.m21.compact_frame("clean"), train_ids, context.dev_ids)
    compact_pre.fit(compact_train_raw)
    Xcomp_tr_df = compact_pre.transform(compact_train_raw).reset_index(drop=True)
    compact_val_encoded: dict[str, pd.DataFrame] = {}
    for sid in ALL_M24A_SCENARIO_ORDER:
        if sid == "clean":
            raw_sid = _select_rows(context.m21.compact_frame("clean"), val_ids, context.dev_ids)
        elif sid in M23_ALL_SCENARIOS:
            base_sid_c = "clean" if sid in TOXICITY_SPECIFIC_SCENARIOS else sid
            raw_sid = _select_rows(context.m21.compact_frame(base_sid_c), val_ids, context.dev_ids)
        elif sid == "E06_ALL_ECG_UNAVAILABLE":
            raw_sid = _select_rows(context.m21.compact_frame("S05a_ecg_absent"), val_ids, context.dev_ids)
        else:
            raw_sid = _select_rows(context.m21.compact_frame("clean"), val_ids, context.dev_ids)
        compact_val_encoded[sid] = compact_pre.transform(raw_sid).reset_index(drop=True)
    T_fits: dict[str, dict[str, Any]] = {}
    for label, scaler, raw_dict, block_names in (
        ("T01_AB_ECG_CONTROL", scaler_ctrl, ctrl_fit_raw, list(active_control)),
        ("T02_AB_QRS_PR", scaler_qrs, qrspr_fit_raw, list(active_qrspr)),
    ):
        Etr = scaler.transform(raw_dict["__train__"])
        df_tr = pd.concat([Xcomp_tr_df, pd.DataFrame(Etr, columns=block_names)], axis=1)
        model_a = fit_component_a(df_tr, targets_train, prefix=f"M24A_{label}_A")
        model_b = fit_component_b(df_tr, targets_train, prefix=f"M24A_{label}_B")
        train_a = np.asarray(model_a.predict(df_tr), dtype=np.float64).reshape(-1)
        train_b = np.asarray(model_b.predict(df_tr), dtype=np.float64).reshape(-1)
        pred_a: dict[str, np.ndarray] = {}
        pred_b: dict[str, np.ndarray] = {}
        clean_a = None; clean_b = None
        for sid in ALL_M24A_SCENARIO_ORDER:
            if sid != "clean" and sid in TOXICITY_SPECIFIC_SCENARIOS:
                pred_a[sid] = clean_a.copy(); pred_b[sid] = clean_b.copy(); continue
            E = scaler.transform(raw_dict[sid])
            df = pd.concat([compact_val_encoded[sid], pd.DataFrame(E, columns=block_names)], axis=1)
            pa = np.asarray(model_a.predict(df), dtype=np.float64).reshape(-1)
            pb = np.asarray(model_b.predict(df), dtype=np.float64).reshape(-1)
            if sid == "clean":
                clean_a = pa.copy(); clean_b = pb.copy()
            pred_a[sid] = pa; pred_b[sid] = pb
        T_fits[label] = {
            "A": {"model": model_a, "train_raw": train_a, "preds": pred_a},
            "B": {"model": model_b, "train_raw": train_b, "preds": pred_b},
            "feature_names": list(df_tr.columns),
        }
    # Assemble candidate component maps and fit normalization states.
    panel = list(cfg["candidate_panel"])
    cand_raw: dict[str, dict[str, Any]] = {}
    candidate_states: dict[str, Any] = {}
    reference_parity: dict[str, Any] = {}
    accepted_cfg_for_ref = {"R00_K03": "V0_N00", "R01_V4_N08": "V4_N08", "R02_V0_N08": "V0_N08", "R03_V4_N07": "V4_N07"}
    for entry in panel:
        cid = str(entry["id"])
        group = str(entry["group"])
        norm = str(entry["normalization"])
        if group == "R":
            comps = entry["components"]
            comp_data = {
                "A": {"train_raw": accepted[comps[0]]["train_raw"], "preds": accepted[comps[0]]["preds"]},
                "B": {"train_raw": accepted[comps[1]]["train_raw"], "preds": accepted[comps[1]]["preds"]},
                "C": {"train_raw": accepted[comps[2]]["train_raw"], "preds": accepted[comps[2]]["preds"]},
            }
        else:
            # Map components.
            if cid.startswith("K"):
                a_id, b_id = "A0", "B0"
                cfit = C_fits[cid]
                comp_data = {
                    "A": {"train_raw": accepted[a_id]["train_raw"], "preds": accepted[a_id]["preds"]},
                    "B": {"train_raw": accepted[b_id]["train_raw"], "preds": accepted[b_id]["preds"]},
                    "C": {"train_raw": cfit["train_raw"], "preds": cfit["preds"]},
                }
            elif cid.startswith("V"):
                a_id, b_id = "A0", "B2"
                cfit = C_fits[cid]
                comp_data = {
                    "A": {"train_raw": accepted[a_id]["train_raw"], "preds": accepted[a_id]["preds"]},
                    "B": {"train_raw": accepted[b_id]["train_raw"], "preds": accepted[b_id]["preds"]},
                    "C": {"train_raw": cfit["train_raw"], "preds": cfit["preds"]},
                }
            elif cid.startswith("T"):
                tfit = T_fits[cid]
                comp_data = {
                    "A": {"train_raw": tfit["A"]["train_raw"], "preds": tfit["A"]["preds"]},
                    "B": {"train_raw": tfit["B"]["train_raw"], "preds": tfit["B"]["preds"]},
                    "C": {"train_raw": accepted["C0"]["train_raw"], "preds": accepted["C0"]["preds"]},
                }
            else:
                raise M24AFoldError(f"Unknown candidate group/ID: {cid}")
        cand_raw[cid] = comp_data
        refs = {k: comp_data[k]["train_raw"] for k in ("A", "B", "C")}
        st = fit_normalization_state(norm, refs)
        candidate_states[cid] = st
        # Validate prediction finiteness and lengths.
        for comp in ("A", "B", "C"):
            for sid in ALL_M24A_SCENARIO_ORDER:
                arr = comp_data[comp]["preds"][sid]
                if len(arr) != len(val_ids) or not bool(np.isfinite(arr).all()):
                    raise M24AFoldError(f"Invalid raw component predictions {cid}:{comp}:{sid}")
        # Accepted reference parity.
        if group == "R":
            acc_cid = accepted_cfg_for_ref[cid]
            ens_clean = st.ensemble({k: comp_data[k]["preds"]["clean"] for k in ("A", "B", "C")})
            acc_clean_arr = np.asarray(ck["clean_arrays"][acc_cid], dtype=np.float64)
            arr_diff = float(np.max(np.abs(ens_clean - acc_clean_arr)))
            ref_sc = ck["scenario_scores"][acc_cid]
            max_score_diff = 0.0
            for sid in M23_ALL_SCENARIOS:
                s_ours = _c_index(val_times, val_events, st.ensemble({k: comp_data[k]["preds"][sid] for k in ("A", "B", "C")}), f"{cid}:{sid}")
                max_score_diff = max(max_score_diff, abs(s_ours - float(ref_sc[sid])))
            ref_clean_score = _c_index(val_times, val_events, ens_clean, f"{cid}:clean")
            accepted_clean_score = float(ck["clean_scores"][acc_cid])
            reference_parity[cid] = {
                "accepted_configuration_id": acc_cid,
                "clean_array_max_abs_diff": arr_diff,
                "clean_score_abs_diff": abs(ref_clean_score - accepted_clean_score),
                "all_36_scenario_score_max_abs_diff": max_score_diff,
                "parity_pass": bool(arr_diff <= 1e-10 and abs(ref_clean_score - accepted_clean_score) <= 1e-10 and max_score_diff <= 1e-9),
            }
            if not reference_parity[cid]["parity_pass"]:
                raise M24AFoldError(f"Reference parity failed for {cid} at {key}: {reference_parity[cid]}")
    # Compute all candidate clean/scenario scores, component scores, covariance shares, coefficient records.
    clean_arrays: dict[str, np.ndarray] = {}
    clean_scores: dict[str, float] = {}
    scenario_scores: dict[str, dict[str, float]] = {}
    component_clean_scores: dict[str, dict[str, float]] = {}
    component_raw_clean_scores: dict[str, dict[str, float]] = {}
    scenario_array_invariance: dict[str, dict[str, Any]] = {}
    covariance_shares: dict[str, dict[str, Any]] = {}
    training_raw_stats: dict[str, dict[str, Any]] = {}
    raw_validation_clean_stats: dict[str, dict[str, Any]] = {}
    for entry in panel:
        cid = str(entry["id"])
        comp_data = cand_raw[cid]
        st = candidate_states[cid]
        ens_by_sid = {}
        for sid in ALL_M24A_SCENARIO_ORDER:
            raws = {k: comp_data[k]["preds"][sid] for k in ("A", "B", "C")}
            e = st.ensemble(raws)
            if len(e) != len(val_ids) or not bool(np.isfinite(e).all()):
                raise M24AFoldError(f"Non-finite ensemble {cid}:{sid}")
            ens_by_sid[sid] = e
        clean_arrays[cid] = ens_by_sid["clean"]
        clean_scores[cid] = _c_index(val_times, val_events, clean_arrays[cid], f"{cid}:clean")
        scenario_scores[cid] = {}
        for sid in M23_ALL_SCENARIOS + NEW_ECG_STRESSES:
            scenario_scores[cid][sid] = _c_index(val_times, val_events, ens_by_sid[sid], f"{cid}:{sid}")
        # Confirm T toxicity scenarios invariant actual for every candidate and E06 duplicate S05a.
        t_invariant = all(float(np.max(np.abs(ens_by_sid[sid] - clean_arrays[cid]))) <= 1e-12 for sid in TOXICITY_SPECIFIC_SCENARIOS)
        if not t_invariant:
            raise M24AFoldError(f"Toxicity detail scenario not invariant for {cid}")
        e06_s05a_equal = bool(np.array_equal(ens_by_sid["E06_ALL_ECG_UNAVAILABLE"], ens_by_sid["S05a_ecg_absent"]))
        scenario_array_invariance[cid] = {
            "toxicity_T01_T06_actual_arrays_equal_clean": bool(t_invariant),
            "E06_all_ecg_absent_actual_array_equal_S05a_ecg_absent": e06_s05a_equal,
        }
        # Component standalone scores and covariance influence shares.
        comp_scores = {}
        comp_raw_scores = {}
        zs = {}
        for comp in ("A", "B", "C"):
            raw_c = comp_data[comp]["preds"]["clean"]
            z = st.transform_component(comp, raw_c)
            zs[comp] = z
            comp_scores[comp] = _c_index(val_times, val_events, z, f"{cid}:{comp}:clean")
            comp_raw_scores[comp] = _c_index(val_times, val_events, raw_c, f"{cid}:{comp}:raw:clean")
            training_raw_stats.setdefault(cid, {})[comp] = _array_stats(comp_data[comp]["train_raw"])
            raw_validation_clean_stats.setdefault(cid, {})[comp] = _array_stats(raw_c)
        component_clean_scores[cid] = comp_scores
        component_raw_clean_scores[cid] = comp_raw_scores
        Z = np.stack([zs["A"], zs["B"], zs["C"]], axis=1)
        Cov = np.cov(Z, rowvar=False, ddof=0)
        ens_norm = ens_by_sid["clean"]
        var_ens = float(np.var(ens_norm, ddof=0))
        # Component contribution to Var(ensemble=mean(Z)): (1/3)*Cov(Z_i, ensemble) per component
        # sums exactly to Var(ensemble). Equivalent to normalized Cov(Z_i, ensemble)/sum_j Cov(Z_j, ensemble).
        cov_with_ens = np.array([np.cov(Z[:, i], ens_norm, ddof=0)[0, 1] for i in range(3)], dtype=float)
        total_cov = float(cov_with_ens.sum())
        shares = (cov_with_ens / total_cov) if total_cov > 0 else np.zeros(3)
        covariance_shares[cid] = {
            "component_order": ["A", "B", "C"],
            "covariance_matrix": [[float(v) for v in row] for row in Cov.tolist()],
            "variance_ensemble": var_ens,
            "influence_shares_sum_to_one": shares.tolist(),
            "share_sum": float(shares.sum()),
            "mean_offdiag_correlation": float(np.mean([Cov[0, 1] / math.sqrt(max(Cov[0, 0] * Cov[1, 1], 1e-30)), Cov[0, 2] / math.sqrt(max(Cov[0, 0] * Cov[2, 2], 1e-30)), Cov[1, 2] / math.sqrt(max(Cov[1, 1] * Cov[2, 2], 1e-30))])),
        }
    # Coefficient/sign records for new linear models.
    coef_records = {}
    for cid in ("K01_C_ECG_CONTROL", "K02_C_QRS_PR", "K03_C_QRS_PR_PERMUTED", "V01_C_ECG_CONTROL", "V02_C_QRS_PR", "V03_C_QRS_PR_PERMUTED"):
        cf = C_fits[cid]
        coef_records[cid] = {
            "block_coefficients": cf["block_coefficients"],
            "block_squared_l2": cf["block_squared_l2"],
            "base_squared_l2": cf["base_squared_l2"],
            "n_features": cf["n_features"],
            "objective_value": float(cf["diagnostics"].get("objective_value")),
            "iterations": int(cf["diagnostics"].get("iterations", 0)),
        }
    qrspr_val_raw_clean = qrspr_raw_all["clean"]
    return _finish_fold_checkpoint(
        context=context, cfg=cfg, key=key, train_ids=train_ids, val_ids=val_ids, split_fp=split_fp,
        ck=ck, accepted=accepted, projection_integrity=projection_integrity, reference_parity=reference_parity,
        cand_raw=cand_raw, candidate_states=candidate_states, clean_arrays=clean_arrays, clean_scores=clean_scores,
        scenario_scores=scenario_scores, component_clean_scores=component_clean_scores,
        component_raw_clean_scores=component_raw_clean_scores, scenario_array_invariance=scenario_array_invariance,
        covariance_shares=covariance_shares, training_raw_stats=training_raw_stats,
        raw_validation_clean_stats=raw_validation_clean_stats, coef_records=coef_records,
        C_fits=C_fits, T_fits=T_fits, scaler_qrs=scaler_qrs, qrspr_val_raw_clean=qrspr_val_raw_clean,
        active_qrspr=active_qrspr, active_control=active_control,
        scaler_ctrl=scaler_ctrl, qrspr_raw_all=qrspr_raw_all, control_raw_all=control_raw_all,
        _x_scenario_base=_x_scenario_base, _x7_scenario_base=_x7_scenario_base,
        compact_val_encoded=compact_val_encoded, val_times=val_times, val_events=val_events,
        perm_fingerprint={"training_permutation_seed": perm_seed, "training_permutation_index_sha256": perm_index_sha, "training_permuted_block_sha256": perm_block_fp},
        qualification=qualification, t_start=t_start,
    )


def _finish_fold_checkpoint(**kw: Any) -> dict[str, Any]:
    """Complete validation permutation analysis and assemble/store fold payload."""
    context = kw["context"]; cfg = kw["cfg"]; key = kw["key"]; val_ids = kw["val_ids"]; val_times = kw["val_times"]; val_events = kw["val_events"]
    ck = kw["ck"]; C_fits = kw["C_fits"]; T_fits = kw["T_fits"]; scaled_qrs = kw["scaler_qrs"]
    qrspr_val_raw_clean = kw["qrspr_val_raw_clean"]; active_qrspr = kw["active_qrspr"]
    states = kw["candidate_states"]; cand_raw = kw["cand_raw"]
    val_perm_seeds = [int(x) for x in cfg["negative_control"]["validation_permutation_seeds"]]
    validation_perm: dict[str, Any] = {}
    for cid in ("K02_C_QRS_PR", "V02_C_QRS_PR", "T02_AB_QRS_PR"):
        st = states[cid]; comp_data = cand_raw[cid]
        deltas = []; perm_fps = []; vals = []
        for ps in val_perm_seeds:
            rng_p = np.random.default_rng(ps)
            pidx = rng_p.permutation(len(val_ids))
            perm_raw = qrspr_val_raw_clean.iloc[pidx].reset_index(drop=True)
            perm_fps.append(_block_sha256(perm_raw))
            E_perm = scaled_qrs.transform(perm_raw)
            if cid in ("K02_C_QRS_PR", "V02_C_QRS_PR"):
                cfit = C_fits[cid]
                base = kw["_x_scenario_base"]("clean") if cid == "K02_C_QRS_PR" else kw["_x7_scenario_base"]("clean")
                model = cfit["model"]
                D = np.concatenate([base, E_perm], axis=1)
                # column names not needed for predict? FittedPairwiseRankingModel validates exact names; reconstruct from model.feature_columns
                df = pd.DataFrame(D, columns=list(model.feature_columns))
                c_raw = np.asarray(model.predict(df), dtype=np.float64)
                raws = {"A": comp_data["A"]["preds"]["clean"], "B": comp_data["B"]["preds"]["clean"], "C": c_raw}
                ens = st.ensemble(raws)
            else:
                tfit = T_fits[cid]
                df_base = kw["compact_val_encoded"]["clean"]
                cols_a = list(tfit["A"]["model"].feature_columns)
                cols_b = list(tfit["B"]["model"].feature_columns)
                block_names = list(active_qrspr)
                df = pd.concat([df_base, pd.DataFrame(E_perm, columns=block_names)], axis=1)
                if list(df.columns) != cols_a or cols_a != cols_b:
                    raise M24AFoldError("T02 validation permutation column order mismatch")
                a_raw = np.asarray(tfit["A"]["model"].predict(df), dtype=np.float64)
                b_raw = np.asarray(tfit["B"]["model"].predict(df), dtype=np.float64)
                raws = {"A": a_raw, "B": b_raw, "C": comp_data["C"]["preds"]["clean"]}
                ens = st.ensemble(raws)
            sc = _c_index(val_times, val_events, ens, f"valperm:{cid}:{ps}")
            vals.append(sc)
            deltas.append(sc - kw["clean_scores"][cid])
        arr = np.asarray(deltas, dtype=float)
        validation_perm[cid] = {
            "n_permutations": len(val_perm_seeds),
            "seeds": val_perm_seeds,
            "delta_vs_clean_scored_on_original_outcomes": [float(x) for x in arr.tolist()],
            "mean_delta": float(np.mean(arr)),
            "sd_delta": float(np.std(arr, ddof=1)) if len(arr) > 1 else 0.0,
            "min_delta": float(np.min(arr)),
            "max_delta": float(np.max(arr)),
            "clean_score": float(kw["clean_scores"][cid]),
            "permuted_validation_score_mean": float(np.mean(vals)),
            "permuted_validation_score_sd": float(np.std(vals, ddof=1)) if len(vals) > 1 else 0.0,
            "permutation_fingerprints": perm_fps,
            "fitted_states_unchanged": True,
            "outcomes_unchanged": True,
            "descriptive_not_definitive_randomization_test": True,
        }
    payload = {
        "fold_key": [int(key[0]), int(key[1])],
        "train_n": len(kw["train_ids"]),
        "val_n": len(val_ids),
        "projection_integrity": kw["projection_integrity"],
        "reference_parity": kw["reference_parity"],
        "clean_arrays": {cid: [float(v) for v in arr.tolist()] for cid, arr in kw["clean_arrays"].items()},
        "clean_scores": {cid: float(v) for cid, v in kw["clean_scores"].items()},
        "scenario_scores": {cid: {sid: float(v) for sid, v in d.items()} for cid, d in kw["scenario_scores"].items()},
        "component_clean_scores": kw["component_clean_scores"],
        "component_raw_clean_scores": kw["component_raw_clean_scores"],
        "scenario_array_invariance": kw["scenario_array_invariance"],
        "component_covariance_influence": kw["covariance_shares"],
        "training_raw_stats": kw["training_raw_stats"],
        "validation_clean_raw_stats": kw["raw_validation_clean_stats"],
        "new_linear_model_records": kw["coef_records"],
        "negative_control_training_permutation": kw["perm_fingerprint"],
        "validation_permutation_fixed_model": validation_perm,
        "qualification_snapshot": {
            "active_qrspr": list(active_qrspr),
            "active_control": list(kw["active_control"]),
            "n_active_qrspr": len(active_qrspr),
            "n_active_control": len(kw["active_control"]),
        },
        "runtime_seconds_internal": float(time.perf_counter() - kw["t_start"]),
        "fold_isolation_confirmed": True,
    }
    return payload

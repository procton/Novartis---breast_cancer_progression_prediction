"""M24B per-fold reference reconstruction, robust fitting and checkpointing."""

from __future__ import annotations

import hashlib
import math
import time
from pathlib import Path
from typing import Any, Mapping, Sequence

import numpy as np
import pandas as pd

from novartis_pfs.m14b.k03 import fit_component_a, fit_component_b
from novartis_pfs.m19.features import make_compact_preprocessor
from novartis_pfs.m21_1.fold_utils import reconstruct_fold_matrices
from novartis_pfs.m21_1.math_core import build_projection_transform, fingerprint_array
from novartis_pfs.m22.config import (
    ALL_SCENARIOS as M22_ALL_SCENARIOS,
    B02,
    T05_SCENARIO as M22_T05_SCENARIO,
    VIEW_COLUMNS as M22_VIEW_COLUMNS,
)
from novartis_pfs.m22.features import assemble_candidate_raw, make_m22_preprocessor
from novartis_pfs.m22.toxicity import ToxicityRepresentationFactory, parse_toxicity_raw_main
from novartis_pfs.m23.config import ALL_SCENARIOS as M23_ALL_SCENARIOS, TOXICITY_SPECIFIC_SCENARIOS
from novartis_pfs.m23.normalization import fit_normalization_state
from novartis_pfs.modeling.m6_models import build_comparable_pairs
from novartis_pfs.modeling.types import SurvivalTargets
from novartis_pfs.validation.isolation import FoldIsolationGuard
from novartis_pfs.validation.metric import fold_registry_concordance

from .config import (
    ALL_STRESS_SCENARIOS,
    CANDIDATE_PANEL,
    FROZEN_ROBUSTNESS_SCENARIOS,
    HELDOUT_SHIFT_SCENARIOS,
    HISTORICAL_36_SCENARIOS,
    H6_ALPHA,
    H6_LAMBDA_DISPERSION,
    H6_TAU,
    H6_TRAINING_PERMUTATION_SEED,
    H7_LAMBDA_CONSISTENCY,
    H7_MISALIGNED_PERMUTATION_SEED,
    H8_LOW_MARGIN_THRESHOLD,
    H8_LOW_MARGIN_WEIGHT,
    L2_LOCKED,
    SCENARIO_ORDER_ALL,
    SOLVER_OPTIONS,
    TRAINING_DOMAINS,
    TRAINING_DOMAIN_ELIGIBILITY,
    TRAINING_VIEWS,
    compact_canonical_json,
    sha256_text,
)
from .context import M24BContext
from .objectives import (
    M24BObjectiveError,
    build_group_pair_specs,
    compute_h8_pair_weights,
    consistency_penalty_matrix,
    fit_robust_linear_ranker,
    pair_loss_grad,
)
from .transforms import compute_domain_support_for_fold

EXPERIMENTAL_IDS = tuple(e["id"] for e in CANDIDATE_PANEL if e["group"] != "R")
REFERENCE_CONFIG_MAP = {
    "R00_K03": "V0_N00",
    "R01_V4_N08": "V4_N08",
    "R02_V0_N08": "V0_N08",
    "R03_V4_N07": "V4_N07",
}
BOOTSTRAP_SCENARIOS = tuple(FROZEN_ROBUSTNESS_SCENARIOS) + tuple(HELDOUT_SHIFT_SCENARIOS)
BOOTSTRAP_MODELS = ("R00_K03", "R01_V4_N08", "V04_GROUP_DRO_CONSISTENCY")


class M24BFoldError(RuntimeError):
    """M24B fold fit, numerical, leakage or checkpoint error."""


def _max_abs(a: Any, b: Any) -> float:
    aa = np.asarray(a, dtype=np.float64).reshape(-1)
    bb = np.asarray(b, dtype=np.float64).reshape(-1)
    if len(aa) != len(bb):
        raise M24BFoldError(f"Array length mismatch: {len(aa)} vs {len(bb)}")
    if len(aa) == 0:
        return 0.0
    if not bool(np.isfinite(aa).all()) or not bool(np.isfinite(bb).all()):
        raise M24BFoldError("Non-finite values in array comparison")
    return float(np.max(np.abs(aa - bb)))


def _score(times: np.ndarray, events: np.ndarray, pred: np.ndarray, label: str) -> float:
    arr = np.asarray(pred, dtype=np.float64).reshape(-1)
    if len(arr) != len(events) or not bool(np.isfinite(arr).all()):
        raise M24BFoldError(f"Invalid predictions for {label}")
    sc = fold_registry_concordance(times, arr, events)
    return float(sc.c_index)


def _array_stats(arr: np.ndarray) -> dict[str, Any]:
    a = np.asarray(arr, dtype=np.float64).reshape(-1)
    if len(a) == 0 or not bool(np.isfinite(a).all()):
        raise M24BFoldError("Invalid array for stats")
    return {
        "n": int(len(a)), "mean": float(np.mean(a)), "sd_ddof0": float(np.std(a, ddof=0)),
        "min": float(np.min(a)), "max": float(np.max(a)),
        "unique_count": int(len(np.unique(a))),
    }


def _slice_ids(frame: pd.DataFrame, ids: Sequence[str], all_ids: Sequence[str]) -> pd.DataFrame:
    pos = {str(p): i for i, p in enumerate(all_ids)}
    req = [str(p) for p in ids]
    idx = [pos[p] for p in req]
    return frame.iloc[idx].reset_index(drop=True).copy()


def _fingerprint_xgb(model: Any) -> str:
    return hashlib.sha256(bytes(model.booster.save_raw(raw_format="json"))).hexdigest()


def _design_c7(X: np.ndarray, B: np.ndarray) -> np.ndarray:
    return np.concatenate([X, X @ B], axis=1)


def _scale_pair_loss_stats(parent_clean: np.ndarray, candidate_clean: np.ndarray) -> dict[str, Any]:
    p = np.asarray(parent_clean, dtype=np.float64)
    c = np.asarray(candidate_clean, dtype=np.float64)
    ps = float(np.std(p, ddof=0))
    cs = float(np.std(c, ddof=0))
    return {
        "parent_clean_sd_ddof0": ps,
        "candidate_clean_sd_ddof0": cs,
        "candidate_over_parent_sd_ratio": float(cs / ps) if ps > 0 else None,
    }


def _component_instability(
    *,
    clean_val: np.ndarray,
    stressed_val_by_sid: Mapping[str, np.ndarray],
    sids: Sequence[str],
) -> dict[str, Any]:
    clean = np.asarray(clean_val, dtype=np.float64).reshape(-1)
    sd = float(np.std(clean, ddof=0))
    per = {}
    rel_vals = []
    abs_vals = []
    for sid in sids:
        s = np.asarray(stressed_val_by_sid[sid], dtype=np.float64).reshape(-1)
        if len(s) != len(clean) or not bool(np.isfinite(s).all()):
            raise M24BFoldError(f"Invalid stressed component C validation array for {sid}")
        rms = float(np.sqrt(np.mean((clean - s) ** 2)))
        rel = float(rms / sd) if sd > 0 else None
        per[sid] = {"rms": rms, "relative_rms": rel}
        abs_vals.append(rms)
        if rel is not None:
            rel_vals.append(rel)
    return {
        "clean_sd_ddof0": sd,
        "per_scenario": per,
        "mean_rms": float(np.mean(abs_vals)) if abs_vals else None,
        "mean_relative_rms": float(np.mean(rel_vals)) if rel_vals else None,
        "n_scenarios": len(sids),
    }


def _refit_compact_components(
    *,
    context: M24BContext,
    ck: Mapping[str, Any],
    train_ids: list[str],
    val_ids: list[str],
    targets: SurvivalTargets,
    ho_compact_val: Mapping[str, pd.DataFrame],
) -> dict[str, Any]:
    """Refit accepted A0 and B0 on clean outer training and predict all scenarios."""
    m23 = context.m23
    base_train = m23.m22.subset_compact("clean", train_ids)
    pre = make_compact_preprocessor(context.m21.compact_blocks)
    pre.fit(base_train)
    Xtr = pre.transform(base_train).reset_index(drop=True)
    model_a = fit_component_a(Xtr, targets, prefix="M24B_REF_A")
    model_b = fit_component_b(Xtr, targets, prefix="M24B_REF_B")
    train_a = np.asarray(model_a.predict(Xtr), dtype=np.float64).reshape(-1)
    train_b = np.asarray(model_b.predict(Xtr), dtype=np.float64).reshape(-1)
    if not bool(np.isfinite(train_a).all()) or not bool(np.isfinite(train_b).all()):
        raise M24BFoldError("Refitted A0/B0 training predictions non-finite")
    existing: dict[str, Any] = {"A0": {}, "B0": {}}
    for sid in HISTORICAL_36_SCENARIOS:
        base_val = m23.m22.subset_compact(sid, val_ids)
        Xva = pre.transform(base_val).reset_index(drop=True)
        existing["A0"][sid] = np.asarray(model_a.predict(Xva), dtype=np.float64).reshape(-1)
        existing["B0"][sid] = np.asarray(model_b.predict(Xva), dtype=np.float64).reshape(-1)
    # Include clean key separately for convenience.
    clean_base = m23.m22.subset_compact("clean", val_ids)
    Xclean = pre.transform(clean_base).reset_index(drop=True)
    clean_a = np.asarray(model_a.predict(Xclean), dtype=np.float64).reshape(-1)
    clean_b = np.asarray(model_b.predict(Xclean), dtype=np.float64).reshape(-1)
    # Parity vs accepted M23 raw arrays (36 scenarios + clean) and training raw.
    par = {
        "A0_training_raw_max_abs_diff": _max_abs(train_a, ck["training_raw_predictions"]["A0"]),
        "B0_training_raw_max_abs_diff": _max_abs(train_b, ck["training_raw_predictions"]["B0"]),
        "A0_clean_max_abs_diff": _max_abs(clean_a, ck["raw_validation_predictions"]["A0"]["clean"]),
        "B0_clean_max_abs_diff": _max_abs(clean_b, ck["raw_validation_predictions"]["B0"]["clean"]),
    }
    max_a = max(par["A0_clean_max_abs_diff"], par["A0_training_raw_max_abs_diff"])
    max_b = max(par["B0_clean_max_abs_diff"], par["B0_training_raw_max_abs_diff"])
    for sid in HISTORICAL_36_SCENARIOS:
        da = _max_abs(existing["A0"][sid], ck["raw_validation_predictions"]["A0"][sid])
        db = _max_abs(existing["B0"][sid], ck["raw_validation_predictions"]["B0"][sid])
        max_a = max(max_a, da)
        max_b = max(max_b, db)
    par["A0_all_36_max_abs_diff"] = float(max_a)
    par["B0_all_36_max_abs_diff"] = float(max_b)
    par["A0_model_fingerprint"] = _fingerprint_xgb(model_a)
    par["A0_model_fingerprint_matches_M23"] = bool(
        par["A0_model_fingerprint"] == ck["component_metadata"]["A0"]["model_fingerprint"]
    )
    if max_a > 1e-9 or max_b > 1e-9:
        raise M24BFoldError(f"Refitted A0/B0 parity failed: {par}")
    if not par["A0_model_fingerprint_matches_M23"]:
        raise M24BFoldError("Refitted A0 model fingerprint mismatch vs accepted M23 checkpoint")
    # Predict HO scenarios using clean-fitted preprocessor and models.
    ho: dict[str, Any] = {"A0": {}, "B0": {}}
    for sid in HELDOUT_SHIFT_SCENARIOS:
        frame = _slice_ids(ho_compact_val[sid], val_ids, context.dev_ids)
        Xho = pre.transform(frame).reset_index(drop=True)
        ho["A0"][sid] = np.asarray(model_a.predict(Xho), dtype=np.float64).reshape(-1)
        ho["B0"][sid] = np.asarray(model_b.predict(Xho), dtype=np.float64).reshape(-1)
        for comp in ("A0", "B0"):
            arr = ho[comp][sid]
            if len(arr) != len(val_ids) or not bool(np.isfinite(arr).all()):
                raise M24BFoldError(f"HO prediction invalid {comp}:{sid}")
    return {
        "preprocessor": pre,
        "existing": existing,
        "ho": ho,
        "clean": {"A0": clean_a, "B0": clean_b},
        "train": {"A0": train_a, "B0": train_b},
        "parity": par,
    }


def _refit_b2_component(
    *,
    context: M24BContext,
    ck: Mapping[str, Any],
    train_ids: list[str],
    val_ids: list[str],
    targets: SurvivalTargets,
    ho_compact_val: Mapping[str, pd.DataFrame],
) -> dict[str, Any]:
    m23 = context.m23
    raw_train_clean = _slice_ids(m23.raw_main_clean, train_ids, context.dev_ids)
    table_train = parse_toxicity_raw_main(raw_train_clean, train_ids)
    raw_val_clean = m23.m22.subset_raw_main("clean", val_ids)
    table_val_clean = parse_toxicity_raw_main(raw_val_clean, val_ids)
    raw_val_by_sid: dict[str, pd.DataFrame] = {"clean": raw_val_clean}
    table_val_by_sid: dict[str, Any] = {"clean": table_val_clean}
    for sid in HISTORICAL_36_SCENARIOS:
        if sid == M22_T05_SCENARIO:
            continue
        raw_s = m23.m22.subset_raw_main(sid, val_ids)
        raw_val_by_sid[sid] = raw_s
        table_val_by_sid[sid] = parse_toxicity_raw_main(raw_s, val_ids)
    factory = ToxicityRepresentationFactory.fit(
        table_train, min_positive_support=10, alpha=2.0, svd_rank=2
    )
    raw_t05 = raw_val_clean.copy(deep=True)
    for g in factory.rare_indices:
        for j in factory.rare_indices[g]:
            raw_t05[M22_VIEW_COLUMNS[g][j]] = ""
    table_t05 = parse_toxicity_raw_main(raw_t05, val_ids)
    table_val_by_sid[M22_T05_SCENARIO] = table_t05
    raw_val_by_sid[M22_T05_SCENARIO] = raw_t05
    blocks_train = factory.compute_blocks(table_train)
    blocks_val = {sid: factory.compute_blocks(table_val_by_sid[sid]) for sid in ("clean",) + tuple(HISTORICAL_36_SCENARIOS)}
    base_train = m23.m22.subset_compact("clean", train_ids)
    raw_train = assemble_candidate_raw(B02, base_train, blocks_train)
    pre = make_m22_preprocessor(B02, raw_train.columns, context.m21.compact_blocks)
    pre.fit(raw_train)
    Xtr = pre.transform(raw_train).reset_index(drop=True)
    model = fit_component_b(Xtr, targets, prefix="M24B_REF_B2")
    train_raw = np.asarray(model.predict(Xtr), dtype=np.float64).reshape(-1)
    existing: dict[str, np.ndarray] = {}
    raw_diff_by_sid = {}
    score_like = {}
    for sid in ("clean",) + tuple(HISTORICAL_36_SCENARIOS):
        base_val = m23.m22.subset_compact(sid, val_ids)
        raw_val = assemble_candidate_raw(B02, base_val, blocks_val[sid])
        Xva = pre.transform(raw_val).reset_index(drop=True)
        if sid == "S03_input_ablation":
            Xva = pre.ablate_acquisition_inputs(Xva).reset_index(drop=True)
        pred = np.asarray(model.predict(Xva), dtype=np.float64).reshape(-1)
        if len(pred) != len(val_ids) or not bool(np.isfinite(pred).all()):
            raise M24BFoldError(f"B2 prediction invalid at {sid}")
        existing[sid] = pred
        ref_key = "clean" if sid == "clean" else sid
        raw_diff_by_sid[sid] = _max_abs(pred, ck["raw_validation_predictions"]["B2"][ref_key])
    par = {
        "B2_training_raw_max_abs_diff": _max_abs(train_raw, ck["training_raw_predictions"]["B2"]),
        "B2_clean_max_abs_diff": raw_diff_by_sid["clean"],
        "B2_all_36_max_abs_diff": float(max(raw_diff_by_sid[s] for s in HISTORICAL_36_SCENARIOS)),
        "B2_clean_raw_max_abs_diff": raw_diff_by_sid["clean"],
        "model_fingerprint": _fingerprint_xgb(model),
    }
    par["model_fingerprint_matches_M23"] = bool(
        par["model_fingerprint"] == ck["component_metadata"]["B2"]["model_fingerprint"]
    )
    if max(par["B2_training_raw_max_abs_diff"], par["B2_clean_max_abs_diff"], par["B2_all_36_max_abs_diff"]) > 1e-9:
        raise M24BFoldError(f"Refitted B2 parity failed: {par}")
    if not par["model_fingerprint_matches_M23"]:
        raise M24BFoldError("Refitted B2 model fingerprint mismatch vs accepted M23 checkpoint")
    # HO predictions: only HO07 changes toxicity; all others use clean toxicity blocks.
    ho: dict[str, np.ndarray] = {}
    for sid in HELDOUT_SHIFT_SCENARIOS:
        base_val = _slice_ids(ho_compact_val[sid], val_ids, context.dev_ids)
        if sid == "HO07_TOXICITY_LONGITUDINAL_REDUCTION":
            raw_ho = _slice_ids(context.raw_main_toxicity_absent, val_ids, context.dev_ids)
            table_ho = parse_toxicity_raw_main(raw_ho, val_ids)
            blocks_ho = factory.compute_blocks(table_ho)
        else:
            blocks_ho = blocks_val["clean"]
        raw_val = assemble_candidate_raw(B02, base_val, blocks_ho)
        Xva = pre.transform(raw_val).reset_index(drop=True)
        pred = np.asarray(model.predict(Xva), dtype=np.float64).reshape(-1)
        if len(pred) != len(val_ids) or not bool(np.isfinite(pred).all()):
            raise M24BFoldError(f"B2 HO prediction invalid at {sid}")
        ho[sid] = pred
    return {
        "preprocessor": pre,
        "existing": existing,
        "ho": ho,
        "clean": existing["clean"],
        "train": train_raw,
        "parity": par,
        "factory_rare_indices": {g: list(v) for g, v in factory.rare_indices.items()},
    }


def _fit_normalization_for_candidate(
    *,
    norm_id: str,
    a_train: np.ndarray,
    b_train: np.ndarray,
    c_train: np.ndarray,
    label: str,
) -> Any:
    try:
        return fit_normalization_state(norm_id, {"A": a_train, "B": b_train, "C": c_train})
    except Exception as exc:
        raise M24BFoldError(f"Normalization state fit failed for {label}: {exc}") from exc


def ensure_m24b_fold(
    *,
    context: M24BContext,
    config: Mapping[str, Any],
    config_sha: str,
    fingerprint: str,
    cfg: Mapping[str, Any],
    store: Any | None,
    key: tuple[int, int],
) -> dict[str, Any]:
    t_start = time.perf_counter()
    meta = context.fold_index[key]
    split_fp = str(meta["expected"]["fingerprint"])
    if store is not None:
        cached = store.load_fold(key, split_fp)
        if cached is not None:
            return cached
    train_ids = [str(p) for p in meta["train_ids"]]
    val_ids = [str(p) for p in meta["val_ids"]]
    if set(train_ids) & set(val_ids):
        raise M24BFoldError(f"Outer train/validation overlap at {key}")
    if not set(train_ids).isdisjoint(context.confirm_ids) or not set(val_ids).isdisjoint(context.confirm_ids):
        raise M24BFoldError(f"Confirmation IDs in outer fold at {key}")
    guard = FoldIsolationGuard(train_ids, protected_ids=context.confirm_ids + val_ids, stage=f"m24b_fold:{key[0]}:{key[1]}")
    guard.assert_fit_ids(train_ids)
    ck = context.m23_checkpoints[key]
    # Verify M23 membership hashes.
    train_hash = sha256_text("\n".join(train_ids) + "\n")
    val_hash = sha256_text("\n".join(val_ids) + "\n")
    if ck.get("training_membership_sha256") != train_hash or ck.get("validation_membership_sha256") != val_hash:
        raise M24BFoldError(f"M23 fold membership hash mismatch at {key}")
    targets_train = SurvivalTargets(
        event=np.asarray([context.dev_target_lookup[p][0] for p in train_ids], dtype=int),
        time=np.asarray([context.dev_target_lookup[p][1] for p in train_ids], dtype=float),
    )
    val_times = np.asarray([context.dev_target_lookup[p][1] for p in val_ids], dtype=float)
    val_events = np.asarray([context.dev_target_lookup[p][0] for p in val_ids], dtype=int)
    # ------------------------------------------------------------------
    # Accepted transfer matrices, C0/C7 coefficients and projection.
    # ------------------------------------------------------------------
    matrices = reconstruct_fold_matrices(context.m21, key, context.m21_config)
    if matrices["train_ids"] != train_ids or matrices["val_ids"] != val_ids:
        raise M24BFoldError(f"Reconstructed M21 fold alignment mismatch at {key}")
    pre_transfer = matrices["preprocessor"]
    Xtr = np.asarray(matrices["Xtr"], dtype=np.float64)
    Ztr = np.asarray(matrices["Ztr"], dtype=np.float64)
    x_names = [str(c) for c in matrices["x_names"]]
    tol = context.m21_1_config["numerical_tolerances"]
    proj_transform, proj_stats = build_projection_transform(
        Xtr, Ztr, rank_abs_tol=float(tol["rank_abs_tol"]), rank_rel_tol=float(tol["rank_rel_tol"]),
        near_thresholds=tol["near_duplicate_corr_thresholds"],
    )
    B = np.asarray(proj_transform.B, dtype=np.float64)
    m211 = context.m21_1_checkpoints[key]
    fit00 = m211["ranker_fits"]["R00_ORIGINAL"]
    fit07 = m211["ranker_fits"]["R07_PROJECTED_GEOMETRY_ONLY"]
    coef0 = np.asarray(fit00["raw_parameter_coefficients"], dtype=np.float64)
    coef7 = np.asarray(fit07["raw_parameter_coefficients"], dtype=np.float64)
    if len(coef0) != Xtr.shape[1]:
        raise M24BFoldError(f"R00 coefficient length mismatch at {key}")
    D7tr = _design_c7(Xtr, B)
    if len(coef7) != D7tr.shape[1]:
        raise M24BFoldError(f"R07 coefficient length mismatch at {key}: {len(coef7)} vs {D7tr.shape[1]}")
    # Validate projection metrics vs M21.1 recorded stats.
    rec_ps = m211["projection_diagnostics"]["projection_stats"]
    stat_keys = ("rank_x", "rank_z", "rank_w", "rank_z_parallel", "rank_z_residual",
                 "z_frobenius_squared", "parallel_frobenius_squared", "residual_frobenius_squared",
                 "B_max_abs_entry", "x_rank_cutoff", "residual_rank_cutoff")
    projection_stat_diffs = {
        k: float(abs(float(proj_stats[k]) - float(rec_ps[k])))
        for k in stat_keys
        if isinstance(proj_stats.get(k), (int, float)) and isinstance(rec_ps.get(k), (int, float))
    }
    max_stat_diff = max(projection_stat_diffs.values()) if projection_stat_diffs else 0.0
    if max_stat_diff > 1e-9:
        raise M24BFoldError(f"Projection numeric stats differ beyond tolerance at {key}: {max_stat_diff}")
    # Build transfer validation X for historical 36 and HO/TR.
    X_val_existing: dict[str, np.ndarray] = {}
    clean_X = np.asarray(matrices["X_val_by_sid"]["clean"], dtype=np.float64)
    for sid in HISTORICAL_36_SCENARIOS:
        if sid in matrices["X_val_by_sid"]:
            arr = np.asarray(matrices["X_val_by_sid"][sid], dtype=np.float64)
        elif sid in TOXICITY_SPECIFIC_SCENARIOS:
            arr = clean_X.copy()
        else:
            raise M24BFoldError(f"Missing M21 validation matrix for historical scenario {sid}")
        if arr.shape != (len(val_ids), len(x_names)):
            raise M24BFoldError(f"Validation X shape mismatch {sid}")
        X_val_existing[sid] = arr
    ho_frames = context.transform_frames["heldout"]
    tr_frames = context.transform_frames["training_views"]
    X_val_ho: dict[str, np.ndarray] = {}
    X_val_tr: dict[str, np.ndarray] = {}
    X_train_tr: dict[str, np.ndarray] = {}
    for sid in HELDOUT_SHIFT_SCENARIOS:
        raw = _slice_ids(ho_frames[sid]["transfer_raw"], val_ids, context.dev_ids)
        arr = pre_transfer.transform(raw).reset_index(drop=True).to_numpy(dtype=np.float64)
        if arr.shape != (len(val_ids), len(x_names)) or not bool(np.isfinite(arr).all()):
            raise M24BFoldError(f"HO transfer X invalid {sid}")
        X_val_ho[sid] = arr
    for name in TRAINING_VIEWS:
        raw_train = _slice_ids(tr_frames[name]["transfer_raw"], train_ids, context.dev_ids)
        raw_val = _slice_ids(tr_frames[name]["transfer_raw"], val_ids, context.dev_ids)
        Xtr_k = pre_transfer.transform(raw_train).reset_index(drop=True).to_numpy(dtype=np.float64)
        Xva_k = pre_transfer.transform(raw_val).reset_index(drop=True).to_numpy(dtype=np.float64)
        if Xtr_k.shape != Xtr.shape or Xva_k.shape != (len(val_ids), len(x_names)):
            raise M24BFoldError(f"Training view transfer X shape mismatch {name}")
        if not bool(np.isfinite(Xtr_k).all()) or not bool(np.isfinite(Xva_k).all()):
            raise M24BFoldError(f"Training view transfer X non-finite {name}")
        X_train_tr[name] = Xtr_k
        X_val_tr[name] = Xva_k
    # Accepted C0/C7 raw predictions and parity.
    c0_existing = {sid: X_val_existing[sid] @ coef0 for sid in HISTORICAL_36_SCENARIOS}
    c7_existing = {sid: _design_c7(X_val_existing[sid], B) @ coef7 for sid in HISTORICAL_36_SCENARIOS}
    c0_clean_ref = ck["raw_validation_predictions"]["C0"]["clean"]
    c7_clean_ref = ck["raw_validation_predictions"]["C7"]["clean"]
    c0_parity = {
        "training": _max_abs(Xtr @ coef0, ck["training_raw_predictions"]["C0"]),
        "clean": _max_abs(X_val_existing["clean"] if "clean" in X_val_existing else clean_X @ coef0, c0_clean_ref),
    }
    c7_parity = {
        "training": _max_abs(D7tr @ coef7, ck["training_raw_predictions"]["C7"]),
        "clean": _max_abs(_design_c7(clean_X, B) @ coef7, c7_clean_ref),
    }
    max_c0 = max(c0_parity.values())
    max_c7 = max(c7_parity.values())
    for sid in HISTORICAL_36_SCENARIOS:
        max_c0 = max(max_c0, _max_abs(c0_existing[sid], ck["raw_validation_predictions"]["C0"][sid]))
        max_c7 = max(max_c7, _max_abs(c7_existing[sid], ck["raw_validation_predictions"]["C7"][sid]))
    c0_parity["all_36_max_abs_diff"] = float(max_c0)
    c7_parity["all_36_max_abs_diff"] = float(max_c7)
    if max_c0 > 1e-9 or max_c7 > 1e-9:
        raise M24BFoldError(f"Stored C0/C7 parity failed at {key}: C0={max_c0} C7={max_c7}")
    c0_ho = {sid: X_val_ho[sid] @ coef0 for sid in HELDOUT_SHIFT_SCENARIOS}
    c7_ho = {sid: _design_c7(X_val_ho[sid], B) @ coef7 for sid in HELDOUT_SHIFT_SCENARIOS}
    # C0/C7 validation raw on TR views for stability diagnostics.
    def _c_design_val(sid: str, kind: str) -> np.ndarray:
        if kind == "C0":
            if sid in X_val_existing:
                return X_val_existing[sid]
            if sid in X_val_ho:
                return X_val_ho[sid]
            if sid in X_val_tr:
                return X_val_tr[sid]
        else:
            if sid in X_val_existing:
                return _design_c7(X_val_existing[sid], B)
            if sid in X_val_ho:
                return _design_c7(X_val_ho[sid], B)
            if sid in X_val_tr:
                return _design_c7(X_val_tr[sid], B)
        raise M24BFoldError(f"Missing validation matrix for {sid}:{kind}")
    # ------------------------------------------------------------------
    # Refit accepted compact A0/B0 and B2 for HO predictions + parity.
    # ------------------------------------------------------------------
    ho_compact_val = {sid: ho_frames[sid]["compact_raw"] for sid in HELDOUT_SHIFT_SCENARIOS}
    compact_refit = _refit_compact_components(
        context=context, ck=ck, train_ids=train_ids, val_ids=val_ids,
        targets=targets_train, ho_compact_val=ho_compact_val,
    )
    b2_refit = _refit_b2_component(
        context=context, ck=ck, train_ids=train_ids, val_ids=val_ids,
        targets=targets_train, ho_compact_val=ho_compact_val,
    )
    # Existing accepted raw components for refs/experiments.
    accepted_validation_raw = {
        comp: {sid: np.asarray(ck["raw_validation_predictions"][comp][sid], dtype=np.float64)
               for sid in ("clean",) + tuple(HISTORICAL_36_SCENARIOS)}
        for comp in ("A0", "B0", "B2", "C0", "C7")
    }
    # Convenience: ensure clean arrays exist for A/B.
    for comp in ("A0", "B0", "B2", "C0", "C7"):
        for sid in ("clean",) + tuple(HISTORICAL_36_SCENARIOS):
            if len(accepted_validation_raw[comp][sid]) != len(val_ids):
                raise M24BFoldError(f"Accepted raw length mismatch {comp}:{sid}")
    # Add HO raw arrays for A/B refits and C0/C7.
    ho_raw = {
        "A0": compact_refit["ho"]["A0"],
        "B0": compact_refit["ho"]["B0"],
        "B2": b2_refit["ho"],
        "C0": c0_ho,
        "C7": c7_ho,
    }
    train_ab_raw = {
        "A0": np.asarray(ck["training_raw_predictions"]["A0"], dtype=np.float64),
        "B0": np.asarray(ck["training_raw_predictions"]["B0"], dtype=np.float64),
        "B2": np.asarray(ck["training_raw_predictions"]["B2"], dtype=np.float64),
        "C0": np.asarray(ck["training_raw_predictions"]["C0"], dtype=np.float64),
        "C7": np.asarray(ck["training_raw_predictions"]["C7"], dtype=np.float64),
    }
    # Reference normalization states and clean/scenario parity.
    ref_states = {
        "R00_K03": _fit_normalization_for_candidate(
            norm_id="N00", a_train=train_ab_raw["A0"], b_train=train_ab_raw["B0"],
            c_train=train_ab_raw["C0"], label="R00_K03",
        ),
        "R01_V4_N08": _fit_normalization_for_candidate(
            norm_id="N08", a_train=train_ab_raw["A0"], b_train=train_ab_raw["B2"],
            c_train=train_ab_raw["C7"], label="R01_V4_N08",
        ),
        "R02_V0_N08": _fit_normalization_for_candidate(
            norm_id="N08", a_train=train_ab_raw["A0"], b_train=train_ab_raw["B0"],
            c_train=train_ab_raw["C0"], label="R02_V0_N08",
        ),
        "R03_V4_N07": _fit_normalization_for_candidate(
            norm_id="N07", a_train=train_ab_raw["A0"], b_train=train_ab_raw["B2"],
            c_train=train_ab_raw["C7"], label="R03_V4_N07",
        ),
    }
    ref_components = {
        "R00_K03": ("A0", "B0", "C0"),
        "R01_V4_N08": ("A0", "B2", "C7"),
        "R02_V0_N08": ("A0", "B0", "C0"),
        "R03_V4_N07": ("A0", "B2", "C7"),
    }
    ref_parity = {}
    clean_arrays: dict[str, np.ndarray] = {}
    scenario_arrays_selected: dict[str, dict[str, np.ndarray]] = {m: {} for m in BOOTSTRAP_MODELS}
    scenario_scores: dict[str, dict[str, float]] = {cid: {} for cid in [e["id"] for e in CANDIDATE_PANEL]}
    scenario_array_diff: dict[str, dict[str, float]] = {cid: {} for cid in [e["id"] for e in CANDIDATE_PANEL]}
    clean_scores: dict[str, float] = {}
    for rid, (ca, cb, cc) in ref_components.items():
        st = ref_states[rid]
        def _raw_comp(comp: str, sid: str) -> np.ndarray:
            if sid in ho_raw[comp]:
                return ho_raw[comp][sid]
            return accepted_validation_raw[comp][sid]
        clean_raws = {"A": _raw_comp(ca, "clean"), "B": _raw_comp(cb, "clean"), "C": _raw_comp(cc, "clean")}
        arr_clean = np.asarray(st.ensemble(clean_raws), dtype=np.float64)
        clean_arrays[rid] = arr_clean
        clean_scores[rid] = _score(val_times, val_events, arr_clean, f"{rid}:clean")
        acc_cid = REFERENCE_CONFIG_MAP[rid]
        acc_clean_arr = np.asarray(ck["clean_arrays"][acc_cid], dtype=np.float64)
        clean_arr_diff = _max_abs(arr_clean, acc_clean_arr)
        clean_score_diff = abs(clean_scores[rid] - float(ck["clean_scores"][acc_cid]))
        max_scen_diff = 0.0
        for sid in HISTORICAL_36_SCENARIOS:
            raws = {"A": _raw_comp(ca, sid), "B": _raw_comp(cb, sid), "C": _raw_comp(cc, sid)}
            pred = np.asarray(st.ensemble(raws), dtype=np.float64)
            sc = _score(val_times, val_events, pred, f"{rid}:{sid}")
            scenario_scores[rid][sid] = sc
            max_scen_diff = max(max_scen_diff, abs(sc - float(ck["scenario_scores"][acc_cid][sid])))
            scenario_array_diff[rid][sid] = _max_abs(pred, arr_clean)
            if rid in BOOTSTRAP_MODELS and sid in BOOTSTRAP_SCENARIOS:
                scenario_arrays_selected[rid][sid] = pred
        for sid in HELDOUT_SHIFT_SCENARIOS:
            raws = {"A": _raw_comp(ca, sid), "B": _raw_comp(cb, sid), "C": _raw_comp(cc, sid)}
            pred = np.asarray(st.ensemble(raws), dtype=np.float64)
            scenario_scores[rid][sid] = _score(val_times, val_events, pred, f"{rid}:{sid}")
            scenario_array_diff[rid][sid] = _max_abs(pred, arr_clean)
            if rid in BOOTSTRAP_MODELS and sid in BOOTSTRAP_SCENARIOS:
                scenario_arrays_selected[rid][sid] = pred
        ref_parity[rid] = {
            "accepted_configuration_id": acc_cid,
            "clean_array_max_abs_diff": clean_arr_diff,
            "clean_score_abs_diff": clean_score_diff,
            "all_36_scenario_score_max_abs_diff": float(max_scen_diff),
            "parity_pass": bool(clean_arr_diff <= 1e-10 and clean_score_diff <= 1e-10 and max_scen_diff <= 1e-9),
        }
        if not ref_parity[rid]["parity_pass"]:
            raise M24BFoldError(f"Reference reconstruction parity failed {rid} at {key}: {ref_parity[rid]}")
    # Store reference clean predictions for parent C stability baseline.
    parent_clean_c = {
        "C0": np.asarray(accepted_validation_raw["C0"]["clean"], dtype=np.float64),
        "C7": np.asarray(accepted_validation_raw["C7"]["clean"], dtype=np.float64),
    }
    # ------------------------------------------------------------------
    # Domain eligibility on outer training (D01-D04) + H6 permuted control.
    # ------------------------------------------------------------------
    ev_train = np.asarray(targets_train.event, dtype=int)
    tm_train = np.asarray(targets_train.time, dtype=float)
    pos_dev = {str(p): i for i, p in enumerate(context.dev_ids)}
    train_dev_idx = np.asarray([pos_dev[p] for p in train_ids], dtype=int)
    domain_train_masks = {
        d: np.asarray(context.domain_masks[d], dtype=bool)[train_dev_idx] for d in TRAINING_DOMAINS
    }
    support_train = compute_domain_support_for_fold(
        masks=context.domain_masks, dev_ids=context.dev_ids, train_ids=train_ids,
        event=context.m21.dev_sources.targets.event, time=context.m21.dev_sources.targets.time,
        domains=TRAINING_DOMAINS,
        min_patients=int(TRAINING_DOMAIN_ELIGIBILITY["n_patients_min"]),
        min_events=int(TRAINING_DOMAIN_ELIGIBILITY["events_min"]),
        min_censored=int(TRAINING_DOMAIN_ELIGIBILITY["censored_min"]),
        min_pairs=int(TRAINING_DOMAIN_ELIGIBILITY["comparable_pairs_min"]),
    )
    eligible_domains = list(support_train["eligible_domains"])
    if not eligible_domains:
        raise M24BFoldError(f"No eligible H6 training domains at {key}: {support_train}")
    groups_original, group_details_original = build_group_pair_specs(
        domain_masks_train=domain_train_masks, eligible_domains=eligible_domains,
        event_train=ev_train, time_train=tm_train,
    )
    # H6 negative-control permutation: permute patient-level membership rows.
    rng_h6 = np.random.default_rng(H6_TRAINING_PERMUTATION_SEED)
    h6_perm = rng_h6.permutation(len(train_ids))
    membership_matrix = np.column_stack([domain_train_masks[d] for d in TRAINING_DOMAINS]).astype(bool)
    perm_matrix = membership_matrix[h6_perm]
    perm_domain_masks = {d: perm_matrix[:, j].copy() for j, d in enumerate(TRAINING_DOMAINS)}
    # Adequacy after permutation (outcomes stay with patients; membership permuted).
    perm_elig = []
    perm_support = {}
    for d in TRAINING_DOMAINS:
        m = perm_domain_masks[d]
        n = int(m.sum()); e = int(ev_train[m].sum()); c = int(n - e)
        if n > 0 and e > 0:
            a_l, b_l = build_comparable_pairs(ev_train[m], tm_train[m])
            pairs = int(len(a_l))
        else:
            pairs = 0
        ok = bool(n >= int(TRAINING_DOMAIN_ELIGIBILITY["n_patients_min"])
                  and e >= int(TRAINING_DOMAIN_ELIGIBILITY["events_min"])
                  and c >= int(TRAINING_DOMAIN_ELIGIBILITY["censored_min"])
                  and pairs >= int(TRAINING_DOMAIN_ELIGIBILITY["comparable_pairs_min"]))
        perm_support[d] = {"n_patients": n, "events": e, "censored": c, "comparable_pairs": pairs, "eligible": ok}
        if ok:
            perm_elig.append(d)
    if not perm_elig:
        raise M24BFoldError(f"No eligible permuted H6 groups at {key}")
    groups_permuted, _ = build_group_pair_specs(
        domain_masks_train=perm_domain_masks, eligible_domains=perm_elig,
        event_train=ev_train, time_train=tm_train,
    )
    h6_perm_info = {
        "permutation_seed": H6_TRAINING_PERMUTATION_SEED,
        "permutation_sha256": sha256_text(compact_canonical_json([int(x) for x in h6_perm.tolist()])),
        "original_eligible_domains": eligible_domains,
        "permuted_support": perm_support,
        "permuted_eligible_domains": perm_elig,
        "membership_overlap_preserved": True,
    }
    # ------------------------------------------------------------------
    # Consistency penalties for C0 and C7 clean designs.
    # ------------------------------------------------------------------
    view_names = list(TRAINING_VIEWS)
    views_X = [X_train_tr[name] for name in view_names]
    cons_p0 = consistency_penalty_matrix(Xtr, views_X)
    views_D7 = [_design_c7(V, B) for V in views_X]
    cons_p7 = consistency_penalty_matrix(D7tr, views_D7)
    # Misaligned transformed views: permute rows with seed 24122 (same permutation all views).
    rng_h7 = np.random.default_rng(H7_MISALIGNED_PERMUTATION_SEED)
    mis_perm = rng_h7.permutation(len(train_ids))
    mis_views_X = [V[mis_perm] for V in views_X]
    cons_p0_mis = consistency_penalty_matrix(Xtr, mis_views_X)
    mis_views_D7 = [_design_c7(V, B) for V in mis_views_X]
    cons_p7_mis = consistency_penalty_matrix(D7tr, mis_views_D7)
    h7_mis_info = {
        "permutation_seed": H7_MISALIGNED_PERMUTATION_SEED,
        "permutation_sha256": sha256_text(compact_canonical_json([int(x) for x in mis_perm.tolist()])),
        "same_permutation_applied_to_all_transformed_views": True,
        "transformed_feature_marginals_preserved": True,
        "clean_X_unchanged": True,
        "validation_rows_never_mixed": True,
    }
    # ------------------------------------------------------------------
    # H8 inner-crossfit pair weights (only outer-training rows).
    # ------------------------------------------------------------------
    m19 = context.m19_inner[key]
    inner_groups = np.asarray(m19["inner_group_values"], dtype=int)
    inner_scores = np.asarray(m19["component_scores"], dtype=np.float64)
    if len(inner_groups) != len(train_ids) or inner_scores.shape[0] != len(train_ids):
        raise M24BFoldError(f"M19 inner crossfit row length mismatch at {key}")
    a_train_pairs, b_train_pairs = build_comparable_pairs(ev_train, tm_train)
    h8 = compute_h8_pair_weights(
        train_ids=train_ids, a_idx=a_train_pairs, b_idx=b_train_pairs,
        inner_group_values=inner_groups, inner_component_scores=inner_scores,
        low_margin_threshold=H8_LOW_MARGIN_THRESHOLD,
        low_margin_weight=H8_LOW_MARGIN_WEIGHT,
    )
    h8_info = {
        "summary": h8["summary"],
        "inner_crossfit_checkpoint_sha256": m19["checkpoint_sha256"],
        "inner_crossfit_outer_train_ids_sha256": m19["outer_train_ids_sha256"],
        "outer_training_membership_sha256_matches": bool(m19["outer_train_ids_sha256"] == train_hash),
        "uses_outer_validation_outcomes_or_predictions": False,
        "patient_difficulty_signal_excludes_own_outcome": True,
        "normalization_factor_total_mass_preserved": h8["summary"]["normalization_factor"],
    }
    # ------------------------------------------------------------------
    # Fit experimental robust C rankers.
    # ------------------------------------------------------------------
    def _fit_model(cid: str, design: np.ndarray, mode: str, **kwargs: Any) -> Any:
        try:
            return fit_robust_linear_ranker(
                design, targets_train.event, targets_train.time,
                mode=mode, model_id=f"M24B_{cid}_{key[0]}_{key[1]}",
                feature_columns=x_names + ([f"x_proj_{j:02d}" for j in range(B.shape[1])] if design.shape[1] == D7tr.shape[1] else []),
                l2=L2_LOCKED, alpha=H6_ALPHA, tau=H6_TAU,
                lambda_group=H6_LAMBDA_DISPERSION, lambda_consistency=H7_LAMBDA_CONSISTENCY,
                solver_options=SOLVER_OPTIONS, **kwargs,
            )
        except Exception as exc:
            raise M24BFoldError(f"Robust ranker fit failed {cid} at {key}: {exc}") from exc
    robust_models: dict[str, Any] = {}
    robust_models["K01_GROUP_DRO"] = _fit_model("K01_GROUP_DRO", Xtr, "h6a", groups=groups_original)
    robust_models["K02_CONSISTENCY"] = _fit_model("K02_CONSISTENCY", Xtr, "h7", consistency_P=cons_p0["P"])
    robust_models["V01_GROUP_DRO"] = _fit_model("V01_GROUP_DRO", D7tr, "h6a", groups=groups_original)
    robust_models["V02_GROUP_DISPERSION"] = _fit_model("V02_GROUP_DISPERSION", D7tr, "h6b", groups=groups_original)
    robust_models["V03_CONSISTENCY"] = _fit_model("V03_CONSISTENCY", D7tr, "h7", consistency_P=cons_p7["P"])
    robust_models["V04_GROUP_DRO_CONSISTENCY"] = _fit_model(
        "V04_GROUP_DRO_CONSISTENCY", D7tr, "h6a_h7", groups=groups_original, consistency_P=cons_p7["P"],
    )
    robust_models["V05_GROUP_DRO_PERMUTED"] = _fit_model(
        "V05_GROUP_DRO_PERMUTED", D7tr, "h6a", groups=groups_permuted,
    )
    robust_models["V06_CONSISTENCY_MISALIGNED"] = _fit_model(
        "V06_CONSISTENCY_MISALIGNED", D7tr, "h7", consistency_P=cons_p7_mis["P"],
    )
    robust_models["V07_DIFFICULT_PAIR"] = _fit_model(
        "V07_DIFFICULT_PAIR", D7tr, "h8", pair_weights=h8["pair_weights"],
    )
    # ------------------------------------------------------------------
    # Candidate predictions, normalization states and scores.
    # ------------------------------------------------------------------
    candidate_meta = {e["id"]: e for e in CANDIDATE_PANEL}
    objective_diag_out: dict[str, Any] = {}
    consistency_diag_out: dict[str, Any] = {}
    h8_diag_out: dict[str, Any] = h8_info
    component_stability: dict[str, Any] = {}
    # Parent component C instability baselines.
    parent_inst = {
        "C0": _component_instability(
            clean_val=parent_clean_c["C0"], stressed_val_by_sid={sid: _c_design_val(sid, "C0") @ coef0 for sid in list(HELDOUT_SHIFT_SCENARIOS) + list(TRAINING_VIEWS)},
            sids=list(HELDOUT_SHIFT_SCENARIOS),
        ),
        "C7": _component_instability(
            clean_val=parent_clean_c["C7"], stressed_val_by_sid={sid: _c_design_val(sid, "C7") @ coef7 for sid in list(HELDOUT_SHIFT_SCENARIOS) + list(TRAINING_VIEWS)},
            sids=list(HELDOUT_SHIFT_SCENARIOS),
        ),
    }
    # TR-view parent instability summaries (diagnostic only).
    parent_tr_inst = {
        "C0": _component_instability(
            clean_val=parent_clean_c["C0"],
            stressed_val_by_sid={sid: _c_design_val(sid, "C0") @ coef0 for sid in TRAINING_VIEWS},
            sids=list(TRAINING_VIEWS),
        ),
        "C7": _component_instability(
            clean_val=parent_clean_c["C7"],
            stressed_val_by_sid={sid: _c_design_val(sid, "C7") @ coef7 for sid in TRAINING_VIEWS},
            sids=list(TRAINING_VIEWS),
        ),
    }
    # Helper to assemble component raw arrays for candidate from existing/HO.
    def _component_raw_for_candidates(
        comp_a: str, comp_b: str, c_raw_existing: Mapping[str, np.ndarray], c_raw_ho: Mapping[str, np.ndarray],
        c_train: np.ndarray,
    ) -> dict[str, Any]:
        return {
            "existing": {
                "A": accepted_validation_raw[comp_a],
                "B": accepted_validation_raw[comp_b],
                "C": {sid: c_raw_existing[sid] for sid in ("clean",) + tuple(HISTORICAL_36_SCENARIOS)},
            },
            "ho": {
                "A": ho_raw[comp_a],
                "B": ho_raw[comp_b],
                "C": {sid: c_raw_ho[sid] for sid in HELDOUT_SHIFT_SCENARIOS},
            },
            "train": {
                "A": train_ab_raw[comp_a],
                "B": train_ab_raw[comp_b],
                "C": c_train,
            },
        }
    for entry in CANDIDATE_PANEL:
        cid = str(entry["id"])
        if entry["group"] == "R":
            continue
        groups = entry["components"]
        comp_a, comp_b, c_label = groups[0], groups[1], groups[2]
        model = robust_models[cid]
        is_c7 = c_label != "C0_H6A" and c_label != "C0_H7"
        design_kind = "C7" if is_c7 else "C0"
        # C raw predictions for clean + historical 36.
        if design_kind == "C0":
            c_train = Xtr @ model.coef_
            c_existing = {"clean": clean_X @ model.coef_}
            c_existing.update({sid: X_val_existing[sid] @ model.coef_ for sid in HISTORICAL_36_SCENARIOS})
            c_ho = {sid: X_val_ho[sid] @ model.coef_ for sid in HELDOUT_SHIFT_SCENARIOS}
            c_tr_val = {sid: X_val_tr[sid] @ model.coef_ for sid in TRAINING_VIEWS}
            parent_kind = "C0"
        else:
            c_train = D7tr @ model.coef_
            c_existing = {"clean": _design_c7(clean_X, B) @ model.coef_}
            c_existing.update({sid: _design_c7(X_val_existing[sid], B) @ model.coef_ for sid in HISTORICAL_36_SCENARIOS})
            c_ho = {sid: _design_c7(X_val_ho[sid], B) @ model.coef_ for sid in HELDOUT_SHIFT_SCENARIOS}
            c_tr_val = {sid: _design_c7(X_val_tr[sid], B) @ model.coef_ for sid in TRAINING_VIEWS}
            parent_kind = "C7"
        # Clean key also in existing; ensure available.
        if not bool(np.isfinite(c_train).all()) or c_train.shape != Xtr.shape[:1]:
            raise M24BFoldError(f"Candidate C train raw invalid {cid}")
        comps = _component_raw_for_candidates(comp_a, comp_b, c_existing, c_ho, c_train)
        norm_id = str(entry["normalization"])
        state = _fit_normalization_for_candidate(
            norm_id=norm_id, a_train=comps["train"]["A"], b_train=comps["train"]["B"],
            c_train=comps["train"]["C"], label=cid,
        )
        # Clean ensemble and scenario scores.
        clean_pred = np.asarray(state.ensemble({
            "A": comps["existing"]["A"]["clean"], "B": comps["existing"]["B"]["clean"],
            "C": comps["existing"]["C"]["clean"],
        }), dtype=np.float64)
        if len(clean_pred) != len(val_ids) or not bool(np.isfinite(clean_pred).all()):
            raise M24BFoldError(f"Clean ensemble invalid {cid}")
        clean_arrays[cid] = clean_pred
        clean_scores[cid] = _score(val_times, val_events, clean_pred, f"{cid}:clean")
        # Check non-collapse: component C clean SD, ensemble SD.
        c_clean_arr = np.asarray(comps["existing"]["C"]["clean"], dtype=np.float64)
        if float(np.std(c_clean_arr, ddof=0)) <= 1e-12 or float(np.std(clean_pred, ddof=0)) <= 1e-12:
            raise M24BFoldError(f"Score collapse detected for {cid} at {key}")
        for sid in HISTORICAL_36_SCENARIOS:
            raws = {"A": comps["existing"]["A"][sid], "B": comps["existing"]["B"][sid], "C": comps["existing"]["C"][sid]}
            pred = np.asarray(state.ensemble(raws), dtype=np.float64)
            if not bool(np.isfinite(pred).all()):
                raise M24BFoldError(f"Invalid scenario ensemble {cid}:{sid}")
            scenario_scores[cid][sid] = _score(val_times, val_events, pred, f"{cid}:{sid}")
            scenario_array_diff[cid][sid] = _max_abs(pred, clean_pred)
            if cid in BOOTSTRAP_MODELS and sid in BOOTSTRAP_SCENARIOS:
                scenario_arrays_selected[cid][sid] = pred
        for sid in HELDOUT_SHIFT_SCENARIOS:
            raws = {"A": comps["ho"]["A"][sid], "B": comps["ho"]["B"][sid], "C": comps["ho"]["C"][sid]}
            pred = np.asarray(state.ensemble(raws), dtype=np.float64)
            if not bool(np.isfinite(pred).all()):
                raise M24BFoldError(f"Invalid HO ensemble {cid}:{sid}")
            scenario_scores[cid][sid] = _score(val_times, val_events, pred, f"{cid}:{sid}")
            scenario_array_diff[cid][sid] = _max_abs(pred, clean_pred)
            if cid in BOOTSTRAP_MODELS and sid in BOOTSTRAP_SCENARIOS:
                scenario_arrays_selected[cid][sid] = pred
        # T-stress own candidate invariance check (detail-only scenarios preserve compact/transfer/B2 totals).
        for sid in TOXICITY_SPECIFIC_SCENARIOS:
            raws = {"A": comps["existing"]["A"][sid], "B": comps["existing"]["B"][sid], "C": comps["existing"]["C"][sid]}
            pred = np.asarray(state.ensemble(raws), dtype=np.float64)
            if _max_abs(pred, clean_pred) > 1e-10:
                raise M24BFoldError(f"T stress invariance failed for {cid}:{sid} diff={_max_abs(pred, clean_pred)}")
        # Component stability diagnostics.
        cand_inst = _component_instability(
            clean_val=c_clean_arr,
            stressed_val_by_sid={**c_ho, **c_tr_val},
            sids=list(HELDOUT_SHIFT_SCENARIOS),
        )
        tr_inst = _component_instability(
            clean_val=c_clean_arr,
            stressed_val_by_sid=c_tr_val,
            sids=list(TRAINING_VIEWS),
        )
        parent_sd = float(parent_inst[parent_kind]["clean_sd_ddof0"])
        cand_sd = float(cand_inst["clean_sd_ddof0"])
        component_stability[cid] = {
            "component_design": design_kind,
            "matched_parent_component": parent_kind,
            "candidate_clean_sd_ddof0": cand_sd,
            "parent_clean_sd_ddof0": parent_sd,
            "candidate_over_parent_sd_ratio": float(cand_sd / parent_sd) if parent_sd > 0 else None,
            "ho_instability": cand_inst,
            "tr_instability": tr_inst,
            "parent_ho_instability": parent_inst[parent_kind],
            "parent_tr_instability": parent_tr_inst[parent_kind],
            "relative_instability_reduction_vs_parent": (
                float(1.0 - cand_inst["mean_relative_rms"] / parent_inst[parent_kind]["mean_relative_rms"])
                if parent_inst[parent_kind]["mean_relative_rms"] not in (None, 0.0)
                and cand_inst["mean_relative_rms"] is not None else None
            ),
            "absolute_instability_reduction_vs_parent": (
                float(1.0 - cand_inst["mean_rms"] / parent_inst[parent_kind]["mean_rms"])
                if parent_inst[parent_kind]["mean_rms"] not in (None, 0.0)
                and cand_inst["mean_rms"] is not None else None
            ),
            "ensemble_clean_sd_ddof0": float(np.std(clean_pred, ddof=0)),
            "component_c_clean_stats": _array_stats(c_clean_arr),
            "ensemble_clean_stats": _array_stats(clean_pred),
        }
        # Objective diagnostics.
        od = dict(model.diagnostics)
        od.pop("coef_fingerprint", None)
        od["coefficient_fingerprint"] = fingerprint_array(np.asarray(model.coef_, dtype=np.float64))
        od["coefficient_l2_norm"] = float(np.linalg.norm(model.coef_))
        od["coefficient_max_abs"] = float(np.max(np.abs(model.coef_)))
        # Remove heavy repeated fields not needed; keep group rows etc.
        od["fold_key"] = [int(key[0]), int(key[1])]
        od["candidate_id"] = cid
        objective_diag_out[cid] = od
        # Consistency diagnostics for H7 and combined.
        if cid in ("K02_CONSISTENCY", "V03_CONSISTENCY", "V04_GROUP_DRO_CONSISTENCY", "V06_CONSISTENCY_MISALIGNED"):
            pobj = cons_p0 if design_kind == "C0" else cons_p7
            pmis = cons_p0_mis if design_kind == "C0" else cons_p7_mis
            # Direct quadratic equivalence check at fitted coefficient.
            clean_design = Xtr if design_kind == "C0" else D7tr
            views_for_cid = views_X if design_kind == "C0" else views_D7
            D_list = [clean_design - V for V in views_for_cid]
            direct = float(np.mean([np.mean((D @ model.coef_) ** 2) for D in D_list]))
            quad = float(model.coef_ @ (pobj["P"] @ model.coef_))
            consistency_diag_out[cid] = {
                "design": design_kind,
                "lambda_consistency": H7_LAMBDA_CONSISTENCY,
                "penalty_trace": float(pobj["trace"]),
                "penalty_rank": int(pobj["rank"]),
                "penalty_min_eigenvalue": float(pobj["min_eigenvalue"]),
                "penalty_max_eigenvalue": float(pobj["max_eigenvalue"]),
                "penalty_condition_number": float(pobj["max_eigenvalue"] / pobj["min_eigenvalue"]) if pobj["min_eigenvalue"] > 0 else None,
                "quadratic_consistency_value": quad,
                "direct_consistency_value": direct,
                "direct_quadratic_max_abs_diff": abs(direct - quad),
                "lambda_times_quadratic": float(H7_LAMBDA_CONSISTENCY * quad),
                "relative_penalty_magnitude_vs_global_loss": (
                    float(H7_LAMBDA_CONSISTENCY * quad / model.diagnostics["global_pair_loss"])
                    if model.diagnostics["global_pair_loss"] > 0 else None
                ),
                "coefficient_l2_norm": float(np.linalg.norm(model.coef_)),
                "coefficient_norm_reduction_vs_parent": (
                    float(1.0 - np.linalg.norm(model.coef_) / np.linalg.norm(coef0 if design_kind == "C0" else coef7))
                    if np.linalg.norm(coef0 if design_kind == "C0" else coef7) > 0 else None
                ),
                "misaligned_penalty_trace": float(pmis["trace"]),
                "misaligned_penalty_rank": int(pmis["rank"]),
                "misaligned_min_eigenvalue": float(pmis["min_eigenvalue"]),
                "misaligned_max_eigenvalue": float(pmis["max_eigenvalue"]),
                "misaligned_quadratic_value_at_own_fit": (
                    float(model.coef_ @ (pmis["P"] @ model.coef_))
                ),
                "is_misaligned_control": cid == "V06_CONSISTENCY_MISALIGNED",
            }
    # H6 training-loss comparison versus matched parent component on identical groups.
    h6_train_comparison: dict[str, Any] = {}
    for cid, design_kind, groups_used in (
        ("K01_GROUP_DRO", "C0", groups_original),
        ("V01_GROUP_DRO", "C7", groups_original),
        ("V02_GROUP_DISPERSION", "C7", groups_original),
        ("V04_GROUP_DRO_CONSISTENCY", "C7", groups_original),
        ("V05_GROUP_DRO_PERMUTED", "C7", groups_permuted),
    ):
        design = Xtr if design_kind == "C0" else D7tr
        pcoef = coef0 if design_kind == "C0" else coef7
        parent_losses = []
        for g in groups_used:
            l, _ = pair_loss_grad(design, pcoef, g.a_idx, g.b_idx)
            parent_losses.append(float(l))
        parent_global, _ = pair_loss_grad(design, pcoef, a_train_pairs, b_train_pairs)
        cand_groups = objective_diag_out[cid]["groups"]
        cand_losses = [float(x["loss"]) for x in cand_groups]
        group_ids = [str(g.group_id) for g in groups_used]
        deltas = [c - p for c, p in zip(cand_losses, parent_losses)]
        worst_parent_idx = int(np.argmax(parent_losses))
        worst_cand_idx = int(np.argmax(cand_losses))
        best_parent_idx = int(np.argmin(parent_losses))
        h6_train_comparison[cid] = {
            "design": design_kind,
            "parent_component": design_kind,
            "group_ids": group_ids,
            "parent_group_losses": parent_losses,
            "candidate_group_losses": cand_losses,
            "group_loss_delta_candidate_minus_parent": deltas,
            "parent_global_loss": float(parent_global),
            "candidate_global_loss": float(objective_diag_out[cid]["global_pair_loss"]),
            "parent_group_loss_mean": float(np.mean(parent_losses)),
            "candidate_group_loss_mean": float(np.mean(cand_losses)),
            "parent_group_loss_max": float(max(parent_losses)),
            "candidate_group_loss_max": float(max(cand_losses)),
            "worst_group_id_parent": group_ids[worst_parent_idx],
            "worst_group_id_candidate": group_ids[worst_cand_idx],
            "parent_group_loss_min": float(min(parent_losses)),
            "candidate_group_loss_min": float(min(cand_losses)),
            "parent_group_loss_dispersion": float(np.mean((np.asarray(parent_losses) - np.mean(parent_losses)) ** 2)),
            "candidate_group_loss_dispersion": float(objective_diag_out[cid]["group_loss_dispersion"]),
            "worst_group_loss_reduction": float(max(parent_losses) - max(cand_losses)),
            "mean_group_loss_reduction": float(np.mean(parent_losses) - np.mean(cand_losses)),
            "worst_group_loss_relative_reduction": float((max(parent_losses) - max(cand_losses)) / max(parent_losses)) if max(parent_losses) > 0 else None,
            "worst_degraded_group_id": group_ids[int(np.argmax(deltas))],
            "worst_group_degradation": float(max(deltas)),
            "best_parent_group_id": group_ids[best_parent_idx],
            "best_parent_group_loss_delta": float(deltas[best_parent_idx]),
            "any_group_degraded": bool(any(d > 1e-9 for d in deltas)),
            "all_groups_improved_or_unchanged": bool(all(d <= 1e-9 for d in deltas)),
            "groups_improved_count": int(sum(1 for d in deltas if d < -1e-9)),
            "groups_degraded_count": int(sum(1 for d in deltas if d > 1e-9)),
            "note": "Training pairwise loss on outer-training only; lower is better; parent losses evaluated with accepted parent component coefficients on identical groups.",
        }
    # Store bootstrap selected scenario arrays for V04 already; ensure R00/R01 exist for all BOOTSTRAP_SCENARIOS.
    for mid in BOOTSTRAP_MODELS:
        if mid not in scenario_arrays_selected:
            scenario_arrays_selected[mid] = {}
    # Checks that all candidate clean arrays/scores and scenario scores complete.
    for cid in [e["id"] for e in CANDIDATE_PANEL]:
        if cid not in clean_arrays or cid not in clean_scores:
            raise M24BFoldError(f"Missing clean result for {cid}")
        if set(scenario_scores[cid]) != set(ALL_STRESS_SCENARIOS):
            raise M24BFoldError(f"Scenario score set incomplete for {cid} at {key}: {len(scenario_scores[cid])}")
        arr = clean_arrays[cid]
        if len(arr) != len(val_ids) or not bool(np.isfinite(arr).all()):
            raise M24BFoldError(f"Invalid clean array {cid} at {key}")
    # T01-T06 actual array invariance for all candidates? We didn't retain all scenario arrays; verify scores? We computed; can trust construction? We already checked for experimental; for references T scenarios may not be invariant? M23 raw T arrays for components equal clean? M23 raw_t_stress_equivalence says all component raw arrays identical to clean for T scenarios. Check for ref scenario predictions equal clean arrays? We didn't store arrays all; but can verify scores equality vs clean scores; not exact array. We can check during scoring? Let's check quickly for refs and experiments by computing arrays? Might skip; later analysis can check score equality; but "verify actual prediction invariance" better. We can compute a quick invariance check for all candidates for T01-T06 and S01/S04 etc maybe expensive? We already have arrays during loop; we can compute max abs diff vs clean_pred and store invariant scenario diagnostics per candidate. Let's add in loop: store `stress_array_invariance[cid][sid] = max_abs(pred,clean_pred)` for all stress scenarios? That would require keeping arrays; we have them in loops. We can store dict of max abs diff for all 44 scenarios for each candidate (scalar) - cheap! Let's modify fold code to record `scenario_array_max_abs_diff_from_clean[cid][sid]`. For references loop we can compute too for existing and HO; but maybe not necessary? Let's do for all candidates (refs and experiments) to identify invariant scenarios accurately. For refs loop currently we compute pred; add `max_diff_from_clean`. For experimental loop add similarly. Then invariant scenarios detected (`max_diff <=1e-12`). Good. We'll patch.
    # Checkpoint payload.
    # Store scenario_scores etc; compile bootstrap scenario arrays selected for all BOOTSTRAP_MODELS/scenarios? For R00/R01 already added in ref loop only if rid in BOOTSTRAP_MODELS and sid in BOOTSTRAP_SCENARIOS; for HO we added; clean not in BOOTSTRAP_SCENARIOS; good. For V04 added in experimental loop.
    # Verify selected arrays complete.
    for mid in BOOTSTRAP_MODELS:
        missing = [s for s in BOOTSTRAP_SCENARIOS if s not in scenario_arrays_selected[mid]]
        if missing:
            raise M24BFoldError(f"Bootstrap scenario arrays missing {mid}:{missing[:5]}")
    payload = {
        "fold_key": [int(key[0]), int(key[1])],
        "train_n": len(train_ids),
        "val_n": len(val_ids),
        "training_membership_sha256": train_hash,
        "validation_membership_sha256": val_hash,
        "reference_parity": ref_parity,
        "projection_parity": {
            "rank_x": int(proj_transform.rank_x), "rank_z": int(proj_transform.rank_z),
            "rank_residual": int(proj_transform.rank_z_residual),
            "B_shape": list(B.shape),
            "projection_stats_max_abs_diff": float(max_stat_diff),
            "C0_training_parity": float(c0_parity["training"]),
            "C0_clean_parity": float(c0_parity["clean"]),
            "C0_all_36_max_abs_diff": float(c0_parity["all_36_max_abs_diff"]),
            "C7_training_parity": float(c7_parity["training"]),
            "C7_clean_parity": float(c7_parity["clean"]),
            "C7_all_36_max_abs_diff": float(c7_parity["all_36_max_abs_diff"]),
            "stored_R00_coef_len": int(len(coef0)),
            "stored_R07_coef_len": int(len(coef7)),
            "original_C7_design_preserved": True,
        },
        "refit_component_parity": {
            "A0_B0": compact_refit["parity"],
            "B2": b2_refit["parity"],
        },
        "domain_support_training": support_train,
        "domain_groups_original": group_details_original,
        "h6_permutation": h6_perm_info,
        "h7_misaligned_permutation": h7_mis_info,
        "h8_weights": h8_diag_out,
        "clean_arrays": {cid: [float(v) for v in np.asarray(arr, dtype=np.float64).tolist()] for cid, arr in clean_arrays.items()},
        "clean_scores": {cid: float(v) for cid, v in clean_scores.items()},
        "scenario_scores": {cid: {sid: float(v) for sid, v in d.items()} for cid, d in scenario_scores.items()},
        "scenario_array_max_abs_diff_from_clean": scenario_array_diff,
        "bootstrap_scenario_arrays": {
            mid: {sid: [float(v) for v in np.asarray(arr, dtype=np.float64).tolist()] for sid, arr in sdict.items()}
            for mid, sdict in scenario_arrays_selected.items()
        },
        "objective_diagnostics": objective_diag_out,
        "h6_training_loss_comparison": h6_train_comparison,
        "consistency_diagnostics": consistency_diag_out,
        "component_c_stability": component_stability,
        "runtime_seconds_internal": float(time.perf_counter() - t_start),
        "fold_isolation_confirmed": True,
    }
    if store is not None:
        return store.save_fold(key, split_fp, payload)
    return payload

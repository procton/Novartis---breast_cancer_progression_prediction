"""Single-fold M21 representation fitting, survival heads and ensemble predictions."""

from __future__ import annotations

import hashlib
import json
import time
from typing import Any, Mapping, Sequence

import numpy as np
import pandas as pd

from novartis_pfs.m14b.k03 import fit_component_a, fit_component_b
from novartis_pfs.modeling.m6_models import fit_pairwise_ranking_linear
from novartis_pfs.modeling.m7_models import TrainingReferenceECDF
from novartis_pfs.modeling.types import SurvivalTargets
from novartis_pfs.validation.isolation import FoldIsolationGuard

from .categorical import (
    FIELD_NAMES,
    JointTupleEncoder,
    RareCategoricalEncoder,
)
from .common import M21RepresentationError, StandardizedAppendedBlock, simple_feature_frame
from .config import (
    A1_REMOVED_RAW_FEATURES,
    A3_REMOVED_RAW_FEATURES,
    ALL_SCENARIOS,
    ALL_STANDALONE_IDS,
    ENSEMBLE_ORDER,
    ENSEMBLE_TO_RANKER,
    M21_REPRESENTATION_STRESSES,
    RANKER_ORDER,
    TREE_CONTROL_IDS,
    sha256_text,
)
from .context import M21Context
from .controls import CenteredSVD4Projector, RandomProjection4
from .lca import LatentClassAnalysis
from .masked import MaskedCategoricalReconstructionEncoder
from .mca import MultipleCorrespondenceAnalysis
from .nmf import NonnegativeMatrixFactorization
from .store import M21Store

SCENARIO_ORDER_ALL = ("clean", *ALL_SCENARIOS)


class M21FoldError(RuntimeError):
    """Single-fold representation, parity or numerical failure."""


def _slice(frame: pd.DataFrame, ids: Sequence[str], all_ids: Sequence[str]) -> pd.DataFrame:
    index = {str(p): i for i, p in enumerate(all_ids)}
    missing = [str(p) for p in ids if str(p) not in index]
    if missing:
        raise M21FoldError(f"Requested {len(missing)} IDs absent from aligned frame")
    idx = [index[str(p)] for p in ids]
    return frame.iloc[idx].reset_index(drop=True)


def _xgb_fingerprint(model: Any) -> str:
    return hashlib.sha256(bytes(model.booster.save_raw(raw_format="json"))).hexdigest()


def _max_diff(a: Sequence[float] | np.ndarray, b: Sequence[float] | np.ndarray) -> float:
    aa = np.asarray(a, dtype=float).reshape(-1)
    bb = np.asarray(b, dtype=float).reshape(-1)
    if len(aa) != len(bb):
        raise M21FoldError("Parity array length mismatch")
    return float(np.max(np.abs(aa - bb))) if len(aa) else 0.0


def _concat(base: pd.DataFrame, appended: pd.DataFrame) -> pd.DataFrame:
    if len(base) != len(appended):
        raise M21FoldError("Base/appended row count mismatch")
    if len(set(base.columns) & set(appended.columns)):
        raise M21FoldError("Base/appended feature name collision")
    out = pd.concat([base.reset_index(drop=True), appended.reset_index(drop=True)], axis=1)
    if not bool(np.isfinite(out.to_numpy(dtype=float)).all()):
        raise M21FoldError("Candidate design matrix contains non-finite values")
    return out


def _standardize_and_append(
    base_train: pd.DataFrame,
    base_val: Mapping[str, pd.DataFrame],
    rep_train: pd.DataFrame,
    rep_queries: Mapping[str, pd.DataFrame],
) -> tuple[pd.DataFrame, dict[str, pd.DataFrame], StandardizedAppendedBlock]:
    scaler = StandardizedAppendedBlock().fit(rep_train)
    train_app = scaler.transform(rep_train)
    out_train = _concat(base_train, train_app)
    out_val = {}
    for sid, base in base_val.items():
        query_key = sid if sid in rep_queries else "clean"
        rep_q = rep_queries[query_key]
        app_q = scaler.transform(rep_q)
        out_val[sid] = _concat(base, app_q)
    return out_train, out_val, scaler


def _fit_ab(
    context: M21Context,
    key: tuple[int, int],
    train_ids: list[str],
    val_ids: list[str],
    targets_train: SurvivalTargets,
    compact_val_by_sid: Mapping[str, pd.DataFrame],
) -> dict[str, Any]:
    pre = context.make_compact_preprocessor()
    train_raw = _slice(context.compact_frames["clean"], train_ids, context.dev_ids)
    pre.fit(train_raw)
    X_train = pre.transform(train_raw).reset_index(drop=True)
    model_a = fit_component_a(X_train, targets_train, prefix=f"M21_AB_{key[0]}_{key[1]}")
    train_ref_a = np.asarray(model_a.predict(X_train), dtype=float).reshape(-1)
    ecdf_a = TrainingReferenceECDF.fit(train_ref_a)
    model_b = fit_component_b(X_train, targets_train, prefix=f"M21_AB_{key[0]}_{key[1]}")
    train_ref_b = np.asarray(model_b.predict(X_train), dtype=float).reshape(-1)
    ecdf_b = TrainingReferenceECDF.fit(train_ref_b)
    if len(train_ref_a) != len(train_ids) or len(train_ref_b) != len(train_ids):
        raise M21FoldError("A/B training reference size mismatch")
    raw_a: dict[str, np.ndarray] = {}
    raw_b: dict[str, np.ndarray] = {}
    norm_a: dict[str, np.ndarray] = {}
    norm_b: dict[str, np.ndarray] = {}
    encoded_val: dict[str, pd.DataFrame] = {}
    for sid in SCENARIO_ORDER_ALL:
        raw_val = compact_val_by_sid[sid]
        X_val = pre.transform(raw_val).reset_index(drop=True)
        encoded_val[sid] = X_val
        pa = np.asarray(model_a.predict(X_val), dtype=float).reshape(-1)
        pb = np.asarray(model_b.predict(X_val), dtype=float).reshape(-1)
        if len(pa) != len(val_ids) or len(pb) != len(val_ids) or not bool(np.isfinite(pa).all()) or not bool(np.isfinite(pb).all()):
            raise M21FoldError(f"Invalid A/B predictions at {key}:{sid}")
        raw_a[sid] = pa
        raw_b[sid] = pb
        norm_a[sid] = np.asarray(ecdf_a.transform(pa), dtype=float)
        norm_b[sid] = np.asarray(ecdf_b.transform(pb), dtype=float)
    return {
        "model_a": model_a, "model_b": model_b, "preprocessor": pre,
        "ecdf_a": ecdf_a, "ecdf_b": ecdf_b, "train_ref_a": train_ref_a, "train_ref_b": train_ref_b,
        "raw_a": raw_a, "raw_b": raw_b, "norm_a": norm_a, "norm_b": norm_b,
        "X_train": X_train, "encoded_val": encoded_val,
        "encoded_feature_count": int(X_train.shape[1]),
        "encoded_feature_names": list(X_train.columns),
        "model_fingerprint_a": _xgb_fingerprint(model_a),
        "model_fingerprint_b": _xgb_fingerprint(model_b),
        "diagnostics_a": dict(model_a.diagnostics),
        "diagnostics_b": dict(model_b.diagnostics),
    }


def _feature_collinearity_diagnostics(X: pd.DataFrame) -> dict[str, Any]:
    matrix = X.to_numpy(dtype=float)
    n, q = matrix.shape
    if n == 0 or q == 0:
        raise M21FoldError("Cannot compute collinearity diagnostics on empty matrix")
    if not bool(np.isfinite(matrix).all()):
        raise M21FoldError("Non-finite candidate training matrix")
    # Exact duplicate columns via bytes.
    seen: dict[bytes, int] = {}
    dup_pairs = 0
    for j in range(q):
        key = np.ascontiguousarray(matrix[:, j], dtype=np.float64).tobytes()
        if key in seen:
            dup_pairs += 1
        else:
            seen[key] = j
    # Correlation matrix (guard tiny variance).
    std = matrix.std(axis=0, ddof=0)
    if np.any(std <= 1e-15):
        bad = int(np.sum(std <= 1e-15))
        raise M21FoldError(f"Candidate matrix has {bad} zero-variance columns")
    corr = np.corrcoef(matrix, rowvar=False)
    if corr.ndim == 0:
        corr = np.ones((1, 1), dtype=float)
    corr = np.nan_to_num(corr, nan=0.0, posinf=0.0, neginf=0.0)
    off = corr - np.eye(q)
    abs_off = np.abs(off)
    max_abs_corr = float(np.max(abs_off)) if q > 1 else 0.0
    high_pairs = int(np.sum(np.triu(abs_off >= 0.95, k=1))) if q > 1 else 0
    near_dup_pairs = int(np.sum(np.triu(abs_off >= 0.999, k=1))) if q > 1 else 0
    # Effective rank using SVD singular values.
    s = np.linalg.svd(matrix, compute_uv=False)
    tol = max(matrix.shape) * np.finfo(float).eps * (float(s[0]) if len(s) else 1.0)
    rank = int(np.sum(s > tol))
    energy = s ** 2
    e_sum = float(energy.sum())
    if e_sum > 0:
        p = energy / e_sum
        eff_rank_entropy = float(np.exp(-np.sum(p * np.log(np.maximum(p, 1e-300)))))
    else:
        eff_rank_entropy = 0.0
    return {
        "n_features": int(q),
        "n_training_rows": int(n),
        "exact_duplicate_column_pairs": int(dup_pairs),
        "matrix_rank": int(rank),
        "rank_deficiency": int(q - rank),
        "effective_rank_entropy": eff_rank_entropy,
        "max_abs_offdiagonal_correlation": max_abs_corr,
        "correlation_pairs_ge_0_95": high_pairs,
        "correlation_pairs_ge_0_999": near_dup_pairs,
        "singular_value_max_min_ratio": float(s[0] / max(s[-1], 1e-300)) if len(s) else None,
        "effective_ridge_l2_interpretation": "Standardized correlated/duplicate appended features share L2 penalty and split coefficient weight; high correlation/rank deficiency indicates effective regularization changes beyond new information.",
    }


def _latent_distribution_diagnostics(df: pd.DataFrame) -> dict[str, Any]:
    arr = df.to_numpy(dtype=float)
    if arr.ndim != 2 or len(arr) == 0:
        return {"rows": int(len(arr)), "columns": int(arr.shape[1]) if arr.ndim == 2 else 0}
    if not bool(np.isfinite(arr).all()):
        raise M21FoldError("Non-finite latent representation")
    mean = arr.mean(axis=0)
    std = arr.std(axis=0, ddof=0)
    if np.any(std <= 1e-15):
        eff_rank = 0
        s = np.zeros(arr.shape[1])
    else:
        centered = arr - mean[None, :]
        s = np.linalg.svd(centered, compute_uv=False)
        tol = 1e-10 * max(1.0, float(s[0])) if len(s) else 0.0
        eff_rank = int(np.sum(s > tol))
    return {
        "rows": int(arr.shape[0]),
        "columns": int(arr.shape[1]),
        "mean": mean.tolist(),
        "std_ddof0": std.tolist(),
        "min": arr.min(axis=0).tolist(),
        "max": arr.max(axis=0).tolist(),
        "quantiles_05_25_50_75_95": [np.quantile(arr, q, axis=0).tolist() for q in (0.05, 0.25, 0.5, 0.75, 0.95)],
        "effective_rank": int(eff_rank),
        "singular_values": [float(v) for v in s[: min(10, len(s))]],
        "finite": bool(np.isfinite(arr).all()),
    }


def _shift_diagnostics(clean_df: pd.DataFrame, query_df: pd.DataFrame, prefix: str) -> dict[str, Any]:
    c = clean_df.to_numpy(dtype=float)
    q = query_df.to_numpy(dtype=float)
    if c.shape != q.shape:
        raise M21FoldError("Representation shift shape mismatch")
    diff = q - c
    l2 = np.linalg.norm(diff, axis=1)
    return {
        "prefix": prefix,
        "rows": int(len(c)),
        "mean_abs_coordinate_shift": float(np.mean(np.abs(diff))) if diff.size else 0.0,
        "max_abs_coordinate_shift": float(np.max(np.abs(diff))) if diff.size else 0.0,
        "mean_l2_row_shift": float(np.mean(l2)) if len(l2) else 0.0,
        "max_l2_row_shift": float(np.max(l2)) if len(l2) else 0.0,
        "fraction_rows_with_any_shift_gt_1e-12": float(np.mean(l2 > 1e-12)) if len(l2) else 0.0,
    }


def ensure_m21_fold(
    context: M21Context,
    store: M21Store,
    key: tuple[int, int],
    reference_folds: Mapping[tuple[int, int], Mapping[str, Any]],
) -> dict[str, Any]:
    meta = context.fold_index[key]
    split_fp = str(meta["expected"]["fingerprint"])
    cached = store.load_fold(key, split_fp)
    if cached is not None:
        return cached
    t0 = time.perf_counter()
    train_ids = list(meta["train_ids"])
    val_ids = list(meta["val_ids"])
    if set(train_ids) & set(val_ids) or not set(train_ids).isdisjoint(context.confirm_ids) or not set(val_ids).isdisjoint(context.confirm_ids):
        raise M21FoldError(f"Fold isolation violation at {key}")
    guard = FoldIsolationGuard(train_ids, protected_ids=context.confirm_ids + val_ids, stage=f"m21_fold:{key[0]}:{key[1]}")
    guard.assert_fit_ids(train_ids)
    targets_train = SurvivalTargets(
        event=np.asarray([context.dev_target_lookup[p][0] for p in train_ids], dtype=int),
        time=np.asarray([context.dev_target_lookup[p][1] for p in train_ids], dtype=float),
    )
    # Prepare all base scenario validation frames once.
    compact_val_by_sid: dict[str, pd.DataFrame] = {}
    transfer_val_full: dict[str, pd.DataFrame] = {}
    transfer_val_a1: dict[str, pd.DataFrame] = {}
    transfer_val_a3: dict[str, pd.DataFrame] = {}
    for sid in SCENARIO_ORDER_ALL:
        compact_val_by_sid[sid] = _slice(context.compact_frame(sid), val_ids, context.dev_ids)
        transfer_val_full[sid] = _slice(context.transfer_frame(sid), val_ids, context.dev_ids)
        transfer_val_a1[sid] = transfer_val_full[sid].drop(columns=list(A1_REMOVED_RAW_FEATURES))
        transfer_val_a3[sid] = transfer_val_full[sid].drop(columns=list(A3_REMOVED_RAW_FEATURES))
    # Accepted A/B refit and all-scenario predictions.
    ab = _fit_ab(context, key, train_ids, val_ids, targets_train, compact_val_by_sid)
    # Transfer preprocessors: full + A1 replacement + A3 replacement.
    full_train_raw = _slice(context.transfer_frames["clean"], train_ids, context.dev_ids)
    full_pre = context.make_transfer_preprocessor()
    full_pre.fit(full_train_raw)
    X_full_train = full_pre.transform(full_train_raw).reset_index(drop=True)
    X_full_val = {sid: full_pre.transform(transfer_val_full[sid]).reset_index(drop=True) for sid in SCENARIO_ORDER_ALL}
    # Accepted S03 input ablation operates on the clean encoded validation matrix.
    X_full_val["S03_input_ablation"] = full_pre.ablate_acquisition_inputs(X_full_val["clean"]).reset_index(drop=True)

    def _subset_preprocessor(removed: Sequence[str]) -> tuple[Any, pd.DataFrame, dict[str, pd.DataFrame]]:
        cols = [c for c in context.transfer_columns if c not in set(removed)]
        blocks = {c: context.transfer_blocks[c] for c in cols}
        from novartis_pfs.m19.features import make_transfer_preprocessor
        pre = make_transfer_preprocessor(cols, blocks)
        raw_train = full_train_raw.loc[:, cols].copy()
        pre.fit(raw_train)
        X_train_sub = pre.transform(raw_train).reset_index(drop=True)
        X_val_sub = {sid: pre.transform(transfer_val_full[sid].loc[:, cols].copy()).reset_index(drop=True) for sid in SCENARIO_ORDER_ALL}
        X_val_sub["S03_input_ablation"] = pre.ablate_acquisition_inputs(X_val_sub["clean"]).reset_index(drop=True)
        return pre, X_train_sub, X_val_sub

    a1_pre, X_a1_train, X_a1_val = _subset_preprocessor(A1_REMOVED_RAW_FEATURES)
    a3_pre, X_a3_train, X_a3_val = _subset_preprocessor(A3_REMOVED_RAW_FEATURES)
    # Categorical representation inputs: trainings clean, query clean/existing + four M21 stresses.
    cat_train = _slice(context.categorical_frame_clean, train_ids, context.dev_ids)
    cat_val_clean = _slice(context.categorical_frame_clean, val_ids, context.dev_ids)
    cat_queries: dict[str, pd.DataFrame] = {"clean": cat_val_clean}
    for sid in M21_REPRESENTATION_STRESSES:
        cat_queries[sid] = _slice(context.m21_stress_categorical_frames[sid], val_ids, context.dev_ids)
    # Fit all representation families strictly on outer-training covariates.
    rare = RareCategoricalEncoder(support_min=20).fit(cat_train)
    rare_train = rare.transform(cat_train)
    rare_val, rare_val_diag = rare.transform_with_diagnostics(cat_val_clean)
    rare_stress_val: dict[str, pd.DataFrame] = {}
    rare_stress_diag: dict[str, dict[str, Any]] = {}
    for sid in M21_REPRESENTATION_STRESSES:
        rare_stress_val[sid], rare_stress_diag[sid] = rare.transform_with_diagnostics(cat_queries[sid])
    tuple_enc = JointTupleEncoder(groups=("R", "M", "T", "S"), support_min=20).fit(cat_train)
    tuple_train, tuple_train_diag = tuple_enc.transform_with_diagnostics(cat_train)
    tuple_val, tuple_val_diag = tuple_enc.transform_with_diagnostics(cat_val_clean)
    tuple_stress_val: dict[str, pd.DataFrame] = {}
    tuple_stress_diag: dict[str, dict[str, Any]] = {}
    for sid in M21_REPRESENTATION_STRESSES:
        tuple_stress_val[sid], tuple_stress_diag[sid] = tuple_enc.transform_with_diagnostics(cat_queries[sid])
    tuple_r_m_t_cols = [c for c in tuple_val.columns if c.startswith(("m21_joint::R::", "m21_joint::M::", "m21_joint::T::"))]
    if not tuple_r_m_t_cols:
        raise M21FoldError("Tuple R/M/T columns empty")
    # MCA, NMF, LCA, Masked.
    mca = MultipleCorrespondenceAnalysis(dimension=4, support_min=20).fit(cat_train)
    mca_train_diag = mca.training_diagnostics(cat_train)
    mca_train = mca.transform(cat_train)
    mca_val, mca_val_diag = mca.transform_with_diagnostics(cat_val_clean)
    mca_stress: dict[str, tuple[pd.DataFrame, dict[str, Any]]] = {
        sid: mca.transform_with_diagnostics(cat_queries[sid]) for sid in M21_REPRESENTATION_STRESSES
    }
    nmf = NonnegativeMatrixFactorization(factors=4, support_min=20, l2_stabilization=0.01, max_iter=2000, tolerance=5e-4, init_floor=1e-6).fit(cat_train)
    nmf_train = nmf.transform(cat_train)
    nmf_val, nmf_val_diag = nmf.transform_with_diagnostics(cat_val_clean)
    nmf_stress: dict[str, tuple[pd.DataFrame, dict[str, Any]]] = {
        sid: nmf.transform_with_diagnostics(cat_queries[sid]) for sid in M21_REPRESENTATION_STRESSES
    }
    lca = LatentClassAnalysis(classes=4, alpha_categorical=1.0, alpha_mixture=1.0, max_iter=300, tolerance=1e-7, init_perturbation=0.10).fit(cat_train)
    lca_train = lca.transform(cat_train)
    lca_val, lca_val_diag = lca.transform_with_diagnostics(cat_val_clean)
    lca_stress: dict[str, tuple[pd.DataFrame, dict[str, Any]]] = {
        sid: lca.transform_with_diagnostics(cat_queries[sid]) for sid in M21_REPRESENTATION_STRESSES
    }
    masked = MaskedCategoricalReconstructionEncoder(
        latent_dimension=4, l2_regularization=1e-3, max_iter=1000, ftol=1e-12, gtol=1e-6,
        weight_bound=5.0, conditional_alpha=1.0,
    ).fit(cat_train)
    masked_train = masked.transform(cat_train)
    masked_val, masked_val_diag = masked.transform_with_diagnostics(cat_val_clean)
    masked_stress: dict[str, tuple[pd.DataFrame, dict[str, Any]]] = {
        sid: masked.transform_with_diagnostics(cat_queries[sid]) for sid in M21_REPRESENTATION_STRESSES
    }
    svd4 = CenteredSVD4Projector(dimension=4).fit(cat_train)
    svd4_train = svd4.transform(cat_train)
    svd4_val, svd4_val_diag = svd4.transform_with_diagnostics(cat_val_clean)
    svd4_stress: dict[str, tuple[pd.DataFrame, dict[str, Any]]] = {
        sid: svd4.transform_with_diagnostics(cat_queries[sid]) for sid in M21_REPRESENTATION_STRESSES
    }
    random4 = RandomProjection4(dimension=4, seed=20261227).fit(cat_train)
    random4_train = random4.transform(cat_train)
    random4_val, random4_val_diag = random4.transform_with_diagnostics(cat_val_clean)
    random4_stress: dict[str, tuple[pd.DataFrame, dict[str, Any]]] = {
        sid: random4.transform_with_diagnostics(cat_queries[sid]) for sid in M21_REPRESENTATION_STRESSES
    }
    # Candidate matrices helper: base + standardized appended representation.
    # Queries mapping for unique categorical scenarios.
    def _rep_queries_for_app(clean_df: pd.DataFrame, stress_dfs: dict[str, pd.DataFrame]) -> dict[str, pd.DataFrame]:
        return {"clean": clean_df, **stress_dfs}
    candidate_train: dict[str, pd.DataFrame] = {}
    candidate_val: dict[str, dict[str, pd.DataFrame]] = {}
    candidate_scaler: dict[str, StandardizedAppendedBlock] = {}
    candidate_rep_diag: dict[str, Any] = {}
    # C00
    candidate_train["C00_CTRL_ORIGINAL"] = X_full_train
    candidate_val["C00_CTRL_ORIGINAL"] = X_full_val
    # C01 independent categorical
    candidate_train["C01_CTRL_INDEPENDENT_CATEGORICAL"], candidate_val["C01_CTRL_INDEPENDENT_CATEGORICAL"], candidate_scaler["C01_CTRL_INDEPENDENT_CATEGORICAL"] = _standardize_and_append(
        X_full_train, X_full_val, rare_train, {"clean": rare_val, **rare_stress_val}
    )
    candidate_rep_diag["C01_CTRL_INDEPENDENT_CATEGORICAL"] = {"clean": rare_val_diag, "stresses": rare_stress_diag}
    # C02 SVD4
    svd_stress_clean = {sid: svd4_stress[sid][0] for sid in M21_REPRESENTATION_STRESSES}
    candidate_train["C02_CTRL_SVD4"], candidate_val["C02_CTRL_SVD4"], candidate_scaler["C02_CTRL_SVD4"] = _standardize_and_append(
        X_full_train, X_full_val, svd4_train, {"clean": svd4_val, **svd_stress_clean}
    )
    candidate_rep_diag["C02_CTRL_SVD4"] = {"clean": svd4_val_diag, "stresses": {sid: svd4_stress[sid][1] for sid in M21_REPRESENTATION_STRESSES}}
    # C03 Random4
    rnd_stress_clean = {sid: random4_stress[sid][0] for sid in M21_REPRESENTATION_STRESSES}
    candidate_train["C03_CTRL_RANDOM4"], candidate_val["C03_CTRL_RANDOM4"], candidate_scaler["C03_CTRL_RANDOM4"] = _standardize_and_append(
        X_full_train, X_full_val, random4_train, {"clean": random4_val, **rnd_stress_clean}
    )
    candidate_rep_diag["C03_CTRL_RANDOM4"] = {"clean": random4_val_diag, "stresses": {sid: random4_stress[sid][1] for sid in M21_REPRESENTATION_STRESSES}}
    # C04 joint replace; C05 joint append; C06 joint no stage.
    tuple_stress_clean = {sid: tuple_stress_val[sid] for sid in M21_REPRESENTATION_STRESSES}
    candidate_train["C04_JOINT_REPLACE"], candidate_val["C04_JOINT_REPLACE"], candidate_scaler["C04_JOINT_REPLACE"] = _standardize_and_append(
        X_a1_train, X_a1_val, tuple_train, {"clean": tuple_val, **tuple_stress_clean}
    )
    candidate_rep_diag["C04_JOINT_REPLACE"] = {"tuple_mapping_fingerprint": tuple_enc.mapping_fingerprint(), "clean": tuple_val_diag, "stresses": tuple_stress_diag, "replacement_removed_features": list(A1_REMOVED_RAW_FEATURES)}
    candidate_train["C05_JOINT_APPEND"], candidate_val["C05_JOINT_APPEND"], candidate_scaler["C05_JOINT_APPEND"] = _standardize_and_append(
        X_full_train, X_full_val, tuple_train, {"clean": tuple_val, **tuple_stress_clean}
    )
    candidate_rep_diag["C05_JOINT_APPEND"] = {"tuple_mapping_fingerprint": tuple_enc.mapping_fingerprint(), "clean": tuple_val_diag, "stresses": tuple_stress_diag}
    # C06 uses R/M/T tuple subset only.
    tuple_train_rmt = tuple_train.loc[:, tuple_r_m_t_cols].reset_index(drop=True)
    tuple_val_rmt = tuple_val.loc[:, tuple_r_m_t_cols].reset_index(drop=True)
    tuple_stress_rmt = {sid: tuple_stress_val[sid].loc[:, tuple_r_m_t_cols].reset_index(drop=True) for sid in M21_REPRESENTATION_STRESSES}
    candidate_train["C06_JOINT_NO_STAGE"], candidate_val["C06_JOINT_NO_STAGE"], candidate_scaler["C06_JOINT_NO_STAGE"] = _standardize_and_append(
        X_a3_train, X_a3_val, tuple_train_rmt, {"clean": tuple_val_rmt, **tuple_stress_rmt}
    )
    candidate_rep_diag["C06_JOINT_NO_STAGE"] = {"tuple_mapping_fingerprint": tuple_enc.mapping_fingerprint(), "groups_used": ["R", "M", "T"], "clean": tuple_val_diag, "stresses": tuple_stress_diag, "replacement_removed_features": list(A3_REMOVED_RAW_FEATURES)}
    # C07 MCA, C08 NMF, C09 LCA, C10 Masked.
    for cid, train_df, clean_df, stress_pairs in (
        ("C07_MCA4_APPEND", mca_train, mca_val, mca_stress),
        ("C08_NMF4_APPEND", nmf_train, nmf_val, nmf_stress),
        ("C09_LCA4_APPEND", lca_train, lca_val, lca_stress),
        ("C10_MASKED4_APPEND", masked_train, masked_val, masked_stress),
    ):
        qmap = {"clean": clean_df, **{sid: stress_pairs[sid][0] for sid in M21_REPRESENTATION_STRESSES}}
        candidate_train[cid], candidate_val[cid], candidate_scaler[cid] = _standardize_and_append(
            X_full_train, X_full_val, train_df, qmap
        )
        candidate_rep_diag[cid] = {"stresses": {sid: stress_pairs[sid][1] for sid in M21_REPRESENTATION_STRESSES}}
    candidate_rep_diag["C07_MCA4_APPEND"]["clean"] = mca_val_diag
    candidate_rep_diag["C08_NMF4_APPEND"]["clean"] = nmf_val_diag
    candidate_rep_diag["C09_LCA4_APPEND"]["clean"] = lca_val_diag
    candidate_rep_diag["C10_MASKED4_APPEND"]["clean"] = masked_val_diag
    # Scaler/feature diagnostics.
    collinearity: dict[str, Any] = {}
    for cid in RANKER_ORDER:
        if cid in candidate_scaler:
            collinearity[cid] = {
                "appended_scaler": candidate_scaler[cid].diagnostics(),
                **_feature_collinearity_diagnostics(candidate_train[cid]),
            }
        else:
            collinearity[cid] = {"appended_scaler": None, **_feature_collinearity_diagnostics(candidate_train[cid])}
    # Fit standalone linear rankers.
    ranker_models: dict[str, Any] = {}
    ranker_raw: dict[str, dict[str, list[float]]] = {}
    ranker_norm: dict[str, dict[str, list[float]]] = {}
    ranker_coef: dict[str, list[float]] = {}
    ranker_feature_names: dict[str, list[str]] = {}
    ranker_fit_diag: dict[str, Any] = {}
    for cid in RANKER_ORDER:
        Xtr = candidate_train[cid]
        model = fit_pairwise_ranking_linear(
            Xtr, targets_train,
            model_id=f"M21_{cid}", config_id=f"M21_{cid}_locked",
            l2=1.0, max_iter=400,
        )
        if model.diagnostics.get("convergence_status") != "converged":
            raise M21FoldError(f"Ranker {cid} did not converge at {key}")
        ranker_models[cid] = model
        coef = model.coef_.to_numpy(dtype=float)
        ranker_coef[cid] = [float(v) for v in coef]
        ranker_feature_names[cid] = [str(c) for c in model.feature_columns]
        ranker_fit_diag[cid] = {
            **{k: v for k, v in model.diagnostics.items() if k in ("iterations", "optimizer_success", "optimizer_message", "objective_value", "n_pairs", "n_features", "n_rows", "convergence_status")},
            "coef_l2_norm": float(np.linalg.norm(coef)),
            "coef_l1_norm": float(np.sum(np.abs(coef))),
            "coef_fingerprint": hashlib.sha256(np.ascontiguousarray(coef, dtype="<f8").tobytes()).hexdigest(),
        }
        train_raw = np.asarray(model.predict(Xtr), dtype=float).reshape(-1)
        if len(train_raw) != len(train_ids) or not bool(np.isfinite(train_raw).all()):
            raise M21FoldError(f"Invalid training ranker scores: {cid}")
        ecdf = TrainingReferenceECDF.fit(train_raw)
        ranker_raw[cid] = {}
        ranker_norm[cid] = {}
        for sid in SCENARIO_ORDER_ALL:
            pred_raw = np.asarray(model.predict(candidate_val[cid][sid]), dtype=float).reshape(-1)
            pred_norm = np.asarray(ecdf.transform(pred_raw), dtype=float)
            if len(pred_raw) != len(val_ids) or not bool(np.isfinite(pred_raw).all()) or not bool(np.isfinite(pred_norm).all()):
                raise M21FoldError(f"Invalid ranker validation prediction: {cid}:{key}:{sid}")
            ranker_raw[cid][sid] = [float(v) for v in pred_raw]
            ranker_norm[cid][sid] = [float(v) for v in pred_norm]
    # Tree controls.
    # TREE0 = accepted component B raw/norm.
    tree0_raw = {sid: [float(v) for v in ab["raw_b"][sid]] for sid in SCENARIO_ORDER_ALL}
    tree0_norm = {sid: [float(v) for v in ab["norm_b"][sid]] for sid in SCENARIO_ORDER_ALL}
    # TREE1 = accepted component B parameters on compact encoded + standardized all-group tuple encodings.
    tree1_train, tree1_val, tree1_scaler = _standardize_and_append(
        ab["X_train"], ab["encoded_val"], tuple_train, {"clean": tuple_val, **tuple_stress_clean}
    )
    tree1_model = fit_component_b(tree1_train, targets_train, prefix=f"M21_TREE1_{key[0]}_{key[1]}")
    tree1_train_raw = np.asarray(tree1_model.predict(tree1_train), dtype=float).reshape(-1)
    if len(tree1_train_raw) != len(train_ids) or not bool(np.isfinite(tree1_train_raw).all()):
        raise M21FoldError("Invalid TREE1 training predictions")
    tree1_ecdf = TrainingReferenceECDF.fit(tree1_train_raw)
    tree1_raw: dict[str, list[float]] = {}
    tree1_norm: dict[str, list[float]] = {}
    for sid in SCENARIO_ORDER_ALL:
        raw = np.asarray(tree1_model.predict(tree1_val[sid]), dtype=float).reshape(-1)
        if len(raw) != len(val_ids) or not bool(np.isfinite(raw).all()):
            raise M21FoldError(f"Invalid TREE1 prediction at {key}:{sid}")
        tree1_raw[sid] = [float(v) for v in raw]
        tree1_norm[sid] = [float(v) for v in tree1_ecdf.transform(raw)]
    tree1_diag = {
        **{k: v for k, v in tree1_model.diagnostics.items() if k in ("iterations", "n_trees", "objective", "model_params", "feature_count")},
        "model_fingerprint": _xgb_fingerprint(tree1_model),
        "encoded_feature_count": int(tree1_train.shape[1]),
        "tuple_encoder_columns": list(tree1_train.columns[ab["X_train"].shape[1]:]),
        "tuple_standardizer": tree1_scaler.diagnostics(),
    }
    # Assemble standalone raw/normalized predictions.
    standalone_raw: dict[str, dict[str, list[float]]] = {cid: ranker_raw[cid] for cid in RANKER_ORDER}
    standalone_norm: dict[str, dict[str, list[float]]] = {cid: ranker_norm[cid] for cid in RANKER_ORDER}
    standalone_raw["TREE0_ORIGINAL"] = tree0_raw
    standalone_norm["TREE0_ORIGINAL"] = tree0_norm
    standalone_raw["TREE1_JOINT_APPEND"] = tree1_raw
    standalone_norm["TREE1_JOINT_APPEND"] = tree1_norm
    # Fixed equal-weight ensembles.
    ensemble_predictions: dict[str, dict[str, list[float]]] = {}
    for cid, eid in zip(RANKER_ORDER, ENSEMBLE_ORDER[:11]):
        ensemble_predictions[eid] = {}
        for sid in SCENARIO_ORDER_ALL:
            arr = (np.asarray(ab["norm_a"][sid]) + np.asarray(ab["norm_b"][sid]) + np.asarray(ranker_norm[cid][sid])) / 3.0
            if len(arr) != len(val_ids) or not bool(np.isfinite(arr).all()):
                raise M21FoldError(f"Invalid ensemble prediction {eid}:{key}:{sid}")
            ensemble_predictions[eid][sid] = [float(v) for v in arr]
    ensemble_predictions["ENS_TREE1"] = {}
    for sid in SCENARIO_ORDER_ALL:
        arr = (np.asarray(ab["norm_a"][sid]) + np.asarray(tree1_norm[sid]) + np.asarray(ranker_norm["C00_CTRL_ORIGINAL"][sid])) / 3.0
        if len(arr) != len(val_ids) or not bool(np.isfinite(arr).all()):
            raise M21FoldError(f"Invalid ENS_TREE1 prediction at {key}:{sid}")
        ensemble_predictions["ENS_TREE1"][sid] = [float(v) for v in arr]
    # Mandatory parity checks against accepted M7/K03 references.
    ref = reference_folds[key]
    tol = float(context.config["reference_k03"]["reference_numerical_tolerance"])
    parity: dict[str, Any] = {}
    for comp_name, prefix, ref_key in (
        ("component_a_aft_ecog", "a", "component_a_aft_ecog"),
        ("component_b_xgbcox_ecog", "b", "component_b_xgbcox_ecog"),
    ):
        raw_diff = _max_diff(ab[f"raw_{prefix}"]["clean"], ref["component_clean_raw"][ref_key])
        norm_diff = _max_diff(ab[f"norm_{prefix}"]["clean"], ref["component_clean_norm"][ref_key])
        train_ref_diff = _max_diff(ab[f"train_ref_{prefix}"], ref["component_train_ref"][ref_key])
        frozen_norm_diffs = {
            sid: _max_diff(ab[f"norm_{prefix}"][sid], ref["component_frozen_norm"][sid][ref_key])
            for sid in ref["component_frozen_norm"]
        }
        parity[comp_name] = {
            "clean_raw_max_abs_diff_vs_m7": raw_diff,
            "clean_normalized_max_abs_diff_vs_m7": norm_diff,
            "training_reference_max_abs_diff_vs_m7": train_ref_diff,
            "frozen_scenario_normalized_max_abs_diff_vs_m7": max(frozen_norm_diffs.values()) if frozen_norm_diffs else 0.0,
            "all_within_tolerance": max([raw_diff, norm_diff, train_ref_diff, *frozen_norm_diffs.values()]) <= tol,
        }
        if not parity[comp_name]["all_within_tolerance"]:
            raise M21FoldError(f"A/B parity failure {comp_name}:{key}: {parity[comp_name]}")
    # C00 raw/norm/train_ref and existing 26 scenario normalized parity vs M7/M12C component C.
    c00_raw_diff = _max_diff(ranker_raw["C00_CTRL_ORIGINAL"]["clean"], ref["component_clean_raw"]["component_c_rank_transfer"])
    c00_norm_diff = _max_diff(ranker_norm["C00_CTRL_ORIGINAL"]["clean"], ref["component_clean_norm"]["component_c_rank_transfer"])
    c00_scen_diffs = {
        sid: _max_diff(ranker_norm["C00_CTRL_ORIGINAL"][sid], ref["component_c_scenario_norm"][sid])
        for sid in ref["component_c_scenario_norm"]
    }
    parity["c00_reference_component_c"] = {
        "clean_raw_max_abs_diff_vs_m7": c00_raw_diff,
        "clean_normalized_max_abs_diff_vs_m7": c00_norm_diff,
        "existing_scenario_normalized_max_abs_diff_vs_m12c": max(c00_scen_diffs.values()),
        "all_within_tolerance": max(c00_raw_diff, c00_norm_diff, max(c00_scen_diffs.values())) <= tol,
    }
    if not parity["c00_reference_component_c"]["all_within_tolerance"]:
        raise M21FoldError(f"C00 parity failed: {key}: {parity['c00_reference_component_c']}")
    # ENS_00 clean/existing 26 parity vs accepted K03.
    e0_clean_diff = _max_diff(ensemble_predictions["ENS_00"]["clean"], ref["clean"])
    e0_scen_diffs = {
        sid: _max_diff(ensemble_predictions["ENS_00"][sid], ref["scenario_predictions"][sid])
        for sid in ref["scenario_predictions"]
    }
    parity["ens00_reference_k03"] = {
        "clean_max_abs_diff_vs_accepted_k03": e0_clean_diff,
        "existing_scenario_max_abs_diff_vs_accepted_k03": max(e0_scen_diffs.values()),
        "all_within_tolerance": max(e0_clean_diff, max(e0_scen_diffs.values())) <= tol,
    }
    if not parity["ens00_reference_k03"]["all_within_tolerance"]:
        raise M21FoldError(f"ENS_00 parity failed: {key}: {parity['ens00_reference_k03']}")
    # TREE0 equals accepted component B.
    parity["tree0_component_b"] = {
        "clean_raw_max_abs_diff": _max_diff(tree0_raw["clean"], ref["component_clean_raw"]["component_b_xgbcox_ecog"]),
        "clean_norm_max_abs_diff": _max_diff(tree0_norm["clean"], ref["component_clean_norm"]["component_b_xgbcox_ecog"]),
        "all_within_tolerance": _max_diff(tree0_norm["clean"], ref["component_clean_norm"]["component_b_xgbcox_ecog"]) <= tol,
    }
    if not parity["tree0_component_b"]["all_within_tolerance"]:
        raise M21FoldError(f"TREE0 parity failed at {key}")
    # Representation stability inputs and shift diagnostics.
    rep_shift: dict[str, Any] = {}
    for name, clean_df, stress_map in (
        ("tuple_joint", tuple_val, tuple_stress_val),
        ("rare_categorical", rare_val, rare_stress_val),
        ("mca", mca_val, {sid: mca_stress[sid][0] for sid in M21_REPRESENTATION_STRESSES}),
        ("svd4", svd4_val, {sid: svd4_stress[sid][0] for sid in M21_REPRESENTATION_STRESSES}),
        ("random4", random4_val, {sid: random4_stress[sid][0] for sid in M21_REPRESENTATION_STRESSES}),
        ("nmf", nmf_val, {sid: nmf_stress[sid][0] for sid in M21_REPRESENTATION_STRESSES}),
        ("lca", lca_val, {sid: lca_stress[sid][0] for sid in M21_REPRESENTATION_STRESSES}),
        ("masked", masked_val, {sid: masked_stress[sid][0] for sid in M21_REPRESENTATION_STRESSES}),
    ):
        rep_shift[name] = {
            "clean_distribution": _latent_distribution_diagnostics(clean_df),
            "new_m21_stress_shifts": {
                sid: {
                    **_shift_diagnostics(clean_df, stress_map[sid], f"{name}:{sid}"),
                    "stress_diagnostic": (
                        tuple_stress_diag[sid] if name == "tuple_joint" else
                        rare_stress_diag[sid] if name == "rare_categorical" else
                        mca_stress[sid][1] if name == "mca" else
                        svd4_stress[sid][1] if name == "svd4" else
                        random4_stress[sid][1] if name == "random4" else
                        nmf_stress[sid][1] if name == "nmf" else
                        lca_stress[sid][1] if name == "lca" else
                        masked_stress[sid][1]
                    ),
                } for sid in M21_REPRESENTATION_STRESSES
            },
            "existing_26_scenario_representation_invariance": {
                "exact_equality_to_clean_expected": True,
                "reason": "Existing 26 stresses do not alter the 19 permitted baseline categorical fields or their fitted representation inputs; stress dependence is handled through other modalities/feature components and base transfer/compact feature transforms.",
            },
        }
    # Query-state support per validation patient (states only) for M21 pair strata.
    tuple_states_clean = tuple_enc.group_states(cat_val_clean)
    # Store representation state inputs useful for fold-to-fold alignment diagnostics (aggregate-only reports).
    rep_stability_inputs = {
        "mca": {
            "category_columns": list(mca.category_columns_),
            "column_masses": [float(v) for v in mca.column_masses_],
            "right_vectors": mca.right_vectors_.tolist(),
            "singular_values": [float(v) for v in mca.singular_values_],
            "explained_inertia": float(mca.explained_inertia_),
            "effective_rank": int(mca.effective_rank_),
            "category_coordinates": mca.category_coordinates().tolist(),
        },
        "nmf": {
            "category_columns": list(nmf.category_columns_),
            "basis": nmf.basis_.tolist(),
            "factor_scales": [float(v) for v in nmf.factor_scales_],
            "convergence": nmf.convergence_,
            "training_reconstruction": nmf.training_reconstruction_,
        },
        "lca": {
            "categories_by_field": lca.categories_by_field_,
            "prior": lca.prior_.tolist(),
            "conditional": {f: v.tolist() for f, v in lca.conditional_.items()},
            "convergence": lca.convergence_,
            "training_fit_summary": lca.training_fit_summary_,
        },
        "masked": {
            "input_categories": masked.input_categories_,
            "output_categories": masked.output_categories_,
            "params": masked.params_.tolist(),
            "convergence": masked.convergence_,
            "training_reconstruction": masked.training_reconstruction_,
        },
        "tuple": {
            "mapping_fingerprint": tuple_enc.mapping_fingerprint(),
            "categories_by_group": tuple_enc.categories_by_group,
            "support_counts_by_group": {
                g: {k: v for k, v in d.items() if k != "_supported_original_levels"}
                for g, d in tuple_enc.support_counts_by_group.items()
            },
            "clean_transform_diagnostic": tuple_val_diag,
        },
        "rare_categorical": {
            "category_count_by_field": {f: len(rare.categories_by_field[f]) for f in rare.field_names},
            "rare_support_counts_by_field": rare.rare_support_counts_by_field,
            "clean_transform_diagnostic": rare_val_diag,
        },
        "svd4": {"singular_values": [float(v) for v in svd4.singular_values_], "effective_rank": int(svd4.effective_rank_), "clean_transform_diagnostic": svd4_val_diag},
        "random4": {"seed": 20261227, "clean_transform_diagnostic": random4_val_diag},
    }
    representation_diagnostics = {
        "mca": {"training": mca_train_diag, "clean_query": mca_val_diag},
        "nmf": {"training": nmf.training_reconstruction_, "convergence": nmf.convergence_, "clean_query": nmf_val_diag},
        "lca": {"training_fit": lca.training_fit_summary_, "convergence": lca.convergence_, "clean_query": lca_val_diag},
        "masked": {"training_reconstruction": masked.training_reconstruction_, "convergence": masked.convergence_, "clean_query": masked_val_diag},
        "tuple": {"clean_query": tuple_val_diag, "stress_query": tuple_stress_diag, "mapping_fingerprint": tuple_enc.mapping_fingerprint()},
        "rare_categorical": {"clean_query": rare_val_diag, "stress_query": rare_stress_diag},
        "svd4": {"clean_query": svd4_val_diag, "stresses": {sid: svd4_stress[sid][1] for sid in M21_REPRESENTATION_STRESSES}},
        "random4": {"clean_query": random4_val_diag, "stresses": {sid: random4_stress[sid][1] for sid in M21_REPRESENTATION_STRESSES}},
    }
    runtime = float(time.perf_counter() - t0)
    payload = {
        "outer_train_n": len(train_ids),
        "validation_n": len(val_ids),
        "encoded_feature_counts": {
            "component_ab_compact": int(ab["encoded_feature_count"]),
            "transfer_full_reference": int(X_full_train.shape[1]),
            "transfer_a1_replace_base": int(X_a1_train.shape[1]),
            "transfer_a3_no_stage_base": int(X_a3_train.shape[1]),
            "tree1_compact_plus_tuple": int(tree1_train.shape[1]),
            **{cid: int(candidate_train[cid].shape[1]) for cid in RANKER_ORDER},
        },
        "feature_collinearity_diagnostics": collinearity,
        "ranker_coefficients": ranker_coef,
        "ranker_feature_names": ranker_feature_names,
        "ranker_fit_diagnostics": ranker_fit_diag,
        "tree0_model_fingerprint": ab["model_fingerprint_b"],
        "tree1_fit_diagnostics": tree1_diag,
        "ab_diagnostics": {"model_a": ab["diagnostics_a"], "model_b": ab["diagnostics_b"], "model_fingerprint_a": ab["model_fingerprint_a"], "model_fingerprint_b": ab["model_fingerprint_b"]},
        "standalone_raw_predictions": standalone_raw,
        "standalone_norm_predictions": standalone_norm,
        "ensemble_predictions": ensemble_predictions,
        "parity": parity,
        "representation_diagnostics": representation_diagnostics,
        "representation_shift_diagnostics": rep_shift,
        "representation_stability_inputs": rep_stability_inputs,
        "tuple_validation_states": tuple_states_clean,
        "tuple_stress_validation_states": {sid: tuple_enc.group_states(cat_queries[sid]) for sid in M21_REPRESENTATION_STRESSES},
        "runtime_seconds": runtime,
    }
    return store.save_fold(key, split_fp, payload)


def validate_cached_m21_fold(context: M21Context, checkpoint: Mapping[str, Any], key: tuple[int, int]) -> None:
    parity = checkpoint.get("parity", {})
    required = ("component_a_aft_ecog", "component_b_xgbcox_ecog", "c00_reference_component_c", "ens00_reference_k03", "tree0_component_b")
    if not parity:
        raise M21FoldError(f"Cached M21 checkpoint missing parity at {key}")
    for section in required:
        if not parity.get(section, {}).get("all_within_tolerance", False):
            raise M21FoldError(f"Cached M21 checkpoint parity failed at {key}: {section}")
    if set(checkpoint.get("ensemble_predictions", {})) != set(ENSEMBLE_ORDER):
        raise M21FoldError(f"Cached M21 ensemble model set mismatch at {key}")
    if set(checkpoint.get("standalone_raw_predictions", {})) != set(ALL_STANDALONE_IDS):
        raise M21FoldError(f"Cached M21 standalone set mismatch at {key}")

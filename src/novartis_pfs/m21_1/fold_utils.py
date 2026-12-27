"""Shared M21.1 fold input reconstruction, diagnostics and serialization helpers."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any, Mapping, Sequence

import numpy as np
import pandas as pd
from scipy.stats import spearmanr

from novartis_pfs.m21.categorical import FIELD_NAMES, RareCategoricalEncoder
from novartis_pfs.m21.common import StandardizedAppendedBlock
from novartis_pfs.m21.config import ALL_SCENARIOS, M21_REPRESENTATION_STRESSES
from novartis_pfs.m21.fold import _slice as m21_slice
from novartis_pfs.modeling.m6_models import build_comparable_pairs
from novartis_pfs.modeling.m7_models import TrainingReferenceECDF
from novartis_pfs.modeling.types import SurvivalTargets
from novartis_pfs.validation.metric import fold_registry_concordance

from .config import (
    ALL_MODEL_IDS,
    DIRECT_R08_RAW_FEATURES,
    M21_CHECKPOINT_ROOT,
    M21_EXPECTED_CONFIG_SHA256,
    M21_EXPECTED_FINGERPRINT,
    RANKER_IDS,
    SCENARIO_ORDER_ALL,
    compact_canonical_json,
    sha256_text,
)
from .math_core import M21_1MathError, fingerprint_array, max_abs_difference, ranking_summary

M21_CKPT_ROOT = M21_CHECKPOINT_ROOT
M21_REPORTS_CONFIG = "configs/m21_anonymous_phenotype_learning.json"

BLOCK_TO_GROUP = {
    "clinical_baseline": "baseline_clinical",
    "clinical_enhancements": "baseline_clinical",
    "ecog": "ecog",
    "prior_med": "prior_medication",
    "prior_rad": "prior_radiotherapy",
    "prior_sur": "prior_surgery",
    "vitals": "vital_signs",
    "ecg": "ecg",
    "qs1": "quality_of_life",
    "qs2": "quality_of_life",
}

Z_ECOG_GROUP_FIELD = "ecog_baseline"


class M21_1FoldError(RuntimeError):
    """Fold reconstruction, parity or numerical failure."""


def jsonable(value: Any) -> Any:
    if isinstance(value, Mapping):
        return {str(k): jsonable(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [jsonable(v) for v in value]
    if isinstance(value, np.ndarray):
        return jsonable(value.tolist())
    if isinstance(value, np.integer):
        return int(value)
    if isinstance(value, np.floating):
        v = float(value)
        if not np.isfinite(v):
            raise M21_1FoldError("Attempted to serialize non-finite float")
        return v
    if isinstance(value, (np.bool_,)):
        return bool(value)
    if isinstance(value, float):
        if not np.isfinite(value):
            raise M21_1FoldError("Attempted to serialize non-finite float")
        return value
    return value


def load_m21_checkpoint(repo_root: str | Path, key: tuple[int, int]) -> dict[str, Any]:
    root = Path(repo_root).resolve()
    p = root / M21_CKPT_ROOT / f"fold_{int(key[0])}_{int(key[1])}.json"
    if not p.is_file():
        raise M21_1FoldError(f"Accepted M21 checkpoint missing: {p}")
    data = json.loads(p.read_text(encoding="utf-8"))
    base = {k: v for k, v in data.items() if k != "checkpoint_sha256"}
    if sha256_text(compact_canonical_json(base)) != data.get("checkpoint_sha256"):
        raise M21_1FoldError(f"Accepted M21 checkpoint checksum mismatch: {p.name}")
    if data.get("config_sha256") != M21_EXPECTED_CONFIG_SHA256:
        raise M21_1FoldError("Accepted M21 checkpoint config hash mismatch")
    if data.get("experiment_fingerprint") != M21_EXPECTED_FINGERPRINT:
        raise M21_1FoldError("Accepted M21 checkpoint fingerprint mismatch")
    if (int(data.get("repeat_seed", -1)), int(data.get("outer_fold", -1))) != (int(key[0]), int(key[1])):
        raise M21_1FoldError("Accepted M21 checkpoint fold key mismatch")
    return data


def ecdf_fingerprint(ecdf: TrainingReferenceECDF) -> str:
    return hashlib.sha256(np.ascontiguousarray(ecdf.reference_sorted, dtype=np.float64).tobytes()).hexdigest()


def reconstruct_fold_matrices(context: Any, key: tuple[int, int], config: Mapping[str, Any]) -> dict[str, Any]:
    meta = context.fold_index[key]
    train_ids = list(meta["train_ids"])
    val_ids = list(meta["val_ids"])
    targets_train = SurvivalTargets(
        event=np.asarray([context.dev_target_lookup[p][0] for p in train_ids], dtype=int),
        time=np.asarray([context.dev_target_lookup[p][1] for p in train_ids], dtype=float),
    )
    val_events = np.asarray([context.dev_target_lookup[p][0] for p in val_ids], dtype=int)
    val_times = np.asarray([context.dev_target_lookup[p][1] for p in val_ids], dtype=float)
    raw_train_clean = m21_slice(context.transfer_frames["clean"], train_ids, context.dev_ids)
    pre = context.make_transfer_preprocessor()
    pre.fit(raw_train_clean)
    Xtr_df = pre.transform(raw_train_clean).reset_index(drop=True)
    x_names = [str(c) for c in Xtr_df.columns]
    Xtr = Xtr_df.to_numpy(dtype=np.float64)
    # All validation X matrices, with exact M21 S03 input-ablation postprocessing.
    X_val_by_sid: dict[str, np.ndarray] = {}
    clean_val_df: pd.DataFrame | None = None
    for sid in SCENARIO_ORDER_ALL:
        if sid == "clean":
            raw = m21_slice(context.transfer_frames["clean"], val_ids, context.dev_ids)
            xdf = pre.transform(raw).reset_index(drop=True)
            clean_val_df = xdf
        elif sid == "S03_input_ablation":
            assert clean_val_df is not None
            xdf = pre.ablate_acquisition_inputs(clean_val_df).reset_index(drop=True)
        else:
            raw = m21_slice(context.transfer_frame(sid), val_ids, context.dev_ids)
            xdf = pre.transform(raw).reset_index(drop=True)
        if list(xdf.columns) != x_names:
            raise M21_1FoldError(f"Validation X feature order mismatch for scenario {sid}")
        arr = xdf.to_numpy(dtype=np.float64)
        if arr.shape != (len(val_ids), len(x_names)) or not bool(np.isfinite(arr).all()):
            raise M21_1FoldError(f"Validation X matrix invalid for scenario {sid}")
        X_val_by_sid[sid] = arr
    # Categorical block Z fitted strictly on outer-training covariates.
    cat_train = m21_slice(context.categorical_frame_clean, train_ids, context.dev_ids)
    cat_val_clean = m21_slice(context.categorical_frame_clean, val_ids, context.dev_ids)
    rare = RareCategoricalEncoder(support_min=20).fit(cat_train)
    rare_train = rare.transform(cat_train)
    scaler = StandardizedAppendedBlock().fit(rare_train)
    Ztr_df = scaler.transform(rare_train).reset_index(drop=True)
    z_names = [str(c) for c in Ztr_df.columns]
    Ztr = Ztr_df.to_numpy(dtype=np.float64)
    Z_val_by_sid: dict[str, np.ndarray] = {}
    clean_z_df = scaler.transform(rare.transform(cat_val_clean)).reset_index(drop=True)
    if [str(c) for c in clean_z_df.columns] != z_names:
        raise M21_1FoldError("Clean Z feature order mismatch")
    clean_z_arr = clean_z_df.to_numpy(dtype=np.float64)
    for sid in SCENARIO_ORDER_ALL:
        if sid in M21_REPRESENTATION_STRESSES:
            cat_s = m21_slice(context.categorical_frame(sid), val_ids, context.dev_ids)
            zdf = scaler.transform(rare.transform(cat_s)).reset_index(drop=True)
            if [str(c) for c in zdf.columns] != z_names:
                raise M21_1FoldError(f"Stress Z feature order mismatch for scenario {sid}")
            zarr = zdf.to_numpy(dtype=np.float64)
        else:
            zarr = clean_z_arr.copy()
        if zarr.shape != (len(val_ids), len(z_names)) or not bool(np.isfinite(zarr).all()):
            raise M21_1FoldError(f"Validation Z matrix invalid for scenario {sid}")
        Z_val_by_sid[sid] = zarr
    Wtr = np.concatenate([Xtr, Ztr], axis=1)
    w_names = x_names + z_names
    if not bool(np.isfinite(Wtr).all()):
        raise M21_1FoldError("Training W matrix non-finite")
    # Feature provenance grouping for X and Z columns.
    x_groups: list[str] = []
    x_origins: list[str] = []
    for col in x_names:
        origin = pre._encoded_origin_raw.get(col)
        if origin is None or origin not in pre.feature_blocks:
            raise M21_1FoldError(f"Missing provenance for encoded X column {col}")
        block = str(pre.feature_blocks[origin])
        if block not in BLOCK_TO_GROUP:
            raise M21_1FoldError(f"Unknown accepted feature block in provenance: {block}")
        x_groups.append(BLOCK_TO_GROUP[block])
        x_origins.append(str(origin))
    z_groups: list[str] = []
    z_fields: list[str] = []
    for col in z_names:
        parts = col.split("::")
        if len(parts) != 3 or parts[0] != "m21_cat":
            raise M21_1FoldError(f"Unrecognized appended Z feature name: {col}")
        field = parts[1]
        if field not in FIELD_NAMES:
            raise M21_1FoldError(f"Unrecognized Z source field: {field}")
        z_fields.append(field)
        z_groups.append("ecog" if field == Z_ECOG_GROUP_FIELD else "baseline_clinical")
    w_groups = x_groups + z_groups
    direct = set(DIRECT_R08_RAW_FEATURES)
    r08_clinical_mask = np.asarray([orig in direct for orig in x_origins], dtype=bool)
    if not np.any(r08_clinical_mask):
        raise M21_1FoldError("R08 clinical mapping selected no X columns")
    r08_clinical_columns = [x_names[i] for i in range(len(x_names)) if r08_clinical_mask[i]]
    r08_other_columns_count = int(len(x_names) - len(r08_clinical_columns))
    r08_origin_counts: dict[str, int] = {}
    for i, col in enumerate(x_names):
        if r08_clinical_mask[i]:
            orig = x_origins[i]
            r08_origin_counts[orig] = r08_origin_counts.get(orig, 0) + 1
    r08_map_fp = sha256_text(
        compact_canonical_json([
            [x_names[i], x_origins[i], "clinical" if r08_clinical_mask[i] else "other"]
            for i in range(len(x_names))
        ])
    )
    # Preprocessing/scaler state fingerprints.
    pre_desc = pre.describe()
    pre_fp = sha256_text(compact_canonical_json({
        "encoded_feature_names": pre_desc["encoded_feature_names"],
        "raw_features_dropped": pre_desc["raw_features_dropped"],
        "encoded_columns_dropped": pre_desc["encoded_columns_dropped"],
        "missing_indicator_by_raw_feature": pre_desc["missing_indicator_by_raw_feature"],
        "categorical_raw_features_encoded": pre_desc["categorical_raw_features_encoded"],
    }))
    rare_fp = sha256_text(compact_canonical_json({
        "categories_by_field": rare.categories_by_field,
        "support_counts_by_field": rare.support_counts_by_field,
        "rare_support_counts_by_field": rare.rare_support_counts_by_field,
        "probabilities_by_field": rare.probabilities_by_field,
    }))
    scaler_fp = sha256_text(compact_canonical_json(scaler.state_dict()))
    return {
        "meta": meta,
        "train_ids": train_ids,
        "val_ids": val_ids,
        "targets_train": targets_train,
        "val_events": val_events,
        "val_times": val_times,
        "preprocessor": pre,
        "rare_encoder": rare,
        "scaler": scaler,
        "preprocessor_fingerprint": pre_fp,
        "rare_encoder_fingerprint": rare_fp,
        "scaler_fingerprint": scaler_fp,
        "Xtr": Xtr, "Ztr": Ztr, "Wtr": Wtr,
        "x_names": x_names, "z_names": z_names, "w_names": w_names,
        "X_val_by_sid": X_val_by_sid, "Z_val_by_sid": Z_val_by_sid,
        "W_val_by_sid": {
            sid: np.concatenate([X_val_by_sid[sid], Z_val_by_sid[sid]], axis=1)
            for sid in SCENARIO_ORDER_ALL
        },
        "x_origins": x_origins,
        "x_groups": x_groups,
        "z_fields": z_fields,
        "z_groups": z_groups,
        "w_groups": w_groups,
        "r08_clinical_mask": r08_clinical_mask,
        "r08_clinical_columns": r08_clinical_columns,
        "r08_other_columns_count": r08_other_columns_count,
        "r08_origin_counts": r08_origin_counts,
        "r08_mapping_fingerprint": r08_map_fp,
        "raw_train_feature_count": int(len(context.transfer_columns)),
        "preprocessor_dropped_raw_count": int(len(pre_desc["raw_features_dropped"])),
    }


def gradient_norm_for_linear(
    design: np.ndarray,
    beta: np.ndarray,
    targets: SurvivalTargets,
    *,
    penalty_diag: np.ndarray | None = None,
    l2: float = 1.0,
) -> float:
    from .math_core import pairwise_loss_gradient
    a_idx, b_idx = build_comparable_pairs(targets.event, targets.time)
    diag = np.ones(design.shape[1], dtype=np.float64) * float(l2) if penalty_diag is None else np.asarray(penalty_diag, dtype=np.float64)
    Q = np.diag(diag)
    _, grad = pairwise_loss_gradient(design, beta, a_idx, b_idx, Q)
    return float(np.linalg.norm(grad))


def prediction_distribution_diagnostics(
    raw: np.ndarray,
    normalized: np.ndarray | None = None,
    *,
    ecdf: TrainingReferenceECDF | None = None,
) -> dict[str, Any]:
    r = np.asarray(raw, dtype=np.float64).reshape(-1)
    n = len(r)
    raw_counts = np.unique(r, return_counts=True)[1]
    raw_tied = int(sum(int(c) * (int(c) - 1) // 2 for c in raw_counts))
    total_pairs = n * (n - 1) // 2
    out = {
        "n": int(n),
        "raw_min": float(np.min(r)),
        "raw_max": float(np.max(r)),
        "raw_mean": float(np.mean(r)),
        "raw_std_ddof0": float(np.std(r, ddof=0)),
        "raw_quantiles_05_25_50_75_95": [float(v) for v in np.quantile(r, [0.05, 0.25, 0.5, 0.75, 0.95])],
        "raw_unique_count": int(len(raw_counts)),
        "raw_tie_pair_count": raw_tied,
        "raw_tie_pair_fraction": float(raw_tied / total_pairs) if total_pairs > 0 else None,
    }
    if normalized is not None:
        nv = np.asarray(normalized, dtype=np.float64).reshape(-1)
        vals, counts = np.unique(nv, return_counts=True)
        tied_n = int(sum(c * (c - 1) // 2 for c in counts))
        out.update({
            "normalized_min": float(np.min(nv)),
            "normalized_max": float(np.max(nv)),
            "normalized_mean": float(np.mean(nv)),
            "normalized_std_ddof0": float(np.std(nv, ddof=0)),
            "normalized_quantiles_05_25_50_75_95": [float(v) for v in np.quantile(nv, [0.05, 0.25, 0.5, 0.75, 0.95])],
            "normalized_unique_count": int(len(vals)),
            "normalized_tie_pair_count": tied_n,
            "normalized_tie_pair_fraction": float(tied_n / total_pairs) if total_pairs > 0 else None,
            "tie_excess_normalized_minus_raw_fraction": (
                float(tied_n / total_pairs - out["raw_tie_pair_fraction"])
                if total_pairs > 0 and out["raw_tie_pair_fraction"] is not None else None
            ),
        })
    if ecdf is not None:
        ref = np.asarray(ecdf.reference_sorted, dtype=np.float64)
        below = int(np.sum(r < ref[0]))
        above = int(np.sum(r > ref[-1]))
        out.update({
            "ecdf_reference_size": int(ecdf.reference_size),
            "ecdf_reference_min": float(ref[0]),
            "ecdf_reference_max": float(ref[-1]),
            "ecdf_saturation_below_training_min_count": below,
            "ecdf_saturation_above_training_max_count": above,
            "ecdf_saturation_below_fraction": float(below / n) if n else 0.0,
            "ecdf_saturation_above_fraction": float(above / n) if n else 0.0,
            "ecdf_outside_training_range_fraction": float((below + above) / n) if n else 0.0,
            "ecdf_midrank_formula": "F(x)=(count(ref<x)+0.5*count(ref==x))/n_ref",
        })
    return out


def _sign_pair(pred: np.ndarray, a_idx: np.ndarray, b_idx: np.ndarray) -> np.ndarray:
    diff = pred[a_idx] - pred[b_idx]
    return np.sign(diff).astype(np.int8)


def equivalence_comparison_metrics(
    *,
    train_raw_a: np.ndarray,
    train_raw_b: np.ndarray,
    val_raw_a_by_sid: Mapping[str, np.ndarray],
    val_raw_b_by_sid: Mapping[str, np.ndarray],
    norm_a_by_sid: Mapping[str, np.ndarray],
    norm_b_by_sid: Mapping[str, np.ndarray],
    val_events: np.ndarray,
    val_times: np.ndarray,
    ecdf_a: TrainingReferenceECDF,
    ecdf_b: TrainingReferenceECDF,
    objective_a: float,
    objective_b: float,
    gradient_norm_a: float,
    gradient_norm_b: float,
    coef_error_max_abs: float,
    coef_error_l2: float,
    coefficient_reconstruction_extra: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    a_idx, b_idx = build_comparable_pairs(val_events, val_times)
    clean_raw_a = np.asarray(val_raw_a_by_sid["clean"], dtype=np.float64)
    clean_raw_b = np.asarray(val_raw_b_by_sid["clean"], dtype=np.float64)
    clean_norm_a = np.asarray(norm_a_by_sid["clean"], dtype=np.float64)
    clean_norm_b = np.asarray(norm_b_by_sid["clean"], dtype=np.float64)
    scenario_raw_diffs = {
        sid: max_abs_difference(val_raw_a_by_sid[sid], val_raw_b_by_sid[sid])
        for sid in SCENARIO_ORDER_ALL
    }
    scenario_norm_diffs = {
        sid: max_abs_difference(norm_a_by_sid[sid], norm_b_by_sid[sid])
        for sid in SCENARIO_ORDER_ALL
    }
    ranking_a = ranking_summary(clean_raw_a, a_idx, b_idx)
    ranking_b = ranking_summary(clean_raw_b, a_idx, b_idx)
    sa = _sign_pair(clean_raw_a, a_idx, b_idx)
    sb = _sign_pair(clean_raw_b, a_idx, b_idx)
    disagree = sa != sb
    tied_a = sa == 0
    tied_b = sb == 0
    sp = None
    if len(clean_raw_a) >= 2 and np.std(clean_raw_a) > 0 and np.std(clean_raw_b) > 0:
        val = float(spearmanr(clean_raw_a, clean_raw_b).statistic)
        sp = val if np.isfinite(val) else None
    c_raw_a = float(fold_registry_concordance(val_times, clean_raw_a, val_events).c_index)
    c_raw_b = float(fold_registry_concordance(val_times, clean_raw_b, val_events).c_index)
    c_norm_a = float(fold_registry_concordance(val_times, clean_norm_a, val_events).c_index)
    c_norm_b = float(fold_registry_concordance(val_times, clean_norm_b, val_events).c_index)
    return {
        "training_raw_prediction_max_abs_diff": max_abs_difference(train_raw_a, train_raw_b),
        "validation_clean_raw_prediction_max_abs_diff": max_abs_difference(clean_raw_a, clean_raw_b),
        "all_31_scenarios_raw_prediction_max_abs_diff": max(scenario_raw_diffs.values()),
        "clean_normalized_ecdf_prediction_max_abs_diff": max_abs_difference(clean_norm_a, clean_norm_b),
        "all_31_scenarios_normalized_ecdf_prediction_max_abs_diff": max(scenario_norm_diffs.values()),
        "objective_absolute_difference": float(abs(objective_a - objective_b)),
        "objective_a": float(objective_a),
        "objective_b": float(objective_b),
        "gradient_norm_a": float(gradient_norm_a),
        "gradient_norm_b": float(gradient_norm_b),
        "coefficient_reconstruction_max_abs_error": float(coef_error_max_abs),
        "coefficient_reconstruction_l2_error": float(coef_error_l2),
        "coefficient_reconstruction_extra": dict(coefficient_reconstruction_extra or {}),
        "validation_tie_count_a": int(ranking_a["tied_pair_count"]),
        "validation_tie_count_b": int(ranking_b["tied_pair_count"]),
        "validation_tie_count_difference": int(ranking_a["tied_pair_count"] - ranking_b["tied_pair_count"]),
        "training_reference_ecdf_fingerprint_equal": bool(ecdf_fingerprint(ecdf_a) == ecdf_fingerprint(ecdf_b)),
        "validation_ranking_disagreement_count_including_ties": int(disagree.sum()),
        "validation_ranking_disagreement_fraction_including_ties": float(disagree.mean()) if len(disagree) else 0.0,
        "validation_strict_order_disagreement_count": int(
            np.sum((sa != 0) & (sb != 0) & (sa != sb))
        ),
        "validation_tie_created_by_b_count": int(np.sum((tied_a == False) & (tied_b == True))),
        "validation_tie_removed_by_b_count": int(np.sum((tied_a == True) & (tied_b == False))),
        "validation_raw_prediction_spearman": sp,
        "validation_c_index_raw_a": c_raw_a,
        "validation_c_index_raw_b": c_raw_b,
        "validation_c_index_raw_abs_difference": float(abs(c_raw_a - c_raw_b)),
        "validation_c_index_normalized_a": c_norm_a,
        "validation_c_index_normalized_b": c_norm_b,
        "validation_c_index_normalized_abs_difference": float(abs(c_norm_a - c_norm_b)),
        "scenario_raw_prediction_max_abs_diff_by_sid": scenario_raw_diffs,
        "scenario_normalized_prediction_max_abs_diff_by_sid": scenario_norm_diffs,
    }

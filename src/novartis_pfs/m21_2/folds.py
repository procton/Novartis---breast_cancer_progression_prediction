"""Single-fold M21.2 model fitting, ensemble construction, diagnostics and checkpointing."""

from __future__ import annotations

import hashlib
import json
import math
import time
from pathlib import Path
from typing import Any, Mapping, Sequence

import numpy as np
from scipy.stats import spearmanr

from novartis_pfs.m21_1.config import M21_1_CONFIG_PATH, load_m21_1_config
from novartis_pfs.m21_1.fold_utils import (
    jsonable,
    load_m21_checkpoint,
    prediction_distribution_diagnostics,
    reconstruct_fold_matrices,
)
from novartis_pfs.m21_1.math_core import (
    build_projection_transform,
    fingerprint_array,
)
from novartis_pfs.modeling.m6_models import build_comparable_pairs
from novartis_pfs.modeling.m7_models import TrainingReferenceECDF
from novartis_pfs.validation.isolation import FoldIsolationGuard
from novartis_pfs.validation.metric import fold_registry_concordance

from .config import (
    ALL_MODEL_IDS,
    ALL_SCENARIOS,
    ENSEMBLE_IDS,
    ENSEMBLE_TO_RANKER,
    M21_1_CHECKPOINT_ROOT,
    M21_1_CONFIG_SHA256,
    M21_1_EXPECTED_FINGERPRINT,
    M21_1_IMPLEMENTATION_SHA256,
    RANKER_IDS,
    RANKER_TO_ENSEMBLE,
    RANKER_LABEL_TO_ID,
    SCENARIO_ORDER_ALL,
    compact_canonical_json,
    sha256_file,
    sha256_text,
)
from .crossfit import ensure_inner_ab_crossfit
from .objective import (
    M21_2ObjectiveError,
    build_full_pair_set,
    build_within_group_pair_data,
    fingerprint_array as objective_fingerprint_array,
    fit_explicit_complementarity_ranker,
    permute_offsets_within_groups,
)


class M21_2FoldError(RuntimeError):
    """Fold reconstruction, fitting, parity or numerical failure."""


def _role_and_geometry(ranker_id: str) -> tuple[str, str]:
    prefix = ranker_id.split("_", 1)[0]
    if len(prefix) != 2 or prefix[0] not in "FMCP" or prefix[1] not in "078":
        raise M21_2FoldError(f"Cannot parse ranker ID: {ranker_id}")
    return prefix[0], prefix[1]


def _dataset_prefix(model_id: str) -> str:
    if model_id in RANKER_IDS:
        return model_id.split("_", 1)[0]
    if model_id in ENSEMBLE_IDS:
        return model_id[2:]
    raise M21_2FoldError(f"Unknown M21.2 model id: {model_id}")


def load_verified_m21_1_checkpoints(
    repo_root: str | Path,
    context: Any,
    config: Mapping[str, Any],
) -> dict[tuple[int, int], dict[str, Any]]:
    root = Path(repo_root).resolve()
    cfg_path = root / config["m21_1_reference"]["config_path"]
    if sha256_file(cfg_path) != M21_1_CONFIG_SHA256:
        raise M21_2FoldError("M21.1 config SHA mismatch")
    out: dict[tuple[int, int], dict[str, Any]] = {}
    expected_root = root / config["m21_1_reference"]["checkpoint_root"]
    expected_keys_count = 0
    for key in sorted(context.fold_index):
        path = expected_root / f"fold_{key[0]}_{key[1]}.json"
        if not path.is_file():
            raise M21_2FoldError(f"M21.1 checkpoint missing: {path}")
        data = json.loads(path.read_text(encoding="utf-8"))
        if "checkpoint_sha256" not in data:
            raise M21_2FoldError(f"M21.1 checkpoint missing checksum: {path.name}")
        base = {k: v for k, v in data.items() if k != "checkpoint_sha256"}
        if sha256_text(compact_canonical_json(base)) != data["checkpoint_sha256"]:
            raise M21_2FoldError(f"M21.1 checkpoint checksum mismatch: {path.name}")
        expected = {
            "schema_version": "m21-1-fold-checkpoint-v1",
            "experiment_fingerprint": M21_1_EXPECTED_FINGERPRINT,
            "config_sha256": M21_1_CONFIG_SHA256,
            "implementation_combined_sha256": M21_1_IMPLEMENTATION_SHA256,
            "repeat_seed": int(key[0]),
            "outer_fold": int(key[1]),
            "split_fingerprint": str(context.fold_index[key]["expected"]["fingerprint"]),
        }
        for k, v in expected.items():
            if data.get(k) != v:
                raise M21_2FoldError(f"M21.1 checkpoint identity mismatch {k}: {path.name}")
        if int(data.get("outer_train_n", -1)) != len(context.fold_index[key]["train_ids"]):
            raise M21_2FoldError("M21.1 checkpoint outer train size mismatch")
        if int(data.get("validation_n", -1)) != len(context.fold_index[key]["val_ids"]):
            raise M21_2FoldError("M21.1 checkpoint validation size mismatch")
        out[key] = data
        expected_keys_count += 1
    if expected_keys_count != int(config["m21_1_reference"]["expected_folds"]):
        raise M21_2FoldError("M21.1 checkpoint count mismatch")
    return out


def load_historical_m21_checkpoints(
    repo_root: str | Path,
    context: Any,
) -> dict[tuple[int, int], dict[str, Any]]:
    return {key: load_m21_checkpoint(Path(repo_root).resolve(), key) for key in sorted(context.fold_index)}


def build_ab_norm_by_sid(
    context: Any,
    key: tuple[int, int],
    historical_m21_ckpt: Mapping[str, Any],
    m21_1_ckpt: Mapping[str, Any],
    reference_fold: Mapping[str, Any] | None,
    *,
    tolerance: float,
) -> tuple[dict[str, dict[str, list[float]]], dict[str, Any]]:
    """Reconstruct accepted outer A/B normalized predictions for all 31 scenarios."""
    meta = context.fold_index[key]
    val_ids = list(meta["val_ids"])
    out: dict[str, dict[str, list[float]]] = {}
    clean_diff_a = None
    clean_diff_b = None
    max_b_vs_m21 = 0.0
    max_ab_clean_parity = 0.0
    for sid in SCENARIO_ORDER_ALL:
        b_ck = np.asarray(historical_m21_ckpt["standalone_norm_predictions"]["TREE0_ORIGINAL"][sid], dtype=float)
        c00 = np.asarray(historical_m21_ckpt["standalone_norm_predictions"]["C00_CTRL_ORIGINAL"][sid], dtype=float)
        e00 = np.asarray(historical_m21_ckpt["ensemble_predictions"]["ENS_00"][sid], dtype=float)
        if reference_fold is not None and sid == "clean":
            a = np.asarray(reference_fold["component_clean_norm"]["component_a_aft_ecog"], dtype=float)
            b = np.asarray(reference_fold["component_clean_norm"]["component_b_xgbcox_ecog"], dtype=float)
        elif reference_fold is not None and sid in reference_fold.get("component_frozen_norm", {}):
            a = np.asarray(reference_fold["component_frozen_norm"][sid]["component_a_aft_ecog"], dtype=float)
            b = np.asarray(reference_fold["component_frozen_norm"][sid]["component_b_xgbcox_ecog"], dtype=float)
        else:
            b = b_ck
            a = 3.0 * e00 - b - c00
        if len(a) != len(val_ids) or len(b) != len(val_ids) or not bool(np.isfinite(a).all()) or not bool(np.isfinite(b).all()):
            raise M21_2FoldError(f"Invalid reconstructed A/B normalization at {key}:{sid}")
        if float(np.max(np.abs(b - b_ck))) > 1e-12:
            raise M21_2FoldError(f"Reconstructed B mismatch vs M21 checkpoint at {key}:{sid}")
        if float(a.min()) < -1e-12 or float(a.max()) > 1.0 + 1e-12 or float(b.min()) < -1e-12 or float(b.max()) > 1.0 + 1e-12:
            raise M21_2FoldError(f"Reconstructed A/B outside [0,1] at {key}:{sid}")
        max_b_vs_m21 = max(max_b_vs_m21, float(np.max(np.abs(b - b_ck))))
        if sid == "clean":
            a_m21 = np.asarray(m21_1_ckpt["ab_norm_clean"]["A_norm_clean"], dtype=float)
            b_m21 = np.asarray(m21_1_ckpt["ab_norm_clean"]["B_norm_clean"], dtype=float)
            clean_diff_a = float(np.max(np.abs(a - a_m21))) if len(a) == len(a_m21) else float("inf")
            clean_diff_b = float(np.max(np.abs(b - b_m21))) if len(b) == len(b_m21) else float("inf")
            max_ab_clean_parity = max(clean_diff_a, clean_diff_b)
            if max_ab_clean_parity > tolerance:
                raise M21_2FoldError(f"Clean A/B parity mismatch at {key}: {max_ab_clean_parity}")
        out[sid] = {"A": [float(v) for v in a], "B": [float(v) for v in b]}
    meta_out = {
        "all_31_scenarios_reconstructed": len(out) == 31,
        "max_abs_B_vs_m21_checkpoint_all_scenarios": max_b_vs_m21,
        "clean_A_vs_m21_ab_norm_clean_max_abs_diff": clean_diff_a,
        "clean_B_vs_m21_ab_norm_clean_max_abs_diff": clean_diff_b,
        "clean_ab_parity_tolerance": float(tolerance),
        "clean_ab_parity_passed": bool(max_ab_clean_parity <= tolerance),
    }
    return out, meta_out


def _margin_stats(vals: np.ndarray) -> dict[str, Any]:
    a = np.asarray(vals, dtype=float).reshape(-1)
    if len(a) == 0:
        return {"n": 0, "mean": None, "sd_ddof0": None, "min": None, "max": None, "quantiles_05_25_50_75_95": None, "mean_abs": None}
    return {
        "n": int(len(a)),
        "mean": float(a.mean()),
        "sd_ddof0": float(a.std(ddof=0)),
        "min": float(a.min()),
        "max": float(a.max()),
        "quantiles_05_25_50_75_95": [float(v) for v in np.quantile(a, [0.05, 0.25, 0.5, 0.75, 0.95])],
        "mean_abs": float(np.mean(np.abs(a))),
    }


def _spearman(a: np.ndarray, b: np.ndarray) -> float | None:
    aa = np.asarray(a, dtype=float).reshape(-1)
    bb = np.asarray(b, dtype=float).reshape(-1)
    if len(aa) < 2 or float(np.std(aa)) == 0.0 or float(np.std(bb)) == 0.0:
        return None
    value = float(spearmanr(aa, bb).statistic)
    return value if math.isfinite(value) else None


def _pair_order_disagreement(a: np.ndarray, b: np.ndarray, a_idx: np.ndarray, b_idx: np.ndarray) -> float:
    if len(a_idx) == 0:
        return 0.0
    da = np.sign(np.asarray(a)[a_idx] - np.asarray(a)[b_idx])
    db = np.sign(np.asarray(b)[a_idx] - np.asarray(b)[b_idx])
    return float(np.mean(da != db))


def _sign_vector(x: np.ndarray, a_idx: np.ndarray, b_idx: np.ndarray) -> np.ndarray:
    d = np.asarray(x, dtype=float)[a_idx] - np.asarray(x, dtype=float)[b_idx]
    return np.sign(d).astype(np.int8)


def _threshold_fractions(vals: np.ndarray, thresholds: Sequence[float]) -> dict[str, float]:
    a = np.abs(np.asarray(vals, dtype=float))
    return {f"abs_gt_{float(t):g}": float(np.mean(a > float(t))) if len(a) else 0.0 for t in thresholds}


def compute_surrogate_diagnostics(
    *,
    raw_val_clean: np.ndarray,
    norm_val_clean: np.ndarray,
    raw_score_train: np.ndarray,
    norm_score_train: np.ndarray,
    train_offset: np.ndarray,
    crossfit_a: np.ndarray,
    crossfit_b: np.ndarray,
    val_offset: np.ndarray,
    ensemble_val_clean: np.ndarray,
    val_times: np.ndarray,
    val_events: np.ndarray,
    val_pair_a: np.ndarray,
    val_pair_b: np.ndarray,
    train_pair_a: np.ndarray,
    train_pair_b: np.ndarray,
    ecdf: TrainingReferenceECDF,
    count_diagnostics: Mapping[str, Any],
    thresholds: Sequence[float],
) -> dict[str, Any]:
    raw = np.asarray(raw_val_clean, dtype=float)
    norm = np.asarray(norm_val_clean, dtype=float)
    off_val = np.asarray(val_offset, dtype=float)
    ens_val = np.asarray(ensemble_val_clean, dtype=float)
    raw_margin = raw[val_pair_a] - raw[val_pair_b]
    norm_margin = norm[val_pair_a] - norm[val_pair_b]
    offset_margin = off_val[val_pair_a] - off_val[val_pair_b]
    raw_sd = float(np.std(raw, ddof=0))
    norm_sd = float(np.std(norm, ddof=0))
    raw_margin_sd = float(np.std(raw_margin, ddof=0)) if len(raw_margin) else 0.0
    norm_margin_sd = float(np.std(norm_margin, ddof=0)) if len(norm_margin) else 0.0
    offset_margin_sd = float(np.std(offset_margin, ddof=0)) if len(offset_margin) else 0.0
    # Training surrogate ordering vs deployed analog ordering.
    surrogate_train = np.asarray(raw_score_train, dtype=float) + np.asarray(train_offset, dtype=float)
    deployed_train_analog = (
        np.asarray(crossfit_a, dtype=float) + np.asarray(crossfit_b, dtype=float) + np.asarray(norm_score_train, dtype=float)
    ) / 3.0
    train_surrogate_pair = surrogate_train[train_pair_a] - surrogate_train[train_pair_b]
    train_deployed_pair = deployed_train_analog[train_pair_a] - deployed_train_analog[train_pair_b]
    train_disagree = float(np.mean(np.sign(train_surrogate_pair) != np.sign(train_deployed_pair))) if len(train_pair_a) else 0.0
    # Validation diagnostic surrogate and deployed score.
    surrogate_val = raw + off_val
    c_sur = fold_registry_concordance(val_times, surrogate_val, val_events)
    c_dep = fold_registry_concordance(val_times, ens_val, val_events)
    # Score distribution fields from accepted M21.1 diagnostics + saturation.
    raw_tie = count_diagnostics.get("raw_tie_pair_fraction")
    norm_tie = count_diagnostics.get("normalized_tie_pair_fraction")
    tie_excess = count_diagnostics.get("tie_excess_normalized_minus_raw_fraction")
    return {
        "raw_component_score_sd_outer_validation_clean": raw_sd,
        "normalized_component_score_sd_outer_validation_clean": norm_sd,
        "raw_component_pair_margin_outer_validation": _margin_stats(raw_margin),
        "normalized_component_pair_margin_outer_validation": _margin_stats(norm_margin),
        "ab_offset_pair_margin_outer_validation": _margin_stats(offset_margin),
        "relative_margin_scale": {
            "raw_sd_over_normalized_sd": (float(raw_sd / norm_sd) if norm_sd > 0 else None),
            "raw_margin_sd_over_normalized_margin_sd": (float(raw_margin_sd / norm_margin_sd) if norm_margin_sd > 0 else None),
            "raw_margin_sd_over_ab_offset_margin_sd": (float(raw_margin_sd / offset_margin_sd) if offset_margin_sd > 0 else None),
            "normalized_margin_sd_over_ab_offset_margin_sd": (float(norm_margin_sd / offset_margin_sd) if offset_margin_sd > 0 else None),
            "ab_offset_margin_sd_over_normalized_margin_sd": (float(offset_margin_sd / norm_margin_sd) if norm_margin_sd > 0 else None),
        },
        "extreme_margin_fractions": {
            "raw_component_pair_margin": _threshold_fractions(raw_margin, thresholds),
            "normalized_component_pair_margin": _threshold_fractions(norm_margin, thresholds),
            "ab_offset_pair_margin": _threshold_fractions(offset_margin, thresholds),
        },
        "ecdf_saturation_and_tie_diagnostics": {
            "raw_tie_pair_fraction_all_validation_pairs": raw_tie,
            "normalized_tie_pair_fraction_all_validation_pairs": norm_tie,
            "tie_excess_normalized_minus_raw_fraction_all_validation_pairs": tie_excess,
            "raw_tie_pair_fraction_comparable_pairs": float(np.mean(raw_margin == 0.0)) if len(raw_margin) else None,
            "normalized_tie_pair_fraction_comparable_pairs": float(np.mean(norm_margin == 0.0)) if len(norm_margin) else None,
            "tie_excess_comparable_pairs": (
                float(np.mean(norm_margin == 0.0) - np.mean(raw_margin == 0.0)) if len(raw_margin) else None
            ),
            "ecdf_reference_size": int(ecdf.reference_size),
            "ecdf_reference_min": float(ecdf.reference_sorted[0]),
            "ecdf_reference_max": float(ecdf.reference_sorted[-1]),
            "raw_saturation_below_training_min_fraction": count_diagnostics.get("ecdf_saturation_below_fraction"),
            "raw_saturation_above_training_max_fraction": count_diagnostics.get("ecdf_saturation_above_fraction"),
            "raw_outside_training_range_fraction": count_diagnostics.get("ecdf_outside_training_range_fraction"),
            "training_reference_support_note": "ECDF fitted strictly on real outer-training predictions; validation raw scores may lie outside training range and saturate at ECDF 0 or 1.",
        },
        "training_surrogate_vs_deployed_ordering": {
            "training_surrogate_definition": "raw linear component-C training score + training offset used by candidate (0 for F/M, cross-fitted A+B for C, permuted cross-fitted A+B for P)",
            "training_deployed_analog_definition": "(cross-fitted A + cross-fitted B + ECDF_C(raw_C_train))/3",
            "spearman_rank_agreement_training": _spearman(surrogate_train, deployed_train_analog),
            "pair_ordering_disagreement_fraction_training_candidate_pairs": train_disagree,
            "training_surrogate_sd": float(np.std(surrogate_train, ddof=0)),
            "training_deployed_analog_sd": float(np.std(deployed_train_analog, ddof=0)),
        },
        "validation_surrogate_vs_deployed": {
            "surrogate_validation_score_definition": "raw linear component-C validation score + outer A_norm + outer B_norm",
            "deployed_validation_score_definition": "(A_norm + B_norm + ECDF_C(raw_C_validation))/3 = final arithmetic ensemble",
            "diagnostic_surrogate_c_index": float(c_sur.c_index),
            "deployed_ensemble_c_index": float(c_dep.c_index),
            "surrogate_minus_deployed_c_index": float(c_sur.c_index - c_dep.c_index),
            "spearman_rank_agreement_validation": _spearman(surrogate_val, ens_val),
            "pair_ordering_disagreement_fraction_validation_comparable_pairs": float(
                np.mean(np.sign(surrogate_val[val_pair_a] - surrogate_val[val_pair_b]) != np.sign(ens_val[val_pair_a] - ens_val[val_pair_b]))
            ) if len(val_pair_a) else 0.0,
            "surrogate_tied_comparable_pairs": int(np.sum(surrogate_val[val_pair_a] == surrogate_val[val_pair_b])),
            "deployed_tied_comparable_pairs": int(np.sum(ens_val[val_pair_a] == ens_val[val_pair_b])),
        },
        "diagnostic_concordance_uses_outer_validation_outcomes": True,
        "deployment_qualification_uses_final_ecdf_ensemble_only": True,
    }


def _geometry_design_and_penalty(
    geometry: str,
    X: np.ndarray,
    B: np.ndarray | None,
    r08_mask: np.ndarray,
) -> tuple[np.ndarray, dict[str, Any], str]:
    if geometry == "0":
        return np.asarray(X, dtype=float), {"kind": "scalar", "value": 1.0}, "X"
    if geometry == "7":
        if B is None:
            raise M21_2FoldError("G7 geometry requires projection B")
        X = np.asarray(X, dtype=float)
        return np.concatenate([X, X @ B], axis=1), {"kind": "scalar", "value": 1.0}, "X_XB"
    if geometry == "8":
        mask = np.asarray(r08_mask, dtype=bool)
        vals = np.where(mask, 0.5, 1.0).astype(float)
        return np.asarray(X, dtype=float), {"kind": "diag", "values": vals}, "X_clinical_diag"
    raise M21_2FoldError(f"Unknown geometry: {geometry}")


def _ecdf_fingerprint(ecdf: TrainingReferenceECDF) -> str:
    return hashlib.sha256(np.ascontiguousarray(ecdf.reference_sorted, dtype=np.float64).tobytes()).hexdigest()


def ensure_m21_2_fold(
    *,
    context: Any,
    config: Mapping[str, Any],
    config_sha: str,
    fingerprint: str,
    store: Any,
    key: tuple[int, int],
    repo_root: str | Path,
    m21_1_config: Mapping[str, Any],
    m21_1_checkpoints: Mapping[tuple[int, int], Mapping[str, Any]],
    m21_historical_checkpoints: Mapping[tuple[int, int], Mapping[str, Any]],
    reference_bundle: Mapping[str, Any],
) -> dict[str, Any]:
    t_start = time.perf_counter()
    meta = context.fold_index[key]
    split_fp = str(meta["expected"]["fingerprint"])
    cached = store.load_fold(key, split_fp)
    if cached is not None:
        validate_cached_m21_2_fold(context, cached, key, config=config)
        return cached
    train_ids = list(meta["train_ids"])
    val_ids = list(meta["val_ids"])
    if set(train_ids) & set(val_ids) or not set(train_ids).isdisjoint(context.confirm_ids) or not set(val_ids).isdisjoint(context.confirm_ids):
        raise M21_2FoldError(f"Fold isolation violation at {key}")
    guard = FoldIsolationGuard(train_ids, protected_ids=context.confirm_ids + val_ids, stage=f"m21_2_fold:{key[0]}:{key[1]}")
    guard.assert_fit_ids(train_ids)
    m21_ckpt = m21_1_checkpoints[key]
    matrices = reconstruct_fold_matrices(context, key, m21_1_config)
    if matrices["train_ids"] != train_ids or matrices["val_ids"] != val_ids:
        raise M21_2FoldError("Reconstructed fold membership mismatch")
    # Verify accepted preprocessing state and feature order match M21.1 checkpoints.
    pre_state_ref = m21_ckpt["preprocessing_state"]
    preprocessing_parity = {
        "preprocessor_fingerprint_equal": matrices["preprocessor_fingerprint"] == pre_state_ref["preprocessor_fingerprint"],
        "rare_encoder_fingerprint_equal": matrices["rare_encoder_fingerprint"] == pre_state_ref["rare_encoder_fingerprint"],
        "scaler_fingerprint_equal": matrices["scaler_fingerprint"] == pre_state_ref["scaler_fingerprint"],
        "raw_train_feature_count_equal": int(matrices["raw_train_feature_count"]) == int(pre_state_ref["raw_train_feature_count"]),
        "r08_mapping_fingerprint_equal": matrices["r08_mapping_fingerprint"] == m21_ckpt["r08_mapping"]["mapping_fingerprint"],
        "r08_clinical_columns_equal": list(matrices["r08_clinical_columns"]) == list(m21_ckpt["r08_mapping"]["clinical_columns"]),
        "x_feature_names_equal": list(matrices["x_names"]) == list(m21_ckpt["feature_ordering"]["X_feature_names"]),
        "z_feature_names_equal": list(matrices["z_names"]) == list(m21_ckpt["feature_ordering"]["Z_feature_names"]),
        "w_feature_names_equal": list(matrices["w_names"]) == list(m21_ckpt["feature_ordering"]["W_feature_names"]),
    }
    if not all(preprocessing_parity.values()):
        raise M21_2FoldError(f"M21.1 preprocessing/feature provenance parity failed at {key}: {preprocessing_parity}")
    Xtr = matrices["Xtr"]
    Ztr = matrices["Ztr"]
    X_val = matrices["X_val_by_sid"]
    r08_mask = np.asarray(matrices["r08_clinical_mask"], dtype=bool)
    # Projection geometry fitted outer-training only, exact M21.1 rank cutoffs.
    proj_transform, proj_stats = build_projection_transform(
        Xtr, Ztr,
        rank_abs_tol=float(config["regularization"]["rank_abs_tol"]),
        rank_rel_tol=float(config["regularization"]["rank_rel_tol"]),
    )
    B = proj_transform.B
    projection_parity = {
        "B_fingerprint_equal": proj_stats["B_fingerprint"] == m21_ckpt["projection_diagnostics"]["projection_stats"]["B_fingerprint"],
        "rank_x_equal": int(proj_stats["rank_x"]) == int(m21_ckpt["projection_diagnostics"]["projection_stats"]["rank_x"]),
        "rank_z_residual_equal": int(proj_stats["rank_z_residual"]) == int(m21_ckpt["projection_diagnostics"]["projection_stats"]["rank_z_residual"]),
        "rank_w_equal": int(proj_stats["rank_w"]) == int(m21_ckpt["projection_diagnostics"]["projection_stats"]["rank_w"]),
        "B_shape": list(proj_stats["B_shape"]),
    }
    if not all(v for k, v in projection_parity.items() if k != "B_shape"):
        raise M21_2FoldError(f"M21.1 projection geometry parity failed at {key}: {projection_parity}")
    # Inner A/B cross-fit and outer full A/B normalized reference.
    inner = ensure_inner_ab_crossfit(context=context, key=key, store=store, repo_root=repo_root)
    a_cf = np.asarray(inner["offset_a"], dtype=float)
    b_cf = np.asarray(inner["offset_b"], dtype=float)
    o_cf = np.asarray(inner["offset_o"], dtype=float)
    inner_group = np.asarray(inner["inner_group_values"], dtype=int)
    if len(a_cf) != len(train_ids) or len(inner_group) != len(train_ids):
        raise M21_2FoldError("Inner offset length mismatch")
    permutation = permute_offsets_within_groups(
        a_cf, b_cf, inner_group, train_ids,
        seed=int(config["offset"]["permutation_seed"]),
    )
    o_perm = np.asarray(permutation["o_perm"], dtype=float)
    # Pair sets: full outer-training and strict within-inner-group.
    event_train = np.asarray([context.dev_target_lookup[p][0] for p in train_ids], dtype=int)
    time_train = np.asarray([context.dev_target_lookup[p][1] for p in train_ids], dtype=float)
    full_pair_set = build_full_pair_set(event_train, time_train)
    within_payload = build_within_group_pair_data(event_train, time_train, inner_group)
    within_pair_set = within_payload["pair_set"]
    pair_support = {
        "full_outer_training_comparable_pairs": int(full_pair_set.pair_count),
        "within_inner_group_comparable_pairs": int(within_pair_set.pair_count),
        "excluded_cross_group_pairs": int(full_pair_set.pair_count - within_pair_set.pair_count),
        "retained_pair_fraction": float(within_pair_set.pair_count / full_pair_set.pair_count) if full_pair_set.pair_count > 0 else None,
        "unique_contributing_patients": int(within_payload["unique_contributing_patients"]),
        "event_event_pair_count": int(within_payload["event_event_pair_count"]),
        "event_censor_pair_count": int(within_payload["event_censor_pair_count"]),
        "event_event_share": within_payload["event_event_share"],
        "event_censor_share": within_payload["event_censor_share"],
        "per_group_support": within_payload["per_group_support"],
        "full_pair_fingerprint": full_pair_set.pair_fingerprint,
        "within_pair_fingerprint": within_pair_set.pair_fingerprint,
    }
    # Outer A/B normalized predictions for all scenarios (accepted K03 components).
    tol_ref = config["numerical_tolerances"]
    ab_by_sid, ab_meta = build_ab_norm_by_sid(
        context, key, m21_historical_checkpoints[key], m21_ckpt, reference_bundle["folds"].get(key),
        tolerance=float(tol_ref["reference_ab_clean_max_abs_tol"]),
    )
    # Validation pair arrays (clean) for surrogate diagnostics.
    val_events = matrices["val_events"]
    val_times = matrices["val_times"]
    val_pair_a, val_pair_b = build_comparable_pairs(val_events, val_times)
    val_offset_clean = np.asarray(ab_by_sid["clean"]["A"], dtype=float) + np.asarray(ab_by_sid["clean"]["B"], dtype=float)
    thresholds = [float(x) for x in config["surrogate_scale_diagnostics"]["extreme_margin_thresholds"]]
    # Fit all twelve locked rankers.
    ranker_fits: dict[str, Any] = {}
    raw_pred_by_ranker: dict[str, dict[str, list[float]]] = {}
    norm_pred_by_ranker: dict[str, dict[str, list[float]]] = {}
    clean_count_diag: dict[str, Any] = {}
    surrogate_diag_rankers: dict[str, Any] = {}
    for rid in RANKER_IDS:
        role, geometry = _role_and_geometry(rid)
        if role == "F":
            pair_set = full_pair_set
            offset_use = None
            offset_mode = "none_full_pairs"
            train_pair_a, train_pair_b = full_pair_set.a_idx, full_pair_set.b_idx
        elif role == "M":
            pair_set = within_pair_set
            offset_use = None
            offset_mode = "none_within_pairs"
            train_pair_a, train_pair_b = within_pair_set.a_idx, within_pair_set.b_idx
        elif role == "C":
            pair_set = within_pair_set
            offset_use = o_cf
            offset_mode = "true_crossfitted_ab_offset"
            train_pair_a, train_pair_b = within_pair_set.a_idx, within_pair_set.b_idx
        elif role == "P":
            pair_set = within_pair_set
            offset_use = o_perm
            offset_mode = "permuted_crossfitted_ab_offset"
            train_pair_a, train_pair_b = within_pair_set.a_idx, within_pair_set.b_idx
        else:
            raise M21_2FoldError(f"Unknown role {role}")
        design_train, penalty, design_kind = _geometry_design_and_penalty(geometry, Xtr, B, r08_mask)
        fit = fit_explicit_complementarity_ranker(
            design_train, pair_set,
            model_id=f"M21_2_{rid}_{key[0]}_{key[1]}",
            penalty=penalty, offset=offset_use,
            solver_options=config["solver"], design_kind=design_kind,
        )
        train_raw = fit.predict(design_train)
        ecdf = TrainingReferenceECDF.fit(train_raw)
        train_norm = np.asarray(ecdf.transform(train_raw), dtype=float)
        raw_by_sid: dict[str, list[float]] = {}
        norm_by_sid: dict[str, list[float]] = {}
        for sid in SCENARIO_ORDER_ALL:
            Xv = matrices["X_val_by_sid"][sid]
            design_val, _, _ = _geometry_design_and_penalty(geometry, Xv, B, r08_mask)
            raw_v = fit.predict(design_val)
            norm_v = np.asarray(ecdf.transform(raw_v), dtype=float)
            if len(raw_v) != len(val_ids) or not bool(np.isfinite(raw_v).all()):
                raise M21_2FoldError(f"Invalid raw validation prediction for {rid}:{sid}")
            if not bool(np.isfinite(norm_v).all()):
                raise M21_2FoldError(f"Invalid normalized validation prediction for {rid}:{sid}")
            raw_by_sid[sid] = [float(v) for v in raw_v]
            norm_by_sid[sid] = [float(v) for v in norm_v]
        dist = prediction_distribution_diagnostics(
            np.asarray(raw_by_sid["clean"], dtype=float),
            np.asarray(norm_by_sid["clean"], dtype=float),
            ecdf=ecdf,
        )
        clean_count_diag[rid] = dist
        train_offset = np.zeros(len(train_ids), dtype=float) if offset_use is None else np.asarray(offset_use, dtype=float)
        surrogate_diag_rankers[rid] = compute_surrogate_diagnostics(
            raw_val_clean=np.asarray(raw_by_sid["clean"], dtype=float),
            norm_val_clean=np.asarray(norm_by_sid["clean"], dtype=float),
            raw_score_train=train_raw,
            norm_score_train=train_norm,
            train_offset=train_offset,
            crossfit_a=a_cf, crossfit_b=b_cf,
            val_offset=val_offset_clean,
            ensemble_val_clean=(val_offset_clean + np.asarray(norm_by_sid["clean"], dtype=float)) / 3.0,
            val_times=val_times, val_events=val_events,
            val_pair_a=val_pair_a, val_pair_b=val_pair_b,
            train_pair_a=train_pair_a, train_pair_b=train_pair_b,
            ecdf=ecdf, count_diagnostics=dist, thresholds=thresholds,
        )
        ranker_fits[rid] = {
            "ranker_id": rid,
            "role": role,
            "geometry_label": geometry,
            "offset_mode": offset_mode,
            "pair_set_kind": "full_outer_training" if role == "F" else "within_inner_groups",
            "pair_count": int(pair_set.pair_count),
            "pair_fingerprint": pair_set.pair_fingerprint,
            "offset_fingerprint": (
                hashlib.sha256(np.ascontiguousarray(np.asarray(offset_use, dtype=np.float64)).tobytes()).hexdigest()
                if offset_use is not None else "none_zero_offset"
            ),
            "design_kind": design_kind,
            "parameter_count": int(fit.feature_count),
            "coefficients": [float(v) for v in fit.coef_],
            "coefficient_fingerprint": fingerprint_array(fit.coef_),
            "objective_value": float(fit.diagnostics["objective_value"]),
            "gradient_l2_norm": float(fit.diagnostics["gradient_l2_norm"]),
            "gradient_max_abs": float(fit.diagnostics["gradient_max_abs"]),
            "gradient_l2_norm_tolerance": float(fit.diagnostics["gradient_l2_norm_tolerance"]),
            "iterations": int(fit.diagnostics["iterations"]),
            "function_evaluations": int(fit.diagnostics["function_evaluations"]),
            "optimizer_success": bool(fit.diagnostics["optimizer_success"]),
            "convergence_status": str(fit.diagnostics["convergence_status"]),
            "penalty_info": fit.diagnostics["penalty"],
            "fit_diagnostics": fit.diagnostics,
            "training_raw_score_distribution": {
                "min": float(train_raw.min()), "max": float(train_raw.max()),
                "mean": float(train_raw.mean()), "std_ddof0": float(train_raw.std(ddof=0)),
                "quantiles_05_25_50_75_95": [float(v) for v in np.quantile(train_raw, [0.05, 0.25, 0.5, 0.75, 0.95])],
            },
            "training_reference_ecdf": {
                **ecdf.metadata(),
                "reference_fingerprint": _ecdf_fingerprint(ecdf),
                "reference_min": float(ecdf.reference_sorted[0]),
                "reference_max": float(ecdf.reference_sorted[-1]),
            },
            "clean_validation_prediction_distribution": dist,
        }
        raw_pred_by_ranker[rid] = raw_by_sid
        norm_pred_by_ranker[rid] = norm_by_sid
    # Fixed equal-third ensembles using accepted outer A/B normalizations.
    ensemble_predictions: dict[str, dict[str, list[float]]] = {}
    surrogate_diag_ensembles: dict[str, Any] = {}
    for eid in ENSEMBLE_IDS:
        rid = ENSEMBLE_TO_RANKER[eid]
        ensemble_predictions[eid] = {}
        for sid in SCENARIO_ORDER_ALL:
            A = np.asarray(ab_by_sid[sid]["A"], dtype=float)
            Bv = np.asarray(ab_by_sid[sid]["B"], dtype=float)
            C = np.asarray(norm_pred_by_ranker[rid][sid], dtype=float)
            E = (A + Bv + C) / 3.0
            if len(E) != len(val_ids) or not bool(np.isfinite(E).all()):
                raise M21_2FoldError(f"Invalid ensemble prediction {eid}:{sid}")
            ensemble_predictions[eid][sid] = [float(v) for v in E]
        # Roll up ensemble diagnostics referencing corresponding ranker + ensemble validation concordance.
        base = dict(surrogate_diag_rankers[rid])
        base["component_c_ranker_id"] = rid
        base["ensemble_id"] = eid
        base["ensemble_validation_clean_concordance"] = float(
            fold_registry_concordance(
                val_times,
                np.asarray(ensemble_predictions[eid]["clean"], dtype=float),
                val_events,
            ).c_index
        )
        surrogate_diag_ensembles[eid] = base
    # Reference parity vs accepted M21.1 checkpoints for historical full-pair references.
    ref_pairs = (
        ("F0_FULL_ORIGINAL", "R00_ORIGINAL", "E_F0", "E00"),
        ("F7_FULL_PROJECTED", "R07_PROJECTED_GEOMETRY_ONLY", "E_F7", "E07"),
        ("F8_FULL_CLINICAL", "R08_CLINICAL_BLOCK_RIDGE", "E_F8", "E08"),
    )
    reference_parity: dict[str, Any] = {}
    parity_ok = True
    for rid, m21_rid, eid, m21_eid in ref_pairs:
        raw_diffs = []
        norm_diffs = []
        ens_diffs = []
        for sid in SCENARIO_ORDER_ALL:
            mraw = np.asarray(m21_ckpt["ranker_predictions"]["raw"][m21_rid][sid], dtype=float)
            mnorm = np.asarray(m21_ckpt["ranker_predictions"]["normalized"][m21_rid][sid], dtype=float)
            mens = np.asarray(m21_ckpt["ensemble_predictions"][m21_eid][sid], dtype=float)
            raw_diffs.append(float(np.max(np.abs(np.asarray(raw_pred_by_ranker[rid][sid], dtype=float) - mraw))))
            norm_diffs.append(float(np.max(np.abs(np.asarray(norm_pred_by_ranker[rid][sid], dtype=float) - mnorm))))
            ens_diffs.append(float(np.max(np.abs(np.asarray(ensemble_predictions[eid][sid], dtype=float) - mens))))
        m21_coef = np.asarray(m21_ckpt["ranker_fits"][m21_rid]["raw_parameter_coefficients"], dtype=float)
        coef_diff = (
            float(np.max(np.abs(np.asarray(ranker_fits[rid]["coefficients"], dtype=float) - m21_coef)))
            if len(m21_coef) == len(ranker_fits[rid]["coefficients"]) else float("inf")
        )
        rec = {
            "ranker_id": rid,
            "m21_1_ranker_id": m21_rid,
            "ensemble_id": eid,
            "m21_1_ensemble_id": m21_eid,
            "clean_raw_max_abs_diff": raw_diffs[0],
            "all_31_scenarios_raw_max_abs_diff": max(raw_diffs),
            "clean_normalized_max_abs_diff": norm_diffs[0],
            "all_31_scenarios_normalized_max_abs_diff": max(norm_diffs),
            "clean_ensemble_max_abs_diff": ens_diffs[0],
            "all_31_scenarios_ensemble_max_abs_diff": max(ens_diffs),
            "coefficient_max_abs_diff": coef_diff,
            "raw_tolerance": float(tol_ref["reference_raw_prediction_max_abs_tol"]),
            "normalized_tolerance": float(tol_ref["reference_normalized_prediction_max_abs_tol"]),
            "ensemble_tolerance": float(tol_ref["reference_ensemble_prediction_max_abs_tol"]),
            "all_checks_passed": bool(
                max(raw_diffs) <= float(tol_ref["reference_raw_prediction_max_abs_tol"])
                and max(norm_diffs) <= float(tol_ref["reference_normalized_prediction_max_abs_tol"])
                and max(ens_diffs) <= float(tol_ref["reference_ensemble_prediction_max_abs_tol"])
                and coef_diff <= 1e-5
            ),
        }
        parity_ok = parity_ok and rec["all_checks_passed"]
        reference_parity[f"{rid}_vs_M21_1_{m21_rid}"] = rec
    if not parity_ok:
        raise M21_2FoldError(f"M21.2 historical reference parity failed at {key}: {reference_parity}")
    reference_parity["all_checks_passed"] = True
    payload = {
        "fold_key": [int(key[0]), int(key[1])],
        "repeat_seed": int(key[0]),
        "outer_fold": int(key[1]),
        "outer_train_n": int(len(train_ids)),
        "validation_n": int(len(val_ids)),
        "outer_train_membership_sha256": sha256_text("\n".join(train_ids) + "\n"),
        "validation_membership_sha256": sha256_text("\n".join(val_ids) + "\n"),
        "split_fingerprint": split_fp,
        "feature_names_sha256": {
            "X": sha256_text("\n".join(matrices["x_names"]) + "\n"),
            "Z": sha256_text("\n".join(matrices["z_names"]) + "\n"),
            "W": sha256_text("\n".join(matrices["w_names"]) + "\n"),
        },
        "preprocessing_parity": preprocessing_parity,
        "projection_parity": projection_parity,
        "projection_B_fingerprint": proj_stats["B_fingerprint"],
        "r08_mapping": {
            "mapping_fingerprint": matrices["r08_mapping_fingerprint"],
            "clinical_column_count": int(len(matrices["r08_clinical_columns"])),
            "clinical_columns": list(matrices["r08_clinical_columns"]),
            "other_column_count": int(matrices["r08_other_columns_count"]),
            "lambda_clinical": 0.5,
            "lambda_other": 1.0,
        },
        "inner_crossfit": {
            "offset_fingerprints": inner["offset_fingerprints"],
            "offset_distribution": inner["offset_distribution"],
            "inner_fold_assignment_sha256": inner["inner_fold_assignment_sha256"],
            "m19_inner_reference_parity": inner["m19_inner_reference_parity"],
        },
        "offset_permutation": {
            "seed": int(permutation["seed"]),
            "fingerprint": permutation["fingerprint"],
            "total_moved_rows": int(permutation["total_moved_rows"]),
            "total_fixed_point_rows": int(permutation["total_fixed_point_rows"]),
            "groups": permutation["groups"],
        },
        "pair_support": pair_support,
        "ab_norm_parity": ab_meta,
        "ranker_fits": ranker_fits,
        "ranker_predictions": {"raw": raw_pred_by_ranker, "normalized": norm_pred_by_ranker},
        "ensemble_predictions": ensemble_predictions,
        "ab_norm_by_sid": ab_by_sid,
        "surrogate_scale_diagnostics": {
            "rankers": surrogate_diag_rankers,
            "ensembles": surrogate_diag_ensembles,
        },
        "reference_parity": reference_parity,
        "all_checks_passed": True,
        "runtime_seconds": float(time.perf_counter() - t_start),
    }
    return store.save_fold(key, split_fp, payload)


def validate_cached_m21_2_fold(
    context: Any,
    checkpoint: Mapping[str, Any],
    key: tuple[int, int],
    *,
    config: Mapping[str, Any],
) -> None:
    meta = context.fold_index[key]
    if checkpoint.get("fold_key") != [int(key[0]), int(key[1])]:
        raise M21_2FoldError("Cached fold key mismatch")
    if checkpoint.get("all_checks_passed") is not True:
        raise M21_2FoldError("Cached fold all_checks_passed is not true")
    if int(checkpoint.get("outer_train_n", -1)) != len(meta["train_ids"]) or int(checkpoint.get("validation_n", -1)) != len(meta["val_ids"]):
        raise M21_2FoldError("Cached fold membership size mismatch")
    if checkpoint.get("outer_train_membership_sha256") != sha256_text("\n".join(meta["train_ids"]) + "\n"):
        raise M21_2FoldError("Cached fold outer-training membership hash mismatch")
    if checkpoint.get("validation_membership_sha256") != sha256_text("\n".join(meta["val_ids"]) + "\n"):
        raise M21_2FoldError("Cached fold validation membership hash mismatch")
    if checkpoint.get("reference_parity", {}).get("all_checks_passed") is not True:
        raise M21_2FoldError("Cached fold reference parity not passed")
    if set(checkpoint.get("ranker_fits", {})) != set(RANKER_IDS):
        raise M21_2FoldError("Cached fold ranker set mismatch")
    if set(checkpoint.get("ensemble_predictions", {})) != set(ENSEMBLE_IDS):
        raise M21_2FoldError("Cached fold ensemble set mismatch")
    n_val = len(meta["val_ids"])
    for rid in RANKER_IDS:
        for kind in ("raw", "normalized"):
            preds = checkpoint["ranker_predictions"][kind].get(rid)
            if preds is None or set(preds) != set(SCENARIO_ORDER_ALL):
                raise M21_2FoldError(f"Cached fold ranker predictions incomplete: {rid}:{kind}")
            for sid, vals in preds.items():
                arr = np.asarray(vals, dtype=float)
                if len(arr) != n_val or not bool(np.isfinite(arr).all()):
                    raise M21_2FoldError(f"Cached fold invalid prediction {rid}:{kind}:{sid}")
    for eid in ENSEMBLE_IDS:
        preds = checkpoint["ensemble_predictions"][eid]
        if set(preds) != set(SCENARIO_ORDER_ALL):
            raise M21_2FoldError(f"Cached fold ensemble predictions incomplete: {eid}")
        for sid, vals in preds.items():
            arr = np.asarray(vals, dtype=float)
            if len(arr) != n_val or not bool(np.isfinite(arr).all()):
                raise M21_2FoldError(f"Cached fold invalid ensemble prediction {eid}:{sid}")
    # Every fitted ranker must report convergence/gradient diagnostic.
    for rid in RANKER_IDS:
        fit = checkpoint["ranker_fits"][rid]
        if fit.get("optimizer_success") is not True or fit.get("convergence_status") != "converged":
            raise M21_2FoldError(f"Cached fold convergence failure {rid}")
        if float(fit.get("gradient_l2_norm", float("inf"))) > float(config["solver"]["gradient_l2_norm_max"]):
            raise M21_2FoldError(f"Cached fold gradient norm exceeds locked tolerance {rid}")

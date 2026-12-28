"""M25R.2 fixed four-arm M3 development campaign runner (CPU-only)."""

from __future__ import annotations

import hashlib
import json
import os
import platform
import resource
import sys
import time
from importlib import metadata as importlib_metadata
from pathlib import Path
from typing import Any, Mapping, Sequence

import numpy as np
import pandas as pd

from novartis_pfs.deployment.k01_parity import write_synthetic_inference_fixture
from novartis_pfs.deployment.k03_pipeline import (
    K03_COMPONENT_A_PARAMS,
    K03_COMPONENT_B_PARAMS,
    K03_COMPONENT_C_PARAMS,
    K03_LOCKED_OFFSET_DAYS,
)
from novartis_pfs.deployment.k05_pipeline import sha256_file
from novartis_pfs.features.m5_factory import build_m5_feature_dataset
from novartis_pfs.m14b.k03 import fit_component_a, fit_component_b
from novartis_pfs.m19.features import make_compact_preprocessor, make_transfer_preprocessor
from novartis_pfs.m21.categorical import RareCategoricalEncoder
from novartis_pfs.m21.common import StandardizedAppendedBlock
from novartis_pfs.m21_1.math_core import build_projection_transform
from novartis_pfs.m22.config import B02
from novartis_pfs.m22.features import assemble_candidate_raw, make_m22_preprocessor
from novartis_pfs.m22.toxicity import ToxicityRepresentationFactory, parse_toxicity_raw_main
from novartis_pfs.modeling.m6_models import fit_pairwise_ranking_linear
from novartis_pfs.modeling.m7_models import TrainingReferenceECDF
from novartis_pfs.modeling.types import SurvivalTargets
from novartis_pfs.validation.metric import fold_registry_concordance

from .analysis import build_all_reports
from .config import (
    ALL_SCENARIOS_DECLARED,
    ARM_IDS,
    BOOTSTRAP_CHUNK_SIZE,
    P0_ID,
    P1_ID,
    P2_ID,
    P3_ID,
    CPU_BLAS_THREADS,
    M25R2_CONFIG_PATH,
    M25R2_IMPLEMENTATION_VERSION,
    M25R2_MILESTONE,
    M25R2_PRIVATE_ARTIFACTS_ROOT,
    REPORT_SCHEMA_VERSION,
    SCIENTIFIC_CAMPAIGN_WALL_BUDGET_SECONDS,
    atomic_write_json,
    compact_canonical_json,
    compute_implementation_fingerprint,
    config_fingerprint,
    load_m25r2_config,
    sha256_text,
)
from .context import (
    M25R2Context,
    build_full_context,
    slice_frame_by_ids,
)
from .eligibility import (
    combine_n07_risk,
    prior_med_temporal_status,
)
from .protection import verify_protected_evidence
from .verification import run_synthetic_verification

K05_RANK_ABS_TOL = 1e-10
K05_RANK_REL_TOL = 1e-10
K05_PROJECTION_NEAR_THRESHOLDS = (0.95, 0.999, 0.9999)
K05_RARE_SUPPORT_MIN = 20
CHECKPOINT_SCHEMA = "m25r-2-fold-checkpoint-v1"


class M25R2CampaignError(RuntimeError):
    """Invalid/failed M25R.2 campaign contract or execution."""


def _peak_rss_kib() -> int:
    return int(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)


def _max_abs(a: Sequence[float] | np.ndarray, b: Sequence[float] | np.ndarray) -> float:
    aa = np.asarray(a, dtype=np.float64).reshape(-1)
    bb = np.asarray(b, dtype=np.float64).reshape(-1)
    if aa.shape != bb.shape:
        raise M25R2CampaignError("Array shape mismatch in comparison")
    if len(aa) == 0:
        return 0.0
    if not bool(np.isfinite(aa).all()) or not bool(np.isfinite(bb).all()):
        raise M25R2CampaignError("Non-finite values in comparison")
    return float(np.max(np.abs(aa - bb)))


def _sorted_ref_fingerprint(values: Sequence[float] | np.ndarray) -> str:
    arr = np.asarray(values, dtype=np.float64).reshape(-1)
    if not bool(np.isfinite(arr).all()):
        raise M25R2CampaignError("Non-finite training reference values")
    return hashlib.sha256(np.ascontiguousarray(np.sort(arr), dtype="<f8").tobytes()).hexdigest()


def _array_fingerprint(values: Sequence[float] | np.ndarray) -> str:
    arr = np.ascontiguousarray(np.asarray(values, dtype=np.float64))
    if not bool(np.isfinite(arr).all()):
        raise M25R2CampaignError("Non-finite array fingerprint input")
    return hashlib.sha256(arr.tobytes()).hexdigest()


def _xgb_fingerprint(model: Any) -> str:
    return hashlib.sha256(bytes(model.booster.save_raw(raw_format="json"))).hexdigest()


def _scenario_prediction_scores(context: M25R2Context, key: tuple[int, int], pred: np.ndarray) -> float:
    meta = context.fold_index[key]
    val_ids = list(meta["val_ids"])
    arr = np.asarray(pred, dtype=np.float64).reshape(-1)
    if len(arr) != len(val_ids) or not bool(np.isfinite(arr).all()):
        raise M25R2CampaignError(f"Invalid predictions for fold {key}")
    events = np.asarray([context.dev_target_lookup[p][0] for p in val_ids], dtype=int)
    times = np.asarray([context.dev_target_lookup[p][1] for p in val_ids], dtype=float)
    sc = fold_registry_concordance(times, arr, events)
    expected = meta["expected"]
    for field, actual in (("n_patients", sc.n), ("events", sc.events), ("censored", sc.censored), ("comparable_pairs", sc.comparable_pairs)):
        if int(actual) != int(expected[field]):
            raise M25R2CampaignError(f"Fold metric count mismatch {field} at {key}: {actual} vs {expected[field]}")
    return float(sc.c_index)


def _prior_med_subset_summary(prior_all: pd.DataFrame, ids: Sequence[str]) -> dict[str, Any]:
    subset = prior_all.loc[prior_all["USUBJID"].astype(str).isin(set(str(x) for x in ids))].copy(deep=True)
    status = prior_med_temporal_status(subset)
    counts = status["counts"]
    b = status["booleans"]
    p2_mask = (~b["eligible_completed"]) & b["linked_any_nonblank"]
    p3_mask = b["linked_any_nonblank"]
    return {
        "subset_patients": int(len(ids)),
        "prior_med_rows": int(len(subset)),
        "prior_med_patients": int(counts["patients"]),
        "eligibility_counts": {
            "future_start_rows": int(counts["future_start_rows"]),
            "future_end_rows": int(counts["future_end_rows"]),
            "blank_start_rows": int(counts["blank_start_rows"]),
            "blank_end_rows": int(counts["blank_end_rows"]),
            "end_before_start_rows": int(counts["end_before_start_rows"]),
            "eligible_completed_rows": int(counts["eligible_completed_rows"]),
            "ambiguous_timing_rows": int(counts["ambiguous_timing_rows"]),
            "unknown_end_with_response_rows": int(counts["unknown_end_with_response_rows"]),
            "unknown_end_with_reason_rows": int(counts["unknown_end_with_reason_rows"]),
            "unknown_start_with_response_or_reason_rows": int(counts["unknown_start_with_response_or_reason_rows"]),
        },
        "P2_masked_linked_rows": int(p2_mask.sum()),
        "P2_masked_linked_patients": int(subset.loc[p2_mask, "USUBJID"].astype(str).nunique()) if bool(p2_mask.any()) else 0,
        "P3_masked_linked_rows": int(p3_mask.sum()),
        "P3_masked_linked_patients": int(subset.loc[p3_mask, "USUBJID"].astype(str).nunique()) if bool(p3_mask.any()) else 0,
    }


def _frame_diff_summary(before: pd.DataFrame, after: pd.DataFrame) -> dict[str, Any]:
    if list(before.columns) != list(after.columns) or len(before) != len(after):
        raise M25R2CampaignError("Validation raw diff shape/column mismatch")
    changed_features: list[str] = []
    missing_changed_features: list[str] = []
    changed_cells = 0
    missing_changed_cells = 0
    changed_rows = np.zeros(len(before), dtype=bool)
    for col in before.columns:
        a = pd.to_numeric(before[col], errors="coerce").to_numpy(dtype=float)
        b = pd.to_numeric(after[col], errors="coerce").to_numpy(dtype=float)
        na = np.isnan(a)
        nb = np.isnan(b)
        miss_diff = na != nb
        val_diff = (~na & ~nb & (a != b)) | miss_diff
        if bool(miss_diff.any()):
            missing_changed_features.append(str(col))
            missing_changed_cells += int(miss_diff.sum())
        if bool(val_diff.any()):
            changed_features.append(str(col))
            changed_cells += int(val_diff.sum())
            changed_rows |= val_diff
    return {
        "changed_feature_count": len(changed_features),
        "changed_feature_names": changed_features,
        "changed_cell_count": int(changed_cells),
        "changed_validation_row_count": int(changed_rows.sum()),
        "missingness_changed_feature_count": len(missing_changed_features),
        "missingness_changed_feature_names": missing_changed_features,
        "missingness_changed_cell_count": int(missing_changed_cells),
    }


def _preproc_summary(pre: Any) -> dict[str, Any]:
    desc = pre.describe()
    return {
        "encoded_feature_names": list(desc["encoded_feature_names"]),
        "encoded_feature_count": int(len(desc["encoded_feature_names"])),
        "raw_features_dropped": dict(sorted(desc["raw_features_dropped"].items())),
        "raw_feature_dropped_count": int(len(desc["raw_features_dropped"])),
        "encoded_columns_dropped": dict(sorted(desc["encoded_columns_dropped"].items())),
        "encoded_columns_dropped_count": int(len(desc["encoded_columns_dropped"])),
        "missing_indicator_by_raw_feature": {k: v for k, v in sorted(desc["missing_indicator_by_raw_feature"].items()) if v is not None},
        "preprocessor_describe_sha256": sha256_text(compact_canonical_json(desc)),
    }


def compute_fold(
    context: M25R2Context,
    config: Mapping[str, Any],
    config_sha: str,
    fingerprint: str,
    impl_fp: Mapping[str, Any],
    key: tuple[int, int],
) -> dict[str, Any]:
    t0 = time.perf_counter()
    meta = context.fold_index[key]
    train_ids = list(meta["train_ids"])
    val_ids = list(meta["val_ids"])
    dev_ids = context.dev_ids
    if set(train_ids) & set(val_ids) or not set(train_ids).isdisjoint(context.confirm_ids) or not set(val_ids).isdisjoint(context.confirm_ids):
        raise M25R2CampaignError(f"Fold isolation violation at {key}")
    if not set(train_ids).issubset(set(dev_ids)) or not set(val_ids).issubset(set(dev_ids)):
        raise M25R2CampaignError(f"Fold ID outside development partition at {key}")
    targets = SurvivalTargets(
        event=np.asarray([context.dev_target_lookup[p][0] for p in train_ids], dtype=int),
        time=np.asarray([context.dev_target_lookup[p][1] for p in train_ids], dtype=float),
    )
    val_events = np.asarray([context.dev_target_lookup[p][0] for p in val_ids], dtype=int)
    if int(val_events.sum()) != int(meta["expected"]["events"]) or int((val_events == 0).sum()) != int(meta["expected"]["censored"]):
        raise M25R2CampaignError(f"Validation outcome counts mismatch at {key}")
    timing: dict[str, float] = {}

    # ---------------- A0: XGBoost AFT on compact 30 raw ----------------
    ta = time.perf_counter()
    compact_train = slice_frame_by_ids(context.compact_clean, train_ids, dev_ids)
    pre_a = make_compact_preprocessor(context.compact_blocks)
    pre_a.fit(compact_train)
    X_a_tr = pre_a.transform(compact_train).reset_index(drop=True)
    model_a = fit_component_a(X_a_tr, targets, prefix=f"M25R2_A_{key[0]}_{key[1]}")
    train_a_raw = np.asarray(model_a.predict(X_a_tr), dtype=np.float64).reshape(-1)
    if len(train_a_raw) != len(train_ids) or not bool(np.isfinite(train_a_raw).all()):
        raise M25R2CampaignError("A0 training raw invalid")
    norm_a = TrainingReferenceECDF.fit(train_a_raw)
    pre_a_desc = _preproc_summary(pre_a)
    model_a_fp = _xgb_fingerprint(model_a)
    ref_a_fp = _sorted_ref_fingerprint(train_a_raw)

    # ---------------- B2: XGBoost Cox on compact + burdens ----------------
    raw_main_train = context.raw_main_clean.set_index("USUBJID").loc[train_ids].reset_index()
    table_train = parse_toxicity_raw_main(raw_main_train, train_ids)
    tox_factory = ToxicityRepresentationFactory.fit(table_train, min_positive_support=10, alpha=2.0, svd_rank=2)
    blocks_train = tox_factory.compute_blocks(table_train)
    raw_b_train = assemble_candidate_raw(B02, compact_train, blocks_train)
    pre_b = make_m22_preprocessor(B02, list(raw_b_train.columns), context.compact_blocks)
    pre_b.fit(raw_b_train)
    X_b_tr = pre_b.transform(raw_b_train).reset_index(drop=True)
    model_b = fit_component_b(X_b_tr, targets, prefix=f"M25R2_B_{key[0]}_{key[1]}")
    train_b_raw = np.asarray(model_b.predict(X_b_tr), dtype=np.float64).reshape(-1)
    if len(train_b_raw) != len(train_ids) or not bool(np.isfinite(train_b_raw).all()):
        raise M25R2CampaignError("B2 training raw invalid")
    norm_b = TrainingReferenceECDF.fit(train_b_raw)
    pre_b_desc = _preproc_summary(pre_b)
    model_b_fp = _xgb_fingerprint(model_b)
    ref_b_fp = _sorted_ref_fingerprint(train_b_raw)
    raw_val_main = context.raw_main_clean.set_index("USUBJID").loc[val_ids].reset_index()
    table_val_clean = parse_toxicity_raw_main(raw_val_main, val_ids)
    blocks_val_clean = tox_factory.compute_blocks(table_val_clean)
    all_sids = ["clean"] + list(ALL_SCENARIOS_DECLARED)
    val_a_raw_by_sid: dict[str, list[float]] = {}
    val_a_norm_by_sid: dict[str, list[float]] = {}
    val_b_raw_by_sid: dict[str, list[float]] = {}
    val_b_norm_by_sid: dict[str, list[float]] = {}
    for sid in all_sids:
        compact_val = slice_frame_by_ids(context.compact_frames[sid], val_ids, dev_ids)
        X_va = pre_a.transform(compact_val).reset_index(drop=True)
        raw_a = np.asarray(model_a.predict(X_va), dtype=np.float64).reshape(-1)
        norm_a_val = np.asarray(norm_a.transform(raw_a), dtype=np.float64).reshape(-1)
        if len(raw_a) != len(val_ids) or not bool(np.isfinite(raw_a).all()) or not bool(np.isfinite(norm_a_val).all()):
            raise M25R2CampaignError(f"A0 validation raw invalid at {key}:{sid}")
        raw_b_va = assemble_candidate_raw(B02, compact_val, blocks_val_clean)
        X_b_va = pre_b.transform(raw_b_va).reset_index(drop=True)
        if sid == "S03_input_ablation":
            X_b_va = pre_b.ablate_acquisition_inputs(X_b_va).reset_index(drop=True)
        raw_b = np.asarray(model_b.predict(X_b_va), dtype=np.float64).reshape(-1)
        norm_b_val = np.asarray(norm_b.transform(raw_b), dtype=np.float64).reshape(-1)
        if len(raw_b) != len(val_ids) or not bool(np.isfinite(raw_b).all()) or not bool(np.isfinite(norm_b_val).all()):
            raise M25R2CampaignError(f"B2 validation raw invalid at {key}:{sid}")
        val_a_raw_by_sid[sid] = [float(x) for x in raw_a]
        val_a_norm_by_sid[sid] = [float(x) for x in norm_a_val]
        val_b_raw_by_sid[sid] = [float(x) for x in raw_b]
        val_b_norm_by_sid[sid] = [float(x) for x in norm_b_val]
    timing["A0_B2_seconds"] = float(time.perf_counter() - ta)

    shared_components = {
        "A": {
            "model_fingerprint": model_a_fp,
            "training_reference_fingerprint": ref_a_fp,
            "training_reference_size": int(len(train_a_raw)),
            "encoded_feature_count": int(X_a_tr.shape[1]),
            "encoded_feature_names_sha256": sha256_text(compact_canonical_json(list(X_a_tr.columns))),
            "preprocessor": pre_a_desc,
            "model_params": dict(K03_COMPONENT_A_PARAMS),
            "val_raw_by_scenario": val_a_raw_by_sid,
            "val_norm_by_scenario": val_a_norm_by_sid,
        },
        "B": {
            "model_fingerprint": model_b_fp,
            "training_reference_fingerprint": ref_b_fp,
            "training_reference_size": int(len(train_b_raw)),
            "encoded_feature_count": int(X_b_tr.shape[1]),
            "encoded_feature_names_sha256": sha256_text(compact_canonical_json(list(X_b_tr.columns))),
            "preprocessor": pre_b_desc,
            "toxicity_factory": tox_factory.metadata() if hasattr(tox_factory, "metadata") else {},
            "model_params": dict(K03_COMPONENT_B_PARAMS),
            "val_raw_by_scenario": val_b_raw_by_sid,
            "val_norm_by_scenario": val_b_norm_by_sid,
        },
    }

    # Categorical rare encoder/scaler fitted on clean outer-training only (no PriorMED).
    cat_train = slice_frame_by_ids(context.categorical_frame_clean, train_ids, dev_ids)
    rare_encoder = RareCategoricalEncoder(support_min=K05_RARE_SUPPORT_MIN).fit(cat_train)
    rare_train = rare_encoder.transform(cat_train)
    scaler = StandardizedAppendedBlock().fit(rare_train)
    Z_tr = scaler.transform(rare_train).reset_index(drop=True).to_numpy(dtype=np.float64)
    rare_fp = sha256_text(compact_canonical_json({
        "categories_by_field": rare_encoder.categories_by_field,
        "support_counts_by_field": rare_encoder.support_counts_by_field,
        "rare_support_counts_by_field": rare_encoder.rare_support_counts_by_field,
        "probabilities_by_field": rare_encoder.probabilities_by_field,
    }))
    scaler_fp = sha256_text(compact_canonical_json(scaler.state_dict()))

    # Prior/validation support summary.
    prior_all = context.sources.supplementary_sources["PriorMED"]
    support_summary = {
        "train": _prior_med_subset_summary(prior_all, train_ids),
        "validation": _prior_med_subset_summary(prior_all, val_ids),
    }

    # Per-fold raw validation frames by arm for diff diagnostics.
    raw_val_frames = {
        arm: {
            sid: slice_frame_by_ids(context.transfer_frames[arm][sid], val_ids, dev_ids)
            for sid in all_sids
        }
        for arm in ARM_IDS
    }
    arms_payload: dict[str, Any] = {}
    for arm in ARM_IDS:
        t_arm = time.perf_counter()
        raw_transfer_train = slice_frame_by_ids(context.transfer_frames[arm]["clean"], train_ids, dev_ids)
        raw_cols = list(raw_transfer_train.columns)
        pre_c = make_transfer_preprocessor(raw_cols, context.transfer_blocks)
        pre_c.fit(raw_transfer_train)
        X_c_tr = pre_c.transform(raw_transfer_train).reset_index(drop=True)
        X_tr_arr = X_c_tr.to_numpy(dtype=np.float64)
        if not bool(np.isfinite(X_tr_arr).all()) or X_tr_arr.shape[1] == 0:
            raise M25R2CampaignError(f"C7 training encoded matrix invalid at {key}:{arm}")
        projection, proj_stats = build_projection_transform(
            X_tr_arr, Z_tr,
            rank_abs_tol=K05_RANK_ABS_TOL, rank_rel_tol=K05_RANK_REL_TOL,
            near_thresholds=K05_PROJECTION_NEAR_THRESHOLDS,
        )
        B = np.asarray(projection.B, dtype=np.float64)
        x_names = [str(c) for c in X_c_tr.columns]
        design_names = x_names + [f"x_projected_geometry_{k:02d}" for k in range(B.shape[1])]
        D_tr = np.concatenate([X_tr_arr, X_tr_arr @ B], axis=1)
        if D_tr.shape[1] != len(design_names):
            raise M25R2CampaignError("C7 projected design dimension mismatch")
        model_c = fit_pairwise_ranking_linear(
            pd.DataFrame(D_tr, columns=design_names),
            targets,
            model_id=f"M25R2_C7_{arm}_{key[0]}_{key[1]}",
            config_id=f"M25R2_C7_{arm}_{key[0]}_{key[1]}",
            l2=float(K03_COMPONENT_C_PARAMS["l2"]),
            max_iter=int(K03_COMPONENT_C_PARAMS["max_iter"]),
        )
        coef = np.asarray(model_c.coef_.to_numpy(), dtype=np.float64).reshape(-1)
        if len(coef) != D_tr.shape[1] or not bool(np.isfinite(coef).all()):
            raise M25R2CampaignError(f"C7 coefficients invalid at {key}:{arm}")
        if model_c.diagnostics.get("convergence_status") != "converged":
            raise M25R2CampaignError(f"C7 ranker did not converge at {key}:{arm}")
        train_c_raw = D_tr @ coef
        if len(train_c_raw) != len(train_ids) or not bool(np.isfinite(train_c_raw).all()):
            raise M25R2CampaignError(f"C7 training raw invalid at {key}:{arm}")
        val_c_raw_by_sid: dict[str, list[float]] = {}
        for sid in all_sids:
            raw_val = raw_val_frames[arm][sid]
            X_c_va = pre_c.transform(raw_val).reset_index(drop=True)
            if tuple(X_c_va.columns) != tuple(x_names):
                raise M25R2CampaignError(f"C7 encoded schema mismatch at {key}:{arm}:{sid}")
            X_va_arr = X_c_va.to_numpy(dtype=np.float64)
            D_va = np.concatenate([X_va_arr, X_va_arr @ B], axis=1)
            c_raw = D_va @ coef
            if len(c_raw) != len(val_ids) or not bool(np.isfinite(c_raw).all()):
                raise M25R2CampaignError(f"C7 validation raw invalid at {key}:{arm}:{sid}")
            val_c_raw_by_sid[sid] = [float(x) for x in c_raw]
        pre_c_desc = _preproc_summary(pre_c)
        sc_clean = _scenario_prediction_scores(
            context, key,
            combine_n07_risk(
                np.asarray(val_a_norm_by_sid["clean"], dtype=float),
                np.asarray(val_b_norm_by_sid["clean"], dtype=float),
                np.asarray(val_c_raw_by_sid["clean"], dtype=float),
            ),
        )
        # Validation-feature diff vs P0 clean.
        if arm == P0_ID:
            raw_diff = {
                "changed_feature_count": 0,
                "changed_feature_names": [],
                "changed_cell_count": 0,
                "changed_validation_row_count": 0,
                "missingness_changed_feature_count": 0,
                "missingness_changed_feature_names": [],
                "missingness_changed_cell_count": 0,
            }
            encoded_added: list[str] = []
            encoded_removed: list[str] = []
            dropped_added: list[str] = []
            dropped_removed: list[str] = []
        else:
            raw_diff = _frame_diff_summary(raw_val_frames[P0_ID]["clean"], raw_val_frames[arm]["clean"])
            p0_desc = shared_components.get("_p0_pre") if False else None
            # P0 preprocessor summary stored after P0 arm; retrieve from arms_payload.
            if P0_ID in arms_payload:
                p0_pre = arms_payload[P0_ID]["preprocessor"]
                p0_names = set(p0_pre["encoded_feature_names"])
                p0_dropped = set(p0_pre["raw_features_dropped"])
            else:
                p0_names = set(pre_c_desc["encoded_feature_names"])
                p0_dropped = set(pre_c_desc["raw_features_dropped"])
            arm_names = set(pre_c_desc["encoded_feature_names"])
            arm_dropped = set(pre_c_desc["raw_features_dropped"])
            encoded_added = sorted(arm_names - p0_names)
            encoded_removed = sorted(p0_names - arm_names)
            dropped_added = sorted(arm_dropped - p0_dropped)
            dropped_removed = sorted(p0_dropped - arm_dropped)
        arm_rec = {
            "arm_id": arm,
            "policy_id": {
                P0_ID: "P0_HISTORICAL",
                P1_ID: "P1_EXPLICIT_FUTURE_GUARD",
                P2_ID: "P2_CONSERVATIVE_PROVENANCE",
                P3_ID: "P3_COMPLETE_LINKED_EXCLUSION",
            }[arm],
            "encoded_feature_count": int(pre_c_desc["encoded_feature_count"]),
            "encoded_feature_names": pre_c_desc["encoded_feature_names"],
            "encoded_feature_names_sha256": sha256_text(compact_canonical_json(pre_c_desc["encoded_feature_names"])),
            "encoded_columns_added_vs_P0": encoded_added,
            "encoded_columns_removed_vs_P0": encoded_removed,
            "raw_features_dropped_added_vs_P0": dropped_added,
            "raw_features_dropped_removed_vs_P0": dropped_removed,
            "preprocessor": pre_c_desc,
            "rare_encoder_fingerprint": rare_fp,
            "scaler_fingerprint": scaler_fp,
            "projection_B_shape": [int(v) for v in B.shape],
            "projection_stats": {
                k: proj_stats[k]
                for k in (
                    "rank_x", "rank_z", "rank_w", "rank_z_parallel", "rank_z_residual",
                    "B_shape", "B_max_abs_entry", "B_condition_number_retained",
                    "parallel_energy_fraction", "residual_energy_fraction", "orthogonality_abs_tol_pass",
                )
                if k in proj_stats
            },
            "projection_fingerprint": _array_fingerprint(B),
            "projection_B_max_abs_entry": float(np.max(np.abs(B))),
            "coefficient_fingerprint": _array_fingerprint(coef),
            "coefficient_l2_norm": float(np.linalg.norm(coef)),
            "coefficient_max_abs": float(np.max(np.abs(coef))),
            "model_fingerprint": _array_fingerprint(coef),
            "training_raw_C_sorted_fingerprint": _sorted_ref_fingerprint(train_c_raw),
            "training_raw_C_unsorted_fingerprint": _array_fingerprint(train_c_raw),
            "training_reference_size": int(len(train_c_raw)),
            "iterations": int(model_c.diagnostics.get("iterations", 0)),
            "optimizer_success": bool(model_c.diagnostics.get("optimizer_success", False)),
            "objective_value": float(model_c.diagnostics.get("objective_value", float("nan"))),
            "gradient_l2_norm": float(model_c.diagnostics.get("gradient_l2_norm", float("nan"))) if "gradient_l2_norm" in model_c.diagnostics else None,
            "convergence_status": str(model_c.diagnostics.get("convergence_status")),
            "clean_score": float(sc_clean),
            "val_raw_C_by_scenario": val_c_raw_by_sid,
            "validation_raw_feature_difference_vs_P0": raw_diff,
            "arm_runtime_seconds": float(time.perf_counter() - t_arm),
        }
        arms_payload[arm] = arm_rec
        if arm == P1_ID:
            p0 = arms_payload[P0_ID]
            raw_c_clean_diff = _max_abs(
                np.asarray(val_c_raw_by_sid["clean"]),
                np.asarray(p0["val_raw_C_by_scenario"]["clean"]),
            )
            final_p1_clean = combine_n07_risk(
                np.asarray(val_a_norm_by_sid["clean"]),
                np.asarray(val_b_norm_by_sid["clean"]),
                np.asarray(val_c_raw_by_sid["clean"]),
            )
            final_p0_clean = combine_n07_risk(
                np.asarray(val_a_norm_by_sid["clean"]),
                np.asarray(val_b_norm_by_sid["clean"]),
                np.asarray(p0["val_raw_C_by_scenario"]["clean"]),
            )
            final_diff_clean = _max_abs(final_p1_clean, final_p0_clean)
            rank_equal = bool(np.array_equal(pd.Series(final_p1_clean).rank(method="average").to_numpy(), pd.Series(final_p0_clean).rank(method="average").to_numpy()))
            # scenario-wide C and final max diffs
            max_c_scenarios = 0.0
            max_final_scenarios = 0.0
            for sid in all_sids:
                max_c_scenarios = max(max_c_scenarios, _max_abs(np.asarray(val_c_raw_by_sid[sid]), np.asarray(p0["val_raw_C_by_scenario"][sid])))
                f1 = combine_n07_risk(np.asarray(val_a_norm_by_sid[sid]), np.asarray(val_b_norm_by_sid[sid]), np.asarray(val_c_raw_by_sid[sid]))
                f0 = combine_n07_risk(np.asarray(val_a_norm_by_sid[sid]), np.asarray(val_b_norm_by_sid[sid]), np.asarray(p0["val_raw_C_by_scenario"][sid]))
                max_final_scenarios = max(max_final_scenarios, _max_abs(f1, f0))
            if max(final_diff_clean, max_final_scenarios) > 1e-12 or not rank_equal:
                raise M25R2CampaignError(f"P1 preservation failure at {key}: rawC={raw_c_clean_diff}, final={final_diff_clean}, allscen={max_final_scenarios}, ranks={rank_equal}")
            arm_rec["P1_preservation_checks"] = {
                "C_raw_clean_max_abs_diff_vs_P0": float(raw_c_clean_diff),
                "C_raw_all_scenarios_max_abs_diff_vs_P0": float(max_c_scenarios),
                "final_clean_max_abs_diff_vs_P0": float(final_diff_clean),
                "final_all_scenarios_max_abs_diff_vs_P0": float(max_final_scenarios),
                "final_clean_ranks_identical": bool(rank_equal),
                "historical_model_fingerprint_identical_to_P0": bool(arm_rec["model_fingerprint"] == p0["model_fingerprint"]),
                "tolerance_abs": 1e-12,
                "passed": True,
            }
            # Cumulative model/ref differences recorded per fold.
    # A/B identical across arms by construction; record explicit invariance.
    for arm in ARM_IDS:
        arms_payload[arm]["A0_B2_shared_invariant"] = True
        arms_payload[arm]["A0_B2_prediction_difference_max_abs_vs_P0"] = 0.0
    # P1 final reproduction target for clean score equals P0.
    if abs(arms_payload[P1_ID]["clean_score"] - arms_payload[P0_ID]["clean_score"]) > 1e-12:
        raise M25R2CampaignError(f"P1 clean score differs from P0 at {key}")
    payload = {
        "schema_version": CHECKPOINT_SCHEMA,
        "milestone": M25R2_MILESTONE,
        "status": "COMPLETE",
        "config_sha256": config_sha,
        "experiment_fingerprint": fingerprint,
        "implementation_version": M25R2_IMPLEMENTATION_VERSION,
        "implementation_combined_sha256": str(impl_fp["combined_sha256"]),
        "repeat_seed": int(key[0]),
        "repeat_index": int(meta["repeat_index"]),
        "outer_fold": int(key[1]),
        "split_fingerprint": str(meta["expected"]["fingerprint"]),
        "train_membership_sha256": sha256_text("\n".join(train_ids) + "\n"),
        "val_membership_sha256": sha256_text("\n".join(val_ids) + "\n"),
        "n_train": int(len(train_ids)),
        "n_validation": int(len(val_ids)),
        "n_validation_events": int(val_events.sum()),
        "n_validation_censored": int((val_events == 0).sum()),
        "targets_unchanged": True,
        "confirmation_ids_absent": True,
        "eligibility_support_summary": support_summary,
        "shared_components": shared_components,
        "arms": arms_payload,
        "timing_seconds": {**timing, "total_fold_seconds": float(time.perf_counter() - t0)},
        "peak_rss_kib": _peak_rss_kib(),
        "aggregate_only_no_patient_identifiers": True,
    }
    payload["checkpoint_sha256"] = sha256_text(compact_canonical_json(payload))
    return payload


class M25R2Store:
    def __init__(self, root: Path, config_sha: str, fingerprint: str, impl_fp: Mapping[str, Any]) -> None:
        self.root = root
        self.config_sha = config_sha
        self.fingerprint = fingerprint
        self.impl_sha = str(impl_fp["combined_sha256"])
        self.root.mkdir(parents=True, exist_ok=True)

    def fold_path(self, key: tuple[int, int]) -> Path:
        return self.root / f"fold_{key[0]}_{key[1]}.json"

    def load_fold(self, key: tuple[int, int], split_fp: str) -> dict[str, Any] | None:
        p = self.fold_path(key)
        if not p.is_file():
            return None
        payload = json.loads(p.read_text(encoding="utf-8"))
        checksum = payload.get("checkpoint_sha256")
        base = {k: v for k, v in payload.items() if k != "checkpoint_sha256"}
        if checksum != sha256_text(compact_canonical_json(base)):
            raise M25R2CampaignError(f"Checkpoint checksum mismatch: {p.name}")
        expected = {
            "schema_version": CHECKPOINT_SCHEMA,
            "config_sha256": self.config_sha,
            "experiment_fingerprint": self.fingerprint,
            "implementation_combined_sha256": self.impl_sha,
            "repeat_seed": int(key[0]),
            "outer_fold": int(key[1]),
            "split_fingerprint": split_fp,
        }
        for k, v in expected.items():
            if payload.get(k) != v:
                raise M25R2CampaignError(f"Checkpoint identity mismatch {k}: {p.name}")
        return payload

    def save_fold(self, key: tuple[int, int], split_fp: str, payload: Mapping[str, Any]) -> None:
        if payload.get("split_fingerprint") != split_fp:
            raise M25R2CampaignError("Checkpoint split fingerprint mismatch on save")
        out = self.fold_path(key)
        tmp = out.with_name(out.name + ".tmp")
        tmp.write_text(json.dumps(payload, indent=1, sort_keys=True, allow_nan=False) + "\n", encoding="utf-8")
        tmp.replace(out)


def _versions() -> dict[str, Any]:
    pkgs = {}
    for name in ("numpy", "pandas", "scipy", "xgboost", "xgboost-cpu", "lifelines", "pytest"):
        try:
            pkgs[name] = str(importlib_metadata.version(name))
        except Exception:
            pkgs[name] = None
    return {
        "python_version": platform.python_version(),
        "python_executable": sys.executable,
        "platform": platform.platform(),
        "distribution_versions": pkgs,
        "imported_module_versions": {
            "numpy": np.__version__,
            "pandas": pd.__version__,
            "scipy": __import__("scipy").__version__,
            "xgboost": __import__("xgboost").__version__,
        },
        "cpu_only": True,
        "gpu_used": False,
        "torch_tensorflow_used": False,
    }


def run_m25r2_campaign(
    *,
    repo_root: str | Path = ".",
    data_root: str | Path = "data",
    config_path: str | Path = M25R2_CONFIG_PATH,
    artifacts_root: str | Path = M25R2_PRIVATE_ARTIFACTS_ROOT,
) -> dict[str, Any]:
    campaign_start = time.perf_counter()
    root = Path(repo_root).resolve()
    cfg_file = Path(config_path) if Path(config_path).is_absolute() else root / config_path
    config, config_sha = load_m25r2_config(cfg_file)
    fingerprint = config_fingerprint(config_sha)
    impl_fp = compute_implementation_fingerprint(root)
    # Audit reference hash must match current audit report.
    audit_file = root / str(config["audit_reference"]["path"])
    if not audit_file.is_file() or sha256_file(audit_file) != config["audit_reference"]["sha256"]:
        raise M25R2CampaignError("M25R.2 audit reference missing or SHA-256 mismatch")
    # Pre-run protected historical check (new deliverables not yet required complete).
    pre_protected = verify_protected_evidence(root, include_new_deliverables=False)
    if pre_protected.get("status") != "PASS":
        raise M25R2CampaignError(f"Pre-run protected evidence check failed: {pre_protected.get('unauthorized_tracked_changes')}")
    # Context and features.
    t_ctx = time.perf_counter()
    context = build_full_context(root, data_root)
    context_seconds = float(time.perf_counter() - t_ctx)
    # Stage C synthetic verification before survival evaluation.
    t_syn = time.perf_counter()
    synthetic = run_synthetic_verification(root, data_root, context=context, write_report=True)
    synthetic_seconds = float(time.perf_counter() - t_syn)
    if synthetic.get("status") != "PASS" or synthetic.get("all_checks_passed") is not True:
        raise M25R2CampaignError("Stage C synthetic/adversarial verification failed before survival evaluation")
    # Checkpoints/fold loop with first fold probe (2027,0).
    store = M25R2Store(
        Path(artifacts_root) if Path(artifacts_root).is_absolute() else root / artifacts_root,
        config_sha, fingerprint, impl_fp,
    )
    keys = sorted(context.fold_index)
    probe_key = (2027, 0)
    ordered_keys = [probe_key] + [k for k in keys if k != probe_key]
    checkpoints: dict[tuple[int, int], dict[str, Any]] = {}
    fold_walls: dict[str, float] = {}
    fresh_folds = 0
    cached_folds = 0
    probe_record: dict[str, Any] | None = None
    for key in ordered_keys:
        elapsed = time.perf_counter() - campaign_start
        if elapsed > SCIENTIFIC_CAMPAIGN_WALL_BUDGET_SECONDS:
            raise M25R2CampaignError(f"Campaign wall budget exceeded at {elapsed:.1f}s before {key}")
        split_fp = str(context.fold_index[key]["expected"]["fingerprint"])
        t_fold = time.perf_counter()
        cached = store.load_fold(key, split_fp)
        if cached is not None:
            ckpt = cached
            fresh = False
            cached_folds += 1
        else:
            ckpt = compute_fold(context, config, config_sha, fingerprint, impl_fp, key)
            store.save_fold(key, split_fp, ckpt)
            fresh = True
            fresh_folds += 1
        wall = float(time.perf_counter() - t_fold)
        fold_walls[f"{key[0]}:{key[1]}"] = wall
        checkpoints[key] = ckpt
        if key == probe_key:
            probe_record = {
                "fold_key": [int(key[0]), int(key[1])],
                "fresh_fit": bool(fresh),
                "wall_seconds": wall,
                "peak_rss_kib": int(ckpt.get("peak_rss_kib", _peak_rss_kib())),
                "total_fold_seconds": float(ckpt.get("timing_seconds", {}).get("total_fold_seconds", wall)),
                "P0_clean_fold_score": float(ckpt["arms"][P0_ID]["clean_score"]),
                "P1_vs_P0_checks": dict(ckpt["arms"][P1_ID]["P1_preservation_checks"]),
            }
            # Compare probe fold score to accepted M23/K05 reference reconstruction if available.
            k05ref = root / "reports/k05_development_reference_reconstruction.json"
            if k05ref.is_file():
                ref_data = json.loads(k05ref.read_text(encoding="utf-8"))
                expected_fold = next((f["accepted_score"] for f in ref_data.get("folds", []) if f.get("fold_key") == "2027:0"), None)
                if expected_fold is not None:
                    probe_record["accepted_K05_2027_0_fold_score"] = float(expected_fold)
                    probe_record["probe_fold_score_abs_diff"] = abs(float(expected_fold) - float(ckpt["arms"][P0_ID]["clean_score"]))
                    if probe_record["probe_fold_score_abs_diff"] > 1e-12:
                        raise M25R2CampaignError(f"Probe fold P0 score mismatch vs accepted K05: {probe_record}")
        print(
            f"[M25R.2] fold {key[0]}:{key[1]} fresh={fresh} wall={wall:.2f}s "
            f"P0={ckpt['arms'][P0_ID]['clean_score']:.12f} P1={ckpt['arms'][P1_ID]['clean_score']:.12f} "
            f"P2={ckpt['arms'][P2_ID]['clean_score']:.12f} P3={ckpt['arms'][P3_ID]['clean_score']:.12f}",
            flush=True,
        )
    if probe_record is None:
        raise M25R2CampaignError("First fold probe missing")
    if set(checkpoints) != set(keys):
        raise M25R2CampaignError("Not all 15 folds completed")
    campaign_seconds_before_reports = float(time.perf_counter() - campaign_start)
    if campaign_seconds_before_reports > SCIENTIFIC_CAMPAIGN_WALL_BUDGET_SECONDS:
        raise M25R2CampaignError("Scientific campaign wall budget exceeded before report generation")
    t_rep = time.perf_counter()
    report_result = build_all_reports(
        context=context,
        config=config,
        config_sha=config_sha,
        fingerprint=fingerprint,
        impl_fp=impl_fp,
        checkpoints=checkpoints,
        synthetic=synthetic,
        synthetic_seconds=synthetic_seconds,
        context_seconds=context_seconds,
        probe_record=probe_record,
        fold_walls=fold_walls,
        fresh_folds=fresh_folds,
        cached_folds=cached_folds,
        campaign_seconds=float(time.perf_counter() - campaign_start),
        report_seconds=0.0,
        root=root,
    )
    report_seconds = float(time.perf_counter() - t_rep)
    runtime = report_result["runtime_report"]
    runtime["report_build_seconds"] = report_seconds
    runtime["campaign_total_seconds"] = float(time.perf_counter() - campaign_start)
    runtime["peak_rss_kib"] = _peak_rss_kib()
    runtime["versions"] = _versions()
    atomic_write_json(root / "reports/m25r_2_runtime_resources.json", runtime)
    protected = verify_protected_evidence(root, include_new_deliverables=True)
    atomic_write_json(root / "reports/m25r_2_protected_evidence.json", protected)
    return {
        "status": report_result["principal_status"],
        "config_sha256": config_sha,
        "experiment_fingerprint": fingerprint,
        "implementation_combined_sha256": impl_fp["combined_sha256"],
        "campaign_total_seconds": float(time.perf_counter() - campaign_start),
        "fresh_folds": fresh_folds,
        "cached_folds": cached_folds,
        "protected_status": protected.get("status"),
    }

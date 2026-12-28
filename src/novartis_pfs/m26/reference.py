"""Reference reconstruction for accepted REF_K03 and REF_K05_P3 across all scenarios."""

from __future__ import annotations

import hashlib
import json
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Mapping, Sequence

import numpy as np
import pandas as pd

from novartis_pfs.deployment.k03_pipeline import (
    K03_COMPONENT_A_PARAMS,
    K03_COMPONENT_B_PARAMS,
    K03_COMPONENT_C_PARAMS,
    K03_LOCKED_OFFSET_DAYS,
)
from novartis_pfs.m12c.stress import apply_m12c_stress
from novartis_pfs.m19.features import make_compact_preprocessor, make_transfer_preprocessor
from novartis_pfs.m21.categorical import RareCategoricalEncoder, build_categorical_field_frame
from novartis_pfs.m21.common import StandardizedAppendedBlock
from novartis_pfs.m21_1.math_core import build_projection_transform
from novartis_pfs.m22.config import B02
from novartis_pfs.m22.features import assemble_candidate_raw, make_m22_preprocessor
from novartis_pfs.m22.toxicity import ToxicityRepresentationFactory, parse_toxicity_raw_main
from novartis_pfs.m25r_2.config import (
    FROZEN_ROBUSTNESS_13 as R2_FROZEN_13,
    FROZEN_SCHEDULE_7 as R2_SCHEDULE_7,
    P0_ID,
    P3_ID,
    TEMPORAL_STRESSES_4 as R2_TEMPORAL_4,
)
from novartis_pfs.m25r_2.context import (
    build_compact_frame,
    build_historical_stress_inputs,
    build_policy_transfer_frame,
    load_development_base,
    raw_sources_for_scenario,
    slice_frame_by_ids,
)
from novartis_pfs.modeling.m6_models import fit_pairwise_ranking_linear, fit_xgboost_aft_model
from novartis_pfs.modeling.m7_models import TrainingReferenceECDF
from novartis_pfs.modeling.models import fit_xgboost_cox_model
from novartis_pfs.modeling.types import SurvivalTargets
from novartis_pfs.validation.metric import fold_registry_concordance

from .config import (
    ALL_SCENARIOS_30,
    COMPACT_RAW_COLUMNS,
    EXPECTED_K03_CLEAN_PRIMARY,
    EXPECTED_K03_MEAN_FROZEN,
    EXPECTED_K03_MEAN_SCHEDULE,
    EXPECTED_K03_WORST_FROZEN,
    EXPECTED_K03_WORST_SCHEDULE,
    EXPECTED_K05_P3_CLEAN_PRIMARY,
    FROZEN_ROBUSTNESS_13,
    FROZEN_SCHEDULE_7,
    M12C_FEATURE_BLOCK_6,
    M26_PRIVATE_ARTIFACTS_ROOT,
    TEMPORAL_STRESSES_4,
    atomic_write_json,
    canonical_json,
    compact_canonical_json,
    sha256_file,
    sha256_text,
)
from .store import array_fingerprint, sorted_reference_fingerprint

K05_RANK_ABS_TOL = 1e-10
K05_RANK_REL_TOL = 1e-10
K05_RARE_SUPPORT_MIN = 20
K05_PROJECTION_NEAR_THRESHOLDS = (0.95, 0.999, 0.9999)
REFERENCE_PREDICTION_TOLERANCE = 1e-9
REFERENCE_FOLD_SCORE_TOLERANCE = 1e-9


class M26ReferenceError(RuntimeError):
    """Reference reconstruction or accepted-evidence verification failure."""


@dataclass
class ReferenceContext:
    repo_root: Path
    data_root: Path
    dev_ids: list[str]
    confirm_ids: list[str]
    dev_target_lookup: dict[str, tuple[int, float]]
    fold_index: dict[tuple[int, int], dict[str, Any]]
    compact_frames: dict[str, pd.DataFrame]
    compact_blocks: dict[str, str]
    transfer_frames_p0: dict[str, pd.DataFrame]
    transfer_blocks_p0: dict[str, str]
    transfer_frames_p3: dict[str, pd.DataFrame]
    transfer_blocks_p3: dict[str, str]
    raw_main_by_scenario: dict[str, pd.DataFrame]
    scenario_sources: dict[str, Any]
    categorical_frame_clean: pd.DataFrame
    build_wall_seconds: float


def _xgb_fingerprint(model: Any) -> str:
    return hashlib.sha256(bytes(model.booster.save_raw(raw_format="json"))).hexdigest()


def build_reference_context(repo_root: str | Path = ".", data_root: str | Path = "data") -> ReferenceContext:
    t0 = time.perf_counter()
    root = Path(repo_root).resolve()
    base = load_development_base(root, data_root)
    data = base["data_root"]
    dev_ids = list(base["dev_ids"])
    confirm_ids = list(base["confirm_ids"])
    sources = base["sources"]
    raw_main_clean = base["raw_main_clean"]
    scenario_specs, schedule_defs, historical_inputs = build_historical_stress_inputs(root, sources, raw_main_clean)
    scenario_sources: dict[str, Any] = {"clean": sources}
    raw_main_by_scenario: dict[str, pd.DataFrame] = {"clean": raw_main_clean}
    for sid in FROZEN_ROBUSTNESS_13 + FROZEN_SCHEDULE_7:
        scenario_sources[sid] = historical_inputs[sid]["sources"]
        raw_main_by_scenario[sid] = historical_inputs[sid]["raw_main"]
    for sid in TEMPORAL_STRESSES_4:
        scenario_sources[sid] = raw_sources_for_scenario(sources, historical_inputs, sid)
        raw_main_by_scenario[sid] = raw_main_clean
    m12c_stress_meta: dict[str, Any] = {}
    for sid in M12C_FEATURE_BLOCK_6:
        stressed_sources, stressed_raw, meta = apply_m12c_stress(
            dev_sources=sources,
            raw_main_clean=raw_main_clean,
            scenario_id=sid,
            scenario_specs=scenario_specs,
            schedule_defs=schedule_defs,
        )
        scenario_sources[sid] = stressed_sources
        raw_main_by_scenario[sid] = stressed_raw
        m12c_stress_meta[sid] = meta
    if set(scenario_sources) != set(ALL_SCENARIOS_30 + ("clean",)):
        raise M26ReferenceError("M26 scenario source construction mismatch")

    compact_clean, compact_blocks = build_compact_frame(sources)
    if list(compact_clean.columns) != list(COMPACT_RAW_COLUMNS):
        raise M26ReferenceError("Compact 30-feature schema mismatch")
    compact_frames: dict[str, pd.DataFrame] = {"clean": compact_clean}
    for sid in ALL_SCENARIOS_30:
        frame, _ = build_compact_frame(scenario_sources[sid], expected_columns=list(compact_clean.columns))
        compact_frames[sid] = frame

    # Transfer raw frames for historical P0 (REF_K03 component C) and P3 (REF_K05_P3 component C7).
    p0_clean, blocks_p0, _ = build_policy_transfer_frame(sources, P0_ID, expected_columns=None)
    p3_clean, blocks_p3, _ = build_policy_transfer_frame(sources, P3_ID, expected_columns=None)
    if list(p0_clean.columns) != list(p3_clean.columns):
        raise M26ReferenceError("Transfer raw column schema differs between P0 and P3")
    transfer_frames_p0: dict[str, pd.DataFrame] = {"clean": p0_clean}
    transfer_frames_p3: dict[str, pd.DataFrame] = {"clean": p3_clean}
    cache_p0: dict[int, pd.DataFrame] = {id(sources): p0_clean}
    cache_p3: dict[int, pd.DataFrame] = {id(sources): p3_clean}
    p0_cols = list(p0_clean.columns)
    p3_cols = list(p3_clean.columns)
    for sid in ALL_SCENARIOS_30:
        src = scenario_sources[sid]
        if id(src) in cache_p0:
            f0 = cache_p0[id(src)]
            f3 = cache_p3[id(src)]
        else:
            f0, _, _ = build_policy_transfer_frame(src, P0_ID, expected_columns=p0_cols)
            f3, _, _ = build_policy_transfer_frame(src, P3_ID, expected_columns=p3_cols)
            cache_p0[id(src)] = f0
            cache_p3[id(src)] = f3
        transfer_frames_p0[sid] = f0
        transfer_frames_p3[sid] = f3

    categorical_clean = build_categorical_field_frame(raw_main_clean, dev_ids, ecog_table=base["ecog_dev"])
    elapsed = time.perf_counter() - t0
    return ReferenceContext(
        repo_root=root,
        data_root=data,
        dev_ids=dev_ids,
        confirm_ids=confirm_ids,
        dev_target_lookup=dict(base["dev_target_lookup"]),
        fold_index=dict(base["fold_index"]),
        compact_frames=compact_frames,
        compact_blocks=compact_blocks,
        transfer_frames_p0=transfer_frames_p0,
        transfer_blocks_p0=blocks_p0,
        transfer_frames_p3=transfer_frames_p3,
        transfer_blocks_p3=blocks_p3,
        raw_main_by_scenario=raw_main_by_scenario,
        scenario_sources=scenario_sources,
        categorical_frame_clean=categorical_clean,
        build_wall_seconds=float(elapsed),
    )


def _score_fold(context: ReferenceContext, key: tuple[int, int], pred: np.ndarray) -> float:
    meta = context.fold_index[key]
    val_ids = list(meta["val_ids"])
    arr = np.asarray(pred, dtype=np.float64).reshape(-1)
    if len(arr) != len(val_ids) or not bool(np.isfinite(arr).all()):
        raise M26ReferenceError(f"Invalid predictions at fold {key}")
    events = np.asarray([context.dev_target_lookup[p][0] for p in val_ids], dtype=int)
    times = np.asarray([context.dev_target_lookup[p][1] for p in val_ids], dtype=float)
    sc = fold_registry_concordance(times, arr, events)
    expected = meta["expected"]
    for field, actual in (("n_patients", sc.n), ("events", sc.events), ("censored", sc.censored), ("comparable_pairs", sc.comparable_pairs)):
        if int(actual) != int(expected[field]):
            raise M26ReferenceError(f"Fold count mismatch {field} at {key}: {actual} vs {expected[field]}")
    return float(sc.c_index)


def fit_and_predict_reference_fold(
    context: ReferenceContext,
    key: tuple[int, int],
    *,
    include_all_scenarios: bool = True,
) -> dict[str, Any]:
    """Fit accepted REF_K03 and REF_K05_P3 models on clean outer training.

    Validation predictions for clean and all 30 stress scenarios are produced
    from the same clean-fitted state (frozen preprocessing, models, ECDF
    training references, projection, coefficients).
    """
    meta = context.fold_index[key]
    train_ids = list(meta["train_ids"])
    val_ids = list(meta["val_ids"])
    if set(train_ids) & set(val_ids):
        raise M26ReferenceError(f"Fold train/validation overlap at {key}")
    targets = SurvivalTargets(
        event=np.asarray([context.dev_target_lookup[p][0] for p in train_ids], dtype=int),
        time=np.asarray([context.dev_target_lookup[p][1] for p in train_ids], dtype=float),
    )
    scenarios = ("clean",) + (tuple(ALL_SCENARIOS_30) if include_all_scenarios else tuple())
    f_meta: dict[str, Any] = {"fold": list(key), "scenarios": list(scenarios)}

    # Compact preprocessing + shared component A fixture.
    compact_train = slice_frame_by_ids(context.compact_frames["clean"], train_ids, context.dev_ids)
    pre_compact = make_compact_preprocessor(context.compact_blocks)
    pre_compact.fit(compact_train)
    X_compact_tr = pre_compact.transform(compact_train).reset_index(drop=True)
    if X_compact_tr.shape[0] != len(train_ids):
        raise M26ReferenceError("Compact preprocessing row mismatch")
    model_a = fit_xgboost_aft_model(
        X_compact_tr,
        targets,
        model_id="REF_K03_A",
        config_id="REF_K02_AFT_ECOG_CLEAN_fixed",
        params=dict(K03_COMPONENT_A_PARAMS),
        offset_days=K03_LOCKED_OFFSET_DAYS,
    )
    train_a_raw = np.asarray(model_a.predict(X_compact_tr), dtype=np.float64).reshape(-1)
    norm_a = TrainingReferenceECDF.fit(train_a_raw)
    f_meta["component_a"] = {
        "model_fingerprint": _xgb_fingerprint(model_a),
        "training_reference_fingerprint": sorted_reference_fingerprint(train_a_raw),
        "training_reference_size": int(len(train_a_raw)),
        "encoded_feature_count": int(X_compact_tr.shape[1]),
        "encoded_feature_names_sha256": sha256_text(compact_canonical_json(list(X_compact_tr.columns))),
    }

    # K03 component B (M7 XGBoost Cox on compact).
    model_b = fit_xgboost_cox_model(
        X_compact_tr,
        targets,
        model_id="M7_XGBCOX_ECOG_CLEAN",
        config_id="M7_XGBCOX_ECOG_CLEAN_fixed",
        params=dict(K03_COMPONENT_B_PARAMS),
    )
    train_b_raw = np.asarray(model_b.predict(X_compact_tr), dtype=np.float64).reshape(-1)
    norm_b_k03 = TrainingReferenceECDF.fit(train_b_raw)
    f_meta["k03_component_b"] = {
        "model_fingerprint": _xgb_fingerprint(model_b),
        "training_reference_fingerprint": sorted_reference_fingerprint(train_b_raw),
        "training_reference_size": int(len(train_b_raw)),
    }

    # K03 component C (M7 linear pairwise ranker on P0 transfer frame).
    transfer_train_p0 = slice_frame_by_ids(context.transfer_frames_p0["clean"], train_ids, context.dev_ids)
    pre_c_p0 = make_transfer_preprocessor(list(transfer_train_p0.columns), context.transfer_blocks_p0)
    pre_c_p0.fit(transfer_train_p0)
    X_p0_tr = pre_c_p0.transform(transfer_train_p0).reset_index(drop=True)
    model_c_k03 = fit_pairwise_ranking_linear(
        X_p0_tr,
        targets,
        model_id="M7_RANK_TRANSFER_CLEAN",
        config_id="M7_RANK_TRANSFER_CLEAN_fixed",
        l2=float(K03_COMPONENT_C_PARAMS["l2"]),
        max_iter=int(K03_COMPONENT_C_PARAMS["max_iter"]),
    )
    if model_c_k03.diagnostics.get("convergence_status") != "converged":
        raise M26ReferenceError("REF_K03 component C did not converge")
    train_c_k03_raw = np.asarray(model_c_k03.predict(X_p0_tr), dtype=np.float64).reshape(-1)
    norm_c_k03 = TrainingReferenceECDF.fit(train_c_k03_raw)
    f_meta["k03_component_c"] = {
        "model_fingerprint": sha256_text(compact_canonical_json([float(x) for x in model_c_k03.coef_.to_numpy()])),
        "training_reference_fingerprint": sorted_reference_fingerprint(train_c_k03_raw),
        "training_reference_size": int(len(train_c_k03_raw)),
        "encoded_feature_count": int(X_p0_tr.shape[1]),
    }

    # K05 P3 component B2 (M22 B02_BURDEN Cox on compact + toxicity burden).
    raw_main_train = slice_frame_by_ids(context.raw_main_by_scenario["clean"], train_ids, context.dev_ids)
    table_train = parse_toxicity_raw_main(raw_main_train, train_ids)
    tox_factory = ToxicityRepresentationFactory.fit(table_train, min_positive_support=10, alpha=2.0, svd_rank=2)
    blocks_train = tox_factory.compute_blocks(table_train)
    raw_b2_train = assemble_candidate_raw(B02, compact_train, blocks_train)
    pre_b2 = make_m22_preprocessor(B02, list(raw_b2_train.columns), context.compact_blocks)
    pre_b2.fit(raw_b2_train)
    X_b2_tr = pre_b2.transform(raw_b2_train).reset_index(drop=True)
    model_b2 = fit_xgboost_cox_model(
        X_b2_tr,
        targets,
        model_id="K05_B2_XGBCOX_BURDEN",
        config_id="K05_B2_XGBCOX_BURDEN_FIXED",
        params=dict(K03_COMPONENT_B_PARAMS),
    )
    train_b2_raw = np.asarray(model_b2.predict(X_b2_tr), dtype=np.float64).reshape(-1)
    norm_b2 = TrainingReferenceECDF.fit(train_b2_raw)
    f_meta["k05_b2"] = {
        "model_fingerprint": _xgb_fingerprint(model_b2),
        "training_reference_fingerprint": sorted_reference_fingerprint(train_b2_raw),
        "training_reference_size": int(len(train_b2_raw)),
        "encoded_feature_count": int(X_b2_tr.shape[1]),
    }

    # K05 P3 component C7 (M21.1 R07 projected geometry pairwise ranker on P3 transfer frame).
    transfer_train_p3 = slice_frame_by_ids(context.transfer_frames_p3["clean"], train_ids, context.dev_ids)
    pre_c_p3 = make_transfer_preprocessor(list(transfer_train_p3.columns), context.transfer_blocks_p3)
    pre_c_p3.fit(transfer_train_p3)
    X_p3_tr = pre_c_p3.transform(transfer_train_p3).reset_index(drop=True)
    X_p3_arr = X_p3_tr.to_numpy(dtype=np.float64)
    cat_train = slice_frame_by_ids(context.categorical_frame_clean, train_ids, context.dev_ids)
    rare_encoder = RareCategoricalEncoder(support_min=K05_RARE_SUPPORT_MIN).fit(cat_train)
    rare_train = rare_encoder.transform(cat_train)
    scaler = StandardizedAppendedBlock().fit(rare_train)
    Z_tr = scaler.transform(rare_train).reset_index(drop=True).to_numpy(dtype=np.float64)
    projection, proj_stats = build_projection_transform(
        X_p3_arr,
        Z_tr,
        rank_abs_tol=K05_RANK_ABS_TOL,
        rank_rel_tol=K05_RANK_REL_TOL,
        near_thresholds=K05_PROJECTION_NEAR_THRESHOLDS,
    )
    B = np.asarray(projection.B, dtype=np.float64)
    design_names = [str(c) for c in X_p3_tr.columns] + [f"x_projected_geometry_{j:02d}" for j in range(B.shape[1])]
    D_tr = np.concatenate([X_p3_arr, X_p3_arr @ B], axis=1)
    model_c7 = fit_pairwise_ranking_linear(
        pd.DataFrame(D_tr, columns=design_names),
        targets,
        model_id="K05_C7_P3_PROJECTED_RANK",
        config_id="K05_C7_P3_PROJECTED_RANK_FIXED",
        l2=float(K03_COMPONENT_C_PARAMS["l2"]),
        max_iter=int(K03_COMPONENT_C_PARAMS["max_iter"]),
    )
    if model_c7.diagnostics.get("convergence_status") != "converged":
        raise M26ReferenceError("REF_K05_P3 C7 did not converge")
    coef_c7 = np.asarray(model_c7.coef_.to_numpy(), dtype=np.float64).reshape(-1)
    train_c7_raw = D_tr @ coef_c7
    f_meta["k05_c7_p3"] = {
        "coefficient_fingerprint": array_fingerprint(coef_c7),
        "training_raw_unsorted_fingerprint": array_fingerprint(train_c7_raw),
        "training_reference_size": int(len(train_c7_raw)),
        "projection_fingerprint": array_fingerprint(B),
        "projection_shape": [int(B.shape[0]), int(B.shape[1])],
        "encoded_feature_count": int(X_p3_arr.shape[1]),
        "design_feature_count": int(D_tr.shape[1]),
        "projection_stats": {
            k: proj_stats[k]
            for k in (
                "rank_x", "rank_z", "rank_w", "rank_z_parallel", "rank_z_residual",
                "B_shape", "B_max_abs_entry", "B_condition_number_retained",
                "parallel_energy_fraction", "residual_energy_fraction", "orthogonality_abs_tol_pass",
            )
            if k in proj_stats
        },
    }

    ref_preds: dict[str, dict[str, list[float]]] = {"REF_K03": {}, "REF_K05_P3": {}}
    clean_fold_meta: dict[str, Any] = {}
    for sid in scenarios:
        compact_val = slice_frame_by_ids(context.compact_frames[sid], val_ids, context.dev_ids)
        X_compact_va = pre_compact.transform(compact_val).reset_index(drop=True)
        raw_a = np.asarray(model_a.predict(X_compact_va), dtype=np.float64).reshape(-1)
        a_norm = np.asarray(norm_a.transform(raw_a), dtype=np.float64).reshape(-1)
        raw_b = np.asarray(model_b.predict(X_compact_va), dtype=np.float64).reshape(-1)
        b_norm_k03 = np.asarray(norm_b_k03.transform(raw_b), dtype=np.float64).reshape(-1)
        transfer_val_p0 = slice_frame_by_ids(context.transfer_frames_p0[sid], val_ids, context.dev_ids)
        X_p0_va = pre_c_p0.transform(transfer_val_p0).reset_index(drop=True)
        if sid == "S03_input_ablation":
            X_p0_va = pre_c_p0.ablate_acquisition_inputs(X_p0_va).reset_index(drop=True)
        raw_c_k03 = np.asarray(model_c_k03.predict(X_p0_va), dtype=np.float64).reshape(-1)
        c_norm_k03 = np.asarray(norm_c_k03.transform(raw_c_k03), dtype=np.float64).reshape(-1)
        k03_pred = (a_norm + b_norm_k03 + c_norm_k03) / 3.0

        raw_main_va = slice_frame_by_ids(context.raw_main_by_scenario[sid], val_ids, context.dev_ids)
        table_va = parse_toxicity_raw_main(raw_main_va, val_ids)
        blocks_va = tox_factory.compute_blocks(table_va)
        raw_b2_va = assemble_candidate_raw(B02, compact_val, blocks_va)
        X_b2_va = pre_b2.transform(raw_b2_va).reset_index(drop=True)
        if sid == "S03_input_ablation":
            X_b2_va = pre_b2.ablate_acquisition_inputs(X_b2_va).reset_index(drop=True)
        raw_b2 = np.asarray(model_b2.predict(X_b2_va), dtype=np.float64).reshape(-1)
        b2_norm = np.asarray(norm_b2.transform(raw_b2), dtype=np.float64).reshape(-1)
        transfer_val_p3 = slice_frame_by_ids(context.transfer_frames_p3[sid], val_ids, context.dev_ids)
        X_p3_va = pre_c_p3.transform(transfer_val_p3).reset_index(drop=True)
        X_p3_va_arr = X_p3_va.to_numpy(dtype=np.float64)
        D_va = np.concatenate([X_p3_va_arr, X_p3_va_arr @ B], axis=1)
        raw_c7 = D_va @ coef_c7
        k05_pred = (a_norm + b2_norm + raw_c7) / 3.0
        for name, arr in (("REF_K03", k03_pred), ("REF_K05_P3", k05_pred)):
            if len(arr) != len(val_ids) or not bool(np.isfinite(arr).all()):
                raise M26ReferenceError(f"Non-finite reference prediction {name} {key} {sid}")
            ref_preds[name][sid] = [float(x) for x in arr]
        if sid == "clean":
            clean_fold_meta = {
                "row_count": int(len(val_ids)),
                "a_norm_min_max": [float(a_norm.min()), float(a_norm.max())],
                "k03_pred_min_max": [float(k03_pred.min()), float(k03_pred.max())],
                "k05_p3_pred_min_max": [float(k05_pred.min()), float(k05_pred.max())],
            }
    return {
        "repeat_seed": int(key[0]),
        "outer_fold": int(key[1]),
        "n_train": int(len(train_ids)),
        "n_validation": int(len(val_ids)),
        "predictions": ref_preds,
        "metadata": {**f_meta, "clean_val_summary": clean_fold_meta},
    }


def _load_accepted_fold_scores(root: Path) -> tuple[dict[tuple[int, int], float], dict[tuple[int, int], float]]:
    k03_path = root / "reports/k03_fixed_config_cv.json"
    m25_path = root / "reports/m25r_2_cv_results.json"
    if not k03_path.is_file() or not m25_path.is_file():
        raise M26ReferenceError("Accepted reference fold-score evidence missing")
    k03 = json.loads(k03_path.read_text(encoding="utf-8"))
    m25 = json.loads(m25_path.read_text(encoding="utf-8"))
    k03_scores: dict[tuple[int, int], float] = {}
    for f in k03["reproduced_ensemble"]["fold_results"]:
        k03_scores[(int(f["repeat_seed"]), int(f["outer_fold"]))] = float(f["c_index"])
    p3_scores: dict[tuple[int, int], float] = {}
    for fk, val in m25["clean_fold_scores"]["P3_COMPLETE_LINKED_EXCLUSION"].items():
        seed_s, fold_s = str(fk).split(":")
        p3_scores[(int(seed_s), int(fold_s))] = float(val)
    if len(k03_scores) != 15 or len(p3_scores) != 15:
        raise M26ReferenceError("Accepted reference fold evidence incomplete")
    return k03_scores, p3_scores


def _primary_from_fold_scores(context: ReferenceContext, scores: Mapping[tuple[int, int], float]) -> dict[str, Any]:
    per_repeat: dict[str, list[float]] = {}
    for key, val in sorted(scores.items()):
        per_repeat.setdefault(str(key[0]), []).append(float(val))
    repeat_means = {k: float(np.mean(v)) for k, v in sorted(per_repeat.items())}
    all_vals = np.asarray([scores[k] for k in sorted(scores)], dtype=float)
    return {
        "primary_c_index": float(np.mean(list(repeat_means.values()))),
        "repeat_means": repeat_means,
        "fold_count": int(len(scores)),
        "fold_sd_ddof1": float(np.std(all_vals, ddof=1)),
        "fold_min": float(all_vals.min()),
        "fold_max": float(all_vals.max()),
    }


def _pending_reference_cache_path(root: Path, config_sha: str, fingerprint: str) -> Path:
    return root / M26_PRIVATE_ARTIFACTS_ROOT / f"m26-{fingerprint[:16]}" / "reference_predictions.json"


def reconstruct_and_verify_references(
    context: ReferenceContext,
    *,
    repo_root: str | Path,
    config_sha: str,
    experiment_fingerprint: str,
    store_fold_payloads: Sequence[Mapping[str, Any]] | None = None,
) -> tuple[dict[str, Any], dict[str, dict[str, dict[str, np.ndarray]]]]:
    """Run all 15 reference folds, verify accepted evidence, and return predictions."""
    root = Path(repo_root).resolve()
    keys = sorted(context.fold_index)
    if len(keys) != 15:
        raise M26ReferenceError("Expected 15 frozen outer folds")
    k03_accepted, p3_accepted = _load_accepted_fold_scores(root)

    per_fold: dict[tuple[int, int], dict[str, Any]] = {}
    k03_scores: dict[tuple[int, int], float] = {}
    p3_scores: dict[tuple[int, int], float] = {}
    scenario_k03_scores: dict[str, dict[tuple[int, int], float]] = {sid: {} for sid in ALL_SCENARIOS_30}
    max_p3_stored_diff = 0.0
    max_k03_fold_diff = 0.0
    max_p3_fold_diff = 0.0
    stored_cache = {}
    m25_artifact_dir = root / "artifacts/m25r_2"
    for key in keys:
        t_fit = time.perf_counter()
        fold_payload = fit_and_predict_reference_fold(context, key, include_all_scenarios=True)
        elapsed = time.perf_counter() - t_fit
        per_fold[key] = fold_payload
        k03_pred = np.asarray(fold_payload["predictions"]["REF_K03"]["clean"], dtype=float)
        p3_pred = np.asarray(fold_payload["predictions"]["REF_K05_P3"]["clean"], dtype=float)
        sc_k03 = _score_fold(context, key, k03_pred)
        sc_p3 = _score_fold(context, key, p3_pred)
        k03_scores[key] = sc_k03
        p3_scores[key] = sc_p3
        max_k03_fold_diff = max(max_k03_fold_diff, abs(sc_k03 - k03_accepted[key]))
        max_p3_fold_diff = max(max_p3_fold_diff, abs(sc_p3 - p3_accepted[key]))
        for sid in ALL_SCENARIOS_30:
            scenario_k03_scores[sid][key] = _score_fold(
                context, key, np.asarray(fold_payload["predictions"]["REF_K03"][sid], dtype=float)
            )
        # Compare REF_K05_P3 predictions to accepted M25R.2 P3 checkpoint reconstruction.
        ck_path = m25_artifact_dir / f"fold_{key[0]}_{key[1]}.json"
        if ck_path.is_file():
            ck = json.loads(ck_path.read_text(encoding="utf-8"))
            if ck.get("schema_version") != "m25r-2-fold-checkpoint-v1":
                raise M26ReferenceError("Unexpected M25R.2 checkpoint schema")
            base_ck = {k: v for k, v in ck.items() if k != "checkpoint_sha256"}
            if sha256_text(compact_canonical_json(base_ck)) != ck.get("checkpoint_sha256"):
                raise M26ReferenceError(f"M25R.2 checkpoint checksum failure: {ck_path.name}")
            val_ids = list(context.fold_index[key]["val_ids"])
            if sha256_text("\n".join(val_ids) + "\n") != ck.get("val_membership_sha256"):
                raise M26ReferenceError(f"M25R.2 checkpoint validation membership mismatch: {ck_path.name}")
            shared = ck["shared_components"]
            p3_arm = ck["arms"]["P3_COMPLETE_LINKED_EXCLUSION"]
            stored_cache[key] = {
                "scenarios": sorted(shared["A"]["val_norm_by_scenario"].keys()),
                "c_pred": p3_arm["val_raw_C_by_scenario"],
            }
            for sid in shared["A"]["val_norm_by_scenario"].keys():
                a_st = np.asarray(shared["A"]["val_norm_by_scenario"][sid], dtype=float)
                b_st = np.asarray(shared["B"]["val_norm_by_scenario"][sid], dtype=float)
                c_st = np.asarray(p3_arm["val_raw_C_by_scenario"][sid], dtype=float)
                combined = (a_st + b_st + c_st) / 3.0
                ours = np.asarray(fold_payload["predictions"]["REF_K05_P3"][sid], dtype=float)
                diff = float(np.max(np.abs(combined - ours)))
                max_p3_stored_diff = max(max_p3_stored_diff, diff)
                if sid not in fold_payload["predictions"]["REF_K05_P3"]:
                    raise M26ReferenceError(f"Missing scenario prediction {sid} at {key}")
        fold_payload["fold_runtime_seconds"] = float(elapsed)

    k03_summary = _primary_from_fold_scores(context, k03_scores)
    p3_summary = _primary_from_fold_scores(context, p3_scores)
    k03_clean_diff = abs(float(k03_summary["primary_c_index"]) - EXPECTED_K03_CLEAN_PRIMARY)
    p3_clean_diff = abs(float(p3_summary["primary_c_index"]) - EXPECTED_K05_P3_CLEAN_PRIMARY)

    scenario_primaries_k03 = {}
    for sid in ALL_SCENARIOS_30:
        scenario_primaries_k03[sid] = _primary_from_fold_scores(context, scenario_k03_scores[sid])["primary_c_index"]
    frozen_scores = [scenario_primaries_k03[s] for s in FROZEN_ROBUSTNESS_13]
    schedule_scores = [scenario_primaries_k03[s] for s in FROZEN_SCHEDULE_7]
    worst_frozen_sid = min(FROZEN_ROBUSTNESS_13, key=lambda s: (scenario_primaries_k03[s], s))
    worst_schedule_sid = min(FROZEN_SCHEDULE_7, key=lambda s: (scenario_primaries_k03[s], s))
    worst_frozen_val = float(scenario_primaries_k03[worst_frozen_sid])
    mean_frozen_val = float(np.mean(frozen_scores))
    worst_schedule_val = float(scenario_primaries_k03[worst_schedule_sid])
    mean_schedule_val = float(np.mean(schedule_scores))
    robust_checks = {
        "worst_frozen_abs_diff": abs(worst_frozen_val - EXPECTED_K03_WORST_FROZEN),
        "mean_frozen_abs_diff": abs(mean_frozen_val - EXPECTED_K03_MEAN_FROZEN),
        "worst_schedule_abs_diff": abs(worst_schedule_val - EXPECTED_K03_WORST_SCHEDULE),
        "mean_schedule_abs_diff": abs(mean_schedule_val - EXPECTED_K03_MEAN_SCHEDULE),
        "worst_frozen_scenario": worst_frozen_sid,
        "worst_schedule_scenario": worst_schedule_sid,
    }
    rounded_tol = 1e-9
    passed = bool(
        k03_clean_diff <= 1e-12
        and p3_clean_diff <= REFERENCE_PREDICTION_TOLERANCE
        and max_k03_fold_diff <= 1e-12
        and max_p3_fold_diff <= REFERENCE_FOLD_SCORE_TOLERANCE
        and max_p3_stored_diff <= REFERENCE_PREDICTION_TOLERANCE
        and all(v <= rounded_tol for k, v in robust_checks.items() if k.endswith("_abs_diff"))
    )
    report = {
        "schema_version": "m26-reference-verification-v1",
        "milestone": "M26",
        "date": "2026-12-28",
        "config_sha256": config_sha,
        "experiment_fingerprint": experiment_fingerprint,
        "aggregate_only_no_patient_identifiers": True,
        "context_build_wall_seconds": float(context.build_wall_seconds),
        "reference_fold_total_seconds": float(sum(v["fold_runtime_seconds"] for v in per_fold.values())),
        "verified_reconstructions": {
            "REF_K03": {
                "expected_clean_primary": EXPECTED_K03_CLEAN_PRIMARY,
                "reconstructed_clean_primary": float(k03_summary["primary_c_index"]),
                "abs_diff": float(k03_clean_diff),
                "repeat_means": k03_summary["repeat_means"],
                "fold_scores": {f"{k[0]}:{k[1]}": float(v) for k, v in sorted(k03_scores.items())},
                "max_abs_fold_score_diff_vs_accepted": float(max_k03_fold_diff),
                "worst_frozen_scenario": worst_frozen_sid,
                "worst_frozen_primary": worst_frozen_val,
                "mean_frozen_primary": mean_frozen_val,
                "worst_schedule_scenario": worst_schedule_sid,
                "worst_schedule_primary": worst_schedule_val,
                "mean_schedule_primary": mean_schedule_val,
                "robustness_expected_abs_diffs": robust_checks,
                "scenario_primaries_all_30": scenario_primaries_k03,
                "tolerances": {"clean_primary": 1e-12, "fold_scores": 1e-12, "rounded_robustness": 1e-9},
            },
            "REF_K05_P3": {
                "expected_clean_primary": EXPECTED_K05_P3_CLEAN_PRIMARY,
                "reconstructed_clean_primary": float(p3_summary["primary_c_index"]),
                "abs_diff": float(p3_clean_diff),
                "repeat_means": p3_summary["repeat_means"],
                "fold_scores": {f"{k[0]}:{k[1]}": float(v) for k, v in sorted(p3_scores.items())},
                "max_abs_fold_score_diff_vs_accepted": float(max_p3_fold_diff),
                "max_abs_prediction_diff_vs_M25R2_artifacts_24_scenarios": float(max_p3_stored_diff),
                "m25r2_artifact_folds_compared": int(len(stored_cache)),
                "m25r2_scenarios_per_fold_compared": int(min((len(v["scenarios"]) for v in stored_cache.values()), default=0)),
                "tolerances": {"clean_primary": REFERENCE_PREDICTION_TOLERANCE, "fold_scores": REFERENCE_FOLD_SCORE_TOLERANCE, "predictions_vs_m25r2_artifacts": REFERENCE_PREDICTION_TOLERANCE},
            },
        },
        "component_metadata_summary": {
            "all_folds_fitted": int(len(per_fold)),
            "component_a_model_fingerprints": [per_fold[k]["metadata"]["component_a"]["model_fingerprint"] for k in keys],
            "component_k03_c_training_reference_fingerprints": [per_fold[k]["metadata"]["k03_component_c"]["training_reference_fingerprint"] for k in keys],
            "component_k05_c7_coefficient_fingerprints": [per_fold[k]["metadata"]["k05_c7_p3"]["coefficient_fingerprint"] for k in keys],
        },
        "per_fold_runtime_seconds": {f"{k[0]}:{k[1]}": float(per_fold[k]["fold_runtime_seconds"]) for k in keys},
        "all_checks_passed": bool(passed),
        "status": "PASS" if passed else "FAIL",
    }
    # Write private reference cache for possible deterministic reuse/resume.
    cache_path = _pending_reference_cache_path(root, config_sha, experiment_fingerprint)
    cache_payload = {
        "schema_version": "m26-reference-predictions-cache-v1",
        "config_sha256": config_sha,
        "experiment_fingerprint": experiment_fingerprint,
        "folds": {},
    }
    for key in keys:
        cache_payload["folds"][f"{key[0]}:{key[1]}"] = {
            ref: per_fold[key]["predictions"][ref] for ref in ("REF_K03", "REF_K05_P3")
        }
    cache_payload["cache_sha256"] = sha256_text(compact_canonical_json(cache_payload))
    cache_path.parent.mkdir(parents=True, exist_ok=True)
    cache_path.write_text(canonical_json(cache_payload), encoding="utf-8")

    # Compact return structure: fold -> ref -> scenario -> np.ndarray.
    predictions: dict[str, dict[str, dict[str, np.ndarray]]] = {}
    for key in keys:
        fold_key = f"{key[0]}:{key[1]}"
        predictions[fold_key] = {
            ref: {sid: np.asarray(per_fold[key]["predictions"][ref][sid], dtype=np.float64) for sid in ("clean",) + tuple(ALL_SCENARIOS_30)}
            for ref in ("REF_K03", "REF_K05_P3")
        }
    return report, predictions

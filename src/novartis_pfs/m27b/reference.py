"""Frozen M27B development context and exact REF_K05_P3 reconstruction."""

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
    K03_COMPONENT_A_PARAMS, K03_COMPONENT_B_PARAMS, K03_COMPONENT_C_PARAMS,
    K03_LOCKED_OFFSET_DAYS,
)
from novartis_pfs.features.factory import LONGITUDINAL_COLUMNS
from novartis_pfs.features.m5_factory import M5FeatureSources
from novartis_pfs.m12c.stress import M12CStressError
from novartis_pfs.m19.features import make_compact_preprocessor, make_transfer_preprocessor
from novartis_pfs.m21.categorical import (
    RareCategoricalEncoder, build_categorical_field_frame,
)
from novartis_pfs.m21.common import StandardizedAppendedBlock
from novartis_pfs.m21_1.math_core import build_projection_transform
from novartis_pfs.m22.config import B02
from novartis_pfs.m22.features import assemble_candidate_raw, make_m22_preprocessor
from novartis_pfs.m22.toxicity import ToxicityRepresentationFactory, parse_toxicity_raw_main
from novartis_pfs.m25r_2.config import P3_ID
from novartis_pfs.m25r_2.context import (
    build_compact_frame, build_policy_transfer_frame, load_development_base,
    slice_frame_by_ids,
)
from novartis_pfs.modeling.m6_models import fit_pairwise_ranking_linear, fit_xgboost_aft_model
from novartis_pfs.modeling.m7_models import TrainingReferenceECDF
from novartis_pfs.modeling.models import fit_xgboost_cox_model
from novartis_pfs.modeling.types import SurvivalTargets
from novartis_pfs.validation.metric import fold_registry_concordance

from .config import (
    DEV_CENSORED, DEV_EVENTS, DEV_MEMBERSHIP_SHA256, DEV_N, ECOG_NOISE_SEED,
    EXPECTED_REF_K05_P3_CLEAN_PRIMARY, M27B_CONFIG_FILE_SHA256,
    M3_CONFIG_SHA256, M3_FOLD_MANIFEST_SHA256, M3_ROBUSTNESS_PROTOCOL_SHA256,
    REF_FOLD_SCORE_ABS_TOL, REF_PREDICTION_ABS_TOL, REF_PRIMARY_ABS_TOL,
    STRESS_LEVELS, STRESS_THINNING_SEED, compact_canonical_json, sha256_file,
    sha256_text,
)
from .ecog import (
    build_arm_raw_values, build_contrast_frame, empty_ecog_table,
    generate_noise_map, thin_ecog_table_dev,
)
from .store import array_fingerprint, sorted_reference_fingerprint

K05_RANK_ABS_TOL = 1e-10
K05_RANK_REL_TOL = 1e-10
K05_RARE_SUPPORT_MIN = 20
K05_PROJECTION_NEAR_THRESHOLDS = (0.95, 0.999, 0.9999)


class M27BReferenceError(RuntimeError):
    """Reference context construction, reconstruction or verification failure."""


@dataclass
class M27BContext:
    repo_root: Path
    data_root: Path
    bundle: Any
    contract: Any
    dev_ids: list[str]
    confirm_ids: list[str]
    dev_target_lookup: dict[str, tuple[int, float]]
    dev_target_strata: list[str]
    dev_target_events: np.ndarray
    dev_target_times: np.ndarray
    fold_index: dict[tuple[int, int], dict[str, Any]]
    sources: M5FeatureSources
    raw_main_clean: pd.DataFrame
    ecog_dev_clean: pd.DataFrame
    compact_blocks: dict[str, str]
    transfer_blocks_p3: dict[str, str]
    frames: dict[str, dict[str, pd.DataFrame]]
    contrast_frames: dict[str, pd.DataFrame]
    arm_raw_values: dict[str, dict[str, np.ndarray]]
    contrast_parse_stats: dict[str, dict[str, Any]]
    stress_meta: dict[str, dict[str, Any]]
    noise_map: dict[str, float]
    noise_fingerprint: str
    build_wall_seconds: float


def _verify_frozen_files(root: Path) -> None:
    from .config import M3_CONFIG_PATH, M3_FOLD_MANIFEST_PATH, M3_ROBUSTNESS_PROTOCOL_PATH
    for rel, exp in (
        (M3_CONFIG_PATH, M3_CONFIG_SHA256),
        (M3_FOLD_MANIFEST_PATH, M3_FOLD_MANIFEST_SHA256),
        (M3_ROBUSTNESS_PROTOCOL_PATH, M3_ROBUSTNESS_PROTOCOL_SHA256),
    ):
        p = root / rel
        if not p.is_file() or sha256_file(p) != exp:
            raise M27BReferenceError(f"Frozen M3 file missing or SHA-256 mismatch: {rel}")


def _copy_sources_with_ecog(sources: M5FeatureSources, ecog_table: pd.DataFrame) -> M5FeatureSources:
    supp = {k: v.copy(deep=True) for k, v in sources.supplementary_sources.items()}
    legacy = {k: v.copy(deep=True) for k, v in sources.m4_legacy_supplementary_sources.items()}
    supp["ECOG"] = ecog_table.copy(deep=True).reset_index(drop=True)
    leg_cols = list(LONGITUDINAL_COLUMNS["ECOG"])
    missing = [c for c in leg_cols if c not in supp["ECOG"].columns]
    if missing:
        raise M27BReferenceError(f"ECOG table missing legacy columns: {missing}")
    legacy["ECOG"] = supp["ECOG"].loc[:, leg_cols].copy(deep=True)
    return M5FeatureSources(
        main_source=sources.main_source.copy(deep=True),
        supplementary_sources=supp,
        targets=sources.targets,
        alignment=sources.alignment,
        metadata=sources.metadata,
        m4_legacy_supplementary_sources=legacy,
    )


def build_m27b_context(repo_root: str | Path = ".", data_root: str | Path = "data") -> M27BContext:
    t0 = time.perf_counter()
    root = Path(repo_root).resolve()
    _verify_frozen_files(root)
    base = load_development_base(root, data_root)
    dev_ids = list(base["dev_ids"])
    confirm_ids = list(base["confirm_ids"])
    if len(dev_ids) != DEV_N or sha256_text("\n".join(dev_ids) + "\n") != DEV_MEMBERSHIP_SHA256:
        raise M27BReferenceError("Frozen development partition membership mismatch")
    if len(confirm_ids) != 172 or set(dev_ids) & set(confirm_ids):
        raise M27BReferenceError("Frozen confirmation/development isolation mismatch")
    events = np.asarray(base["target_events"], dtype=int)
    times = np.asarray(base["target_times"], dtype=float)
    if int(events.sum()) != DEV_EVENTS or int((events == 0).sum()) != DEV_CENSORED:
        raise M27BReferenceError("Development event/censoring counts mismatch")
    raw_main_clean = base["raw_main_clean"].copy(deep=True).reset_index(drop=True)
    ecog_clean = base["ecog_dev"].copy(deep=True).reset_index(drop=True)
    for col in ("USUBJID", "ECOGDAY", "ECOG"):
        if col not in ecog_clean.columns:
            raise M27BReferenceError(f"Development ECOG table missing column: {col}")

    # Clean reference frames (exactly accepted M26/M25R.2 construction).
    compact_clean, compact_blocks = build_compact_frame(base["sources"])
    transfer_clean, transfer_blocks_p3, _meta = build_policy_transfer_frame(base["sources"], P3_ID)
    if list(compact_clean.columns) != list(build_compact_frame(base["sources"])[0].columns):
        raise M27BReferenceError("Compact frame determinism mismatch")
    categorical_clean = build_categorical_field_frame(
        raw_main_clean, dev_ids, ecog_table=ecog_clean
    )
    frames: dict[str, dict[str, pd.DataFrame]] = {
        "clean": {
            "compact": compact_clean.reset_index(drop=True),
            "transfer_p3": transfer_clean.reset_index(drop=True),
            "categorical": categorical_clean.reset_index(drop=True),
        }
    }
    contrast_frames: dict[str, pd.DataFrame] = {}
    parse_stats: dict[str, dict[str, Any]] = {}
    stress_meta: dict[str, dict[str, Any]] = {}
    contrast_frames["clean"], parse_stats["clean"] = build_contrast_frame(ecog_clean, dev_ids)
    stress_meta["clean"] = {"level": "clean", "outcomes_unchanged": True, "operator": "none"}

    # Seed-3101 geometry applied exclusively to ECOG patient-local table.
    for sid, pct in (("S_ECOG_75pct", 75), ("S_ECOG_50pct", 50)):
        stressed_ecog, meta = thin_ecog_table_dev(
            ecog_clean, retention_percent=pct, seed=STRESS_THINNING_SEED
        )
        stressed_sources = _copy_sources_with_ecog(base["sources"], stressed_ecog)
        c_frame, _ = build_compact_frame(stressed_sources, expected_columns=list(compact_clean.columns))
        t_frame, _, _ = build_policy_transfer_frame(
            stressed_sources, P3_ID, expected_columns=list(transfer_clean.columns)
        )
        cat_frame = build_categorical_field_frame(raw_main_clean, dev_ids, ecog_table=stressed_ecog)
        frames[sid] = {
            "compact": c_frame.reset_index(drop=True),
            "transfer_p3": t_frame.reset_index(drop=True),
            "categorical": cat_frame.reset_index(drop=True),
        }
        contrast_frames[sid], parse_stats[sid] = build_contrast_frame(stressed_ecog, dev_ids)
        stress_meta[sid] = {**meta, "level": sid, "outcomes_unchanged": True, "main_table_unchanged": True}
    dropped_ecog, dropout_meta = empty_ecog_table(ecog_clean)
    dropped_sources = _copy_sources_with_ecog(base["sources"], dropped_ecog)
    c_frame, _ = build_compact_frame(dropped_sources, expected_columns=list(compact_clean.columns))
    t_frame, _, _ = build_policy_transfer_frame(
        dropped_sources, P3_ID, expected_columns=list(transfer_clean.columns)
    )
    cat_frame = build_categorical_field_frame(raw_main_clean, dev_ids, ecog_table=dropped_ecog)
    frames["S_ECOG_DROPOUT"] = {
        "compact": c_frame.reset_index(drop=True),
        "transfer_p3": t_frame.reset_index(drop=True),
        "categorical": cat_frame.reset_index(drop=True),
    }
    contrast_frames["S_ECOG_DROPOUT"], parse_stats["S_ECOG_DROPOUT"] = build_contrast_frame(dropped_ecog, dev_ids)
    stress_meta["S_ECOG_DROPOUT"] = {**dropout_meta, "level": "S_ECOG_DROPOUT", "outcomes_unchanged": True, "main_table_unchanged": True}

    # Pre-generated noise map by canonical sorted patient index only; no outcome use.
    noise_map = generate_noise_map(sorted(dev_ids), seed=ECOG_NOISE_SEED)
    noise_arr = np.asarray([noise_map[p] for p in dev_ids], dtype=np.float64)
    noise_fp = array_fingerprint(noise_arr)
    arm_raw_values: dict[str, dict[str, np.ndarray]] = {}
    for sid in STRESS_LEVELS:
        arm_raw_values[sid] = build_arm_raw_values(contrast_frames[sid], noise_map)

    fold_index: dict[tuple[int, int], dict[str, Any]] = {}
    for repeat in sorted(base["bundle"].repeats, key=lambda r: int(r.repeat_index)):
        for fold in sorted(repeat.folds, key=lambda f: int(f.outer_fold)):
            key = (int(repeat.repeat_seed), int(fold.outer_fold))
            train_ids = sorted(str(v) for v in fold.training_ids)
            val_ids = sorted(str(v) for v in fold.validation_ids)
            if set(train_ids) & set(val_ids) or not set(train_ids).isdisjoint(confirm_ids) or not set(val_ids).isdisjoint(confirm_ids):
                raise M27BReferenceError(f"Fold isolation failure at {key}")
            fold_index[key] = {
                "repeat_index": int(repeat.repeat_index),
                "repeat_seed": int(repeat.repeat_seed),
                "outer_fold": int(fold.outer_fold),
                "train_ids": train_ids,
                "val_ids": val_ids,
                "expected": base["contract"].expected_folds[key],
            }
    if len(fold_index) != 15:
        raise M27BReferenceError("Expected 15 frozen outer folds")
    elapsed = time.perf_counter() - t0
    return M27BContext(
        repo_root=root,
        data_root=Path(data_root) if Path(data_root).is_absolute() else root / data_root,
        bundle=base["bundle"],
        contract=base["contract"],
        dev_ids=dev_ids,
        confirm_ids=confirm_ids,
        dev_target_lookup=dict(base["dev_target_lookup"]),
        dev_target_strata=list(base["target_strata"]),
        dev_target_events=events,
        dev_target_times=times,
        fold_index=fold_index,
        sources=base["sources"],
        raw_main_clean=raw_main_clean,
        ecog_dev_clean=ecog_clean,
        compact_blocks={str(k): str(v) for k, v in compact_blocks.items()},
        transfer_blocks_p3={str(k): str(v) for k, v in transfer_blocks_p3.items()},
        frames=frames,
        contrast_frames=contrast_frames,
        arm_raw_values=arm_raw_values,
        contrast_parse_stats=parse_stats,
        stress_meta=stress_meta,
        noise_map=noise_map,
        noise_fingerprint=noise_fp,
        build_wall_seconds=float(elapsed),
    )


def inner_folds_for_key(context: M27BContext, key: tuple[int, int]) -> list[dict[str, Any]]:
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
                raise M27BReferenceError(f"Expected exactly three accepted inner folds for {key}")
            return out
    raise M27BReferenceError(f"Outer fold missing from frozen M3 bundle: {key}")


def _xgb_fingerprint(model: Any) -> str:
    return hashlib.sha256(bytes(model.booster.save_raw(raw_format="json"))).hexdigest()


def _pre_fingerprint(pre: Any) -> str:
    return sha256_text(compact_canonical_json(pre.describe()))


def _rare_fingerprint(enc: Any) -> str:
    return sha256_text(compact_canonical_json({
        "categories_by_field": enc.categories_by_field,
        "support_counts_by_field": enc.support_counts_by_field,
        "rare_support_counts_by_field": enc.rare_support_counts_by_field,
        "probabilities_by_field": enc.probabilities_by_field,
    }))


@dataclass
class FittedK05P3:
    train_ids: tuple[str, ...]
    pre_compact: Any
    model_a: Any
    norm_a: TrainingReferenceECDF
    tox_factory: ToxicityRepresentationFactory
    pre_b2: Any
    model_b2: Any
    norm_b2: TrainingReferenceECDF
    pre_c_p3: Any
    rare_encoder: RareCategoricalEncoder
    scaler: StandardizedAppendedBlock
    projection_B: np.ndarray
    coef_c7: np.ndarray
    design_names: tuple[str, ...]
    metadata: dict[str, Any]


def fit_k05_p3(context: M27BContext, train_ids: Sequence[str]) -> FittedK05P3:
    ids = [str(p) for p in train_ids]
    if len(ids) == 0 or len(ids) != len(set(ids)):
        raise M27BReferenceError("Invalid training IDs for REF_K05_P3 fit")
    if not set(ids).issubset(set(context.dev_ids)):
        raise M27BReferenceError("REF_K05_P3 training IDs outside frozen development partition")
    targets = SurvivalTargets(
        event=np.asarray([context.dev_target_lookup[p][0] for p in ids], dtype=int),
        time=np.asarray([context.dev_target_lookup[p][1] for p in ids], dtype=float),
    )
    f_meta: dict[str, Any] = {"fold_training_n": len(ids)}
    compact_train = slice_frame_by_ids(context.frames["clean"]["compact"], ids, context.dev_ids)
    pre_compact = make_compact_preprocessor(context.compact_blocks)
    pre_compact.fit(compact_train)
    X_compact_tr = pre_compact.transform(compact_train).reset_index(drop=True)
    if X_compact_tr.shape[0] != len(ids):
        raise M27BReferenceError("Compact preprocessing row mismatch")
    model_a = fit_xgboost_aft_model(
        X_compact_tr, targets,
        model_id="REF_K03_A", config_id="REF_K02_AFT_ECOG_CLEAN_fixed",
        params=dict(K03_COMPONENT_A_PARAMS), offset_days=K03_LOCKED_OFFSET_DAYS,
    )
    train_a_raw = np.asarray(model_a.predict(X_compact_tr), dtype=np.float64).reshape(-1)
    norm_a = TrainingReferenceECDF.fit(train_a_raw)
    f_meta["component_a"] = {
        "model_fingerprint": _xgb_fingerprint(model_a),
        "training_reference_fingerprint": sorted_reference_fingerprint(train_a_raw),
        "training_reference_size": int(len(train_a_raw)),
        "encoded_feature_count": int(X_compact_tr.shape[1]),
        "encoded_feature_names_sha256": sha256_text(compact_canonical_json(list(X_compact_tr.columns))),
        "preprocessor_fingerprint": _pre_fingerprint(pre_compact),
    }

    raw_main_train = slice_frame_by_ids(context.raw_main_clean, ids, context.dev_ids)
    table_train = parse_toxicity_raw_main(raw_main_train, ids)
    tox_factory = ToxicityRepresentationFactory.fit(
        table_train, min_positive_support=10, alpha=2.0, svd_rank=2
    )
    blocks_train = tox_factory.compute_blocks(table_train)
    raw_b2_train = assemble_candidate_raw(B02, compact_train, blocks_train)
    pre_b2 = make_m22_preprocessor(B02, list(raw_b2_train.columns), context.compact_blocks)
    pre_b2.fit(raw_b2_train)
    X_b2_tr = pre_b2.transform(raw_b2_train).reset_index(drop=True)
    model_b2 = fit_xgboost_cox_model(
        X_b2_tr, targets,
        model_id="K05_B2_XGBCOX_BURDEN",
        config_id="K05_B2_XGBCOX_BURDEN_FIXED",
        params=dict(K03_COMPONENT_B_PARAMS),
    )
    train_b2_raw = np.asarray(model_b2.predict(X_b2_tr), dtype=np.float64).reshape(-1)
    norm_b2 = TrainingReferenceECDF.fit(train_b2_raw)
    f_meta["component_b2"] = {
        "model_fingerprint": _xgb_fingerprint(model_b2),
        "training_reference_fingerprint": sorted_reference_fingerprint(train_b2_raw),
        "training_reference_size": int(len(train_b2_raw)),
        "encoded_feature_count": int(X_b2_tr.shape[1]),
        "encoded_feature_names_sha256": sha256_text(compact_canonical_json(list(X_b2_tr.columns))),
        "preprocessor_fingerprint": _pre_fingerprint(pre_b2),
        "toxicity_factory_state_sha256": sha256_text(compact_canonical_json(tox_factory._state)),
    }

    transfer_train_p3 = slice_frame_by_ids(
        context.frames["clean"]["transfer_p3"], ids, context.dev_ids
    )
    pre_c_p3 = make_transfer_preprocessor(
        list(transfer_train_p3.columns), context.transfer_blocks_p3
    )
    pre_c_p3.fit(transfer_train_p3)
    X_p3_tr = pre_c_p3.transform(transfer_train_p3).reset_index(drop=True)
    X_p3_arr = X_p3_tr.to_numpy(dtype=np.float64)
    cat_train = slice_frame_by_ids(
        context.frames["clean"]["categorical"], ids, context.dev_ids
    )
    rare_encoder = RareCategoricalEncoder(support_min=K05_RARE_SUPPORT_MIN).fit(cat_train)
    rare_train = rare_encoder.transform(cat_train)
    scaler = StandardizedAppendedBlock().fit(rare_train)
    Z_tr = scaler.transform(rare_train).reset_index(drop=True).to_numpy(dtype=np.float64)
    projection, proj_stats = build_projection_transform(
        X_p3_arr, Z_tr,
        rank_abs_tol=K05_RANK_ABS_TOL,
        rank_rel_tol=K05_RANK_REL_TOL,
        near_thresholds=K05_PROJECTION_NEAR_THRESHOLDS,
    )
    B = np.asarray(projection.B, dtype=np.float64)
    design_names = [str(c) for c in X_p3_tr.columns] + [
        f"x_projected_geometry_{j:02d}" for j in range(B.shape[1])
    ]
    D_tr = np.concatenate([X_p3_arr, X_p3_arr @ B], axis=1)
    model_c7 = fit_pairwise_ranking_linear(
        pd.DataFrame(D_tr, columns=design_names), targets,
        model_id="K05_C7_P3_PROJECTED_RANK",
        config_id="K05_C7_P3_PROJECTED_RANK_FIXED",
        l2=float(K03_COMPONENT_C_PARAMS["l2"]),
        max_iter=int(K03_COMPONENT_C_PARAMS["max_iter"]),
    )
    if model_c7.diagnostics.get("convergence_status") != "converged":
        raise M27BReferenceError("REF_K05_P3 C7 did not converge")
    coef_c7 = np.asarray(model_c7.coef_.to_numpy(), dtype=np.float64).reshape(-1)
    train_c7_raw = D_tr @ coef_c7
    f_meta["component_c7"] = {
        "coefficient_fingerprint": array_fingerprint(coef_c7),
        "training_raw_unsorted_fingerprint": array_fingerprint(train_c7_raw),
        "training_reference_size": int(len(train_c7_raw)),
        "projection_fingerprint": array_fingerprint(B),
        "projection_shape": [int(B.shape[0]), int(B.shape[1])],
        "encoded_feature_count": int(X_p3_arr.shape[1]),
        "design_feature_count": int(D_tr.shape[1]),
        "preprocessor_fingerprint": _pre_fingerprint(pre_c_p3),
        "rare_encoder_fingerprint": _rare_fingerprint(rare_encoder),
        "standardized_appended_block_fingerprint": sha256_text(compact_canonical_json(scaler.state_dict())),
        "projection_stats": {
            k: proj_stats[k] for k in (
                "rank_x", "rank_z", "rank_w", "rank_z_parallel", "rank_z_residual",
                "B_shape", "B_max_abs_entry", "B_condition_number_retained",
                "parallel_energy_fraction", "residual_energy_fraction",
                "orthogonality_abs_tol_exact", "orthogonality_abs_tol_pass",
            ) if k in proj_stats
        },
        "c7_convergence_status": str(model_c7.diagnostics.get("convergence_status")),
        "c7_iterations": model_c7.diagnostics.get("iterations"),
    }
    return FittedK05P3(
        train_ids=tuple(ids),
        pre_compact=pre_compact,
        model_a=model_a,
        norm_a=norm_a,
        tox_factory=tox_factory,
        pre_b2=pre_b2,
        model_b2=model_b2,
        norm_b2=norm_b2,
        pre_c_p3=pre_c_p3,
        rare_encoder=rare_encoder,
        scaler=scaler,
        projection_B=B,
        coef_c7=coef_c7,
        design_names=tuple(design_names),
        metadata=f_meta,
    )


def predict_k05_p3(
    fitted: FittedK05P3,
    context: M27BContext,
    scenario: str,
    query_ids: Sequence[str],
) -> tuple[np.ndarray, dict[str, Any]]:
    """Apply a clean-fitted REF_K05_P3 state to clean/stressed validation features."""
    ids = [str(p) for p in query_ids]
    if not set(ids).issubset(set(context.dev_ids)):
        raise M27BReferenceError("Query IDs outside frozen development partition")
    compact_val = slice_frame_by_ids(context.frames[scenario]["compact"], ids, context.dev_ids)
    X_compact_va = fitted.pre_compact.transform(compact_val).reset_index(drop=True)
    raw_a = np.asarray(fitted.model_a.predict(X_compact_va), dtype=np.float64).reshape(-1)
    a_norm = np.asarray(fitted.norm_a.transform(raw_a), dtype=np.float64).reshape(-1)

    raw_main_va = slice_frame_by_ids(context.raw_main_clean, ids, context.dev_ids)
    table_va = parse_toxicity_raw_main(raw_main_va, ids)
    blocks_va = fitted.tox_factory.compute_blocks(table_va)
    raw_b2_va = assemble_candidate_raw(B02, compact_val, blocks_va)
    X_b2_va = fitted.pre_b2.transform(raw_b2_va).reset_index(drop=True)
    raw_b2 = np.asarray(fitted.model_b2.predict(X_b2_va), dtype=np.float64).reshape(-1)
    b2_norm = np.asarray(fitted.norm_b2.transform(raw_b2), dtype=np.float64).reshape(-1)

    transfer_val_p3 = slice_frame_by_ids(
        context.frames[scenario]["transfer_p3"], ids, context.dev_ids
    )
    X_p3_va = fitted.pre_c_p3.transform(transfer_val_p3).reset_index(drop=True)
    X_p3_arr = X_p3_va.to_numpy(dtype=np.float64)
    D_va = np.concatenate([X_p3_arr, X_p3_arr @ fitted.projection_B], axis=1)
    raw_c7 = D_va @ fitted.coef_c7
    pred = (a_norm + b2_norm + raw_c7) / 3.0
    if len(pred) != len(ids) or not bool(np.isfinite(pred).all()):
        raise M27BReferenceError(f"Non-finite REF_K05_P3 prediction for scenario {scenario}")
    comp = {
        "component_a_raw_sha256": array_fingerprint(raw_a),
        "component_a_norm_sha256": array_fingerprint(a_norm),
        "component_b2_raw_sha256": array_fingerprint(raw_b2),
        "component_b2_norm_sha256": array_fingerprint(b2_norm),
        "component_c7_raw_sha256": array_fingerprint(raw_c7),
        "final_prediction_sha256": array_fingerprint(pred),
        "min": float(pred.min()),
        "max": float(pred.max()),
    }
    return pred, comp


def score_fold_reference_prediction(
    context: M27BContext,
    key: tuple[int, int],
    pred: np.ndarray,
) -> dict[str, Any]:
    meta = context.fold_index[key]
    val_ids = list(meta["val_ids"])
    arr = np.asarray(pred, dtype=np.float64).reshape(-1)
    if len(arr) != len(val_ids) or not bool(np.isfinite(arr).all()):
        raise M27BReferenceError(f"Invalid REF prediction at fold {key}")
    events = np.asarray([context.dev_target_lookup[p][0] for p in val_ids], dtype=int)
    times = np.asarray([context.dev_target_lookup[p][1] for p in val_ids], dtype=float)
    sc = fold_registry_concordance(times, arr, events)
    exp = meta["expected"]
    for field, actual in (("n_patients", sc.n), ("events", sc.events), ("censored", sc.censored), ("comparable_pairs", sc.comparable_pairs)):
        if int(actual) != int(exp[field]):
            raise M27BReferenceError(f"Fold count mismatch {field} at {key}: {actual} vs {exp[field]}")
    return {
        "c_index": float(sc.c_index),
        "n_patients": int(sc.n),
        "events": int(sc.events),
        "censored": int(sc.censored),
        "comparable_pairs": int(sc.comparable_pairs),
    }


def load_accepted_p3_fold_scores(root: Path) -> dict[tuple[int, int], float]:
    p = root / "reports/m25r_2_cv_results.json"
    if not p.is_file():
        raise M27BReferenceError("Accepted M25R.2 CV evidence missing")
    data = json.loads(p.read_text(encoding="utf-8"))
    vals = data.get("clean_fold_scores", {}).get("P3_COMPLETE_LINKED_EXCLUSION", {})
    out = {}
    for k, v in vals.items():
        seed_s, fold_s = str(k).split(":")
        out[(int(seed_s), int(fold_s))] = float(v)
    if len(out) != 15:
        raise M27BReferenceError("Accepted P3 fold score evidence incomplete")
    return out


def locate_m26_reference_cache(root: Path) -> tuple[Path | None, dict[str, Any] | None]:
    candidates = sorted((root / "artifacts/m26").glob("m26-*/reference_predictions.json"))
    if not candidates:
        return None, None
    p = candidates[0]
    try:
        payload = json.loads(p.read_text(encoding="utf-8"))
    except Exception:
        return p, None
    return p, payload


def run_reference_reconstruction(
    context: M27BContext,
) -> tuple[dict[str, Any], dict[str, dict[str, np.ndarray]], dict[str, dict[str, dict[str, np.ndarray]]]]:
    """Stage A: fit and verify REF_K05_P3 on all 15 outer folds.

    Returns (report, metadata_by_fold, predictions[scenario][fold_key]).
    Predictions are recomputed for clean and three ECOG-only stress scenarios
    from the same clean-fitted outer state.
    """
    root = context.repo_root
    accepted_scores = load_accepted_p3_fold_scores(root)
    cache_path, cache_payload = locate_m26_reference_cache(root)
    keys = sorted(context.fold_index)
    meta_by_fold: dict[tuple[int, int], dict[str, Any]] = {}
    preds_clean: dict[tuple[int, int], np.ndarray] = {}
    stress_preds: dict[str, dict[tuple[int, int], np.ndarray]] = {sid: {} for sid in STRESS_LEVELS}
    fold_scores: dict[tuple[int, int], float] = {}
    max_fold_diff = 0.0
    max_cache_diff = 0.0
    cache_compared_folds = 0
    fold_records: list[dict[str, Any]] = []
    common_metadata_keys = {
        "component_a": ["model_fingerprint", "training_reference_fingerprint", "preprocessor_fingerprint"],
        "component_b2": ["model_fingerprint", "training_reference_fingerprint", "preprocessor_fingerprint"],
        "component_c7": ["coefficient_fingerprint", "projection_fingerprint", "preprocessor_fingerprint", "rare_encoder_fingerprint"],
    }
    for key in keys:
        t0 = time.perf_counter()
        meta = context.fold_index[key]
        train_ids = list(meta["train_ids"])
        val_ids = list(meta["val_ids"])
        if set(train_ids) & set(val_ids) or set(train_ids) & set(context.confirm_ids) or set(val_ids) & set(context.confirm_ids):
            raise M27BReferenceError(f"Fold isolation violation at {key}")
        fitted = fit_k05_p3(context, train_ids)
        fitted_secs = time.perf_counter() - t0
        pred_by_scenario: dict[str, np.ndarray] = {}
        comp_by_scenario: dict[str, Any] = {}
        for sid in STRESS_LEVELS:
            ts = time.perf_counter()
            p, comp = predict_k05_p3(fitted, context, sid, val_ids)
            pred_by_scenario[sid] = p
            comp_by_scenario[sid] = comp
            stress_preds[sid][key] = p
            comp["prediction_seconds"] = float(time.perf_counter() - ts)
        preds_clean[key] = pred_by_scenario["clean"]
        sc = score_fold_reference_prediction(context, key, pred_by_scenario["clean"])
        fold_scores[key] = sc["c_index"]
        diff_acc = abs(sc["c_index"] - accepted_scores[key])
        max_fold_diff = max(max_fold_diff, diff_acc)
        cache_diff_fold = None
        if cache_payload is not None:
            try:
                cached = np.asarray(
                    cache_payload["folds"][f"{key[0]}:{key[1]}"]["REF_K05_P3"]["clean"],
                    dtype=np.float64,
                ).reshape(-1)
                if cached.shape != pred_by_scenario["clean"].shape:
                    raise M27BReferenceError(f"M26 reference cache length mismatch at {key}")
                cache_diff_fold = float(np.max(np.abs(cached - pred_by_scenario["clean"])))
                max_cache_diff = max(max_cache_diff, cache_diff_fold)
                cache_compared_folds += 1
            except KeyError as exc:
                raise M27BReferenceError(f"M26 reference cache missing fold {key}") from exc
        meta_by_fold[key] = {
            "fold_key": f"{key[0]}:{key[1]}",
            "repeat_seed": int(key[0]),
            "outer_fold": int(key[1]),
            "train_membership_sha256": sha256_text("\n".join(train_ids) + "\n"),
            "val_membership_sha256": sha256_text("\n".join(val_ids) + "\n"),
            "split_fingerprint": str(meta["expected"]["fingerprint"]),
            "training_n": int(len(train_ids)),
            "validation_n": int(len(val_ids)),
            "component_metadata": fitted.metadata,
            "fold_c_index": sc["c_index"],
            "counts": {k: sc[k] for k in ("n_patients", "events", "censored", "comparable_pairs")},
            "accepted_fold_score": float(accepted_scores[key]),
            "accepted_fold_score_abs_diff": float(diff_acc),
            "m26_cache_prediction_max_abs_diff": cache_diff_fold,
            "scenario_prediction_fingerprints": comp_by_scenario,
            "fit_seconds": float(fitted_secs),
            "total_seconds": float(time.perf_counter() - t0),
            "fitted_model_fingerprints": {
                "component_a": fitted.metadata["component_a"]["model_fingerprint"],
                "component_b2": fitted.metadata["component_b2"]["model_fingerprint"],
                "component_c7_coef": fitted.metadata["component_c7"]["coefficient_fingerprint"],
                "projection": fitted.metadata["component_c7"]["projection_fingerprint"],
            },
        }
        fold_records.append(meta_by_fold[key])

    per_repeat: dict[str, list[float]] = {}
    for (seed, _fold), val in sorted(fold_scores.items()):
        per_repeat.setdefault(str(seed), []).append(float(val))
    repeat_means = {k: float(np.mean(v)) for k, v in sorted(per_repeat.items())}
    primary = float(np.mean(list(repeat_means.values())))
    primary_diff = abs(primary - EXPECTED_REF_K05_P3_CLEAN_PRIMARY)
    if cache_payload is None:
        cache_status = "M26_CACHE_NOT_PRESENT"
    else:
        cache_status = "M26_CACHE_COMPARED" if cache_compared_folds == 15 else "M26_CACHE_INCOMPLETE"
    passed = bool(
        primary_diff <= REF_PRIMARY_ABS_TOL
        and max_fold_diff <= REF_FOLD_SCORE_ABS_TOL
        and (cache_compared_folds == 0 or max_cache_diff <= REF_PREDICTION_ABS_TOL)
        and len(fold_records) == 15
    )
    report = {
        "schema_version": "m27b-reference-verification-v1",
        "milestone": "M27B",
        "date": "2026-12-29",
        "config_file_sha256": M27B_CONFIG_FILE_SHA256,
        "aggregate_only_no_patient_identifiers": True,
        "reference_id": "REF_K05_P3",
        "expected_clean_primary": EXPECTED_REF_K05_P3_CLEAN_PRIMARY,
        "reconstructed_clean_primary": primary,
        "primary_abs_diff": float(primary_diff),
        "primary_absolute_tolerance": REF_PRIMARY_ABS_TOL,
        "repeat_means": repeat_means,
        "fold_scores": {f"{k[0]}:{k[1]}": float(v) for k, v in sorted(fold_scores.items())},
        "max_abs_fold_score_diff_vs_accepted_m25r2": float(max_fold_diff),
        "fold_score_absolute_tolerance": REF_FOLD_SCORE_ABS_TOL,
        "m26_reference_cache_path": str(cache_path.relative_to(root)) if cache_path is not None else None,
        "m26_reference_cache_status": cache_status,
        "m26_cache_folds_compared": int(cache_compared_folds),
        "m26_cache_prediction_max_abs_diff": float(max_cache_diff) if cache_compared_folds else None,
        "prediction_absolute_tolerance": REF_PREDICTION_ABS_TOL,
        "outer_fold_count": int(len(fold_records)),
        "validation_count_total_15fold": int(sum(r["counts"]["n_patients"] for r in fold_records)),
        "comparable_pairs_total_15fold": int(sum(r["counts"]["comparable_pairs"] for r in fold_records)),
        "context_build_wall_seconds": float(context.build_wall_seconds),
        "outer_reference_fit_total_seconds": float(sum(r["total_seconds"] for r in fold_records)),
        "per_fold": fold_records,
        "all_checks_passed": passed,
        "status": "PASS" if passed else "FAIL",
    }
    if not passed:
        raise M27BReferenceError(
            f"REF_K05_P3 reconstruction failed: primary={primary:.16f} diff={primary_diff:.3e} "
            f"max_fold_diff={max_fold_diff:.3e} cache_diff={max_cache_diff:.3e}"
        )
    return report, meta_by_fold, stress_preds

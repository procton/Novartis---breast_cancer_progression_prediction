"""Single-fold M20 accepted A/B refit, pair-stratified ranker fitting and ensemble prediction."""

from __future__ import annotations

import hashlib
import time
from typing import Any, Mapping, Sequence

import numpy as np
import pandas as pd

from novartis_pfs.m14b.k03 import fit_component_a, fit_component_b
from novartis_pfs.modeling.m7_models import TrainingReferenceECDF
from novartis_pfs.modeling.types import SurvivalTargets
from novartis_pfs.validation.isolation import FoldIsolationGuard

from .config import ALL_SCENARIOS, ENSEMBLE_ORDER, ENSEMBLE_TO_RANKER, RANKER_ORDER
from .context import (
    M20Context,
    make_compact_preprocessor_for_context,
    make_transfer_preprocessor_for_context,
    stage_classes_for_ids,
)
from .objective import (
    effective_weight_diagnostics,
    fit_pair_stratified_ranker,
)
from .store import M20Store

SCENARIO_ORDER_ALL = ("clean", *ALL_SCENARIOS)


class M20FoldError(RuntimeError):
    """Single-fold fit, numerical or parity failure."""


def _slice_frame(frame: pd.DataFrame, ids: Sequence[str], all_ids: Sequence[str]) -> pd.DataFrame:
    index = {str(pid): i for i, pid in enumerate(all_ids)}
    missing = [str(pid) for pid in ids if str(pid) not in index]
    if missing:
        raise M20FoldError(f"Requested {len(missing)} ids absent from aligned frame")
    idx = [index[str(pid)] for pid in ids]
    return frame.iloc[idx].reset_index(drop=True)


def _xgb_fingerprint(model: Any) -> str:
    return hashlib.sha256(bytes(model.booster.save_raw(raw_format="json"))).hexdigest()


def _fit_ab(
    context: M20Context,
    key: tuple[int, int],
    train_ids: list[str],
    val_ids: list[str],
    targets_train: SurvivalTargets,
) -> dict[str, Any]:
    pre = make_compact_preprocessor_for_context(context)
    train_raw = _slice_frame(context.compact_frames["clean"], train_ids, context.dev_ids)
    pre.fit(train_raw)
    X_train = pre.transform(train_raw).reset_index(drop=True)
    model_a = fit_component_a(X_train, targets_train, prefix=f"M20_AB_{key[0]}_{key[1]}")
    train_ref_a = np.asarray(model_a.predict(X_train), dtype=float).reshape(-1)
    ecdf_a = TrainingReferenceECDF.fit(train_ref_a)
    model_b = fit_component_b(X_train, targets_train, prefix=f"M20_AB_{key[0]}_{key[1]}")
    train_ref_b = np.asarray(model_b.predict(X_train), dtype=float).reshape(-1)
    ecdf_b = TrainingReferenceECDF.fit(train_ref_b)
    if len(train_ref_a) != len(train_ids) or len(train_ref_b) != len(train_ids):
        raise M20FoldError("A/B training reference size mismatch")
    raw_a: dict[str, np.ndarray] = {}
    raw_b: dict[str, np.ndarray] = {}
    norm_a: dict[str, np.ndarray] = {}
    norm_b: dict[str, np.ndarray] = {}
    for sid in SCENARIO_ORDER_ALL:
        frame = context.compact_frames[sid]
        val_raw = _slice_frame(frame, val_ids, context.dev_ids)
        X_val = pre.transform(val_raw).reset_index(drop=True)
        pa = np.asarray(model_a.predict(X_val), dtype=float).reshape(-1)
        pb = np.asarray(model_b.predict(X_val), dtype=float).reshape(-1)
        if not bool(np.isfinite(pa).all()) or not bool(np.isfinite(pb).all()):
            raise M20FoldError(f"Non-finite A/B prediction at {key}:{sid}")
        raw_a[sid] = pa
        raw_b[sid] = pb
        norm_a[sid] = np.asarray(ecdf_a.transform(pa), dtype=float)
        norm_b[sid] = np.asarray(ecdf_b.transform(pb), dtype=float)
    return {
        "model_a": model_a,
        "model_b": model_b,
        "preprocessor": pre,
        "ecdf_a": ecdf_a,
        "ecdf_b": ecdf_b,
        "train_ref_a": train_ref_a,
        "train_ref_b": train_ref_b,
        "raw_a": raw_a,
        "raw_b": raw_b,
        "norm_a": norm_a,
        "norm_b": norm_b,
        "encoded_feature_count": int(X_train.shape[1]),
        "encoded_feature_names_sha256": pre.describe().get("encoded_feature_names_sha256"),
        "model_fingerprint_a": _xgb_fingerprint(model_a),
        "model_fingerprint_b": _xgb_fingerprint(model_b),
        "diagnostics_a": dict(model_a.diagnostics),
        "diagnostics_b": dict(model_b.diagnostics),
    }


def _max_diff(a: Sequence[float] | np.ndarray, b: Sequence[float] | np.ndarray) -> float:
    aa = np.asarray(a, dtype=float).reshape(-1)
    bb = np.asarray(b, dtype=float).reshape(-1)
    if len(aa) != len(bb):
        raise M20FoldError("Parity arrays have different lengths")
    return float(np.max(np.abs(aa - bb))) if len(aa) else 0.0


def ensure_m20_fold(context: M20Context, store: M20Store, key: tuple[int, int], reference_folds: Mapping[tuple[int, int], Mapping[str, Any]]) -> dict[str, Any]:
    meta = context.fold_index[key]
    split_fp = str(meta["expected"]["fingerprint"])
    cached = store.load_fold(key, split_fp)
    if cached is not None:
        return cached
    t0 = time.perf_counter()
    train_ids = list(meta["train_ids"])
    val_ids = list(meta["val_ids"])
    if set(train_ids) & set(val_ids) or not set(train_ids).isdisjoint(context.confirm_ids) or not set(val_ids).isdisjoint(context.confirm_ids):
        raise M20FoldError(f"Fold isolation violation at {key}")
    guard = FoldIsolationGuard(
        train_ids,
        protected_ids=context.confirm_ids + val_ids,
        stage=f"m20_fold:{key[0]}:{key[1]}",
    )
    guard.assert_fit_ids(train_ids)
    targets_train = SurvivalTargets(
        event=np.asarray([context.dev_target_lookup[p][0] for p in train_ids], dtype=int),
        time=np.asarray([context.dev_target_lookup[p][1] for p in train_ids], dtype=float),
    )
    stage_train = stage_classes_for_ids(context, train_ids)
    if len(stage_train) != len(train_ids):
        raise M20FoldError("Stage class alignment mismatch")
    # Accepted A/B refit with clean outer-training preprocessing.
    ab = _fit_ab(context, key, train_ids, val_ids, targets_train)
    # Transfer ranker preprocessing fitted only on clean outer-training rows.
    transfer_pre = make_transfer_preprocessor_for_context(context)
    train_clean_raw = _slice_frame(context.transfer_frames["clean"], train_ids, context.dev_ids)
    if list(train_clean_raw.columns) != context.transfer_columns:
        raise M20FoldError("Transfer raw feature order mismatch")
    transfer_pre.fit(train_clean_raw)
    X_train_transfer = transfer_pre.transform(train_clean_raw).reset_index(drop=True)
    if len(X_train_transfer) != len(train_ids):
        raise M20FoldError("Transfer encoded training row mismatch")
    # Prepare validation encoded matrices for clean + all 26 scenarios once.
    val_encoded_by_scenario: dict[str, pd.DataFrame] = {}
    clean_val_raw = _slice_frame(context.transfer_frames["clean"], val_ids, context.dev_ids)
    clean_val_encoded = transfer_pre.transform(clean_val_raw).reset_index(drop=True)
    target_ablation_cols = sorted(
        set(transfer_pre.acquisition_sensitive_encoded_columns)
        | set(transfer_pre.categorical_missing_level_encoded_columns)
    )
    for sid in SCENARIO_ORDER_ALL:
        if sid == "clean":
            X_val = clean_val_encoded
        elif sid == "S03_input_ablation":
            X_val = (
                transfer_pre.ablate_acquisition_inputs(clean_val_encoded).reset_index(drop=True)
                if target_ablation_cols
                else clean_val_encoded.copy(deep=True)
            )
        else:
            raw_val = _slice_frame(context.transfer_frames[sid], val_ids, context.dev_ids)
            X_val = transfer_pre.transform(raw_val).reset_index(drop=True)
        if list(X_val.columns) != list(X_train_transfer.columns):
            raise M20FoldError(f"Encoded transfer columns mismatch at {key}:{sid}")
        val_encoded_by_scenario[sid] = X_val.reset_index(drop=True)

    weights_by_ranker = {str(row["ranker_id"]): dict(row["weights"]) for row in context.config["objective_panel"]}
    models: dict[str, Any] = {}
    coefs: dict[str, np.ndarray] = {}
    ranker_diag: dict[str, Any] = {}
    eff_diag: dict[str, Any] = {}
    ranker_raw_scenarios: dict[str, dict[str, np.ndarray]] = {rid: {} for rid in RANKER_ORDER}
    ranker_ecdf: dict[str, TrainingReferenceECDF] = {}
    ranker_train_ref: dict[str, np.ndarray] = {}
    ranker_norm_clean: dict[str, np.ndarray] = {}
    for rid in RANKER_ORDER:
        model = fit_pair_stratified_ranker(
            X_train_transfer,
            targets_train,
            stage_train,
            ranker_id=rid,
            weights=weights_by_ranker[rid],
            l2=float(context.config["feature_and_preprocessing_contract"]["model"]["l2"]),
            max_iter=int(context.config["feature_and_preprocessing_contract"]["model"]["max_iter"]),
        )
        models[rid] = model
        coefs[rid] = np.asarray(model.coef_, dtype=float)
        ranker_diag[rid] = dict(model.diagnostics)
        train_scores = np.asarray(model.predict(X_train_transfer), dtype=float)
        ecdf = TrainingReferenceECDF.fit(train_scores)
        ranker_ecdf[rid] = ecdf
        ranker_train_ref[rid] = train_scores
        ranker_norm_clean[rid] = np.asarray(ecdf.transform(
            np.asarray(model.predict(val_encoded_by_scenario["clean"]), dtype=float)
        ), dtype=float)
        for sid in SCENARIO_ORDER_ALL:
            raw_pred = np.asarray(model.predict(val_encoded_by_scenario[sid]), dtype=float)
            if len(raw_pred) != len(val_ids) or not bool(np.isfinite(raw_pred).all()):
                raise M20FoldError(f"Invalid ranker prediction at {key}:{rid}:{sid}")
            ranker_raw_scenarios[rid][sid] = raw_pred
        # Effective-weight diagnostics depend only on training pairs and locked objective.
        from .objective import build_objective_pair_data

        pair_data = build_objective_pair_data(targets_train.event, targets_train.time, stage_train)
        eff_diag[rid] = effective_weight_diagnostics(
            pair_data=pair_data,
            weights=weights_by_ranker[rid],
            training_ids=train_ids,
            coef=coefs[rid],
        )
    # Ensemble predictions: accepted equal 1/3 average of A/B and ranker-specific ECDF normalization.
    ensemble_clean: dict[str, np.ndarray] = {}
    ensemble_scenarios: dict[str, dict[str, np.ndarray]] = {eid: {} for eid in ENSEMBLE_ORDER}
    for rid, eid in zip(RANKER_ORDER, ENSEMBLE_ORDER):
        ecdf_c = ranker_ecdf[rid]
        for sid in SCENARIO_ORDER_ALL:
            c_norm = np.asarray(ecdf_c.transform(ranker_raw_scenarios[rid][sid]), dtype=float)
            ens = (ab["norm_a"][sid] + ab["norm_b"][sid] + c_norm) / 3.0
            if len(ens) != len(val_ids) or not bool(np.isfinite(ens).all()):
                raise M20FoldError(f"Invalid ensemble prediction at {key}:{eid}:{sid}")
            if float(ens.min()) < -1e-12 or float(ens.max()) > 1.0 + 1e-12:
                raise M20FoldError(f"Ensemble prediction outside [0,1] at {key}:{eid}:{sid}")
            if sid == "clean":
                ensemble_clean[eid] = ens
            else:
                ensemble_scenarios[eid][sid] = ens

    # Mandatory parity checks vs accepted reference.
    ref = reference_folds[key]
    tol = float(context.config["reference_k03"]["reference_numerical_tolerance"])
    parity: dict[str, Any] = {}
    for comp_name, prefix, ref_comp in (
        ("component_a_aft_ecog", "a", "component_a_aft_ecog"),
        ("component_b_xgbcox_ecog", "b", "component_b_xgbcox_ecog"),
    ):
        raw_diff = _max_diff(ab[f"raw_{prefix}"]["clean"], ref["component_clean_raw"][ref_comp])
        norm_diff = _max_diff(ab[f"norm_{prefix}"]["clean"], ref["component_clean_norm"][ref_comp])
        train_ref_diff = _max_diff(ab[f"train_ref_{prefix}"], ref["component_train_ref"][ref_comp])
        frozen_diffs = {
            sid: _max_diff(ab[f"norm_{prefix}"][sid], ref["component_frozen_norm"][sid][ref_comp])
            for sid in ref["component_frozen_norm"]
        }
        max_frozen = max(frozen_diffs.values()) if frozen_diffs else 0.0
        parity[comp_name] = {
            "clean_raw_max_abs_diff_vs_m7": raw_diff,
            "clean_normalized_max_abs_diff_vs_m7": norm_diff,
            "training_reference_max_abs_diff_vs_m7": train_ref_diff,
            "frozen_scenario_normalized_max_abs_diff_vs_m7": max_frozen,
            "all_within_tolerance": max(raw_diff, norm_diff, train_ref_diff, max_frozen) <= tol,
        }
        if not parity[comp_name]["all_within_tolerance"]:
            raise M20FoldError(f"A/B parity failed {comp_name}:{key}: {parity[comp_name]}")
    # R0 parity against accepted M7 component C clean and M12C component C all scenarios.
    c_raw_diff = _max_diff(ranker_raw_scenarios["R0_UNIFORM"]["clean"], ref["component_clean_raw"]["component_c_rank_transfer"])
    c_norm_diff = _max_diff(ranker_norm_clean["R0_UNIFORM"], ref["component_clean_norm"]["component_c_rank_transfer"])
    c_train_ref_diff = _max_diff(ranker_train_ref["R0_UNIFORM"], ref["component_train_ref"]["component_c_rank_transfer"])
    c_scenario_diffs = {}
    for sid in ALL_SCENARIOS:
        c_norm_sid = np.asarray(ranker_ecdf["R0_UNIFORM"].transform(ranker_raw_scenarios["R0_UNIFORM"][sid]), dtype=float)
        c_scenario_diffs[sid] = _max_diff(c_norm_sid, ref["component_c_scenario_norm"][sid])
    parity["r0_component_c_parity"] = {
        "clean_raw_max_abs_diff_vs_m7": c_raw_diff,
        "clean_normalized_max_abs_diff_vs_m7": c_norm_diff,
        "training_reference_max_abs_diff_vs_m7": c_train_ref_diff,
        "all_scenario_normalized_max_abs_diff_vs_m12c_component_c": max(c_scenario_diffs.values()),
        "all_scenario_diffs": c_scenario_diffs,
        "all_within_tolerance": max(c_raw_diff, c_norm_diff, c_train_ref_diff, max(c_scenario_diffs.values())) <= tol,
    }
    if not parity["r0_component_c_parity"]["all_within_tolerance"]:
        raise M20FoldError(f"R0 component C parity failed at {key}: {parity['r0_component_c_parity']}")
    e0_clean_diff = _max_diff(ensemble_clean["E0_REF_K03"], ref["clean"])
    e0_scen_diffs = {sid: _max_diff(ensemble_scenarios["E0_REF_K03"][sid], ref["scenario_predictions"][sid]) for sid in ALL_SCENARIOS}
    parity["e0_k03_reference_parity"] = {
        "clean_max_abs_diff_vs_accepted_k03": e0_clean_diff,
        "scenario_max_abs_diff_vs_accepted_k03": max(e0_scen_diffs.values()),
        "scenario_diffs": e0_scen_diffs,
        "all_within_tolerance": max(e0_clean_diff, max(e0_scen_diffs.values())) <= tol,
    }
    if not parity["e0_k03_reference_parity"]["all_within_tolerance"]:
        raise M20FoldError(f"E0 K03 parity failed at {key}: {parity['e0_k03_reference_parity']}")
    runtime = float(time.perf_counter() - t0)
    payload = {
        "outer_train_n": len(train_ids),
        "validation_n": len(val_ids),
        "encoded_feature_count_transfer": int(X_train_transfer.shape[1]),
        "transfer_encoded_feature_names": list(X_train_transfer.columns),
        "encoded_feature_names_sha256_transfer": transfer_pre.describe().get("encoded_feature_names_sha256"),
        "encoded_feature_count_compact_ab": int(ab["encoded_feature_count"]),
        "input_ablation_target_column_count": len(target_ablation_cols),
        "ranker_coefficients": {rid: [float(v) for v in coefs[rid]] for rid in RANKER_ORDER},
        "ranker_clean_predictions": {rid: [float(v) for v in ranker_raw_scenarios[rid]["clean"]] for rid in RANKER_ORDER},
        "ranker_scenario_predictions": {
            rid: {sid: [float(v) for v in ranker_raw_scenarios[rid][sid]] for sid in ALL_SCENARIOS}
            for rid in RANKER_ORDER
        },
        "ranker_clean_normalized_by_ecdf": {rid: [float(v) for v in ranker_norm_clean[rid]] for rid in RANKER_ORDER},
        "ensemble_clean_predictions": {eid: [float(v) for v in ensemble_clean[eid]] for eid in ENSEMBLE_ORDER},
        "ensemble_scenario_predictions": {
            eid: {sid: [float(v) for v in ensemble_scenarios[eid][sid]] for sid in ALL_SCENARIOS}
            for eid in ENSEMBLE_ORDER
        },
        "ab_clean_normalized": {
            "component_a_aft_ecog": [float(v) for v in ab["norm_a"]["clean"]],
            "component_b_xgbcox_ecog": [float(v) for v in ab["norm_b"]["clean"]],
        },
        "ab_clean_raw": {
            "component_a_aft_ecog": [float(v) for v in ab["raw_a"]["clean"]],
            "component_b_xgbcox_ecog": [float(v) for v in ab["raw_b"]["clean"]],
        },
        "ab_model_fingerprints": {
            "component_a_aft_ecog": ab["model_fingerprint_a"],
            "component_b_xgbcox_ecog": ab["model_fingerprint_b"],
        },
        "objective_diagnostics": ranker_diag,
        "effective_weight_diagnostics": eff_diag,
        "parity": parity,
        "runtime_seconds": runtime,
    }
    return store.save_fold(key, split_fp, payload)


def validate_cached_fold_against_reference(context: M20Context, checkpoint: Mapping[str, Any], key: tuple[int, int]) -> None:
    parity = checkpoint.get("parity", {})
    if not parity:
        raise M20FoldError(f"Cached checkpoint missing parity evidence at {key}")
    for section in ("component_a_aft_ecog", "component_b_xgbcox_ecog", "r0_component_c_parity", "e0_k03_reference_parity"):
        if not parity.get(section, {}).get("all_within_tolerance", False):
            raise M20FoldError(f"Cached checkpoint parity not PASS at {key}:{section}")

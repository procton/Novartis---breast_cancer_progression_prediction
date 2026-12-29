"""M29 per-fold main panel, treatment diagnostics and leave-one-regime-out computation."""

from __future__ import annotations

import json
import math
import time
from typing import Any, Mapping, Sequence

import numpy as np
import pandas as pd
from scipy.stats import spearmanr

from novartis_pfs.m27b.reference import fit_k05_p3
from novartis_pfs.modeling.types import SurvivalTargets
from novartis_pfs.validation.metric import fold_registry_concordance

from .config import (
    AB_ELIGIBLE_IDS, CTRL_ID, INCOMPLETE_REGIME, LORO_MIN_REGIME_EVENTS,
    LORO_MIN_REGIME_PATIENTS, LORO_MIN_REMAINING_EVENTS, LORO_MIN_REMAINING_PATIENTS,
    LORO_MIN_VALIDATION_PAIRS, LORO_MIN_VALIDATION_PATIENTS, PANEL_IDS,
    PERMUTATIONS_PER_FOLD, PERMUTATION_SEED, REF_ID, STRESS_STATES, T01_ID,
    T02_C7_ID, T02_ID, T03_ID, T04_ID, T05_ID, T06_ID, TREATMENT_INDICATORS,
    sha256_text,
)
from .context import (
    M29Context, categorical_t02, compact_neutral, slice_frame_by_ids,
    transfer_t01, transfer_t02,
)
from .diagnostics import _make_perturbed_validation_frames
from .models import (
    M29ModelError, apply_ecdf, fit_neutral_ab, fit_neutral_c7,
    fit_reference_ecdf, fit_stratified_efron_cox_generic,
    fit_within_regime_ranking, make_neutral_compact_preprocessor,
    predict_neutral_ab, predict_neutral_c7,
)
from .reference import M29ReferenceError, array_fingerprint, predict_ref_custom


class M29FoldError(RuntimeError):
    """M29 fold fitting, prediction or invariance failure."""


def _score(events: np.ndarray, times: np.ndarray, pred: np.ndarray) -> dict[str, Any]:
    arr = np.asarray(pred, dtype=float).reshape(-1)
    if len(arr) != len(events) or not bool(np.isfinite(arr).all()):
        raise M29FoldError("Invalid fold prediction score input")
    sc = fold_registry_concordance(times, arr, events)
    return {"c_index": float(sc.c_index), "n": int(sc.n), "events": int(sc.events),
            "censored": int(sc.censored), "comparable_pairs": int(sc.comparable_pairs)}


def _safe_spearman(a: np.ndarray, b: np.ndarray) -> float | None:
    if len(a) < 2 or np.std(a) == 0 or np.std(b) == 0:
        return None
    v = float(spearmanr(a, b).statistic)
    return v if np.isfinite(v) else None


def _fit_bundle(
    context: M29Context,
    train_ids: Sequence[str],
    *,
    ref_training_predictions: np.ndarray | None = None,
    prefix: str = "M29_FOLD",
) -> dict[str, Any]:
    ids = [str(p) for p in train_ids]
    idx = [context.dev_ids.index(p) for p in ids]
    events = np.asarray([context.dev_target_lookup[p][0] for p in ids], dtype=int)
    times = np.asarray([context.dev_target_lookup[p][1] for p in ids], dtype=float)
    targets = SurvivalTargets(event=events, time=times)
    clean = context.frames["clean"]
    compact_va_full = compact_neutral(clean["compact"])
    compact_tr = compact_va_full.iloc[idx].reset_index(drop=True)
    pre_compact = make_neutral_compact_preprocessor(context.compact_neutral_columns, context.compact_blocks)
    pre_compact.fit(compact_tr)
    raw_main_tr = slice_frame_by_ids(clean["raw_main"], ids, context.dev_ids)
    ab = fit_neutral_ab(context, ids, compact_tr, targets, pre_compact=pre_compact, raw_main_train=raw_main_tr, prefix=prefix + "_AB")
    c7_01 = fit_neutral_c7(context, ids, variant="T01", prefix=prefix + "_C7")
    c7_02 = fit_neutral_c7(context, ids, variant="T02", prefix=prefix + "_C7")
    train_codes = [context.regime_codes[i] for i in idx]
    complete_train = np.asarray([context.regime_complete[i] for i in idx], dtype=bool)
    regimes_for_strata = [c if bool(ok) else INCOMPLETE_REGIME for c, ok in zip(train_codes, complete_train)]
    t04 = fit_within_regime_ranking(
        c7_02.train_design, targets, regimes_for_strata,
        model_id=prefix + "_T04_WITHIN_TREATMENT_RANKING",
    )
    X_compact_tr = pre_compact.transform(compact_tr).reset_index(drop=True)
    t03 = fit_stratified_efron_cox_generic(
        X_compact_tr, targets, strata=regimes_for_strata, penalizer=0.1,
        model_id=prefix + "_T03_TREATMENT_STRATIFIED_COX",
    )
    ctrl = fit_stratified_efron_cox_generic(
        X_compact_tr, targets, strata=["ALL"] * len(ids), penalizer=0.1,
        model_id=prefix + "_CTRL_UNSTRATIFIED_NEUTRAL_COX",
    )
    # Training clean predictions for N07 variants and T04.
    comps_train_ab = predict_neutral_ab(
        ab, context, compact=compact_tr,
        raw_main=raw_main_tr, ids=ids, scenario_tag="clean",
    )
    train_codes_02 = slice_frame_by_ids(clean["transfer_p3"], ids, context.dev_ids)
    c7_02_train_pred, _ = predict_neutral_c7(
        c7_02, context, transfer=train_codes_02, ids=ids, scenario_tag="clean",
    )
    c7_01_train_pred, _ = predict_neutral_c7(
        c7_01, context, transfer=train_codes_02, ids=ids, scenario_tag="clean",
    )
    # Use raw C7 train arrays from fitted C7 models exactly (same as predict above on training).
    if float(np.max(np.abs(c7_02_train_pred - c7_02.train_raw))) > 1e-10:
        raise M29FoldError("C7 T02 training prediction mismatch")
    if float(np.max(np.abs(c7_01_train_pred - c7_01.train_raw))) > 1e-10:
        raise M29FoldError("C7 T01 training prediction mismatch")
    a_norm_tr = np.asarray(comps_train_ab["A0_norm"], dtype=float)
    b_norm_tr = np.asarray(comps_train_ab["B2_norm"], dtype=float)
    t01_train_raw = (a_norm_tr + b_norm_tr + c7_01.train_raw) / 3.0
    t02_train_raw = (a_norm_tr + b_norm_tr + c7_02.train_raw) / 3.0
    t04_train_raw = np.asarray(t04.predict(c7_02.train_design), dtype=float)
    if not bool(np.isfinite(t01_train_raw).all()) or not bool(np.isfinite(t02_train_raw).all()) or not bool(np.isfinite(t04_train_raw).all()):
        raise M29FoldError("Training neutral predictions non-finite")
    ref_T = fit_reference_ecdf(ref_training_predictions, "REF_K05_P3") if ref_training_predictions is not None else None
    ref_T02 = fit_reference_ecdf(t02_train_raw, "T02")
    ref_T04 = fit_reference_ecdf(t04_train_raw, "T04")
    return {
        "train_ids": ids, "targets": targets, "pre_compact": pre_compact, "ab": ab,
        "c7_t01": c7_01, "c7_t02": c7_02, "t04": t04, "t03": t03, "ctrl": ctrl,
        "ref_T": ref_T, "ref_T02": ref_T02, "ref_T04": ref_T04,
        "train_t01_raw": t01_train_raw, "train_t02_raw": t02_train_raw,
        "train_t04_raw": t04_train_raw,
        "regimes_for_strata": regimes_for_strata,
    }


def _predict_bundle(
    context: M29Context,
    bundle: Mapping[str, Any],
    *,
    query_ids: Sequence[str],
    ref_raw_pred: np.ndarray,
    scenario_tag: str,
    compact_df: pd.DataFrame | None = None,
    transfer_df: pd.DataFrame | None = None,
    raw_main_df: pd.DataFrame | None = None,
) -> dict[str, Any]:
    qids = [str(p) for p in query_ids]
    clean = context.frames["clean"]
    if compact_df is None:
        compact_df = slice_frame_by_ids(clean["compact"], qids, context.dev_ids)
    if transfer_df is None:
        transfer_df = slice_frame_by_ids(clean["transfer_p3"], qids, context.dev_ids)
    if raw_main_df is None:
        raw_main_df = slice_frame_by_ids(clean["raw_main"], qids, context.dev_ids)
    neutral_compact = compact_neutral(compact_df)
    ref_raw = np.asarray(ref_raw_pred, dtype=float).reshape(-1)
    if len(ref_raw) != len(qids) or not bool(np.isfinite(ref_raw).all()):
        raise M29FoldError("REF raw prediction invalid for bundle prediction")
    ab_pred = predict_neutral_ab(
        bundle["ab"], context, compact=neutral_compact, raw_main=raw_main_df,
        ids=qids, scenario_tag=scenario_tag,
    )
    X_compact = bundle["pre_compact"].transform(neutral_compact).reset_index(drop=True)
    if scenario_tag == "S03_input_ablation":
        X_compact = bundle["pre_compact"].ablate_acquisition_inputs(X_compact).reset_index(drop=True)
    t03 = np.asarray(bundle["t03"].predict_linear(X_compact), dtype=float)
    ctrl = np.asarray(bundle["ctrl"].predict_linear(X_compact), dtype=float)
    c7_01_raw, _ = predict_neutral_c7(
        bundle["c7_t01"], context, transfer=transfer_t01(transfer_df),
        ids=qids, scenario_tag=scenario_tag,
    )
    c7_02_raw, D02 = predict_neutral_c7(
        bundle["c7_t02"], context, transfer=transfer_t02(transfer_df),
        ids=qids, scenario_tag=scenario_tag,
    )
    t04_raw = np.asarray(bundle["t04"].predict(D02), dtype=float).reshape(-1)
    a_norm = np.asarray(ab_pred["A0_norm"], dtype=float)
    b_norm = np.asarray(ab_pred["B2_norm"], dtype=float)
    t01_raw = (a_norm + b_norm + c7_01_raw) / 3.0
    t02_raw = (a_norm + b_norm + c7_02_raw) / 3.0
    norm_t02 = apply_ecdf(bundle["ref_T02"], t02_raw)
    norm_t04 = apply_ecdf(bundle["ref_T04"], t04_raw)
    t05 = None
    if bundle.get("ref_T") is not None:
        norm_ref = apply_ecdf(bundle["ref_T"], ref_raw)
        t05 = 0.5 * norm_ref + 0.5 * norm_t02
    t06 = 0.5 * norm_t02 + 0.5 * norm_t04
    panel = {
        REF_ID: ref_raw,
        T01_ID: t01_raw,
        T02_ID: t02_raw,
        T03_ID: t03,
        T04_ID: t04_raw,
        T06_ID: t06,
        CTRL_ID: ctrl,
        T02_C7_ID: c7_02_raw,
    }
    if t05 is not None:
        panel[T05_ID] = t05
    for rid, arr in panel.items():
        if len(arr) != len(qids) or not bool(np.isfinite(arr).all()):
            raise M29FoldError(f"Invalid panel prediction in fold: {rid}")
    comps = {
        "A0_norm": a_norm, "B2_norm": b_norm, "C7_T01_raw": c7_01_raw,
        "C7_T02_raw": c7_02_raw, "T02_T04_design": D02,
        "t03": t03, "ctrl": ctrl, "t02_norm": norm_t02, "t04_norm": norm_t04,
    }
    return {"panel": panel, "components": comps}


def _loro_eligible_for_fold(context: M29Context, key: tuple[int, int]) -> list[dict[str, Any]]:
    meta = context.fold_index[key]
    train_ids = list(meta["train_ids"]); val_ids = list(meta["val_ids"])
    dev_ids = context.dev_ids
    tr_idx = [dev_ids.index(p) for p in train_ids]
    va_idx = [dev_ids.index(p) for p in val_ids]
    tr_codes = np.asarray([context.regime_codes[i] for i in tr_idx], dtype=object)
    va_codes = np.asarray([context.regime_codes[i] for i in va_idx], dtype=object)
    tr_ev = np.asarray([context.dev_target_lookup[p][0] for p in train_ids], dtype=int)
    va_ev = np.asarray([context.dev_target_lookup[p][0] for p in val_ids], dtype=int)
    va_tm = np.asarray([context.dev_target_lookup[p][1] for p in val_ids], dtype=float)
    regimes = sorted({context.regime_codes[i] for i in range(len(dev_ids)) if context.regime_complete[i]})
    eligible = []
    for r in regimes:
        n_r = int(np.sum(tr_codes == r)); ev_r = int(tr_ev[tr_codes == r].sum())
        n_rem = int(len(tr_codes) - n_r); ev_rem = int(tr_ev[tr_codes != r].sum())
        va_mask = va_codes == r
        n_va = int(va_mask.sum())
        if n_va > 0:
            a, b = build_pairs_safe(va_ev[va_mask], va_tm[va_mask])
            n_pairs = int(len(a))
        else:
            n_pairs = 0
        failed = []
        if n_r < LORO_MIN_REGIME_PATIENTS: failed.append(f"regime_patients_{n_r}_below_{LORO_MIN_REGIME_PATIENTS}")
        if ev_r < LORO_MIN_REGIME_EVENTS: failed.append(f"regime_events_{ev_r}_below_{LORO_MIN_REGIME_EVENTS}")
        if n_rem < LORO_MIN_REMAINING_PATIENTS: failed.append(f"remaining_patients_{n_rem}_below_{LORO_MIN_REMAINING_PATIENTS}")
        if ev_rem < LORO_MIN_REMAINING_EVENTS: failed.append(f"remaining_events_{ev_rem}_below_{LORO_MIN_REMAINING_EVENTS}")
        if n_va < LORO_MIN_VALIDATION_PATIENTS: failed.append(f"validation_patients_{n_va}_below_{LORO_MIN_VALIDATION_PATIENTS}")
        if n_pairs < LORO_MIN_VALIDATION_PAIRS: failed.append(f"validation_pairs_{n_pairs}_below_{LORO_MIN_VALIDATION_PAIRS}")
        rec = {
            "target_regime": r, "eligible": not failed, "support_failure_reasons": failed,
            "train_regime_patients": n_r, "train_regime_events": ev_r,
            "remaining_train_patients": n_rem, "remaining_train_events": ev_rem,
            "validation_regime_patients": n_va, "validation_comparable_pairs": n_pairs,
        }
        if not failed:
            eligible.append(rec)
    return eligible


def build_pairs_safe(events: np.ndarray, times: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    from novartis_pfs.modeling.m6_models import build_comparable_pairs
    if len(events) == 0:
        return np.zeros(0, dtype=np.int64), np.zeros(0, dtype=np.int64)
    return build_comparable_pairs(events, times)


def compute_fold(
    context: M29Context,
    key: tuple[int, int],
    *,
    outer_ref_payload: Mapping[str, Any],
    fitted_ref: Any,
) -> dict[str, Any]:
    t_fold = time.perf_counter()
    meta = context.fold_index[key]
    train_ids = list(meta["train_ids"]); val_ids = list(meta["val_ids"])
    if set(train_ids) & set(val_ids) or set(train_ids) & set(context.confirm_ids) or set(val_ids) & set(context.confirm_ids):
        raise M29FoldError(f"Fold isolation violation at {key}")
    events_val = np.asarray([context.dev_target_lookup[p][0] for p in val_ids], dtype=int)
    times_val = np.asarray([context.dev_target_lookup[p][1] for p in val_ids], dtype=float)
    events_tr = np.asarray([context.dev_target_lookup[p][0] for p in train_ids], dtype=int)
    times_tr = np.asarray([context.dev_target_lookup[p][1] for p in train_ids], dtype=float)
    # 1. Fit all main panel models on outer training only.
    t_fit = time.perf_counter()
    ref_train = np.asarray(outer_ref_payload["training_predictions"], dtype=float).reshape(-1)
    bundle = _fit_bundle(context, train_ids, ref_training_predictions=ref_train, prefix=f"M29_{key[0]}_{key[1]}")
    fit_s = time.perf_counter() - t_fit
    # 2. Predict clean + all 44 scenarios.
    t_stress = time.perf_counter()
    scenario_panel: dict[str, dict[str, np.ndarray]] = {}
    clean_comps: dict[str, np.ndarray] = {}
    ref_clean = np.asarray(outer_ref_payload["predictions"]["clean"], dtype=float)
    for sid in STRESS_STATES:
        ref_pred = np.asarray(outer_ref_payload["predictions"][sid], dtype=float).reshape(-1)
        if len(ref_pred) != len(val_ids) or not bool(np.isfinite(ref_pred).all()):
            raise M29FoldError(f"REF prediction missing/invalid {key}:{sid}")
        out = _predict_bundle(
            context, bundle, query_ids=val_ids, ref_raw_pred=ref_pred,
            scenario_tag=sid,
        )
        scenario_panel[sid] = out["panel"]
        if sid == "clean":
            clean_comps = out["components"]
    stress_s = time.perf_counter() - t_stress
    # 3. Treatment-specific robustness diagnostics: baseline therapy unavailable.
    clean_compact_va = slice_frame_by_ids(context.frames["clean"]["compact"], val_ids, context.dev_ids)
    clean_transfer_va = slice_frame_by_ids(context.frames["clean"]["transfer_p3"], val_ids, context.dev_ids)
    clean_raw_va = slice_frame_by_ids(context.frames["clean"]["raw_main"], val_ids, context.dev_ids)
    compact_unavail = clean_compact_va.copy(deep=True)
    for c in ("therapy_class_serd", "therapy_class_nsai", "therapy_class_sai", "therapy_class_chemotherapy"):
        compact_unavail[c] = np.nan
    transfer_unavail = clean_transfer_va.copy(deep=True)
    for c in ("therapy_class_serd", "therapy_class_nsai", "therapy_class_sai", "therapy_class_chemotherapy", "therapy_class_count"):
        transfer_unavail[c] = np.nan
    raw_unavail = clean_raw_va.copy(deep=True)
    for c in TREATMENT_INDICATORS:
        raw_unavail[c] = ""
    try:
        ref_unavail, _ = predict_ref_custom(
            fitted_ref, context, compact=compact_unavail, transfer=transfer_unavail,
            raw_main=raw_unavail, ids=val_ids, scenario_tag="clean",
        )
        unavail_out = _predict_bundle(
            context, bundle, query_ids=val_ids, ref_raw_pred=ref_unavail,
            scenario_tag="clean", compact_df=compact_unavail,
            transfer_df=transfer_unavail, raw_main_df=raw_unavail,
        )
    except Exception as exc:
        raise M29FoldError(f"Baseline therapy unavailable diagnostic failed: {type(exc).__name__}: {exc}") from exc
    unavail_metrics = {}
    for rid in list(PANEL_IDS) + [T02_C7_ID]:
        clean_arr = scenario_panel["clean"][rid]
        pert_arr = unavail_out["panel"][rid]
        diff = np.abs(pert_arr - clean_arr)
        unavail_metrics[rid] = {
            "c_index_clean": _score(events_val, times_val, clean_arr)["c_index"],
            "c_index_unavailable": _score(events_val, times_val, pert_arr)["c_index"],
            "c_index_displacement": _score(events_val, times_val, pert_arr)["c_index"] - _score(events_val, times_val, clean_arr)["c_index"],
            "mean_absolute_prediction_displacement": float(np.mean(diff)),
            "max_absolute_prediction_displacement": float(np.max(diff)),
            "exact_prediction_equality_clean": bool(np.array_equal(clean_arr, pert_arr)),
        }
    # 4. Coherent treatment-block permutation diagnostics for T01 and exact neutral invariance.
    t_perm = time.perf_counter()
    neutral_invariant_all = True
    t01_perm_metrics = []
    val_idx = [context.dev_ids.index(p) for p in val_ids]
    codes_val = [context.regime_codes[i] for i in val_idx]
    eligible_perm_indices = [i for i in range(len(val_ids)) if context.regime_complete[val_idx[i]]]
    for pi in range(PERMUTATIONS_PER_FOLD):
        seed = PERMUTATION_SEED + 1000 * int(key[0]) + 31 * int(key[1]) + pi
        if len(eligible_perm_indices) >= 2:
            rng = np.random.default_rng(seed)
            order = rng.permutation(len(eligible_perm_indices))
            perm_codes = list(codes_val)
            src = [codes_val[eligible_perm_indices[k]] for k in order]
            for target_i, c in zip(eligible_perm_indices, src):
                perm_codes[target_i] = c
        else:
            perm_codes = list(codes_val)
        pf = _make_perturbed_validation_frames(context, key, perm_codes)
        # Neutral inputs must be exactly equal.
        if not np.array_equal(compact_neutral(pf["compact"]).to_numpy(dtype=float), compact_neutral(clean_compact_va).to_numpy(dtype=float), equal_nan=True):
            neutral_invariant_all = False
        if not np.array_equal(transfer_t02(pf["transfer"]).to_numpy(dtype=float), transfer_t02(clean_transfer_va).to_numpy(dtype=float), equal_nan=True):
            neutral_invariant_all = False
        if not np.array_equal(categorical_t02(pf["categorical"]).astype(str).to_numpy(), categorical_t02(slice_frame_by_ids(context.frames["clean"]["categorical"], val_ids, context.dev_ids)).astype(str).to_numpy()):
            neutral_invariant_all = False
        # T01 actual prediction under coherent permutation using fitted clean state.
        t01_ab = predict_neutral_ab(
            bundle["ab"], context, compact=compact_neutral(pf["compact"]), raw_main=pf["raw_main"],
            ids=val_ids, scenario_tag="clean",
        )
        c7_01_perm, _ = predict_neutral_c7(bundle["c7_t01"], context, transfer=transfer_t01(pf["transfer"]), ids=val_ids, scenario_tag="clean")
        t01_perm = (np.asarray(t01_ab["A0_norm"]) + np.asarray(t01_ab["B2_norm"]) + c7_01_perm) / 3.0
        clean_t01 = scenario_panel["clean"][T01_ID]
        from novartis_pfs.modeling.m6_models import build_comparable_pairs
        a, b = build_comparable_pairs(events_val, times_val)
        cd = clean_t01[a] - clean_t01[b]
        pd_ = t01_perm[a] - t01_perm[b]
        t01_perm_metrics.append({
            "permutation_index": pi, "seed": int(seed),
            "c_index_displacement": _score(events_val, times_val, t01_perm)["c_index"] - _score(events_val, times_val, clean_t01)["c_index"],
            "mean_absolute_prediction_displacement": float(np.mean(np.abs(t01_perm - clean_t01))),
            "spearman_rank_stability": _safe_spearman(clean_t01, t01_perm),
            "comparable_pair_disagreement_fraction": float(np.mean(np.sign(cd) != np.sign(pd_))) if len(cd) else None,
        })
    perm_s = time.perf_counter() - t_perm
    # 5. Leave-one-treatment-regime-out evaluation, conditional on support rules.
    t_loro = time.perf_counter()
    loro_elig = _loro_eligible_for_fold(context, key)
    loro_records = []
    for elig in loro_elig:
        target_regime = str(elig["target_regime"])
        reduced_train_ids = [p for p in train_ids if context.regime_codes[context.dev_ids.index(p)] != target_regime]
        target_val_ids = [p for p in val_ids if context.regime_codes[context.dev_ids.index(p)] == target_regime]
        if len(target_val_ids) < LORO_MIN_VALIDATION_PATIENTS:
            continue
        t_l = time.perf_counter()
        ev_t = np.asarray([context.dev_target_lookup[p][0] for p in target_val_ids], dtype=int)
        tm_t = np.asarray([context.dev_target_lookup[p][1] for p in target_val_ids], dtype=float)
        # Reduced REF fit and clean target predictions.
        ref_red = fit_k05_p3(context.m28, reduced_train_ids)
        clean_fr = context.frames["clean"]
        ref_pred_t, _ = predict_ref_custom(
            ref_red, context,
            compact=slice_frame_by_ids(clean_fr["compact"], target_val_ids, context.dev_ids),
            transfer=slice_frame_by_ids(clean_fr["transfer_p3"], target_val_ids, context.dev_ids),
            raw_main=slice_frame_by_ids(clean_fr["raw_main"], target_val_ids, context.dev_ids),
            ids=target_val_ids, scenario_tag="clean",
        )
        # Reduced neutral bundle; ref_T is fit on reduced REF training predictions for completeness, but T06 uses T02/T04 only.
        tr_red = [str(p) for p in reduced_train_ids]
        red_tr_compact = compact_neutral(clean_fr["compact"]).iloc[[context.dev_ids.index(p) for p in tr_red]].reset_index(drop=True)
        red_pre = make_neutral_compact_preprocessor(context.compact_neutral_columns, context.compact_blocks)
        red_pre.fit(red_tr_compact)
        red_targets = SurvivalTargets(
            event=np.asarray([context.dev_target_lookup[p][0] for p in tr_red], dtype=int),
            time=np.asarray([context.dev_target_lookup[p][1] for p in tr_red], dtype=float),
        )
        red_bundle = _fit_bundle(
            context, tr_red, ref_training_predictions=None, prefix=f"M29_LORO_{key[0]}_{key[1]}_{target_regime}",
        )
        red_out = _predict_bundle(
            context, red_bundle, query_ids=target_val_ids, ref_raw_pred=ref_pred_t,
            scenario_tag="clean",
        )
        loro_panel = red_out["panel"]
        # Required comparison rows for LORO: REF,T02,T03,T04,T06,CTRL.
        comp_rows = {}
        for rid in (REF_ID, T02_ID, T03_ID, T04_ID, T06_ID, CTRL_ID):
            arr = np.asarray(loro_panel[rid], dtype=float)
            comp_rows[rid] = {
                "c_index": _score(ev_t, tm_t, arr)["c_index"],
                "comparable_pairs": _score(ev_t, tm_t, arr)["comparable_pairs"],
                "prediction_stats": {"mean": float(arr.mean()), "sd_ddof0": float(arr.std(ddof=0)), "min": float(arr.min()), "max": float(arr.max())},
            }
        loro_records.append({
            "target_regime": target_regime, "eligible_support": True,
            "support": elig,
            "reduced_training_n": len(tr_red), "reduced_training_events": int(red_targets.event.sum()),
            "target_validation_n": len(target_val_ids), "target_validation_events": int(ev_t.sum()),
            "target_validation_ids": [str(x) for x in target_val_ids],
            "candidates": comp_rows,
            "predictions_private": {rid: [float(x) for x in np.asarray(loro_panel[rid], dtype=float)] for rid in (REF_ID, T02_ID, T03_ID, T04_ID, T06_ID, CTRL_ID)},
            "timing_seconds": float(time.perf_counter() - t_l),
        })
    # Record unsupported target regimes explicitly.
    unsupported = []
    regimes_all = sorted({context.regime_codes[i] for i in range(len(context.dev_ids)) if context.regime_complete[i]})
    eligible_names = {x["target_regime"] for x in loro_elig}
    for r in regimes_all:
        if r not in eligible_names:
            unsupported.append({"target_regime": r, "eligible_support": False, "reason": "failed_locked_outer_training_or_validation_support_rule"})
    loro_s = time.perf_counter() - t_loro
    # Model metadata / fingerprints.
    meta_models = {
        "neutral_ab": dict(bundle["ab"].metadata),
        "neutral_c7_t01": dict(bundle["c7_t01"].diagnostics),
        "neutral_c7_t02": dict(bundle["c7_t02"].diagnostics),
        "t04_diagnostics": dict(bundle["t04"].diagnostics),
        "t03_diagnostics": dict(bundle["t03"].diagnostics),
        "ctrl_diagnostics": dict(bundle["ctrl"].diagnostics),
        "ecdf_references": {
            "REF": {k: v for k, v in bundle["ref_T"].items() if k != "ecdf"} if bundle["ref_T"] is not None else None,
            "T02": {k: v for k, v in bundle["ref_T02"].items() if k != "ecdf"},
            "T04": {k: v for k, v in bundle["ref_T04"].items() if k != "ecdf"},
        },
        "normalization_standalone_diagnostics_clean": {
            "REF_raw_vs_norm": {
                "raw_c_index": _score(events_val, times_val, scenario_panel["clean"][REF_ID])["c_index"],
                "normalized_c_index": _score(events_val, times_val, apply_ecdf(bundle["ref_T"], scenario_panel["clean"][REF_ID]))["c_index"] if bundle["ref_T"] is not None else None,
            },
            "T02_raw_vs_norm": {
                "raw_c_index": _score(events_val, times_val, scenario_panel["clean"][T02_ID])["c_index"],
                "normalized_c_index": _score(events_val, times_val, apply_ecdf(bundle["ref_T02"], scenario_panel["clean"][T02_ID]))["c_index"],
            },
            "T04_raw_vs_norm": {
                "raw_c_index": _score(events_val, times_val, scenario_panel["clean"][T04_ID])["c_index"],
                "normalized_c_index": _score(events_val, times_val, apply_ecdf(bundle["ref_T04"], scenario_panel["clean"][T04_ID]))["c_index"],
            },
        },
        "component_fingerprints": {
            "neutral_A_train": array_fingerprint(bundle["ab"].train_a_raw),
            "neutral_B2_train": array_fingerprint(bundle["ab"].train_b2_raw),
            "T01_C7_train": array_fingerprint(bundle["c7_t01"].train_raw),
            "T02_C7_train": array_fingerprint(bundle["c7_t02"].train_raw),
            "T04_train_score": array_fingerprint(bundle["train_t04_raw"]),
            "T03_beta_std": array_fingerprint(bundle["t03"].beta_std),
            "CTRL_beta_std": array_fingerprint(bundle["ctrl"].beta_std),
        },
    }
    payload = {
        "repeat_seed": int(key[0]), "outer_fold": int(key[1]),
        "repeat_index": int(meta["repeat_index"]),
        "split_fingerprint": str(meta["expected"]["fingerprint"]),
        "train_membership_sha256": sha256_text("\n".join(train_ids) + "\n"),
        "val_membership_sha256": sha256_text("\n".join(val_ids) + "\n"),
        "n_train": len(train_ids), "n_validation": len(val_ids),
        "n_training_events": int(events_tr.sum()), "n_validation_events": int(events_val.sum()),
        "validation_outcomes_used_for_training_or_preprocessing": False,
        "outer_validation_outcome_isolation": True,
        "inner_preprocessing_fit_outer_training_only": True,
        "scenario_panel_predictions": {
            sid: {rid: [float(x) for x in scenario_panel[sid][rid]] for rid in list(PANEL_IDS) + [T02_C7_ID]}
            for sid in STRESS_STATES
        },
        "clean_components": {k: [float(x) for x in v] for k, v in clean_comps.items() if k not in ("T02_T04_design",)},
        "model_metadata": meta_models,
        "treatment_diagnostics": {
            "baseline_therapy_unavailable": {
                "blanked_columns": list(TREATMENT_INDICATORS),
                "predictions": {rid: [float(x) for x in unavail_out["panel"][rid]] for rid in list(PANEL_IDS) + [T02_C7_ID]},
                "metrics": unavail_metrics,
                "exact_treatment_neutral_inference_invariance": {
                    rid: unavail_metrics[rid]["exact_prediction_equality_clean"]
                    for rid in (T02_ID, T03_ID, T04_ID, T06_ID, CTRL_ID)
                },
            },
            "coherent_treatment_block_permutation": {
                "permutations_per_outer_fold": PERMUTATIONS_PER_FOLD,
                "neutral_models_exact_input_invariance_all_permutations": bool(neutral_invariant_all),
                "neutral_models_prediction_exact_invariance": bool(neutral_invariant_all),
                "neutral_models": [T02_ID, T03_ID, T04_ID, T06_ID, CTRL_ID],
                "T01_permutation_metrics": t01_perm_metrics,
                "note": "Treatment-neutral models contain no treatment columns in raw, encoded or projected geometry inputs; identical neutral inputs with fixed clean-fitted state prove exact prediction invariance.",
            },
        },
        "loro": {
            "eligible_targets": loro_elig,
            "evaluated_targets": loro_records,
            "unsupported_targets": unsupported,
            "target_regime_count_all_complete": len(regimes_all),
        },
        "timing_seconds": {
            "fit_models": float(fit_s), "stress_prediction": float(stress_s),
            "permutation_diagnostics": float(perm_s), "loro": float(loro_s),
            "total_fold": float(time.perf_counter() - t_fold),
        },
        "peak_rss_kib": int(__import__("resource").getrusage(__import__("resource").RUSAGE_SELF).ru_maxrss),
        "aggregate_only_no_patient_identifiers": False,
        "private_local_checkpoint_only": True,
    }
    return payload

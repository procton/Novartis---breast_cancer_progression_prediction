"""K03 accepted reference reconstruction and component-C stress refits for M16.2."""

from __future__ import annotations

from typing import Any, Mapping, Sequence

import numpy as np

from novartis_pfs.m14b.k03 import (
    build_clean_preprocessor,
    fit_component_c_linear,
    load_k03_schedule_cache,
    load_m7_checkpoint,
    prediction_map,
    slice_by_ids,
)
from novartis_pfs.m16_2.config import (
    ALL_SCENARIOS,
    COMPONENT_C_SCENARIOS,
    FEATURE_BLOCK_STRESSES,
    FROZEN_ROBUSTNESS,
    K03_COMPONENT_M7_IDS,
    K03_COMPONENTS,
    PRIOR_STRESSES,
    SCHEDULE_STRESSES,
)
from novartis_pfs.modeling.m7_models import TrainingReferenceECDF
from novartis_pfs.modeling.types import SurvivalTargets
from novartis_pfs.validation.metric import fold_registry_concordance


class ReferenceError(RuntimeError):
    """K03 reference or component-C reconstruction failure."""


def score_fold_preds(context: Any, key: tuple[int, int], preds: np.ndarray, label: str) -> dict[str, Any]:
    meta = context.fold_index[key]
    val_ids = list(meta["val_ids"])
    expected = meta["expected"]
    pred = np.asarray(preds, dtype=float).reshape(-1)
    if len(pred) != len(val_ids) or not bool(np.isfinite(pred).all()):
        raise ReferenceError(f"{label}: invalid predictions at {key}")
    score = fold_registry_concordance(
        np.asarray([context.targets_lookup[p][1] for p in val_ids], dtype=float),
        pred,
        np.asarray([context.targets_lookup[p][0] for p in val_ids], dtype=int),
    )
    for field in ("n_patients", "events", "censored", "comparable_pairs"):
        actual = getattr(score, "n" if field == "n_patients" else field)
        if int(actual) != int(expected[field]):
            raise ReferenceError(f"{label}: fold count mismatch {field} at {key}")
    return {"c_index": float(score.c_index), "n_patients": int(score.n), "events": int(score.events), "censored": int(score.censored), "comparable_pairs": int(score.comparable_pairs)}


def primary_from_rows(rows: Sequence[tuple[tuple[int, int], float]]) -> tuple[float, dict[int, float]]:
    by_rep: dict[int, list[float]] = {}
    for (seed, _fold), value in rows:
        by_rep.setdefault(int(seed), []).append(float(value))
    rep_means = {seed: float(np.mean(vals)) for seed, vals in by_rep.items()}
    return float(np.mean(list(rep_means.values()))), rep_means


def load_reference_folds(context: Any) -> None:
    ref = context.config["reference_k03"]
    comp_order = list(K03_COMPONENTS)
    comp_map = dict(K03_COMPONENT_M7_IDS)
    tol = 1e-9
    checkpoint_count = 0
    schedule_count = 0
    folds: dict[tuple[int, int], dict[str, Any]] = {}
    clean_entries: list[tuple[tuple[int, int], float]] = []
    scen_entries: dict[str, list[tuple[tuple[int, int], float]]] = {
        sid: [] for sid in FROZEN_ROBUSTNESS + SCHEDULE_STRESSES
    }
    for key in sorted(context.fold_index):
        meta = context.fold_index[key]
        val_ids = list(meta["val_ids"])
        split_fp = str(meta["expected"]["fingerprint"])
        comp_norm_clean: dict[str, np.ndarray] = {}
        comp_raw_clean: dict[str, np.ndarray] = {}
        comp_train_ref: dict[str, np.ndarray] = {}
        comp_frozen_norm: dict[str, dict[str, np.ndarray]] = {sid: {} for sid in FROZEN_ROBUSTNESS}
        comp_frozen_raw_c: dict[str, np.ndarray] = {}
        normalizers: dict[str, TrainingReferenceECDF] = {}
        for comp in comp_order:
            cid = comp_map[comp]
            raw = load_m7_checkpoint(context.repo_root, ref, cid, key, split_fp)
            checkpoint_count += 1
            cmap = prediction_map(raw["clean_predictions"])
            if sorted(cmap) != val_ids:
                raise ReferenceError(f"M7 clean prediction IDs mismatch: {cid}:{key}")
            raw_clean = np.asarray([cmap[p] for p in val_ids], dtype=float)
            train_ref = np.asarray(raw["training_reference_scores"], dtype=float)
            if len(train_ref) != len(meta["train_ids"]) or not bool(np.isfinite(train_ref).all()):
                raise ReferenceError(f"M7 training reference invalid: {cid}:{key}")
            nz = TrainingReferenceECDF.fit(train_ref)
            comp_raw_clean[comp] = raw_clean
            comp_train_ref[comp] = train_ref
            comp_norm_clean[comp] = np.asarray(nz.transform(raw_clean), dtype=float)
            normalizers[comp] = nz
            if set(raw["scenario_predictions"]) != set(FROZEN_ROBUSTNESS):
                raise ReferenceError(f"M7 frozen scenario keys mismatch: {cid}:{key}")
            for sid in FROZEN_ROBUSTNESS:
                smap = prediction_map(raw["scenario_predictions"][sid])
                if sorted(smap) != val_ids:
                    raise ReferenceError(f"M7 scenario IDs mismatch: {cid}:{key}:{sid}")
                raw_arr = np.asarray([smap[p] for p in val_ids], dtype=float)
                comp_frozen_norm[sid][comp] = np.asarray(nz.transform(raw_arr), dtype=float)
                if comp == "component_c_rank_transfer":
                    comp_frozen_raw_c[sid] = raw_arr
        clean_ens = np.mean(np.vstack([comp_norm_clean[c] for c in comp_order]), axis=0)
        clean_score = score_fold_preds(context, key, clean_ens, f"REF_K03:clean:{key}")
        clean_entries.append((key, clean_score["c_index"]))
        scenario_predictions: dict[str, np.ndarray | None] = {}
        for sid in FROZEN_ROBUSTNESS:
            ens = np.mean(np.vstack([comp_frozen_norm[sid][c] for c in comp_order]), axis=0)
            scenario_predictions[sid] = ens.astype(float)
            scen_entries[sid].append((key, score_fold_preds(context, key, ens, f"REF_K03:{sid}:{key}")["c_index"]))
        sched = load_k03_schedule_cache(context.repo_root, ref, key, split_fp)
        schedule_count += 1
        if float(np.max(np.abs(sched["clean"] - clean_ens))) > tol:
            raise ReferenceError(f"K03 schedule cache clean mismatch: {key}")
        for sid in SCHEDULE_STRESSES:
            arr = np.asarray(sched[f"scenario_{sid}"], dtype=float)
            scenario_predictions[sid] = arr.astype(float)
            scen_entries[sid].append((key, score_fold_preds(context, key, arr, f"REF_K03:{sid}:{key}")["c_index"]))
        for sid in FEATURE_BLOCK_STRESSES:
            scenario_predictions[sid] = None if sid in PRIOR_STRESSES else clean_ens.astype(float)
        folds[key] = {
            "clean": clean_ens,
            "clean_score": clean_score,
            "scenario_predictions": scenario_predictions,
            "val_ids": val_ids,
            "component_norm_clean": comp_norm_clean,
            "component_raw_clean": comp_raw_clean,
            "component_train_ref": comp_train_ref,
            "component_frozen_norm": comp_frozen_norm,
            "component_frozen_raw_c": comp_frozen_raw_c,
            "component_normalizers": normalizers,
            "component_c_diagnostics": None,
        }
    if checkpoint_count != int(ref["expected_component_checkpoints"]):
        raise ReferenceError("Expected 45 M7 component checkpoints verified")
    if schedule_count != int(ref["expected_schedule_caches"]):
        raise ReferenceError("Expected 15 K03 schedule caches verified")
    clean_primary, rep_means = primary_from_rows(clean_entries)
    frozen_primary = {sid: primary_from_rows(scen_entries[sid])[0] for sid in FROZEN_ROBUSTNESS}
    schedule_primary = {sid: primary_from_rows(scen_entries[sid])[0] for sid in SCHEDULE_STRESSES}
    worst_frozen = min(frozen_primary, key=lambda s: (frozen_primary[s], s))
    worst_schedule = min(schedule_primary, key=lambda s: (schedule_primary[s], s))
    mean_frozen = float(np.mean(list(frozen_primary.values())))
    mean_schedule = float(np.mean(list(schedule_primary.values())))
    exp = context.config["expected_k03_reference"]
    checks = {
        "clean_primary": abs(clean_primary - exp["clean_primary"]) <= tol,
        "repeat_2027_primary": abs(rep_means[2027] - exp["repeat_2027_primary"]) <= tol,
        "worst_frozen_scenario": worst_frozen == exp["worst_frozen_scenario"],
        "worst_frozen_primary": abs(frozen_primary[worst_frozen] - exp["worst_frozen_primary"]) <= tol,
        "mean_frozen_primary": abs(mean_frozen - exp["mean_frozen_primary"]) <= tol,
        "worst_schedule_scenario": worst_schedule == exp["worst_schedule_scenario"],
        "worst_schedule_primary": abs(schedule_primary[worst_schedule] - exp["worst_schedule_primary"]) <= 1e-8,
        "mean_schedule_primary": abs(mean_schedule - exp["mean_schedule_primary"]) <= 1e-8,
    }
    if not all(checks.values()):
        raise ReferenceError(f"K03 reference reconstruction failed: {checks}")
    context.reference_folds = folds
    context.reference_metrics = {
        "status": "PASS",
        "all_reference_checks_passed": True,
        "checks": checks,
        "numerical_parity_tolerance": tol,
        "m7_component_checkpoints_verified": checkpoint_count,
        "k03_schedule_caches_verified": schedule_count,
        "reconstructed_clean_primary": clean_primary,
        "reconstructed_repeat_means": {str(k): v for k, v in sorted(rep_means.items())},
        "reconstructed_worst_frozen_scenario": worst_frozen,
        "reconstructed_worst_frozen_primary": frozen_primary[worst_frozen],
        "reconstructed_mean_frozen_primary": mean_frozen,
        "reconstructed_worst_schedule_scenario": worst_schedule,
        "reconstructed_worst_schedule_primary": schedule_primary[worst_schedule],
        "reconstructed_mean_schedule_primary": mean_schedule,
        "frozen_scenario_primaries": frozen_primary,
        "schedule_scenario_primaries": schedule_primary,
    }


def ensure_component_c(context: Any, key: tuple[int, int]) -> dict[str, Any]:
    if key in context.component_c_ready:
        cached = context.store.load_component_c(key, str(context.fold_index[key]["expected"]["fingerprint"]))
        if cached is not None:
            return cached
    meta = context.fold_index[key]
    split_fp = str(meta["expected"]["fingerprint"])
    cached = context.store.load_component_c(key, split_fp)
    if cached is not None and set(cached.get("normalized_by_scenario", {}).keys()) >= set(COMPONENT_C_SCENARIOS):
        rf = context.reference_folds[key]
        for sid in PRIOR_STRESSES:
            c = np.asarray(cached["normalized_by_scenario"][sid], dtype=float)
            a = np.asarray(rf["component_norm_clean"]["component_a_aft_ecog"], dtype=float)
            b = np.asarray(rf["component_norm_clean"]["component_b_xgbcox_ecog"], dtype=float)
            rf["scenario_predictions"][sid] = ((a + b + c) / 3.0).astype(float)
            rf["component_c_scenarios"] = cached["normalized_by_scenario"]
        context.component_c_ready.add(key)
        context.cache_hits.append(f"component_c:{key[0]}:{key[1]}")
        return cached
    train_ids = list(meta["train_ids"])
    val_ids = list(meta["val_ids"])
    clean_transfer = context.transfer_raw_frames["clean"]
    cols = list(clean_transfer.columns)
    train_raw = slice_by_ids(clean_transfer, train_ids, context.dev_ids)
    val_raw = slice_by_ids(clean_transfer, val_ids, context.dev_ids)
    pre = build_clean_preprocessor(cols, feature_blocks=context.transfer_blocks, extra_aux_feature=False)
    pre.fit(train_raw)
    X_train = pre.transform(train_raw)
    targets = SurvivalTargets(
        event=np.asarray([context.targets_lookup[p][0] for p in train_ids], dtype=int),
        time=np.asarray([context.targets_lookup[p][1] for p in train_ids], dtype=float),
    )
    model = fit_component_c_linear(X_train, targets, prefix=f"M16_2_COMP_C_{key[0]}_{key[1]}")
    raw_train_ref = np.asarray(model.predict(X_train), dtype=float)
    accepted_train_ref = np.asarray(context.reference_folds[key]["component_train_ref"]["component_c_rank_transfer"], dtype=float)
    diff_train = float(np.max(np.abs(raw_train_ref - accepted_train_ref)))
    norm_c = TrainingReferenceECDF.fit(raw_train_ref)
    X_val = pre.transform(val_raw)
    clean_raw = np.asarray(model.predict(X_val), dtype=float)
    accepted_clean_raw = np.asarray(context.reference_folds[key]["component_raw_clean"]["component_c_rank_transfer"], dtype=float)
    diff_clean = float(np.max(np.abs(clean_raw - accepted_clean_raw)))
    clean_norm = np.asarray(norm_c.transform(clean_raw), dtype=float)
    accepted_clean_norm = np.asarray(context.reference_folds[key]["component_norm_clean"]["component_c_rank_transfer"], dtype=float)
    diff_clean_norm = float(np.max(np.abs(clean_norm - accepted_clean_norm)))
    parity = {
        "training_reference_max_abs_diff_vs_accepted": diff_train,
        "clean_raw_prediction_max_abs_diff_vs_accepted": diff_clean,
        "clean_normalized_prediction_max_abs_diff_vs_accepted": diff_clean_norm,
        "parity_tolerance": 1e-9,
    }
    if max(diff_train, diff_clean, diff_clean_norm) > 1e-9:
        raise ReferenceError(f"K03 component C clean parity failed for {key}: {parity}")
    normalized: dict[str, list[float]] = {}
    for sid in COMPONENT_C_SCENARIOS:
        val_raw_s = slice_by_ids(context.transfer_raw_frames[sid], val_ids, context.dev_ids)
        if list(val_raw_s.columns) != cols:
            raise ReferenceError(f"Transfer stress columns mismatch for component C: {sid}")
        raw_s = np.asarray(model.predict(pre.transform(val_raw_s)), dtype=float)
        norm_s = np.asarray(norm_c.transform(raw_s), dtype=float)
        if not bool(np.isfinite(norm_s).all()):
            raise ReferenceError(f"Non-finite component C stress prediction: {key}:{sid}")
        normalized[sid] = norm_s.astype(float).tolist()
    diag = getattr(model, "diagnostics", None)
    uniform_diag = {}
    if isinstance(diag, Mapping):
        for k in ("n_pairs", "n_comparable_pairs", "iterations", "optimizer_success", "objective_value", "l2", "n_features", "pair_weighting"):
            if k in diag:
                uniform_diag[k] = diag[k]
    saved = context.store.save_component_c(key, split_fp, {
        "component_c_parity": parity,
        "normalized_by_scenario": normalized,
        "uniform_linear_ranking_diagnostics": uniform_diag,
        "reference_formula": "accepted K03 component C clean/frozen normalized predictions; schedule/prior stresses from deterministic clean-fitted accepted component C refit",
    })
    rf = context.reference_folds[key]
    rf["component_c_scenarios"] = saved["normalized_by_scenario"]
    rf["component_c_diagnostics"] = uniform_diag
    for sid in PRIOR_STRESSES:
        c = np.asarray(saved["normalized_by_scenario"][sid], dtype=float)
        a = np.asarray(rf["component_norm_clean"]["component_a_aft_ecog"], dtype=float)
        b = np.asarray(rf["component_norm_clean"]["component_b_xgbcox_ecog"], dtype=float)
        rf["scenario_predictions"][sid] = ((a + b + c) / 3.0).astype(float)
    context.component_c_ready.add(key)
    context.cache_misses.append(f"component_c:{key[0]}:{key[1]}")
    return saved


def component_c_for_scenario(context: Any, key: tuple[int, int], sid: str) -> np.ndarray:
    rf = context.reference_folds[key]
    if sid in COMPONENT_C_SCENARIOS:
        comp_c = ensure_component_c(context, key)
        return np.asarray(comp_c["normalized_by_scenario"][sid], dtype=float)
    if sid in FROZEN_ROBUSTNESS:
        return np.asarray(rf["component_frozen_norm"][sid]["component_c_rank_transfer"], dtype=float)
    return np.asarray(rf["component_norm_clean"]["component_c_rank_transfer"], dtype=float)

"""M29 metric aggregation, comparisons, robustness, LORO, K06 feasibility and decision."""

from __future__ import annotations

import math
from typing import Any, Mapping, Sequence

import numpy as np
import pandas as pd
from scipy.stats import kendalltau, pearsonr, spearmanr

from novartis_pfs.m23.metrics import aggregate_scores, paired_fold_delta
from novartis_pfs.modeling.m6_models import build_comparable_pairs
from novartis_pfs.validation.metric import fold_registry_concordance

from .config import (
    AB_ELIGIBLE_IDS, ALL_44, BOOTSTRAP_REPLICATES, BOOTSTRAP_SEED, CTRL_ID,
    DIAGNOSTIC_COMPONENT_IDS, DUPLICATE_EFFECTIVE_EXCLUSIONS, FROZEN_SCENARIOS,
    HO_SCENARIOS, INCOMPLETE_REGIME, M29_CONFIG_FILE_SHA256, MIN_WITHIN_PAIR_FRACTION,
    PANEL_IDS, REF_ID, ROUTE_A, ROUTE_B, ROUTE_C, ROUTE_C_ELIGIBLE_IDS,
    SCHEDULE_SCENARIOS, STRESS_STATES, T01_ID, T02_C7_ID, T02_ID, T03_ID,
    T04_ID, T05_ID, T06_ID, TRANSFER_PROXY_8,
)

ROWS_ALL = tuple(PANEL_IDS) + (T02_C7_ID,)


class M29EvaluationError(RuntimeError):
    """Invalid M29 metric, comparison, robustness or decision evaluation."""


def _safe_pearson(a: np.ndarray, b: np.ndarray) -> float | None:
    if len(a) < 2 or np.std(a) == 0.0 or np.std(b) == 0.0:
        return None
    v = float(pearsonr(a, b).statistic)
    return v if np.isfinite(v) else None


def _safe_spearman(a: np.ndarray, b: np.ndarray) -> float | None:
    if len(a) < 2 or np.std(a) == 0.0 or np.std(b) == 0.0:
        return None
    v = float(spearmanr(a, b).statistic)
    return v if np.isfinite(v) else None


def _safe_kendall(a: np.ndarray, b: np.ndarray) -> float | None:
    if len(a) < 2 or np.std(a) == 0.0 or np.std(b) == 0.0:
        return None
    v = float(kendalltau(a, b, variant="b").statistic)
    return v if np.isfinite(v) else None


def _shrink_summary(vals: Sequence[float]) -> dict[str, Any]:
    a = np.asarray([float(v) for v in vals if v is not None and np.isfinite(float(v))], dtype=float)
    if len(a) == 0:
        return {"n": 0, "mean": None, "sd_ddof1": None, "min": None, "max": None}
    return {"n": int(len(a)), "mean": float(a.mean()), "sd_ddof1": float(a.std(ddof=1)) if len(a) > 1 else 0.0,
            "min": float(a.min()), "max": float(a.max())}


def _fold_predictions(context: Any, key: tuple[int, int], payload: Mapping[str, Any], row: str, sid: str) -> np.ndarray:
    meta = context.fold_index[key]
    arr = np.asarray(payload["scenario_panel_predictions"][sid][row], dtype=float).reshape(-1)
    val_ids = list(meta["val_ids"])
    if len(arr) != len(val_ids) or not bool(np.isfinite(arr).all()):
        raise M29EvaluationError(f"Invalid panel prediction {row}:{sid}:{key}")
    return arr


def _pair_units(pred: np.ndarray, a: np.ndarray, b: np.ndarray) -> np.ndarray:
    diff = pred[a] - pred[b]
    return (diff > 0).astype(float) + 0.5 * (diff == 0).astype(float)


def build_aggregates(context: Any, fold_payloads: Mapping[tuple[int, int], Mapping[str, Any]]) -> dict[str, Any]:
    keys = sorted(context.fold_index)
    if len(keys) != 15 or set(fold_payloads) != set(keys):
        raise M29EvaluationError("Expected 15 complete outer fold payloads")
    row_list = list(ROWS_ALL)
    panel_arrays: dict[str, dict[str, dict[tuple[int, int], np.ndarray]]] = {sid: {r: {} for r in row_list} for sid in STRESS_STATES}
    fold_scores: dict[str, dict[str, dict[tuple[int, int], float]]] = {sid: {r: {} for r in row_list} for sid in STRESS_STATES}
    clean_within_fold: dict[str, dict[tuple[int, int], float | None]] = {r: {} for r in row_list}
    clean_cross_fold: dict[str, dict[tuple[int, int], float | None]] = {r: {} for r in row_list}
    clean_pair_changed_within: dict[str, dict[tuple[int, int], float | None]] = {r: {} for r in row_list}
    clean_pair_changed_cross: dict[str, dict[tuple[int, int], float | None]] = {r: {} for r in row_list}
    category_counts_total = {"P1": 0, "P2": 0, "P3": 0, "P4": 0}
    for key in keys:
        meta = context.fold_index[key]
        val_ids = list(meta["val_ids"])
        events = np.asarray([context.dev_target_lookup[p][0] for p in val_ids], dtype=int)
        times = np.asarray([context.dev_target_lookup[p][1] for p in val_ids], dtype=float)
        val_idx = [context.dev_ids.index(p) for p in val_ids]
        codes = np.asarray([context.regime_codes[i] for i in val_idx], dtype=object)
        complete = np.asarray([context.regime_complete[i] for i in val_idx], dtype=bool)
        a, b = build_comparable_pairs(events, times)
        both = complete[a] & complete[b]
        p1 = both & (codes[a] == codes[b])
        p2 = both & (codes[a] != codes[b])
        p3 = complete[a] ^ complete[b]
        p4 = (~complete[a]) & (~complete[b])
        category_counts_total["P1"] += int(p1.sum()); category_counts_total["P2"] += int(p2.sum())
        category_counts_total["P3"] += int(p3.sum()); category_counts_total["P4"] += int(p4.sum())
        for sid in STRESS_STATES:
            for row in row_list:
                pred = _fold_predictions(context, key, fold_payloads[key], row, sid)
                panel_arrays[sid][row][key] = pred
                sc = fold_registry_concordance(times, pred, events)
                exp = meta["expected"]
                for field, actual in (("n_patients", sc.n), ("events", sc.events), ("censored", sc.censored), ("comparable_pairs", sc.comparable_pairs)):
                    if int(actual) != int(exp[field]):
                        raise M29EvaluationError(f"Fold count mismatch {field}: {row}:{sid}:{key}")
                fold_scores[sid][row][key] = float(sc.c_index)
                if sid == "clean":
                    u = _pair_units(pred, a, b)
                    clean_within_fold[row][key] = float(u[p1].mean()) if p1.any() else None
                    clean_cross_fold[row][key] = float(u[p2].mean()) if p2.any() else None
    # Pairwise rank-change within/cross on clean vs REF.
    for row in row_list:
        for key in keys:
            c = panel_arrays["clean"][row][key]
            r = panel_arrays["clean"][REF_ID][key]
            val_ids = list(context.fold_index[key]["val_ids"])
            events = np.asarray([context.dev_target_lookup[p][0] for p in val_ids], dtype=int)
            times = np.asarray([context.dev_target_lookup[p][1] for p in val_ids], dtype=float)
            a, b = build_comparable_pairs(events, times)
            val_idx = [context.dev_ids.index(p) for p in val_ids]
            codes = np.asarray([context.regime_codes[i] for i in val_idx], dtype=object)
            complete = np.asarray([context.regime_complete[i] for i in val_idx], dtype=bool)
            both = complete[a] & complete[b]
            p1 = both & (codes[a] == codes[b])
            p2 = both & (codes[a] != codes[b])
            clean_pair_changed_within[row][key] = float(np.mean(np.sign(c[a] - c[b])[p1] != np.sign(r[a] - r[b])[p1])) if p1.any() else None
            clean_pair_changed_cross[row][key] = float(np.mean(np.sign(c[a] - c[b])[p2] != np.sign(r[a] - r[b])[p2])) if p2.any() else None
    scenario_primaries: dict[str, dict[str, float]] = {
        row: {sid: float(aggregate_scores(fold_scores[sid][row], context.fold_index)["primary_c_index"]) for sid in STRESS_STATES}
        for row in row_list
    }
    clean_aggregates = {row: aggregate_scores(fold_scores["clean"][row], context.fold_index) for row in row_list}
    def _agg_subset(fold_dict):
        vals = [v for v in fold_dict.values() if v is not None]
        if not vals:
            return None
        per_rep = {}
        for key, v in fold_dict.items():
            if v is not None:
                per_rep.setdefault(str(key[0]), []).append(float(v))
        rep_means = {k: float(np.mean(v)) for k, v in sorted(per_rep.items())}
        return {"primary": float(np.mean(list(rep_means.values()))), "repeat_means": rep_means,
                "fold_count_non_null": len(vals), "fold_mean": float(np.mean(vals))}
    clean_within = {row: _agg_subset(clean_within_fold[row]) for row in row_list}
    clean_cross = {row: _agg_subset(clean_cross_fold[row]) for row in row_list}
    rank_change_within = {row: _agg_subset(clean_pair_changed_within[row]) for row in row_list}
    rank_change_cross = {row: _agg_subset(clean_pair_changed_cross[row]) for row in row_list}
    return {
        "keys": keys, "panel_arrays": panel_arrays, "fold_scores": fold_scores,
        "scenario_primaries": scenario_primaries, "clean_aggregates": clean_aggregates,
        "clean_within_fold": clean_within_fold, "clean_cross_fold": clean_cross_fold,
        "clean_within": clean_within, "clean_cross": clean_cross,
        "rank_change_within": rank_change_within, "rank_change_cross": rank_change_cross,
        "pair_category_counts_total": category_counts_total,
    }


def _prediction_tie_stats(context: Any, arrs: Mapping[tuple[int, int], np.ndarray]) -> dict[str, Any]:
    comp_ties = []
    all_ties = []
    for key in sorted(context.fold_index):
        val_ids = list(context.fold_index[key]["val_ids"])
        events = np.asarray([context.dev_target_lookup[p][0] for p in val_ids], dtype=int)
        times = np.asarray([context.dev_target_lookup[p][1] for p in val_ids], dtype=float)
        arr = arrs[key]
        a, b = build_comparable_pairs(events, times)
        comp_ties.append(float(np.mean(arr[a] == arr[b])) if len(a) else 0.0)
        all_ties.append(float(np.mean(arr[:, None] == arr[None, :])))
    return {"comparable_prediction_tie_fraction_mean": float(np.mean(comp_ties)),
            "comparable_prediction_tie_fraction_max": float(np.max(comp_ties)),
            "all_pairs_prediction_tie_fraction_mean": float(np.mean(all_ties))}


def _rank_agreement(context: Any, arrays: Mapping[tuple[int, int], np.ndarray], ref_arrays: Mapping[tuple[int, int], np.ndarray]) -> dict[str, Any]:
    sps, kts = [], []
    changed = total = 0
    for key in sorted(context.fold_index):
        a = arrays[key]; b = ref_arrays[key]
        sp = _safe_spearman(a, b); kt = _safe_kendall(a, b)
        if sp is not None: sps.append(sp)
        if kt is not None: kts.append(kt)
        ra = pd.Series(a).rank(method="average").to_numpy()
        rb = pd.Series(b).rank(method="average").to_numpy()
        changed += int(np.sum(np.abs(ra - rb) > 1e-12)); total += len(a)
    return {"within_fold_spearman_mean": float(np.mean(sps)) if sps else None,
            "min": float(min(sps)) if sps else None, "max": float(max(sps)) if sps else None,
            "within_fold_kendall_tau_b_mean": float(np.mean(kts)) if kts else None,
            "rank_changed_row_fraction": float(changed / total) if total else None}


def build_cv_results(context: Any, agg: Mapping[str, Any], fold_payloads: Mapping[tuple[int, int], Mapping[str, Any]]) -> dict[str, Any]:
    keys = agg["keys"]; fold_scores = agg["fold_scores"]
    rows_out = []
    for idx, rid in enumerate(list(PANEL_IDS) + [T02_C7_ID], start=1):
        clean = agg["clean_aggregates"][rid]
        d = paired_fold_delta(fold_scores["clean"][rid], fold_scores["clean"][REF_ID], context.fold_index)
        if rid == REF_ID:
            d = {"observed_primary_delta": 0.0, "fold_deltas": {f"{k[0]}:{k[1]}": 0.0 for k in keys},
                 "repeat_mean_deltas": {r: 0.0 for r in clean["repeat_means"].keys()},
                 "fold_wins": 0, "fold_losses": 0, "fold_ties": 15, "min_fold_delta": 0.0,
                 "max_fold_delta": 0.0, "nonnegative_fold_count": 15, "positive_repeat_delta_count": 0}
        nonneg_repeat = int(sum(1 for v in d["repeat_mean_deltas"].values() if float(v) >= 0.0))
        rows_out.append({
            "panel_row": idx if rid in PANEL_IDS else None,
            "candidate_id": rid,
            "role": "diagnostic_component_not_selectable" if rid == T02_C7_ID else next(p["role"] for p in config_panel_lookup()),
            "selectable_panel_row": rid in PANEL_IDS,
            "clean_primary": float(clean["primary_c_index"]),
            "repeat_means": clean["repeat_means"], "fold_scores": clean["fold_scores"],
            "repeat_sd_ddof1": clean["repeat_sd_ddof1"],
            "fold_sd_ddof1": float(clean["fold_sd_ddof1"]),
            "fold_min": float(clean["fold_min"]), "fold_max": float(clean["fold_max"]), "fold_range": float(clean["fold_range"]),
            "pair_count_weighted_within_fold_sensitivity": float(clean["pair_count_weighted_within_fold_sensitivity"]),
            "comparable_pairs_total_15fold": int(clean["comparable_pairs_total_15fold"]),
            "within_treatment_concordance": agg["clean_within"][rid],
            "cross_treatment_concordance": agg["clean_cross"][rid],
            "within_regime_rank_change_fraction_vs_REF": agg["rank_change_within"][rid],
            "cross_regime_rank_change_fraction_vs_REF": agg["rank_change_cross"][rid],
            "prediction_rank_agreement_vs_REF_K05_P3": _rank_agreement(context, agg["panel_arrays"]["clean"][rid], agg["panel_arrays"]["clean"][REF_ID]),
            "prediction_tie_statistics": _prediction_tie_stats(context, agg["panel_arrays"]["clean"][rid]),
            "paired_vs_REF_K05_P3": {
                "observed_primary_delta": float(d["observed_primary_delta"]),
                "repeat_mean_deltas": d["repeat_mean_deltas"],
                "positive_repeat_delta_count": int(d["positive_repeat_delta_count"]),
                "nonnegative_repeat_delta_count": nonneg_repeat,
                "fold_wins": int(d["fold_wins"]), "fold_losses": int(d["fold_losses"]), "fold_ties": int(d["fold_ties"]),
                "nonnegative_fold_count": int(d["nonnegative_fold_count"]),
                "fold_deltas": d["fold_deltas"], "min_fold_delta": float(d["min_fold_delta"]),
                "max_fold_delta": float(d["max_fold_delta"]),
                "fold_delta_sd_ddof1": float(np.std(list(d["fold_deltas"].values()), ddof=1)),
            },
        })
    return {
        "schema_version": "m29-cv-results-v1", "milestone": "M29", "date": "2026-12-29",
        "config_file_sha256": M29_CONFIG_FILE_SHA256, "aggregate_only_no_patient_identifiers": True,
        "primary_metric": "mean over repeats of per-repeat mean outer-fold official Harrell C-index, equal weight across three repeats",
        "reference_expected_clean_primary": 0.6521840059161509,
        "reference_reconstructed_clean_primary": float(agg["clean_aggregates"][REF_ID]["primary_c_index"]),
        "comparable_pairs_by_category_pooled_15fold": agg["pair_category_counts_total"],
        "rows": rows_out,
    }


def config_panel_lookup():
    # local static role map to avoid config loading during evaluation; matches locked config exactly.
    return (
        {"id": REF_ID, "role": "authoritative_unmodified_reference"},
        {"id": T01_ID, "role": "eligible_intervention"},
        {"id": T02_ID, "role": "eligible_intervention"},
        {"id": T03_ID, "role": "eligible_intervention"},
        {"id": T04_ID, "role": "eligible_intervention"},
        {"id": T05_ID, "role": "eligible_intervention"},
        {"id": T06_ID, "role": "eligible_intervention"},
        {"id": CTRL_ID, "role": "diagnostic_control_not_eligible"},
    )


def _comparison_metrics(context: Any, agg: Mapping[str, Any], cand: str, comp: str) -> dict[str, Any]:
    keys = agg["keys"]
    arrays = agg["panel_arrays"]["clean"]; fold_scores = agg["fold_scores"]["clean"]
    c_arrs = arrays[cand]; r_arrs = arrays[comp]
    d = paired_fold_delta(fold_scores[cand], fold_scores[comp], context.fold_index)
    spearmans, kendalls, pearsons = [], [], []
    pair_count = disagreement_count = 0
    strict_rec = strict_lost = 0
    rec_eq = lost_eq = 0.0
    cand_units_dis = ref_units_dis = 0.0
    correct_flips = incorrect_flips = 0
    within_dis = cross_dis = within_cnt = cross_cnt = 0
    rank_changed_within = rank_changed_cross = 0
    max_abs_diff = sum_abs_diff = 0.0
    changed_rows = total_rows = 0
    for key in keys:
        c = c_arrs[key]; r = r_arrs[key]
        val_ids = list(context.fold_index[key]["val_ids"])
        events = np.asarray([context.dev_target_lookup[p][0] for p in val_ids], dtype=int)
        times = np.asarray([context.dev_target_lookup[p][1] for p in val_ids], dtype=float)
        a, b = build_comparable_pairs(events, times)
        if len(a) != int(context.fold_index[key]["expected"]["comparable_pairs"]):
            raise M29EvaluationError(f"Pair count mismatch at {key}")
        sp = _safe_spearman(c, r); kt = _safe_kendall(c, r); pe = _safe_pearson(c, r)
        if sp is not None: spearmans.append(sp)
        if kt is not None: kendalls.append(kt)
        if pe is not None: pearsons.append(pe)
        rc = pd.Series(c).rank(method="average").to_numpy(); rr = pd.Series(r).rank(method="average").to_numpy()
        ad = np.abs(c - r)
        max_abs_diff = max(max_abs_diff, float(ad.max()))
        sum_abs_diff += float(ad.sum())
        changed_rows += int(np.sum(ad > 1e-12)); total_rows += len(c)
        cd = c[a] - c[b]; rd = r[a] - r[b]
        cu = (cd > 0).astype(float) + 0.5 * (cd == 0).astype(float)
        ru = (rd > 0).astype(float) + 0.5 * (rd == 0).astype(float)
        diff = cu - ru
        strict_rec += int(np.sum((ru == 0.0) & (cu == 1.0)))
        strict_lost += int(np.sum((ru == 1.0) & (cu == 0.0)))
        rec_eq += float(np.sum(np.maximum(diff, 0.0))); lost_eq += float(np.sum(np.maximum(-diff, 0.0)))
        dis = np.sign(cd) != np.sign(rd)
        dis_count = int(dis.sum())
        pair_count += int(len(a)); disagreement_count += dis_count
        cand_units_dis += float(cu[dis].sum()); ref_units_dis += float(ru[dis].sum())
        correct_flips += int(np.sum(dis & (cu > ru))); incorrect_flips += int(np.sum(dis & (cu < ru)))
        val_idx = [context.dev_ids.index(p) for p in val_ids]
        codes = np.asarray([context.regime_codes[i] for i in val_idx], dtype=object)
        complete = np.asarray([context.regime_complete[i] for i in val_idx], dtype=bool)
        p1 = (complete[a] & complete[b]) & (codes[a] == codes[b])
        p2 = (complete[a] & complete[b]) & (codes[a] != codes[b])
        within_cnt += int(p1.sum()); cross_cnt += int(p2.sum())
        within_dis += int(dis[p1].sum()); cross_dis += int(dis[p2].sum())
        rank_changed_within += int(np.sum((np.abs(rc - rr) > 1e-12)[np.unique(a[p1].tolist() + b[p1].tolist())])) if p1.any() else 0
        rank_changed_cross += int(np.sum((np.abs(rc - rr) > 1e-12)[np.unique(a[p2].tolist() + b[p2].tolist())])) if p2.any() else 0
    nonneg_rep = int(sum(1 for v in d["repeat_mean_deltas"].values() if float(v) >= 0.0))
    return {
        "candidate": cand, "comparator": comp,
        "candidate_primary": float(aggregate_scores(fold_scores[cand], context.fold_index)["primary_c_index"]),
        "comparator_primary": float(aggregate_scores(fold_scores[comp], context.fold_index)["primary_c_index"]),
        "observed_primary_delta": float(d["observed_primary_delta"]),
        "repeat_mean_deltas": d["repeat_mean_deltas"],
        "positive_repeat_delta_count": int(d["positive_repeat_delta_count"]),
        "nonnegative_repeat_delta_count": nonneg_rep,
        "fold_wins": int(d["fold_wins"]), "fold_losses": int(d["fold_losses"]), "fold_ties": int(d["fold_ties"]),
        "nonnegative_fold_count": int(d["nonnegative_fold_count"]),
        "fold_deltas": d["fold_deltas"], "min_fold_delta": float(d["min_fold_delta"]), "max_fold_delta": float(d["max_fold_delta"]),
        "fold_delta_mean": float(d["fold_delta_mean"]), "fold_delta_sd_ddof1": float(np.std(list(d["fold_deltas"].values()), ddof=1)),
        "within_fold_pearson_mean": float(np.mean(pearsons)) if pearsons else None,
        "within_fold_spearman_mean": float(np.mean(spearmans)) if spearmans else None,
        "within_fold_spearman_min": float(min(spearmans)) if spearmans else None,
        "within_fold_spearman_max": float(max(spearmans)) if spearmans else None,
        "within_fold_kendall_tau_b_mean": float(np.mean(kendalls)) if kendalls else None,
        "comparable_pair_instances_total_15repeated_folds": int(pair_count),
        "pair_count_note": "Sum over 15 repeated outer folds; descriptive repeated-fold pair instances, not independent patient evidence.",
        "strictly_recovered_pairs_0_to_1": int(strict_rec), "strictly_lost_pairs_1_to_0": int(strict_lost),
        "tie_adjusted_recovered_equivalent_pairs": float(rec_eq), "tie_adjusted_lost_equivalent_pairs": float(lost_eq),
        "net_equivalent_pair_improvement": float(rec_eq - lost_eq),
        "ranking_disagreement_count": int(disagreement_count),
        "ranking_disagreement_fraction_pooled_repeated_folds": float(disagreement_count / pair_count) if pair_count else None,
        "ranking_disagreement_fraction_mean_within_fold": None,
        "disagreement_pair_concordance_candidate": float(cand_units_dis / disagreement_count) if disagreement_count else None,
        "disagreement_pair_concordance_comparator": float(ref_units_dis / disagreement_count) if disagreement_count else None,
        "correct_rank_flips_count": int(correct_flips), "incorrect_rank_flips_count": int(incorrect_flips),
        "net_correct_minus_incorrect_flips": int(correct_flips - incorrect_flips),
        "within_regime_pair_disagreement_fraction": float(within_dis / within_cnt) if within_cnt else None,
        "cross_regime_pair_disagreement_fraction": float(cross_dis / cross_cnt) if cross_cnt else None,
        "within_regime_changed_row_fraction_vs_REF": float(rank_changed_within / total_rows) if total_rows else None,
        "cross_regime_changed_row_fraction_vs_REF": float(rank_changed_cross / total_rows) if total_rows else None,
        "max_abs_prediction_difference_clean": float(max_abs_diff),
        "mean_abs_prediction_difference_clean": float(sum_abs_diff / total_rows) if total_rows else None,
        "changed_row_instance_fraction": float(changed_rows / total_rows) if total_rows else None,
        "candidate_prediction_tie_statistics": _prediction_tie_stats(context, c_arrs),
        "comparator_prediction_tie_statistics": _prediction_tie_stats(context, r_arrs),
    }


def build_paired_comparisons(context: Any, agg: Mapping[str, Any], bootstrap: Mapping[str, Any]) -> dict[str, Any]:
    pairs: list[tuple[str, str, str]] = []
    for cand in AB_ELIGIBLE_IDS:
        pairs.append((cand, REF_ID, "candidate_vs_REF"))
    pairs.append((CTRL_ID, REF_ID, "diagnostic_control_vs_REF"))
    pairs.extend([
        (T03_ID, CTRL_ID, "matched_attribution_incremental"),
        (T04_ID, T02_C7_ID, "matched_attribution_incremental"),
        (T06_ID, T02_ID, "matched_attribution_incremental"),
        (T02_ID, T01_ID, "additional_required_comparison"),
        (T02_C7_ID, REF_ID, "diagnostic_component_vs_REF"),
    ])
    # Attach bootstrap intervals by matching candidate/comparator and comparison type.
    boot_clean = {}
    boot_within = {}
    boot_cross = {}
    boot_transfer = {}
    for it in bootstrap["intervals"]:
        ct = it["comparison_type"]
        key = (it["candidate"], it["comparator"])
        if ct == "clean_delta_vs_REF_K05_P3":
            boot_clean[key] = it
        elif ct == "within_treatment_delta_vs_REF_K05_P3":
            boot_within[key] = it
        elif ct == "cross_treatment_delta_vs_REF_K05_P3":
            boot_cross[key] = it
        elif ct == "mean_transfer_proxy_delta_vs_REF_K05_P3":
            boot_transfer[key] = it
        elif ct == "matched_incremental_clean_delta":
            boot_clean[key] = it
        elif ct == "matched_incremental_within_treatment_delta":
            boot_within[key] = it
        elif ct == "matched_incremental_cross_treatment_delta":
            boot_cross[key] = it
        elif ct == "matched_incremental_mean_transfer_delta":
            boot_transfer[key] = it
    comparisons = []
    for cand, comp, role in pairs:
        row = _comparison_metrics(context, agg, cand, comp)
        # fix mean within-fold disagreement fraction by explicit recompute
        row["ranking_disagreement_fraction_mean_within_fold"] = _mean_disagreement_fraction(context, agg, cand, comp)
        row["comparison_role"] = role
        key = (cand, comp)
        row["bootstrap_clean_delta"] = boot_clean.get(key)
        row["bootstrap_within_treatment_delta"] = boot_within.get(key)
        row["bootstrap_cross_treatment_delta"] = boot_cross.get(key)
        row["bootstrap_transfer_mean_delta"] = boot_transfer.get(key)
        # within/cross aggregate comparisons
        row["within_treatment_candidate_primary"] = agg["clean_within"][cand]["primary"] if agg["clean_within"].get(cand) else None
        row["within_treatment_comparator_primary"] = agg["clean_within"][comp]["primary"] if agg["clean_within"].get(comp) else None
        row["within_treatment_primary_delta"] = (row["within_treatment_candidate_primary"] - row["within_treatment_comparator_primary"]) if (row["within_treatment_candidate_primary"] is not None and row["within_treatment_comparator_primary"] is not None) else None
        row["cross_treatment_candidate_primary"] = agg["clean_cross"][cand]["primary"] if agg["clean_cross"].get(cand) else None
        row["cross_treatment_comparator_primary"] = agg["clean_cross"][comp]["primary"] if agg["clean_cross"].get(comp) else None
        row["cross_treatment_primary_delta"] = (row["cross_treatment_candidate_primary"] - row["cross_treatment_comparator_primary"]) if (row["cross_treatment_candidate_primary"] is not None and row["cross_treatment_comparator_primary"] is not None) else None
        comparisons.append(row)
    return {
        "schema_version": "m29-paired-comparisons-v1", "milestone": "M29", "date": "2026-12-29",
        "config_file_sha256": M29_CONFIG_FILE_SHA256, "aggregate_only_no_patient_identifiers": True,
        "comparisons": comparisons,
        "bootstrap": bootstrap,
        "by_pair_key": {f"{r['candidate']}__vs__{r['comparator']}": r for r in comparisons},
        "pair_count_note": "Pair counts sum over 15 repeated outer folds; descriptive repeated-fold instances, not independent patient evidence.",
    }


def _mean_disagreement_fraction(context: Any, agg: Mapping[str, Any], cand: str, comp: str) -> float:
    arrays = agg["panel_arrays"]["clean"]
    fracs = []
    for key in agg["keys"]:
        val_ids = list(context.fold_index[key]["val_ids"])
        events = np.asarray([context.dev_target_lookup[p][0] for p in val_ids], dtype=int)
        times = np.asarray([context.dev_target_lookup[p][1] for p in val_ids], dtype=float)
        a, b = build_comparable_pairs(events, times)
        c = arrays[cand][key]; r = arrays[comp][key]
        dis = np.sign(c[a] - c[b]) != np.sign(r[a] - r[b])
        fracs.append(float(np.mean(dis)) if len(dis) else 0.0)
    return float(np.mean(fracs))


def _group_scenario_summary(scenario_primaries: Mapping[str, Mapping[str, float]], cand: str, ref: str, sids: Sequence[str]) -> dict[str, Any]:
    sids = list(sids)
    c = np.asarray([scenario_primaries[cand][s] for s in sids], dtype=float)
    r = np.asarray([scenario_primaries[ref][s] for s in sids], dtype=float)
    deltas = c - r
    return {
        "scenario_count": len(sids), "scenarios": sids,
        "candidate_primary_by_scenario": {s: float(scenario_primaries[cand][s]) for s in sids},
        "reference_primary_by_scenario": {s: float(scenario_primaries[ref][s]) for s in sids},
        "matched_candidate_minus_reference_delta_by_scenario": {s: float(scenario_primaries[cand][s] - scenario_primaries[ref][s]) for s in sids},
        "candidate_mean_primary": float(c.mean()), "reference_mean_primary": float(r.mean()),
        "mean_matched_delta": float(deltas.mean()),
        "candidate_worst_primary": float(c.min()), "candidate_worst_scenario": sids[int(np.argmin(c))],
        "reference_worst_primary": float(r.min()), "reference_worst_scenario": sids[int(np.argmin(r))],
        "worst_score_delta_min_candidate_minus_min_reference": float(c.min() - r.min()),
        "minimum_scenario_specific_paired_delta": float(deltas.min()),
        "minimum_scenario_specific_paired_delta_scenario": sids[int(np.argmin(deltas))],
        "positive_scenario_delta_count": int(np.sum(deltas > 1e-12)),
        "nonnegative_scenario_delta_count": int(np.sum(deltas >= -1e-12)),
    }


def build_robustness_results(context: Any, agg: Mapping[str, Any], fold_payloads: Mapping[tuple[int, int], Mapping[str, Any]]) -> dict[str, Any]:
    sp = agg["scenario_primaries"]
    row_summaries = {}
    stability = {}
    keys = agg["keys"]
    for rid in PANEL_IDS:
        clean_primary = float(sp[rid]["clean"])
        groups = {
            "frozen_13": _group_scenario_summary(sp, rid, REF_ID, FROZEN_SCENARIOS),
            "schedule_7": _group_scenario_summary(sp, rid, REF_ID, SCHEDULE_SCENARIOS),
            "heldout_8": _group_scenario_summary(sp, rid, REF_ID, HO_SCENARIOS),
            "all_44": _group_scenario_summary(sp, rid, REF_ID, ALL_44),
            "transfer_proxy_8": _group_scenario_summary(sp, rid, REF_ID, TRANSFER_PROXY_8),
        }
        row_summaries[rid] = {
            "role": next(p["role"] for p in config_panel_lookup() if p["id"] == rid),
            "clean_primary": clean_primary,
            "scenario_primary_by_state": {sid: float(sp[rid][sid]) for sid in STRESS_STATES},
            "absolute_degradation_from_own_clean_by_scenario": {sid: float(sp[rid][sid] - clean_primary) for sid in STRESS_STATES},
            "delta_vs_equally_stressed_REF_K05_P3_by_scenario": {sid: float(sp[rid][sid] - sp[REF_ID][sid]) for sid in STRESS_STATES},
            "group_summaries": groups,
            "transfer_proxy_mean_primary": float(np.mean([sp[rid][s] for s in TRANSFER_PROXY_8])),
            "transfer_proxy_worst_primary": float(np.min([sp[rid][s] for s in TRANSFER_PROXY_8])),
            "transfer_proxy_mean_delta_vs_REF": float(np.mean([sp[rid][s] - sp[REF_ID][s] for s in TRANSFER_PROXY_8])),
            "transfer_proxy_worst_delta_vs_REF": float(np.min([sp[rid][s] for s in TRANSFER_PROXY_8]) - np.min([sp[REF_ID][s] for s in TRANSFER_PROXY_8])),
        }
        stability[rid] = {}
        for sid in STRESS_STATES:
            sps, rank_disp, abs_diff = [], [], []
            exact_equal_all = True
            for key in keys:
                a = agg["panel_arrays"][sid][rid][key]
                b = agg["panel_arrays"]["clean"][rid][key]
                sp_s = _safe_spearman(a, b)
                if sp_s is not None: sps.append(sp_s)
                ra = pd.Series(a).rank(method="average").to_numpy()
                rb = pd.Series(b).rank(method="average").to_numpy()
                rank_disp.append(float(np.mean(np.abs(ra - rb))))
                ad = np.abs(a - b)
                abs_diff.append(float(np.mean(ad)))
                if not bool(np.array_equal(a, b)):
                    exact_equal_all = False
            stability[rid][sid] = {
                "mean_abs_rank_displacement": float(np.mean(rank_disp)),
                "spearman_vs_clean_mean": float(np.mean(sps)) if sps else None,
                "mean_abs_prediction_difference_vs_clean": float(np.mean(abs_diff)),
                "exact_prediction_equal_clean_all_folds": bool(exact_equal_all),
            }
    # Additional treatment diagnostics aggregated across folds.
    unavail_panel_rows = {}
    for rid in list(PANEL_IDS) + [T02_C7_ID]:
        disp, cdel, maxd = [], [], []
        exact_all = True
        for key in keys:
            m = fold_payloads[key]["treatment_diagnostics"]["baseline_therapy_unavailable"]["metrics"][rid]
            disp.append(m["mean_absolute_prediction_displacement"])
            cdel.append(m["c_index_displacement"])
            maxd.append(m["max_absolute_prediction_displacement"])
            if not m["exact_prediction_equality_clean"]:
                exact_all = False
        unavail_panel_rows[rid] = {
            "fold_count": len(keys), "mean_absolute_prediction_displacement": float(np.mean(disp)),
            "max_absolute_prediction_displacement": float(np.max(maxd)),
            "mean_c_index_displacement": float(np.mean(cdel)),
            "exact_prediction_equality_clean_all_folds": bool(exact_all),
        }
    neutral_inv_flags = {rid: all(bool(fold_payloads[key]["treatment_diagnostics"]["baseline_therapy_unavailable"]["exact_treatment_neutral_inference_invariance"][rid]) for key in keys) for rid in (T02_ID, T03_ID, T04_ID, T06_ID, CTRL_ID)}
    perm_neutral_flags = all(bool(fold_payloads[key]["treatment_diagnostics"]["coherent_treatment_block_permutation"]["neutral_models_exact_input_invariance_all_permutations"]) for key in keys)
    t01_perm_all = [m for key in keys for m in fold_payloads[key]["treatment_diagnostics"]["coherent_treatment_block_permutation"]["T01_permutation_metrics"]]
    t01_perm_summary = {
        "permutation_count": len(t01_perm_all),
        "mean_c_index_displacement": float(np.mean([x["c_index_displacement"] for x in t01_perm_all])),
        "mean_absolute_prediction_displacement": float(np.mean([x["mean_absolute_prediction_displacement"] for x in t01_perm_all])),
        "spearman_rank_stability_mean": float(np.mean([x["spearman_rank_stability"] for x in t01_perm_all if x["spearman_rank_stability"] is not None])) if any(x["spearman_rank_stability"] is not None for x in t01_perm_all) else None,
        "comparable_pair_disagreement_fraction_mean": float(np.mean([x["comparable_pair_disagreement_fraction"] for x in t01_perm_all if x["comparable_pair_disagreement_fraction"] is not None])) if any(x["comparable_pair_disagreement_fraction"] is not None for x in t01_perm_all) else None,
    }
    # Duplicate effective sensitivity excluding duplicate labels.
    excluded = set(DUPLICATE_EFFECTIVE_EXCLUSIONS)
    sens_sets = {
        "historical_36_excluding_duplicate_effective": [s for s in ALL_44 if s not in excluded and s not in set(HO_SCENARIOS)],
        "frozen_13_excluding_duplicate_effective": [s for s in FROZEN_SCENARIOS if s not in excluded],
        "schedule_7_excluding_duplicate_effective": [s for s in SCHEDULE_SCENARIOS if s not in excluded],
        "all_44_excluding_duplicate_effective": [s for s in ALL_44 if s not in excluded],
    }
    sensitivity = {rid: {k: _group_scenario_summary(sp, rid, REF_ID, sids) for k, sids in sens_sets.items()} for rid in PANEL_IDS}
    return {
        "schema_version": "m29-robustness-results-v1", "milestone": "M29", "date": "2026-12-29",
        "config_file_sha256": M29_CONFIG_FILE_SHA256, "aggregate_only_no_patient_identifiers": True,
        "all_45_evaluated_states": list(STRESS_STATES),
        "scenario_groups": {"frozen_13": list(FROZEN_SCENARIOS), "schedule_7": list(SCHEDULE_SCENARIOS), "heldout_8": list(HO_SCENARIOS), "all_44": list(ALL_44), "transfer_proxy_8": list(TRANSFER_PROXY_8)},
        "scenario_primaries_by_row": {r: dict(sp[r]) for r in PANEL_IDS},
        "row_summaries": row_summaries,
        "prediction_stability_and_rank_displacement": stability,
        "representation_noop": {
            "per_row_exact_prediction_noop_scenarios": {rid: [sid for sid in STRESS_STATES if stability[rid][sid]["exact_prediction_equal_clean_all_folds"]] for rid in PANEL_IDS},
            "definition": "exact prediction equality to clean across all 15 folds for every validation patient",
        },
        "duplicate_effective_exclusions": list(DUPLICATE_EFFECTIVE_EXCLUSIONS),
        "duplicate_excluded_descriptive_sensitivity": sensitivity,
        "additional_treatment_specific_diagnostics": {
            "baseline_therapy_unavailable": unavail_panel_rows,
            "coherent_treatment_block_permutation": {
                "neutral_models_exact_input_invariance_all_folds_and_permutations": bool(perm_neutral_flags),
                "neutral_models": [T02_ID, T03_ID, T04_ID, T06_ID, CTRL_ID],
                "neutral_models_baseline_unavailable_exact_invariance_all_folds": neutral_inv_flags,
                "T01_permutation_summary": t01_perm_summary,
                "note": "Treatment-specific diagnostics are descriptive and cannot drive qualification.",
            },
        },
        "registry_proxy_only_not_trial_performance": True,
    }


def build_regime_transfer(context: Any, fold_payloads: Mapping[tuple[int, int], Mapping[str, Any]]) -> dict[str, Any]:
    keys = sorted(context.fold_index)
    rows_req = (REF_ID, T02_ID, T03_ID, T04_ID, T06_ID, CTRL_ID)
    by_regime: dict[str, list[tuple[tuple[int, int], Mapping[str, Any]]]] = {}
    unsupported = {}
    for key in keys:
        rec = fold_payloads[key]["loro"]
        for u in rec.get("unsupported_targets", []):
            unsupported.setdefault(u["target_regime"], []).append({"fold_key": f"{key[0]}:{key[1]}", "reason": u.get("reason")})
        for t in rec.get("evaluated_targets", []):
            by_regime.setdefault(str(t["target_regime"]), []).append((key, t))
    regime_results = {}
    for r, items in sorted(by_regime.items()):
        per_candidate = {}
        fold_cov = {f"{k[0]}:{k[1]}": True for k, _ in items}
        for row in rows_req:
            fold_vals = {}
            pair_counts = {}
            pred_stats = []
            support_records = []
            for key, t in items:
                c = t["candidates"][row]
                fk = f"{key[0]}:{key[1]}"
                fold_vals[fk] = float(c["c_index"])
                pair_counts[fk] = int(c["comparable_pairs"])
                pred_stats.append(c["prediction_stats"])
                support_records.append({"fold_key": fk, "support": t["support"], "target_validation_n": t["target_validation_n"], "target_validation_events": t["target_validation_events"]})
            agg = aggregate_scores({k: fold_vals[f"{k[0]}:{k[1]}"] for k in keys if f"{k[0]}:{k[1]}" in fold_vals}, {k: context.fold_index[k] for k in keys if f"{k[0]}:{k[1]}" in fold_vals}) if fold_vals else None
            weights = np.asarray([pair_counts[k] for k in sorted(fold_vals)], dtype=float)
            vals = np.asarray([fold_vals[k] for k in sorted(fold_vals)], dtype=float)
            per_candidate[row] = {
                "fold_count": len(fold_vals), "fold_scores": fold_vals,
                "primary": float(agg["primary_c_index"]) if agg else None,
                "repeat_means": agg["repeat_means"] if agg else {},
                "repeat_sd_ddof1": agg["repeat_sd_ddof1"] if agg else None,
                "pair_count_weighted_sensitivity": float(np.sum(weights * vals) / np.sum(weights)) if len(vals) and weights.sum() > 0 else None,
                "comparable_pairs_by_fold": pair_counts,
                "prediction_distributions_summary": {
                    "mean_of_fold_means": float(np.mean([x["mean"] for x in pred_stats])) if pred_stats else None,
                    "mean_of_fold_sd": float(np.mean([x["sd_ddof0"] for x in pred_stats])) if pred_stats else None,
                },
                "support_records": support_records if row == REF_ID else None,
            }
        # repeat-specific deltas vs ref
        for row in rows_req:
            if row == REF_ID:
                continue
            rep_delta = {}
            for rep in sorted({int(k[0]) for k, _ in items}):
                cvals = [float(t["candidates"][row]["c_index"]) for k, t in items if int(k[0]) == rep]
                rvals = [float(t["candidates"][REF_ID]["c_index"]) for k, t in items if int(k[0]) == rep]
                rep_delta[str(rep)] = float(np.mean(cvals) - np.mean(rvals)) if cvals and rvals else None
            per_candidate[row]["delta_vs_REF_K05_P3"] = float(per_candidate[row]["primary"] - per_candidate[REF_ID]["primary"]) if per_candidate[row]["primary"] is not None else None
            per_candidate[row]["repeat_mean_deltas_vs_REF"] = rep_delta
            per_candidate[row]["positive_repeat_delta_count_vs_REF"] = int(sum(1 for v in rep_delta.values() if v is not None and v > 0.0))
        regime_results[r] = {
            "evaluated_fold_count": len(items), "coverage_all_15_folds": bool(len(items) == 15),
            "coverage_all_three_repeats": bool(len({int(k[0]) for k, _ in items}) == 3),
            "candidates": per_candidate,
        }
    adequately_evaluated = [r for r, v in regime_results.items() if v["coverage_all_15_folds"] and v["coverage_all_three_repeats"]]
    # Macro averages across adequately evaluated regimes; if none use all evaluated and flag not evaluable.
    macro_regimes = adequately_evaluated if adequately_evaluated else sorted(regime_results)
    macro = {}
    for row in rows_req:
        vals = [regime_results[r]["candidates"][row]["primary"] for r in macro_regimes if regime_results[r]["candidates"][row]["primary"] is not None]
        macro[row] = {
            "regime_count": len(vals), "primary": float(np.mean(vals)) if vals else None,
            "per_regime": {r: regime_results[r]["candidates"][row]["primary"] for r in macro_regimes},
            "worst_eligible_regime_primary": float(np.min(vals)) if vals else None,
            "worst_eligible_regime": macro_regimes[int(np.argmin(vals))] if vals else None,
        }
    for row in rows_req:
        if row == REF_ID:
            continue
        # per repeat macro deltas: average across macro regimes of repeat-specific delta vs REF.
        rep_deltas = {}
        for rep in ("2027", "2028", "2029"):
            vals = [regime_results[r]["candidates"][row]["repeat_mean_deltas_vs_REF"].get(rep) for r in macro_regimes]
            vals = [v for v in vals if v is not None]
            rep_deltas[rep] = float(np.mean(vals)) if vals else None
        macro[row]["delta_vs_REF_K05_P3"] = float(macro[row]["primary"] - macro[REF_ID]["primary"]) if macro[row]["primary"] is not None and macro[REF_ID]["primary"] is not None else None
        macro[row]["repeat_mean_deltas_vs_REF"] = rep_deltas
        macro[row]["positive_repeat_delta_count_vs_REF"] = int(sum(1 for v in rep_deltas.values() if v is not None and v > 0.0))
    return {
        "schema_version": "m29-regime-transfer-v1", "milestone": "M29", "date": "2026-12-29",
        "config_file_sha256": M29_CONFIG_FILE_SHA256, "aggregate_only_no_patient_identifiers": True,
        "target_selection": "outer-training-only support rule: >=40 regime patients, >=15 regime events, >=400 remaining patients, >=150 remaining events; validation >=10 target patients and >=10 comparable pairs",
        "unsupported_target_regimes": unsupported,
        "per_regime": regime_results,
        "adequately_evaluated_target_regimes_all_15_folds": adequately_evaluated,
        "adequately_evaluated_target_regime_count": len(adequately_evaluated),
        "route_c_requires_at_least_two_regimes": len(adequately_evaluated) >= 2,
        "macro_by_candidate": macro,
        "transfer_route_evaluable_for_quantitative_qualification": bool(len(adequately_evaluated) >= 2),
        "note": "Leave-one-treatment-regime-out transfer within registry does not estimate hidden trial performance.",
    }


def _route_metrics(context: Any, agg: Mapping[str, Any], regime_transfer: Mapping[str, Any], cand: str, route: str) -> dict[str, Any]:
    keys = agg["keys"]; fs = agg["fold_scores"]
    sp = agg["scenario_primaries"]
    # repeat-level metrics vs REF.
    clean_rep = {}
    transfer_rep = {}
    within_rep = {}
    for rep in ("2027", "2028", "2029"):
        rkeys = [k for k in keys if int(k[0]) == int(rep)]
        clean_rep[rep] = float(np.mean([fs["clean"][cand][k] for k in rkeys]) - np.mean([fs["clean"][REF_ID][k] for k in rkeys]))
        within_rep[rep] = float(np.mean([agg["clean_within_fold"][cand][k] for k in rkeys]) - np.mean([agg["clean_within_fold"][REF_ID][k] for k in rkeys]))
        tr_deltas = []
        for sid in TRANSFER_PROXY_8:
            tr_deltas.append(float(np.mean([fs[sid][cand][k] for k in rkeys]) - np.mean([fs[sid][REF_ID][k] for k in rkeys])))
        transfer_rep[rep] = float(np.mean(tr_deltas))
    clean_delta = float(sp[cand]["clean"] - sp[REF_ID]["clean"])
    mean_tp_delta = float(np.mean([sp[cand][s] - sp[REF_ID][s] for s in TRANSFER_PROXY_8]))
    positive_tp_scenarios = int(sum(1 for s in TRANSFER_PROXY_8 if sp[cand][s] - sp[REF_ID][s] > 1e-12))
    worst_frozen_delta = float(min(sp[cand][s] for s in FROZEN_SCENARIOS) - min(sp[REF_ID][s] for s in FROZEN_SCENARIOS))
    mean_schedule_delta = float(np.mean([sp[cand][s] - sp[REF_ID][s] for s in SCHEDULE_SCENARIOS]))
    disagreement = _mean_disagreement_fraction(context, agg, cand, REF_ID)
    within_primary_cand = agg["clean_within"][cand]["primary"]
    within_primary_ref = agg["clean_within"][REF_ID]["primary"]
    within_delta = float(within_primary_cand - within_primary_ref) if within_primary_cand is not None and within_primary_ref is not None else None
    macro = regime_transfer["macro_by_candidate"]
    if cand in macro:
        loro_delta = macro[cand]["delta_vs_REF_K05_P3"]
        loro_pos_reps = macro[cand]["positive_repeat_delta_count_vs_REF"]
        loro_macro_primary = macro[cand]["primary"]
    else:
        loro_delta = None
        loro_pos_reps = 0
        loro_macro_primary = None
    n_adequate = int(regime_transfer["adequately_evaluated_target_regime_count"])
    exact_invariance = bool(all(
        fold_payloads_check.get("treatment_diagnostics", {}).get("baseline_therapy_unavailable", {}).get("exact_treatment_neutral_inference_invariance", {}).get(cand, False)
        for fold_payloads_check in [context._m29_fold_payloads_for_decision] if hasattr(context, "_m29_fold_payloads_for_decision")
    )) if hasattr(context, "_m29_fold_payloads_for_decision") else None
    if route == "A":
        conds = {
            "clean_delta_vs_ref_min": {"passed": clean_delta >= ROUTE_A["clean_delta_vs_ref_min"], "observed": clean_delta, "threshold": ROUTE_A["clean_delta_vs_ref_min"]},
            "positive_clean_repeat_deltas_min": {"passed": sum(1 for v in clean_rep.values() if v > 0.0) >= 2, "observed": sum(1 for v in clean_rep.values() if v > 0.0), "threshold": 2},
            "mean_transfer_proxy_delta_vs_ref_min": {"passed": mean_tp_delta >= ROUTE_A["mean_transfer_proxy_delta_vs_ref_min"], "observed": mean_tp_delta, "threshold": ROUTE_A["mean_transfer_proxy_delta_vs_ref_min"]},
            "worst_frozen_delta_vs_ref_min": {"passed": worst_frozen_delta >= ROUTE_A["worst_frozen_delta_vs_ref_min"], "observed": worst_frozen_delta, "threshold": ROUTE_A["worst_frozen_delta_vs_ref_min"]},
            "mean_schedule_delta_vs_ref_min": {"passed": mean_schedule_delta >= ROUTE_A["mean_schedule_delta_vs_ref_min"], "observed": mean_schedule_delta, "threshold": ROUTE_A["mean_schedule_delta_vs_ref_min"]},
        }
    elif route == "B":
        conds = {
            "clean_delta_vs_ref_min": {"passed": clean_delta >= ROUTE_B["clean_delta_vs_ref_min"], "observed": clean_delta, "threshold": ROUTE_B["clean_delta_vs_ref_min"]},
            "mean_transfer_proxy_delta_vs_ref_min": {"passed": mean_tp_delta >= ROUTE_B["mean_transfer_proxy_delta_vs_ref_min"], "observed": mean_tp_delta, "threshold": ROUTE_B["mean_transfer_proxy_delta_vs_ref_min"]},
            "positive_mean_transfer_proxy_repeat_deltas_min": {"passed": sum(1 for v in transfer_rep.values() if v > 0.0) >= 2, "observed": sum(1 for v in transfer_rep.values() if v > 0.0), "threshold": 2},
            "positive_transfer_proxy_scenario_delta_count_min": {"passed": positive_tp_scenarios >= 5, "observed": positive_tp_scenarios, "threshold": 5},
            "worst_frozen_delta_vs_ref_min": {"passed": worst_frozen_delta >= ROUTE_B["worst_frozen_delta_vs_ref_min"], "observed": worst_frozen_delta, "threshold": ROUTE_B["worst_frozen_delta_vs_ref_min"]},
            "mean_schedule_delta_vs_ref_min": {"passed": mean_schedule_delta >= ROUTE_B["mean_schedule_delta_vs_ref_min"], "observed": mean_schedule_delta, "threshold": ROUTE_B["mean_schedule_delta_vs_ref_min"]},
            "clean_comparable_pair_ranking_disagreement_vs_ref_min": {"passed": disagreement >= ROUTE_B["clean_comparable_pair_ranking_disagreement_vs_ref_min"], "observed": disagreement, "threshold": ROUTE_B["clean_comparable_pair_ranking_disagreement_vs_ref_min"]},
        }
    elif route == "C":
        conds = {
            "clean_delta_vs_ref_min": {"passed": clean_delta >= ROUTE_C["clean_delta_vs_ref_min"], "observed": clean_delta, "threshold": ROUTE_C["clean_delta_vs_ref_min"]},
            "within_treatment_delta_vs_ref_min": {"passed": within_delta is not None and within_delta >= ROUTE_C["within_treatment_delta_vs_ref_min"], "observed": within_delta, "threshold": ROUTE_C["within_treatment_delta_vs_ref_min"]},
            "positive_within_treatment_repeat_deltas_min": {"passed": sum(1 for v in within_rep.values() if v > 0.0) >= 2, "observed": sum(1 for v in within_rep.values() if v > 0.0), "threshold": 2},
            "leave_one_regime_out_macro_delta_vs_ref_min": {"passed": loro_delta is not None and loro_delta >= ROUTE_C["leave_one_regime_out_macro_delta_vs_ref_min"], "observed": loro_delta, "threshold": ROUTE_C["leave_one_regime_out_macro_delta_vs_ref_min"]},
            "positive_leave_one_regime_out_repeat_deltas_min": {"passed": loro_pos_reps >= 2, "observed": loro_pos_reps, "threshold": 2},
            "min_adequately_evaluated_target_regimes_across_all_three_repeats": {"passed": n_adequate >= 2, "observed": n_adequate, "threshold": 2},
            "mean_transfer_proxy_delta_vs_ref_min": {"passed": mean_tp_delta >= ROUTE_C["mean_transfer_proxy_delta_vs_ref_min"], "observed": mean_tp_delta, "threshold": ROUTE_C["mean_transfer_proxy_delta_vs_ref_min"]},
            "worst_frozen_delta_vs_ref_min": {"passed": worst_frozen_delta >= ROUTE_C["worst_frozen_delta_vs_ref_min"], "observed": worst_frozen_delta, "threshold": ROUTE_C["worst_frozen_delta_vs_ref_min"]},
            "clean_comparable_pair_ranking_disagreement_vs_ref_min": {"passed": disagreement >= ROUTE_C["clean_comparable_pair_ranking_disagreement_vs_ref_min"], "observed": disagreement, "threshold": ROUTE_C["clean_comparable_pair_ranking_disagreement_vs_ref_min"]},
            "exact_treatment_only_inference_invariance": {"passed": bool(context._m29_treatment_neutral_invariance_ok), "observed": bool(context._m29_treatment_neutral_invariance_ok)},
        }
    else:
        raise M29EvaluationError(f"Unknown route {route}")
    return {
        "candidate": cand, "route": route, "conditions": conds, "passed": bool(all(v["passed"] for v in conds.values())),
        "clean_primary": float(sp[cand]["clean"]), "clean_delta_vs_ref": clean_delta,
        "repeat_clean_deltas_vs_ref": clean_rep, "mean_transfer_proxy_delta_vs_ref": mean_tp_delta,
        "repeat_mean_transfer_proxy_deltas_vs_ref": transfer_rep,
        "positive_transfer_proxy_scenario_count": positive_tp_scenarios,
        "worst_frozen_delta_vs_ref": worst_frozen_delta, "mean_schedule_delta_vs_ref": mean_schedule_delta,
        "clean_comparable_pair_ranking_disagreement_vs_ref": disagreement,
        "within_treatment_primary": within_primary_cand, "within_treatment_delta_vs_ref": within_delta,
        "repeat_within_treatment_deltas_vs_ref": within_rep,
        "leave_one_regime_out_macro_primary": loro_macro_primary,
        "leave_one_regime_out_macro_delta_vs_ref": loro_delta,
        "leave_one_regime_out_positive_repeat_delta_count_vs_ref": loro_pos_reps,
        "adequately_evaluated_target_regime_count": n_adequate,
        "exact_treatment_only_inference_invariance": bool(context._m29_treatment_neutral_invariance_ok),
    }


def build_complementarity(paired: Mapping[str, Any]) -> dict[str, Any]:
    out = {}
    for r in paired["comparisons"]:
        key = f"{r['candidate']}__vs__{r['comparator']}"
        out[key] = {k: r[k] for k in (
            "candidate", "comparator", "comparison_role", "observed_primary_delta",
            "fold_wins", "fold_losses", "fold_ties", "nonnegative_fold_count",
            "nonnegative_repeat_delta_count", "within_fold_pearson_mean",
            "within_fold_spearman_mean", "within_fold_kendall_tau_b_mean",
            "ranking_disagreement_fraction_mean_within_fold",
            "disagreement_pair_concordance_candidate", "disagreement_pair_concordance_comparator",
            "strictly_recovered_pairs_0_to_1", "strictly_lost_pairs_1_to_0",
            "tie_adjusted_recovered_equivalent_pairs", "tie_adjusted_lost_equivalent_pairs",
            "net_equivalent_pair_improvement", "correct_rank_flips_count", "incorrect_rank_flips_count",
            "within_regime_pair_disagreement_fraction", "cross_regime_pair_disagreement_fraction",
            "within_regime_changed_row_fraction_vs_REF", "cross_regime_changed_row_fraction_vs_REF",
            "within_treatment_primary_delta", "cross_treatment_primary_delta",
            "candidate_prediction_tie_statistics", "comparator_prediction_tie_statistics",
        )}
    return {
        "schema_version": "m29-complementarity-v1", "milestone": "M29", "date": "2026-12-29",
        "config_file_sha256": M29_CONFIG_FILE_SHA256, "aggregate_only_no_patient_identifiers": True,
        "direct_comparisons": out,
        "pair_count_note": "Pair counts sum over 15 repeated outer folds and are descriptive repeated-fold pair instances, not independent patient evidence.",
    }


def build_k06_feasibility() -> dict[str, Any]:
    def route(studytpe: Sequence[int], k05: Sequence[float], cand: Sequence[float]) -> np.ndarray:
        st = np.asarray(studytpe, dtype=int)
        a = np.asarray(k05, dtype=float)
        b = np.asarray(cand, dtype=float)
        if len(st) != len(a) or len(st) != len(b) or len(st) == 0:
            raise ValueError("K06 synthetic routing length mismatch")
        if not np.isin(st, [1, 2]).all():
            raise ValueError("Unknown study label in K06 synthetic fixture")
        if not np.isfinite(a).all() or not np.isfinite(b).all():
            raise ValueError("Non-finite score in K06 synthetic fixture")
        return np.where(st == 2, a, b)
    rng = np.random.default_rng(29051)
    n = 37
    st = rng.integers(1, 3, size=n)
    st[:10] = 2; st[10:20] = 1
    k05 = rng.normal(size=n); cand = rng.normal(size=n)
    out = route(st, k05, cand)
    perm = rng.permutation(n)
    out_perm = route(st[perm], k05[perm], cand[perm])
    # population-size independence: subset of registry and trial rows reproduces values
    sub = np.arange(0, n, 2)
    out_sub = route(st[sub], k05[sub], cand[sub])
    reg_mask = st == 2
    trial_mask = st == 1
    # cross-study branch independence: perturb registry branch scores, trial outputs unchanged.
    k05_pert = k05.copy(); k05_pert[trial_mask] = 1e6
    out_reg_pert = route(st, k05_pert, cand)
    # cross-patient leakage: change one trial patient candidate score, only that patient's output changes.
    cand_one = cand.copy(); cand_one[np.where(trial_mask)[0][0]] += 10.0
    out_one = route(st, k05, cand_one)
    diff_idx = np.where(out_one != out)[0]
    unknown_rejected = False
    try:
        route([0], [1.0], [2.0])
    except ValueError:
        unknown_rejected = True
    checks = {
        "correct_population_separation": bool(np.array_equal(out[reg_mask], k05[reg_mask]) and np.array_equal(out[trial_mask], cand[trial_mask])),
        "exact_registry_branch_identity": bool(np.array_equal(out[reg_mask], k05[reg_mask])),
        "no_cross_study_rank_normalization": bool(np.array_equal(out_reg_pert[trial_mask], out[trial_mask]) and np.array_equal(out_reg_pert[reg_mask], k05_pert[reg_mask])),
        "no_dependence_on_study_population_size": bool(np.array_equal(out_sub, out[sub])),
        "no_dependence_on_test_row_order": bool(np.array_equal(out_perm, out[perm])),
        "no_cross_patient_leakage": bool(len(diff_idx) == 1 and trial_mask[diff_idx[0]]),
        "failure_on_unknown_study_labels": unknown_rejected,
    }
    return {
        "schema_version": "m29-k06-feasibility-v1", "milestone": "M29", "date": "2026-12-29",
        "config_file_sha256": M29_CONFIG_FILE_SHA256, "aggregate_only_no_patient_identifiers": True,
        "stage": "design_and_synthetic_score_fixture_only_no_production_routing",
        "semantics": {"STUDYTYPE_2": "preserve exact original accepted K05 predictions", "STUDYTYPE_1": "apply qualified treatment-transfer candidate only if separately authorized and qualified"},
        "synthetic_fixture_checks": checks, "all_synthetic_checks_passed": all(checks.values()),
        "distinguish_original_k05_release_vs_REF_K05_P3": "Original K05 V4_N07 is the immutable experimental calibration release; REF_K05_P3 is the conservative P3 research comparator with clean primary 0.6521840059161509 differing slightly from K05 development 0.652473955657.",
        "production_routing_implemented": False,
        "notebook_generated": False,
        "kaggle_executed": False,
        "submission_generated": False,
        "requires_separate_architect_review_and_owner_release_authorization": True,
        "remaining_requirements": ["qualified candidate passing locked route and separate Owner release authorization", "explicit production routing architecture approval", "Kaggle native runtime compatibility verification", "temporal contract validation of any release pipeline", "K06 human-readable deterministic notebook generation and manual Kaggle validation by Owner"],
        "candidate_dependent_deployment_assessment": "Evaluated after decision; no candidate deployment dependencies active unless a candidate qualifies.",
    }


def evaluate_decision(
    context: Any,
    agg: Mapping[str, Any],
    robustness: Mapping[str, Any],
    regime_transfer: Mapping[str, Any],
    paired: Mapping[str, Any],
    bootstrap: Mapping[str, Any],
    k06: Mapping[str, Any],
    *,
    integrity_ok: bool,
    integrity_failures: Sequence[str] = (),
) -> dict[str, Any]:
    route_results: dict[str, Any] = {}
    for cand in AB_ELIGIBLE_IDS:
        merged = {"route_a": _route_metrics(context, agg, regime_transfer, cand, "A"),
                  "route_b": _route_metrics(context, agg, regime_transfer, cand, "B")}
        if cand in ROUTE_C_ELIGIBLE_IDS:
            merged["route_c"] = _route_metrics(context, agg, regime_transfer, cand, "C")
        merged["route_a_passed"] = merged["route_a"]["passed"]
        merged["route_b_passed"] = merged["route_b"]["passed"]
        merged["route_c_passed"] = bool(merged.get("route_c", {}).get("passed", False))
        merged["any_route_passed"] = bool(merged["route_a_passed"] or merged["route_b_passed"] or merged["route_c_passed"])
        merged["clean_primary"] = merged["route_a"]["clean_primary"]
        merged["clean_delta_vs_ref"] = merged["route_a"]["clean_delta_vs_ref"]
        merged["mean_transfer_proxy_delta_vs_ref"] = merged["route_a"]["mean_transfer_proxy_delta_vs_ref"]
        route_results[cand] = merged
    qualified = sorted([c for c, v in route_results.items() if v["any_route_passed"]])
    # Matched attribution disclosure.
    pair_by_key = {f"{r['candidate']}__vs__{r['comparator']}": r for r in paired["comparisons"]}
    matched_attribution = {}
    for cand, comp in ((T03_ID, CTRL_ID), (T04_ID, T02_C7_ID), (T06_ID, T02_ID)):
        pr = pair_by_key[f"{cand}__vs__{comp}"]
        matched_attribution[cand] = {
            "comparator": comp, "clean_delta": pr["observed_primary_delta"],
            "positive_clean_delta": bool(pr["observed_primary_delta"] > 0.0),
            "transfer_mean_delta": (bootstrap_transfer_mean(bootstrap, cand, comp)),
            "disclosure": "Qualification does not establish treatment-transfer benefit if matched attribution remains negative." if pr["observed_primary_delta"] <= 0.0 else "Matched attribution positive on clean primary; still exploratory.",
        }
    # Diagnostic CTLR finding condition.
    sp = agg["scenario_primaries"]
    max_elig_clean = max(sp[c][ "clean"] for c in AB_ELIGIBLE_IDS)
    max_elig_tp = max(float(np.mean([sp[c][s] for s in TRANSFER_PROXY_8])) for c in AB_ELIGIBLE_IDS)
    ctrl_clean = float(sp[CTRL_ID]["clean"])
    ctrl_tp = float(np.mean([sp[CTRL_ID][s] for s in TRANSFER_PROXY_8]))
    ctrl_better_clean = bool(ctrl_clean >= max_elig_clean + 0.001)
    ctrl_better_tp = bool(ctrl_tp >= max_elig_tp + 0.003)
    diagnostic_condition = bool(ctrl_better_clean or ctrl_better_tp)
    if not integrity_ok:
        final_status = "M29_INCOMPLETE_TECHNICAL_OR_INTEGRITY_FAILURE"
    elif len(qualified) >= 2:
        final_status = "M29_MULTIPLE_COMPETITIVE_CANDIDATES_IDENTIFIED"
    elif len(qualified) == 1:
        c = qualified[0]
        if route_results[c]["route_a_passed"]:
            final_status = "M29_CLEAN_COMPETITIVE_CANDIDATE_IDENTIFIED"
        elif route_results[c]["route_b_passed"]:
            final_status = "M29_ROBUSTNESS_CANDIDATE_IDENTIFIED"
        else:
            final_status = "M29_TREATMENT_TRANSFER_CANDIDATE_IDENTIFIED"
    elif diagnostic_condition:
        final_status = "M29_DIAGNOSTIC_IMPROVEMENT_ONLY"
    else:
        final_status = "M29_NO_COMPETITIVE_CANDIDATE_IDENTIFIED"
    route_a_ranked = sorted([c for c in AB_ELIGIBLE_IDS if route_results[c]["route_a_passed"]],
                            key=lambda c: (-route_results[c]["route_a"]["clean_primary"], c))
    route_b_ranked = sorted([c for c in AB_ELIGIBLE_IDS if route_results[c]["route_b_passed"]],
                            key=lambda c: (-float(np.mean([sp[c][s] for s in TRANSFER_PROXY_8])), c))
    route_c_ranked = sorted([c for c in ROUTE_C_ELIGIBLE_IDS if route_results[c]["route_c_passed"]],
                            key=lambda c: (-(regime_transfer["macro_by_candidate"][c]["primary"] if regime_transfer["macro_by_candidate"][c]["primary"] is not None else -np.inf), c))
    return {
        "schema_version": "m29-decision-v1", "milestone": "M29", "date": "2026-12-29",
        "config_file_sha256": M29_CONFIG_FILE_SHA256, "aggregate_only_no_patient_identifiers": True,
        "final_scientific_status": final_status,
        "candidate_route_ab_eligible": list(AB_ELIGIBLE_IDS),
        "candidate_route_c_eligible": list(ROUTE_C_ELIGIBLE_IDS),
        "control_diagnostic_only": [CTRL_ID],
        "route_results": route_results,
        "qualified_candidates_any_route": qualified,
        "route_a_qualified_ranked_by_clean_primary": route_a_ranked,
        "route_b_qualified_ranked_by_clean_primary": route_b_ranked,
        "route_c_qualified_ranked_by_loro_macro": route_c_ranked,
        "matched_attribution_disclosure": matched_attribution,
        "diagnostic_control_finding": {
            "control_id": CTRL_ID, "clean_primary": ctrl_clean, "max_candidate_clean_primary": max_elig_clean,
            "mean_transfer_proxy_primary": ctrl_tp, "max_candidate_mean_transfer_proxy": max_elig_tp,
            "materially_better_clean_by_0_001": ctrl_better_clean,
            "materially_better_transfer_proxy_by_0_003": ctrl_better_tp,
            "diagnostic_improvement_only_condition": diagnostic_condition,
        },
        "integrity_ok": bool(integrity_ok), "integrity_failures": list(integrity_failures),
        "automatic_promotion": False,
        "production_routing_implemented": False,
        "no_k06_notebook_or_submission": True,
        "threshold_relaxation_after_evaluation": False,
        "valid_failed_qualification_not_proof_hypothesis_false": True,
        "interpretation": "Exploratory competitive-priority criteria; intervals spanning zero disclosed but not automatically invalidating; no promotion or clinical/trial claim. Stop after M29 for Architect review and Owner decision.",
    }


def bootstrap_transfer_mean(bootstrap: Mapping[str, Any], cand: str, comp: str) -> dict[str, Any] | None:
    for it in bootstrap.get("intervals", []):
        if it.get("candidate") == cand and it.get("comparator") == comp and it.get("comparison_type") in ("matched_incremental_mean_transfer_delta", "mean_transfer_proxy_delta_vs_REF_K05_P3"):
            return it
    return None

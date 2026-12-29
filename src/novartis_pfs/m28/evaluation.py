"""M28 metric aggregation, scenario evaluations, fidelity, pseudo-domains and decision reports."""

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
    ADDITIONAL_COMPARISONS, ALL_44, ALL_VS_REF, CONTROL_IDS, DIAGNOSTIC_TEACHER_ID, DUPLICATE_EFFECTIVE_EXCLUSIONS,
    ELIGIBLE_IDS, FROZEN_SCENARIOS, HO_SCENARIOS, MATCHED_CONTROL_MAP, M28_CONFIG_FILE_SHA256,
    PANEL_IDS, PRIMARY_MATCHED_COMPARISONS, REF_PRIMARY_TOL, SCHEDULE_SCENARIOS,
    STRESS_STATES, TRANSFER_PROXY_8,
)

CLEAN_ONLY = "clean"


class M28EvaluationError(RuntimeError):
    """Invalid metric, scenario, fidelity or decision evaluation."""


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


def _rank_tie_structure_identical(a: np.ndarray, b: np.ndarray) -> bool:
    aa = np.asarray(a, dtype=float).reshape(-1)
    bb = np.asarray(b, dtype=float).reshape(-1)
    return bool(aa.shape == bb.shape and len(aa) and np.array_equal(np.sign(aa[:, None] - aa[None, :]), np.sign(bb[:, None] - bb[None, :])))


def _metrics_summary(vals: Sequence[float]) -> dict[str, Any]:
    a = np.asarray([float(v) for v in vals if v is not None and np.isfinite(float(v))], dtype=float)
    if len(a) == 0:
        return {"n": 0, "mean": None, "sd": None, "min": None, "max": None}
    return {
        "n": int(len(a)), "mean": float(a.mean()),
        "sd_ddof1": float(a.std(ddof=1)) if len(a) > 1 else 0.0,
        "min": float(a.min()), "max": float(a.max()),
    }


def _score_fold(context: Any, key: tuple[int, int], pred: np.ndarray) -> dict[str, Any]:
    meta = context.fold_index[key]
    val_ids = list(meta["val_ids"])
    arr = np.asarray(pred, dtype=float).reshape(-1)
    if len(arr) != len(val_ids) or not bool(np.isfinite(arr).all()):
        raise M28EvaluationError(f"Invalid predictions at {key}")
    events = np.asarray([context.dev_target_lookup[p][0] for p in val_ids], dtype=int)
    times = np.asarray([context.dev_target_lookup[p][1] for p in val_ids], dtype=float)
    sc = fold_registry_concordance(times, arr, events)
    exp = meta["expected"]
    for field, actual in (("n_patients", sc.n), ("events", sc.events), ("censored", sc.censored), ("comparable_pairs", sc.comparable_pairs)):
        if int(actual) != int(exp[field]):
            raise M28EvaluationError(f"Fold count mismatch {field} at {key}: {actual} vs {exp[field]}")
    return {"c_index": float(sc.c_index), "n": int(sc.n), "events": int(sc.events), "censored": int(sc.censored), "comparable_pairs": int(sc.comparable_pairs)}


def build_aggregates(context: Any, fold_payloads: Mapping[tuple[int, int], Mapping[str, Any]]) -> dict[str, Any]:
    keys = sorted(context.fold_index)
    if len(keys) != 15 or set(fold_payloads) != set(keys):
        raise M28EvaluationError("Expected exactly 15 complete outer fold payloads")
    panel_arrays: dict[str, dict[str, dict[tuple[int, int], np.ndarray]]] = {
        sid: {rid: {} for rid in list(PANEL_IDS) + [DIAGNOSTIC_TEACHER_ID]} for sid in STRESS_STATES
    }
    fold_scores: dict[str, dict[str, dict[tuple[int, int], float]]] = {
        sid: {rid: {} for rid in list(PANEL_IDS) + [DIAGNOSTIC_TEACHER_ID]} for sid in STRESS_STATES
    }
    for key in keys:
        p = fold_payloads[key]
        meta = context.fold_index[key]
        val_ids = list(meta["val_ids"])
        scmap = p["scenario_panel_predictions"]
        if set(scmap) != set(STRESS_STATES):
            raise M28EvaluationError(f"Fold checkpoint scenario set mismatch at {key}")
        for sid in STRESS_STATES:
            for rid in list(PANEL_IDS) + [DIAGNOSTIC_TEACHER_ID]:
                arr = np.asarray(scmap[sid][rid], dtype=float).reshape(-1)
                if len(arr) != len(val_ids) or not bool(np.isfinite(arr).all()):
                    raise M28EvaluationError(f"Invalid panel prediction {rid}:{sid}:{key}")
                panel_arrays[sid][rid][key] = arr
                fold_scores[sid][rid][key] = _score_fold(context, key, arr)["c_index"]
    scenario_primaries: dict[str, dict[str, float]] = {
        rid: {sid: float(aggregate_scores(fold_scores[sid][rid], context.fold_index)["primary_c_index"]) for sid in STRESS_STATES}
        for rid in list(PANEL_IDS) + [DIAGNOSTIC_TEACHER_ID]
    }
    clean_aggregates = {
        rid: aggregate_scores(fold_scores["clean"][rid], context.fold_index)
        for rid in list(PANEL_IDS) + [DIAGNOSTIC_TEACHER_ID]
    }
    return {
        "keys": keys,
        "panel_arrays": panel_arrays,
        "fold_scores": fold_scores,
        "scenario_primaries": scenario_primaries,
        "clean_aggregates": clean_aggregates,
    }


def _prediction_tie_statistics(context: Any, arrays_by_key: Mapping[tuple[int, int], np.ndarray]) -> dict[str, Any]:
    comp_ties = []
    all_ties = []
    for key in sorted(context.fold_index):
        val_ids = context.fold_index[key]["val_ids"]
        arr = np.asarray(arrays_by_key[key], dtype=float)
        events = np.asarray([context.dev_target_lookup[p][0] for p in val_ids], dtype=int)
        times = np.asarray([context.dev_target_lookup[p][1] for p in val_ids], dtype=float)
        ai, bi = build_comparable_pairs(events, times)
        comp_ties.append(float(np.mean(arr[ai] == arr[bi])) if len(ai) else 0.0)
        all_ties.append(float(np.mean(arr[:, None] == arr[None, :])))
    return {
        "comparable_prediction_tie_fraction_mean": float(np.mean(comp_ties)),
        "comparable_prediction_tie_fraction_max": float(np.max(comp_ties)),
        "all_pairs_prediction_tie_fraction_mean": float(np.mean(all_ties)),
    }


def build_cv_results(
    context: Any, agg: Mapping[str, Any], config: Mapping[str, Any]
) -> dict[str, Any]:
    keys = agg["keys"]
    fold_scores = agg["fold_scores"]
    arrays = agg["panel_arrays"]["clean"]
    rows = []
    for idx, rid in enumerate(PANEL_IDS, start=1):
        agg_clean = agg["clean_aggregates"][rid]
        d = paired_fold_delta(fold_scores["clean"][rid], fold_scores["clean"]["REF_K05_P3"], context.fold_index)
        if rid == "REF_K05_P3":
            d = {**d, "observed_primary_delta": 0.0,
                 "fold_deltas": {f"{k[0]}:{k[1]}": 0.0 for k in keys},
                 "repeat_mean_deltas": {r: 0.0 for r in agg_clean["repeat_means"].keys()},
                 "fold_wins": 0, "fold_losses": 0, "fold_ties": 15,
                 "nonnegative_fold_count": 15, "positive_repeat_delta_count": 0}
        nonneg_rep = int(sum(1 for v in d["repeat_mean_deltas"].values() if float(v) >= 0.0))
        # Rank agreement vs REF.
        if rid == "REF_K05_P3":
            rank_agreement = {"within_fold_spearman_mean": 1.0, "min": 1.0, "max": 1.0,
                              "within_fold_kendall_tau_b_mean": 1.0, "rank_changed_row_fraction": 0.0}
        else:
            sps, kts = [], []
            changed = total = 0
            for k in keys:
                a = arrays[rid][k]; b = arrays["REF_K05_P3"][k]
                sp = _safe_spearman(a, b); kt = _safe_kendall(a, b)
                if sp is not None: sps.append(sp)
                if kt is not None: kts.append(kt)
                ra = pd.Series(a).rank(method="average").to_numpy()
                rb = pd.Series(b).rank(method="average").to_numpy()
                changed += int(np.sum(np.abs(ra - rb) > 1e-12)); total += len(a)
            rank_agreement = {
                "within_fold_spearman_mean": float(np.mean(sps)) if sps else None,
                "min": float(min(sps)) if sps else None, "max": float(max(sps)) if sps else None,
                "within_fold_kendall_tau_b_mean": float(np.mean(kts)) if kts else None,
                "rank_changed_row_fraction": float(changed / total) if total else None,
            }
        role = next(p["role"] for p in config["panel"] if p["id"] == rid)
        rows.append({
            "panel_row": idx, "candidate_id": rid, "role": role,
            "clean_primary": float(agg_clean["primary_c_index"]),
            "repeat_means": agg_clean["repeat_means"],
            "repeat_sd_ddof1": agg_clean["repeat_sd_ddof1"],
            "fold_scores": agg_clean["fold_scores"],
            "fold_sd_ddof1": float(agg_clean["fold_sd_ddof1"]),
            "fold_min": float(agg_clean["fold_min"]), "fold_max": float(agg_clean["fold_max"]),
            "fold_range": float(agg_clean["fold_range"]),
            "pair_count_weighted_within_fold_sensitivity": float(agg_clean["pair_count_weighted_within_fold_sensitivity"]),
            "comparable_pairs_total_15fold": int(agg_clean["comparable_pairs_total_15fold"]),
            "prediction_rank_agreement_vs_REF_K05_P3": rank_agreement,
            "prediction_tie_statistics": _prediction_tie_statistics(context, arrays[rid]),
            "paired_vs_REF_K05_P3": {
                "observed_primary_delta": float(d["observed_primary_delta"]),
                "repeat_mean_deltas": d["repeat_mean_deltas"],
                "positive_repeat_delta_count": int(d["positive_repeat_delta_count"]),
                "nonnegative_repeat_delta_count": nonneg_rep,
                "fold_wins": int(d["fold_wins"]), "fold_losses": int(d["fold_losses"]),
                "fold_ties": int(d["fold_ties"]), "nonnegative_fold_count": int(d["nonnegative_fold_count"]),
                "fold_deltas": d["fold_deltas"],
                "min_fold_delta": float(d["min_fold_delta"]), "max_fold_delta": float(d["max_fold_delta"]),
                "fold_delta_sd_ddof1": float(np.std(list(d["fold_deltas"].values()), ddof=1)),
            },
        })
    return {
        "schema_version": "m28-cv-results-v1", "milestone": "M28", "date": "2026-12-29",
        "config_file_sha256": M28_CONFIG_FILE_SHA256,
        "aggregate_only_no_patient_identifiers": True,
        "primary_metric": "mean over repeats of per-repeat mean outer-fold official Harrell C-index, equal weight across three repeats",
        "reference_expected_clean_primary": config["teacher_contract"]["expected_clean_primary"],
        "reference_reconstructed_clean_primary": float(agg["clean_aggregates"]["REF_K05_P3"]["primary_c_index"]),
        "reference_primary_abs_diff": float(abs(float(agg["clean_aggregates"]["REF_K05_P3"]["primary_c_index"]) - float(config["teacher_contract"]["expected_clean_primary"]))),
        "comparable_pairs_per_fold": {f"{k[0]}:{k[1]}": int(context.fold_index[k]["expected"]["comparable_pairs"]) for k in keys},
        "rows": rows,
        "normalized_teacher_diagnostic_clean_primary": float(agg["clean_aggregates"][DIAGNOSTIC_TEACHER_ID]["primary_c_index"]),
    }


def _comparison_metrics(
    context: Any,
    arrays: Mapping[str, Mapping[tuple[int, int], np.ndarray]],
    fold_scores: Mapping[str, Mapping[tuple[int, int], float]],
    cand: str,
    ref: str,
) -> dict[str, Any]:
    keys = sorted(context.fold_index)
    d = paired_fold_delta(fold_scores[cand], fold_scores[ref], context.fold_index)
    spearmans, kendalls = [], []
    pair_count = disagreement_count = 0
    strict_rec = strict_lost = 0
    rec_eq = lost_eq = 0.0
    cand_units_dis = ref_units_dis = 0.0
    correct_flips = incorrect_flips = 0
    within_fold_disagreement = []
    rank_changed_folds = rank_changed_rows = total_rows = 0
    max_abs_diff = 0.0
    sum_abs_diff = 0.0
    changed_rows = 0
    for key in keys:
        c = np.asarray(arrays[cand][key], dtype=float)
        r = np.asarray(arrays[ref][key], dtype=float)
        if c.shape != r.shape or len(c) == 0 or not bool(np.isfinite(c).all()) or not bool(np.isfinite(r).all()):
            raise M28EvaluationError(f"Invalid clean arrays for {cand}/{ref} at {key}")
        sp = _safe_spearman(c, r); kt = _safe_kendall(c, r)
        if sp is not None: spearmans.append(sp)
        if kt is not None: kendalls.append(kt)
        rc = pd.Series(c).rank(method="average").to_numpy()
        rr = pd.Series(r).rank(method="average").to_numpy()
        rd = np.abs(rc - rr)
        if bool(np.any(rd > 1e-12)):
            rank_changed_folds += 1
        rank_changed_rows += int(np.sum(rd > 1e-12)); total_rows += len(c)
        ad = np.abs(c - r)
        max_abs_diff = max(max_abs_diff, float(ad.max()))
        sum_abs_diff += float(ad.sum())
        changed_rows += int(np.sum(ad > 1e-12))
        val_ids = context.fold_index[key]["val_ids"]
        events = np.asarray([context.dev_target_lookup[p][0] for p in val_ids], dtype=int)
        times = np.asarray([context.dev_target_lookup[p][1] for p in val_ids], dtype=float)
        ai, bi = build_comparable_pairs(events, times)
        if len(ai) != int(context.fold_index[key]["expected"]["comparable_pairs"]):
            raise M28EvaluationError(f"Pair count mismatch at {key}")
        cd = c[ai] - c[bi]; rd_pair = r[ai] - r[bi]
        cu = (cd > 0).astype(float) + 0.5 * (cd == 0).astype(float)
        ru = (rd_pair > 0).astype(float) + 0.5 * (rd_pair == 0).astype(float)
        diff = cu - ru
        strict_rec += int(np.sum((ru == 0.0) & (cu == 1.0)))
        strict_lost += int(np.sum((ru == 1.0) & (cu == 0.0)))
        rec_eq += float(np.sum(np.maximum(diff, 0.0)))
        lost_eq += float(np.sum(np.maximum(-diff, 0.0)))
        dis = np.sign(cd) != np.sign(rd_pair)
        dis_count = int(dis.sum())
        within_fold_disagreement.append(float(dis_count / len(ai)) if len(ai) else 0.0)
        pair_count += int(len(ai)); disagreement_count += dis_count
        cand_units_dis += float(cu[dis].sum()); ref_units_dis += float(ru[dis].sum())
        correct_flips += int(np.sum(dis & (cu > ru)))
        incorrect_flips += int(np.sum(dis & (cu < ru)))
    if pair_count == 0:
        raise M28EvaluationError("No comparable pairs encountered")
    nonneg_rep = int(sum(1 for v in d["repeat_mean_deltas"].values() if float(v) >= 0.0))
    return {
        "candidate": cand, "comparator": ref,
        "candidate_primary": float(aggregate_scores(fold_scores[cand], context.fold_index)["primary_c_index"]),
        "comparator_primary": float(aggregate_scores(fold_scores[ref], context.fold_index)["primary_c_index"]),
        "observed_primary_delta": float(d["observed_primary_delta"]),
        "repeat_mean_deltas": d["repeat_mean_deltas"],
        "positive_repeat_delta_count": int(d["positive_repeat_delta_count"]),
        "nonnegative_repeat_delta_count": nonneg_rep,
        "fold_wins": int(d["fold_wins"]), "fold_losses": int(d["fold_losses"]), "fold_ties": int(d["fold_ties"]),
        "nonnegative_fold_count": int(d["nonnegative_fold_count"]),
        "fold_deltas": d["fold_deltas"],
        "min_fold_delta": float(d["min_fold_delta"]), "max_fold_delta": float(d["max_fold_delta"]),
        "fold_delta_mean": float(d["fold_delta_mean"]),
        "fold_delta_sd_ddof1": float(np.std(list(d["fold_deltas"].values()), ddof=1)),
        "within_fold_spearman_mean": float(np.mean(spearmans)) if spearmans else None,
        "within_fold_spearman_min": float(min(spearmans)) if spearmans else None,
        "within_fold_spearman_max": float(max(spearmans)) if spearmans else None,
        "within_fold_kendall_tau_b_mean": float(np.mean(kendalls)) if kendalls else None,
        "comparable_pair_instances_total_15repeated_folds": int(pair_count),
        "pair_count_note": "Sum over 15 repeated outer folds; descriptive repeated-fold pair instances, not independent patient evidence.",
        "strictly_recovered_pairs_0_to_1": int(strict_rec),
        "strictly_lost_pairs_1_to_0": int(strict_lost),
        "tie_adjusted_recovered_equivalent_pairs": float(rec_eq),
        "tie_adjusted_lost_equivalent_pairs": float(lost_eq),
        "net_equivalent_pair_improvement": float(rec_eq - lost_eq),
        "ranking_disagreement_count": int(disagreement_count),
        "ranking_disagreement_fraction_pooled_repeated_folds": float(disagreement_count / pair_count),
        "ranking_disagreement_fraction_mean_within_fold": float(np.mean(within_fold_disagreement)),
        "disagreement_pair_concordance_candidate": float(cand_units_dis / disagreement_count) if disagreement_count else None,
        "disagreement_pair_concordance_comparator": float(ref_units_dis / disagreement_count) if disagreement_count else None,
        "correct_rank_flips_count": int(correct_flips), "incorrect_rank_flips_count": int(incorrect_flips),
        "net_correct_minus_incorrect_flips": int(correct_flips - incorrect_flips),
        "rank_changed_folds_count": int(rank_changed_folds),
        "rank_changed_row_instances": int(rank_changed_rows),
        "rank_changed_row_instance_fraction": float(rank_changed_rows / total_rows) if total_rows else None,
        "max_abs_prediction_difference_clean": float(max_abs_diff),
        "mean_abs_prediction_difference_clean": float(sum_abs_diff / total_rows) if total_rows else None,
        "changed_row_instances_prediction_gt_1e12": int(changed_rows),
        "changed_row_instance_fraction": float(changed_rows / total_rows) if total_rows else None,
        "candidate_prediction_tie_statistics": _prediction_tie_statistics(context, arrays[cand]),
        "comparator_prediction_tie_statistics": _prediction_tie_statistics(context, arrays[ref]),
    }


def build_paired_comparisons(
    context: Any, agg: Mapping[str, Any], bootstrap: Mapping[str, Any], config: Mapping[str, Any]
) -> dict[str, Any]:
    arrays = agg["panel_arrays"]["clean"]; fold_scores = agg["fold_scores"]["clean"]
    pairs = []
    for pair in list(PRIMARY_MATCHED_COMPARISONS) + list(ALL_VS_REF) + [
        ("M28_D1_PURE_DISTILLATION", "M28_D2_HYBRID_STUDENT"),
        ("M28_D3_TEACHER_DISTILLED", "M28_D4_TEACHER_HYBRID"),
        (DIAGNOSTIC_TEACHER_ID, "REF_K05_P3"),
        ("CTRL_COMPACT_SUPERVISED", "REF_K05_P3"),
        ("CTRL_CONVENTIONAL_ENSEMBLE", "REF_K05_P3"),
    ]:
        if pair not in pairs:
            pairs.append(pair)
    rows = []
    for c, r in pairs:
        row = _comparison_metrics(context, arrays, fold_scores, c, r)
        # Attach bootstrap if matching clean interval exists.
        intervals = bootstrap["intervals"]
        boot = None
        for it in intervals:
            if it.get("scenario") == "clean" and it["candidate"] == c and it["comparator"] == r:
                boot = it; break
        title = None
        if (c, r) in PRIMARY_MATCHED_COMPARISONS:
            title = "primary_matched_attribution"
        elif (c, r) in ALL_VS_REF:
            title = "candidate_vs_REF"
        elif (c, r) in ADDITIONAL_COMPARISONS:
            title = "additional_required_comparison"
        else:
            title = "diagnostic_descriptive"
        row["comparison_role"] = title
        row["bootstrap_clean"] = boot
        rows.append(row)
    transfer_intervals = [it for it in bootstrap["intervals"] if "transfer_proxy" in it.get("comparison_type", "")]
    return {
        "schema_version": "m28-paired-comparisons-v1", "milestone": "M28", "date": "2026-12-29",
        "config_file_sha256": M28_CONFIG_FILE_SHA256,
        "aggregate_only_no_patient_identifiers": True,
        "comparisons": rows,
        "bootstrap": bootstrap,
        "transfer_proxy_bootstrap_intervals": transfer_intervals,
        "by_pair_key": {f"{r['candidate']}__vs__{r['comparator']}": r for r in rows},
        "pair_count_note": "Pair counts sum over 15 repeated outer folds; descriptive repeated-fold instances, not independent patient evidence.",
    }


def _group_scenario_summary(
    context: Any, scenario_primaries: Mapping[str, Mapping[str, float]], cand: str, ref: str, sids: Sequence[str]
) -> dict[str, Any]:
    sids = list(sids)
    c = np.asarray([scenario_primaries[cand][s] for s in sids], dtype=float)
    r = np.asarray([scenario_primaries[ref][s] for s in sids], dtype=float)
    deltas = c - r
    worst_c_idx = int(np.argmin(c)); worst_r_idx = int(np.argmin(r))
    return {
        "scenario_count": len(sids), "scenarios": sids,
        "candidate_primary_by_scenario": {s: float(scenario_primaries[cand][s]) for s in sids},
        "reference_primary_by_scenario": {s: float(scenario_primaries[ref][s]) for s in sids},
        "matched_candidate_minus_reference_delta_by_scenario": {s: float(scenario_primaries[cand][s] - scenario_primaries[ref][s]) for s in sids},
        "candidate_mean_primary": float(c.mean()),
        "reference_mean_primary": float(r.mean()),
        "mean_matched_delta": float(deltas.mean()),
        "candidate_worst_primary": float(c.min()),
        "candidate_worst_scenario": sids[worst_c_idx],
        "reference_worst_primary": float(r.min()),
        "reference_worst_scenario": sids[worst_r_idx],
        "worst_score_delta_min_candidate_minus_min_reference": float(c.min() - r.min()),
        "minimum_scenario_specific_paired_delta": float(deltas.min()),
        "minimum_scenario_specific_paired_delta_scenario": sids[int(np.argmin(deltas))],
        "positive_scenario_delta_count": int(np.sum(deltas > 1e-12)),
        "nonnegative_scenario_delta_count": int(np.sum(deltas >= -1e-12)),
    }


def _repeat_scenario_primary(context: Any, fold_scores: Mapping[str, Mapping[tuple[int, int], float]], row: str, sid: str, repeat_seed: int) -> float:
    vals = [float(v) for k, v in fold_scores[sid][row].items() if int(k[0]) == int(repeat_seed)]
    if len(vals) != 5:
        raise M28EvaluationError(f"Expected 5 folds for repeat {repeat_seed}")
    return float(np.mean(vals))


def _scenario_stability(
    context: Any, panel_arrays: Mapping[str, Any], row: str, sid: str, clean_sid: str = "clean"
) -> dict[str, Any]:
    keys = sorted(context.fold_index)
    sps, rank_disp, abs_pred_diff = [], [], []
    changed_total = 0; total = 0
    max_diff = 0.0
    for key in keys:
        a = np.asarray(panel_arrays[sid][row][key], dtype=float)
        b = np.asarray(panel_arrays[clean_sid][row][key], dtype=float)
        sp = _safe_spearman(a, b)
        if sp is not None: sps.append(sp)
        ra = pd.Series(a).rank(method="average").to_numpy()
        rb = pd.Series(b).rank(method="average").to_numpy()
        rd = np.abs(ra - rb)
        rank_disp.append(float(rd.mean()))
        changed_total += int(np.sum(rd > 1e-12)); total += len(a)
        ad = np.abs(a - b)
        abs_pred_diff.append(float(ad.mean()))
        max_diff = max(max_diff, float(ad.max()))
    return {
        "mean_abs_rank_displacement": float(np.mean(rank_disp)),
        "rank_changed_row_fraction": float(changed_total / total) if total else 0.0,
        "spearman_vs_clean_mean": float(np.mean(sps)) if sps else None,
        "mean_abs_prediction_difference_vs_clean": float(np.mean(abs_pred_diff)),
        "max_abs_prediction_difference_vs_clean": float(max_diff),
        "exact_prediction_equal_clean_all_folds": bool(max_diff == 0.0),
    }


def build_robustness_results(
    context: Any, agg: Mapping[str, Any], config: Mapping[str, Any]
) -> dict[str, Any]:
    keys = agg["keys"]; panel_arrays = agg["panel_arrays"]; scenario_primaries = agg["scenario_primaries"]
    groups = config["scenario_groups"]
    row_summaries: dict[str, Any] = {}
    stability: dict[str, dict[str, Any]] = {}
    for rid in PANEL_IDS:
        clean_primary = float(scenario_primaries[rid]["clean"])
        matched = config["matched_control_map"].get(rid)
        groupsum = {
            "frozen_13": _group_scenario_summary(context, scenario_primaries, rid, "REF_K05_P3", FROZEN_SCENARIOS),
            "schedule_7": _group_scenario_summary(context, scenario_primaries, rid, "REF_K05_P3", SCHEDULE_SCENARIOS),
            "historical_36": _group_scenario_summary(context, scenario_primaries, rid, "REF_K05_P3", groups["historical_36"]),
            "heldout_8": _group_scenario_summary(context, scenario_primaries, rid, "REF_K05_P3", HO_SCENARIOS),
            "all_44": _group_scenario_summary(context, scenario_primaries, rid, "REF_K05_P3", ALL_44),
            "transfer_proxy_8": _group_scenario_summary(context, scenario_primaries, rid, "REF_K05_P3", TRANSFER_PROXY_8),
        }
        if matched:
            groupsum["transfer_proxy_8_vs_matched_control"] = _group_scenario_summary(
                context, scenario_primaries, rid, matched, TRANSFER_PROXY_8
            )
        row_summaries[rid] = {
            "role": next(p["role"] for p in config["panel"] if p["id"] == rid),
            "clean_primary": clean_primary,
            "scenario_primary_by_state": {sid: float(scenario_primaries[rid][sid]) for sid in STRESS_STATES},
            "absolute_degradation_from_own_clean_by_scenario": {
                sid: float(scenario_primaries[rid][sid] - clean_primary) for sid in STRESS_STATES
            },
            "delta_vs_equally_stressed_REF_K05_P3_by_scenario": {
                sid: float(scenario_primaries[rid][sid] - scenario_primaries["REF_K05_P3"][sid]) for sid in STRESS_STATES
            },
            "group_summaries": groupsum,
            "transfer_proxy_mean_primary": float(np.mean([scenario_primaries[rid][s] for s in TRANSFER_PROXY_8])),
            "transfer_proxy_worst_primary": float(np.min([scenario_primaries[rid][s] for s in TRANSFER_PROXY_8])),
            "transfer_proxy_mean_delta_vs_REF": float(np.mean([scenario_primaries[rid][s] - scenario_primaries["REF_K05_P3"][s] for s in TRANSFER_PROXY_8])),
            "transfer_proxy_worst_delta_vs_REF": float(np.min([scenario_primaries[rid][s] for s in TRANSFER_PROXY_8]) - np.min([scenario_primaries["REF_K05_P3"][s] for s in TRANSFER_PROXY_8])),
            "matched_control": matched,
        }
        stability[rid] = {sid: _scenario_stability(context, panel_arrays, rid, sid) for sid in STRESS_STATES}
    # Duplicate-effective sensitivity excluding duplicate labels.
    excluded = set(DUPLICATE_EFFECTIVE_EXCLUSIONS)
    sensitivity: dict[str, Any] = {}
    sets_filtered = {
        "historical_36_excluding_duplicate_effective": [s for s in groups["historical_36"] if s not in excluded],
        "frozen_13_excluding_duplicate_effective": [s for s in FROZEN_SCENARIOS if s not in excluded],
        "schedule_7_excluding_duplicate_effective": [s for s in SCHEDULE_SCENARIOS if s not in excluded],
        "all_44_excluding_duplicate_effective": [s for s in ALL_44 if s not in excluded],
    }
    for rid in PANEL_IDS:
        sensitivity[rid] = {
            key: _group_scenario_summary(context, scenario_primaries, rid, "REF_K05_P3", sids)
            for key, sids in sets_filtered.items()
        }
    # Representation no-ops and prediction stability.
    row_noop = {}
    stability_compact = {}
    for rid in PANEL_IDS:
        row_noop[rid] = [sid for sid in STRESS_STATES if stability[rid][sid]["exact_prediction_equal_clean_all_folds"]]
        stability_compact[rid] = {
            sid: stability[rid][sid] for sid in STRESS_STATES
        }
    all_row_noop = [
        sid for sid in STRESS_STATES
        if all(stability[rid][sid]["exact_prediction_equal_clean_all_folds"] for rid in PANEL_IDS)
    ]
    clean_ranks = pd.Series({rid: scenario_primaries[rid]["clean"] for rid in PANEL_IDS}).rank(method="average", ascending=False).to_dict()
    rank_displacement = {}
    for sid in STRESS_STATES:
        scen_ranks = pd.Series({rid: scenario_primaries[rid][sid] for rid in PANEL_IDS}).rank(method="average", ascending=False).to_dict()
        rank_displacement[sid] = {
            rid: {
                "clean_rank": float(clean_ranks[rid]),
                "scenario_rank": float(scen_ranks[rid]),
                "rank_displacement": float(scen_ranks[rid] - clean_ranks[rid]),
            }
            for rid in PANEL_IDS
        }
    # compact no-op input states from fold checkpoints metadata aggregated in runner (filled externally if supplied)
    return {
        "schema_version": "m28-robustness-results-v1", "milestone": "M28", "date": "2026-12-29",
        "config_file_sha256": M28_CONFIG_FILE_SHA256,
        "aggregate_only_no_patient_identifiers": True,
        "all_45_evaluated_states": list(STRESS_STATES),
        "scenario_groups": {k: list(v) for k, v in groups.items()},
        "scenario_primaries_by_row": scenario_primaries,
        "scenario_fold_scores_by_row": {
            rid: {sid: {f"{k[0]}:{k[1]}": float(v) for k, v in agg["fold_scores"][sid][rid].items()} for sid in STRESS_STATES}
            for rid in list(PANEL_IDS) + [DIAGNOSTIC_TEACHER_ID]
        },
        "row_summaries": row_summaries,
        "prediction_stability_and_rank_displacement": stability_compact,
        "representation_noop": {
            "per_row_exact_prediction_noop_scenarios": row_noop,
            "all_panel_rows_exact_prediction_noop_scenarios": all_row_noop,
            "definition": "exact prediction equality to clean across all 15 folds for every validation patient",
            "note": "A no-op for compact student does not imply no-op for teacher or vice versa; per-row lists reported.",
        },
        "duplicate_effective_exclusions": list(DUPLICATE_EFFECTIVE_EXCLUSIONS),
        "duplicate_excluded_descriptive_sensitivity": sensitivity,
        "panel_scenario_rank_displacement_vs_clean": rank_displacement,
        "panel_scenario_rank_displacement_definition": "rank of each panel row's scenario primary among the seven panel rows (1=highest C) minus its clean rank; descriptive rank displacement across scenarios",
    }


def build_transfer_proxy_results(
    context: Any,
    agg: Mapping[str, Any],
    config: Mapping[str, Any],
    fold_payloads: Mapping[tuple[int, int], Mapping[str, Any]],
) -> dict[str, Any]:
    scenario_primaries = agg["scenario_primaries"]
    fold_scores = agg["fold_scores"]
    rows = {}
    for rid in PANEL_IDS:
        matched = config["matched_control_map"].get(rid)
        scenario_primary = {s: float(scenario_primaries[rid][s]) for s in TRANSFER_PROXY_8}
        ref_primary = {s: float(scenario_primaries["REF_K05_P3"][s]) for s in TRANSFER_PROXY_8}
        deltas_ref = {s: scenario_primary[s] - ref_primary[s] for s in TRANSFER_PROXY_8}
        repeat_deltas_ref = {}
        repeat_deltas_matched = {}
        for rep in (2027, 2028, 2029):
            rep_d = []
            rep_m = []
            for s in TRANSFER_PROXY_8:
                c_rep = _repeat_scenario_primary(context, fold_scores, rid, s, rep)
                r_rep = _repeat_scenario_primary(context, fold_scores, "REF_K05_P3", s, rep)
                rep_d.append(c_rep - r_rep)
                if matched:
                    m_rep = _repeat_scenario_primary(context, fold_scores, matched, s, rep)
                    rep_m.append(c_rep - m_rep)
            repeat_deltas_ref[str(rep)] = float(np.mean(rep_d))
            if matched:
                repeat_deltas_matched[str(rep)] = float(np.mean(rep_m))
        rec = {
            "role": next(p["role"] for p in config["panel"] if p["id"] == rid),
            "scenario_primaries": scenario_primary,
            "reference_scenario_primaries": ref_primary,
            "per_scenario_delta_vs_REF": deltas_ref,
            "mean_transfer_proxy_primary": float(np.mean(list(scenario_primary.values()))),
            "worst_transfer_proxy_primary": float(np.min(list(scenario_primary.values()))),
            "worst_transfer_proxy_scenario": min(TRANSFER_PROXY_8, key=lambda s: (scenario_primary[s], s)),
            "mean_transfer_proxy_delta_vs_REF": float(np.mean(list(deltas_ref.values()))),
            "worst_transfer_proxy_delta_vs_REF_min_candidate_minus_min_reference": float(min(scenario_primary.values()) - min(ref_primary.values())),
            "minimum_scenario_specific_delta_vs_REF": float(min(deltas_ref.values())),
            "positive_scenario_delta_count_vs_REF": int(sum(1 for v in deltas_ref.values() if v > 1e-12)),
            "nonnegative_scenario_delta_count_vs_REF": int(sum(1 for v in deltas_ref.values() if v >= -1e-12)),
            "repeat_mean_transfer_proxy_delta_vs_REF": repeat_deltas_ref,
            "positive_repeat_transfer_proxy_delta_count_vs_REF": int(sum(1 for v in repeat_deltas_ref.values() if v > 0.0)),
            "matched_control": matched,
            "mean_transfer_proxy_delta_vs_matched_control": None,
            "repeat_mean_transfer_proxy_delta_vs_matched_control": repeat_deltas_matched if matched else None,
        }
        if matched:
            m_scen = {s: float(scenario_primaries[matched][s]) for s in TRANSFER_PROXY_8}
            rec["matched_control_scenario_primaries"] = m_scen
            rec["per_scenario_delta_vs_matched_control"] = {s: scenario_primary[s] - m_scen[s] for s in TRANSFER_PROXY_8}
            rec["mean_transfer_proxy_delta_vs_matched_control"] = float(np.mean(list(rec["per_scenario_delta_vs_matched_control"].values())))
            rec["positive_scenario_delta_count_vs_matched_control"] = int(sum(1 for v in rec["per_scenario_delta_vs_matched_control"].values() if v > 1e-12))
        rows[rid] = rec
    # Pseudo-domain diagnostics from accepted M8C pseudo-domains.
    dev_ids = list(context.dev_ids)
    id_index = {p: i for i, p in enumerate(dev_ids)}
    n_dev = len(dev_ids)
    events_all = np.asarray([context.dev_target_lookup[p][0] for p in dev_ids], dtype=int)
    times_all = np.asarray([context.dev_target_lookup[p][1] for p in dev_ids], dtype=float)
    repeat_preds: dict[int, dict[str, np.ndarray]] = {}
    for rep in (2027, 2028, 2029):
        repeat_preds[rep] = {}
        for rid in PANEL_IDS:
            arr = np.full(n_dev, np.nan, dtype=float)
            for key in sorted(context.fold_index):
                if int(key[0]) != rep:
                    continue
                val_ids = context.fold_index[key]["val_ids"]
                pred = np.asarray(agg["panel_arrays"]["clean"][rid][key], dtype=float)
                for pid, v in zip(val_ids, pred):
                    arr[id_index[pid]] = float(v)
            if bool(np.isnan(arr).any()):
                raise M28EvaluationError(f"Incomplete repeat OOF vector {rid}:{rep}")
            repeat_preds[rep][rid] = arr
    domain_details: dict[str, Any] = {}
    for rec_d in context.m8c_records:
        d = str(rec_d["domain"])
        mask = np.asarray(context.m8c_masks[d], dtype=bool)
        detail = {
            "axis": str(rec_d.get("axis_id") or rec_d.get("axis")),
            "rule": rec_d.get("rule"),
            "n_patients": int(rec_d.get("n_patients", int(mask.sum()))),
            "events": int(rec_d.get("events", int(events_all[mask].sum()))),
            "censored": int(rec_d.get("censored", int(mask.sum() - events_all[mask].sum()))),
            "comparable_pairs": int(rec_d.get("comparable_pairs", 0)),
            "adequacy_status": str(rec_d.get("adequacy_status")),
            "definition_uses_outcome": False,
        }
        if detail["adequacy_status"] == "eligible_for_pseudo_domain_diagnostic":
            c_by_repeat = {}
            for rid in PANEL_IDS:
                vals = []
                for rep in (2027, 2028, 2029):
                    pred_d = repeat_preds[rep][rid][mask]
                    try:
                        sc = fold_registry_concordance(times_all[mask], pred_d, events_all[mask])
                        vals.append(float(sc.c_index) if int(sc.comparable_pairs) > 0 else None)
                    except Exception:
                        vals.append(None)
                good = [v for v in vals if v is not None]
                c_by_repeat[rid] = {"by_repeat": {str(r): v for r, v in zip((2027, 2028, 2029), vals)}, "mean_over_repeats": float(np.mean(good)) if good else None}
            detail["panel_metrics"] = c_by_repeat
        else:
            detail["status"] = "DESCRIPTIVE_ONLY_SKIPPED_INADEQUATE_ADEQUACY_FLOOR"
        domain_details[d] = detail
    eligible_domains = [d for d, v in domain_details.items() if v["adequacy_status"] == "eligible_for_pseudo_domain_diagnostic"]
    pseudo_summary: dict[str, Any] = {}
    for rid in PANEL_IDS:
        cs = np.asarray([domain_details[d]["panel_metrics"][rid]["mean_over_repeats"] for d in eligible_domains], dtype=float)
        rs = np.asarray([domain_details[d]["panel_metrics"]["REF_K05_P3"]["mean_over_repeats"] for d in eligible_domains], dtype=float)
        deltas = cs - rs
        entry = {
            "mean_eligible_domain_c_index": float(cs.mean()),
            "mean_eligible_domain_delta_vs_REF": float(deltas.mean()),
            "worst_domain_delta_vs_REF": float(deltas.min()),
            "worst_domain": eligible_domains[int(np.argmin(deltas))],
            "worst_domain_candidate_c_index": float(cs.min()),
            "positive_domain_delta_count": int(np.sum(deltas > 0.0)),
            "eligible_domain_count": len(eligible_domains),
        }
        matched = config["matched_control_map"].get(rid)
        if matched:
            ms = np.asarray([domain_details[d]["panel_metrics"][matched]["mean_over_repeats"] for d in eligible_domains], dtype=float)
            entry["mean_eligible_domain_delta_vs_matched_control"] = float(cs.mean() - ms.mean())
        pseudo_summary[rid] = entry
    return {
        "schema_version": "m28-transfer-proxy-results-v1", "milestone": "M28", "date": "2026-12-29",
        "config_file_sha256": M28_CONFIG_FILE_SHA256,
        "aggregate_only_no_patient_identifiers": True,
        "transfer_proxy_scenarios": list(TRANSFER_PROXY_8),
        "equal_scenario_weighting": True,
        "scenario_primary_definition": "mean over repeats of mean five outer-fold Harrell C-index within scenario",
        "rows": rows,
        "pseudo_domain_diagnostics": {
            "source_config": config["pseudo_domain_protocol"]["source_config"],
            "source_config_sha256": config["pseudo_domain_protocol"]["source_config_sha256"],
            "adequacy_rule": config["pseudo_domain_protocol"]["adequacy_rule"],
            "eligible_domains": eligible_domains,
            "inadequate_domains_descriptive_only": [
                d for d, v in domain_details.items() if v["adequacy_status"] != "eligible_for_pseudo_domain_diagnostic"
            ],
            "domain_details": domain_details,
            "summary_by_panel_row": pseudo_summary,
            "descriptive_only_no_subgroup_selection_or_routing": True,
        },
        "registry_proxy_only_not_trial_performance": True,
    }


def _fidelity_pair_metrics(
    *,
    teacher_scores: Mapping[tuple[int, int], np.ndarray],
    student_scores: Mapping[tuple[int, int], np.ndarray],
    context: Any,
    fold_payloads: Mapping[tuple[int, int], Mapping[str, Any]],
    model_id_for_ref: str,
    compute_pair_performance: bool,
) -> dict[str, Any]:
    keys = sorted(context.fold_index)
    per_fold = []
    agg_pearson = []; agg_spearman = []; agg_kendall = []
    agg_rmse = []; agg_mae = []; agg_r2 = []
    agg_qagree = []; agg_qwithin1 = []; agg_top_j = []; agg_bot_j = []
    agg_top_teacher_frac = []; agg_bot_teacher_frac = []
    agg_disagree = []; agg_conc_dis_t = []; agg_conc_dis_s = []
    agg_perf_diff = []
    for key in keys:
        T = np.asarray(teacher_scores[key], dtype=float)
        X = np.asarray(student_scores[key], dtype=float)
        val_ids = context.fold_index[key]["val_ids"]
        events = np.asarray([context.dev_target_lookup[p][0] for p in val_ids], dtype=int)
        times = np.asarray([context.dev_target_lookup[p][1] for p in val_ids], dtype=float)
        payload = fold_payloads[key]
        t_ref_train = payload["ecdf_references"]["T_teacher"]["normalized_training_stats"]
        sd_train_t = float(t_ref_train["sd_ddof0"])
        mean_train_t = float(t_ref_train["mean"])
        if not (np.isfinite(sd_train_t) and sd_train_t > 0.0):
            raise M28EvaluationError("Invalid training-defined teacher score SD for fidelity")
        diff = X - T
        pearson = _safe_pearson(X, T)
        spearman = _safe_spearman(X, T)
        kendall = _safe_kendall(X, T)
        rmse_std = float(np.sqrt(np.mean(diff ** 2)) / sd_train_t)
        mae_std = float(np.mean(np.abs(diff)) / sd_train_t)
        explain_var = float(1.0 - np.mean(diff ** 2) / np.mean((T - mean_train_t) ** 2))
        t_cuts = t_ref_train["quartiles_linear"]
        # Training-defined teacher risk-quartile cutoffs applied identically to teacher and student normalized scores.
        t_bins = np.searchsorted(np.asarray(t_cuts, dtype=float), T, side="right")
        s_bins = np.searchsorted(np.asarray(t_cuts, dtype=float), X, side="right")
        qagree = float(np.mean(t_bins == s_bins))
        qwithin1 = float(np.mean(np.abs(t_bins - s_bins) <= 1))
        t_top = t_bins == 3; s_top = s_bins == 3
        t_bot = t_bins == 0; s_bot = s_bins == 0
        top_j = float(np.sum(t_top & s_top) / max(1, np.sum(t_top | s_top)))
        bot_j = float(np.sum(t_bot & s_bot) / max(1, np.sum(t_bot | s_bot)))
        top_teacher_frac = float(np.sum(t_top & s_top) / max(1, np.sum(t_top)))
        bot_teacher_frac = float(np.sum(t_bot & s_bot) / max(1, np.sum(t_bot)))
        ai, bi = build_comparable_pairs(events, times)
        t_diff = T[ai] - T[bi]; x_diff = X[ai] - X[bi]
        dis = np.sign(t_diff) != np.sign(x_diff)
        dis_frac = float(np.mean(dis)) if len(ai) else 0.0
        t_units = (t_diff > 0).astype(float) + 0.5 * (t_diff == 0).astype(float)
        x_units = (x_diff > 0).astype(float) + 0.5 * (x_diff == 0).astype(float)
        conc_t_dis = float(t_units[dis].mean()) if dis.any() else None
        conc_x_dis = float(x_units[dis].mean()) if dis.any() else None
        perf_diff = float(x_units[dis].mean() - t_units[dis].mean()) if dis.any() else None
        rec = {
            "fold_key": f"{key[0]}:{key[1]}",
            "pearson": pearson, "spearman": spearman, "kendall_tau_b": kendall,
            "standardized_rmse": rmse_std, "standardized_mae": mae_std,
            "explained_variance": explain_var,
            "risk_quartile_agreement": qagree, "risk_quartile_within_one_agreement": qwithin1,
            "highest_risk_quartile_jaccard_overlap": top_j,
            "lowest_risk_quartile_jaccard_overlap": bot_j,
            "highest_risk_quartile_overlap_fraction_of_teacher_set": top_teacher_frac,
            "lowest_risk_quartile_overlap_fraction_of_teacher_set": bot_teacher_frac,
            "comparable_pair_teacher_student_disagreement_fraction": dis_frac,
            "disagreement_pair_count": int(dis.sum()),
            "disagreement_pair_concordance_teacher": conc_t_dis,
            "disagreement_pair_concordance_student": conc_x_dis,
            "student_minus_teacher_concordance_on_disagreement_pairs": perf_diff,
        }
        per_fold.append(rec)
        def _push(dst, v):
            if v is not None and np.isfinite(float(v)):
                dst.append(float(v))
        _push(agg_pearson, pearson); _push(agg_spearman, spearman); _push(agg_kendall, kendall)
        _push(agg_rmse, rmse_std); _push(agg_mae, mae_std); _push(agg_r2, explain_var)
        _push(agg_qagree, qagree); _push(agg_qwithin1, qwithin1)
        _push(agg_top_j, top_j); _push(agg_bot_j, bot_j)
        _push(agg_top_teacher_frac, top_teacher_frac); _push(agg_bot_teacher_frac, bot_teacher_frac)
        _push(agg_disagree, dis_frac); _push(agg_conc_dis_t, conc_t_dis); _push(agg_conc_dis_s, conc_x_dis)
        _push(agg_perf_diff, perf_diff)
    return {
        "per_fold": per_fold,
        "summary": {
            "pearson": _metrics_summary(agg_pearson),
            "spearman": _metrics_summary(agg_spearman),
            "kendall_tau_b": _metrics_summary(agg_kendall),
            "standardized_rmse": _metrics_summary(agg_rmse),
            "standardized_mae": _metrics_summary(agg_mae),
            "explained_variance": _metrics_summary(agg_r2),
            "risk_quartile_agreement": _metrics_summary(agg_qagree),
            "risk_quartile_within_one_agreement": _metrics_summary(agg_qwithin1),
            "highest_risk_quartile_jaccard_overlap": _metrics_summary(agg_top_j),
            "lowest_risk_quartile_jaccard_overlap": _metrics_summary(agg_bot_j),
            "highest_risk_quartile_overlap_fraction_of_teacher_set": _metrics_summary(agg_top_teacher_frac),
            "lowest_risk_quartile_overlap_fraction_of_teacher_set": _metrics_summary(agg_bot_teacher_frac),
            "comparable_pair_teacher_student_disagreement_fraction": _metrics_summary(agg_disagree),
            "disagreement_pair_concordance_teacher": _metrics_summary(agg_conc_dis_t),
            "disagreement_pair_concordance_student": _metrics_summary(agg_conc_dis_s),
            "student_minus_teacher_concordance_on_disagreement_pairs": _metrics_summary(agg_perf_diff),
        },
    }


def build_student_fidelity(
    context: Any,
    agg: Mapping[str, Any],
    config: Mapping[str, Any],
    fold_payloads: Mapping[tuple[int, int], Mapping[str, Any]],
) -> dict[str, Any]:
    panel_arrays = agg["panel_arrays"]
    clean_T = panel_arrays["clean"][DIAGNOSTIC_TEACHER_ID]
    # Map panel row to ECDF reference key in fold payload; model S uses S_supervised_compact, D uses D_pure_distillation, T uses T_teacher.
    pairs = [
        ("T_teacher_vs_D_pure_distillation", DIAGNOSTIC_TEACHER_ID, "M28_D1_PURE_DISTILLATION", "D_pure_distillation"),
        ("T_teacher_vs_S_supervised_compact", DIAGNOSTIC_TEACHER_ID, "CTRL_COMPACT_SUPERVISED", "S_supervised_compact"),
        ("T_teacher_vs_D2_hybrid_student", DIAGNOSTIC_TEACHER_ID, "M28_D2_HYBRID_STUDENT", "D_pure_distillation"),
        ("T_teacher_vs_D3_teacher_distilled", DIAGNOSTIC_TEACHER_ID, "M28_D3_TEACHER_DISTILLED", "D_pure_distillation"),
        ("T_teacher_vs_D4_teacher_hybrid", DIAGNOSTIC_TEACHER_ID, "M28_D4_TEACHER_HYBRID", "D_pure_distillation"),
    ]
    pair_results: dict[str, Any] = {}
    for label, t_row, s_row, ref_key in pairs:
        if ref_key == "D_pure_distillation" and s_row in ("M28_D2_HYBRID_STUDENT", "M28_D3_TEACHER_DISTILLED", "M28_D4_TEACHER_HYBRID"):
            # Composite rows: quartile cutoffs based on D reference not exact; use D ref as training-defined proxy cutoffs documented.
            pass
        pair_results[label] = _fidelity_pair_metrics(
            teacher_scores=clean_T,
            student_scores=panel_arrays["clean"][s_row],
            context=context, fold_payloads=fold_payloads,
            model_id_for_ref=ref_key,
            compute_pair_performance=(label == "T_teacher_vs_D_pure_distillation"),
        )
    # Missing-modality teacher vs D fidelity across transfer-proxy scenarios + clean.
    scenario_fidelity: dict[str, Any] = {}
    for sid in ["clean"] + list(TRANSFER_PROXY_8):
        res = _fidelity_pair_metrics(
            teacher_scores=panel_arrays[sid][DIAGNOSTIC_TEACHER_ID],
            student_scores=panel_arrays[sid]["M28_D1_PURE_DISTILLATION"],
            context=context, fold_payloads=fold_payloads,
            model_id_for_ref="D_pure_distillation",
            compute_pair_performance=False,
        )
        s = res["summary"]
        scenario_fidelity[sid] = {
            "pearson_mean": s["pearson"]["mean"], "spearman_mean": s["spearman"]["mean"],
            "standardized_rmse_mean": s["standardized_rmse"]["mean"],
            "standardized_mae_mean": s["standardized_mae"]["mean"],
            "explained_variance_mean": s["explained_variance"]["mean"],
            "risk_quartile_agreement_mean": s["risk_quartile_agreement"]["mean"],
            "highest_risk_quartile_jaccard_mean": s["highest_risk_quartile_jaccard_overlap"]["mean"],
            "lowest_risk_quartile_jaccard_mean": s["lowest_risk_quartile_jaccard_overlap"]["mean"],
            "comparable_pair_disagreement_mean": s["comparable_pair_teacher_student_disagreement_fraction"]["mean"],
        }
    clean_primary_T = float(agg["scenario_primaries"][DIAGNOSTIC_TEACHER_ID]["clean"])
    clean_primary_D = float(agg["scenario_primaries"]["M28_D1_PURE_DISTILLATION"]["clean"])
    clean_primary_S = float(agg["scenario_primaries"]["CTRL_COMPACT_SUPERVISED"]["clean"])
    return {
        "schema_version": "m28-student-fidelity-v1", "milestone": "M28", "date": "2026-12-29",
        "config_file_sha256": M28_CONFIG_FILE_SHA256,
        "aggregate_only_no_patient_identifiers": True,
        "scope": "untouched outer-validation patients only; training-defined risk cutoffs and score transformations; descriptive fidelity only and cannot independently qualify a candidate",
        "primary_pair": "T_teacher_vs_D_pure_distillation",
        "pair_results": pair_results,
        "primary_summary": pair_results["T_teacher_vs_D_pure_distillation"]["summary"],
        "missing_modality_fidelity_T_vs_D": scenario_fidelity,
        "outcome_comparison_T_vs_D_clean": {
            "normalized_teacher_primary": clean_primary_T,
            "pure_student_D_primary": clean_primary_D,
            "student_minus_teacher_primary": clean_primary_D - clean_primary_T,
            "supervised_compact_S_primary": clean_primary_S,
            "S_minus_teacher_primary": clean_primary_S - clean_primary_T,
            "interpretation_note": "Descriptive only: checks whether compact imitation improves or reproduces teacher errors; high fidelity alone is not evidence of predictive benefit.",
        },
        "teacher_information_recovery_note": "Compact features can recover predictable teacher structure but cannot reconstruct teacher-exclusive independent patient information; privileged-information synthetic checks verify limited recoverability.",
    }


def build_complementarity(
    context: Any, paired: Mapping[str, Any], config: Mapping[str, Any]
) -> dict[str, Any]:
    rows = {}
    for r in paired["comparisons"]:
        key = f"{r['candidate']}__vs__{r['comparator']}"
        rows[key] = {
            "candidate": r["candidate"], "comparator": r["comparator"],
            "comparison_role": r["comparison_role"],
            "observed_primary_delta": r["observed_primary_delta"],
            "fold_wins_losses_ties": [r["fold_wins"], r["fold_losses"], r["fold_ties"]],
            "nonnegative_fold_count": r["nonnegative_fold_count"],
            "nonnegative_repeat_delta_count": r["nonnegative_repeat_delta_count"],
            "within_fold_spearman_mean": r["within_fold_spearman_mean"],
            "within_fold_kendall_tau_b_mean": r["within_fold_kendall_tau_b_mean"],
            "ranking_disagreement_fraction_pooled_repeated_folds": r["ranking_disagreement_fraction_pooled_repeated_folds"],
            "ranking_disagreement_fraction_mean_within_fold": r["ranking_disagreement_fraction_mean_within_fold"],
            "disagreement_pair_concordance_candidate": r["disagreement_pair_concordance_candidate"],
            "disagreement_pair_concordance_comparator": r["disagreement_pair_concordance_comparator"],
            "strictly_recovered_pairs_0_to_1": r["strictly_recovered_pairs_0_to_1"],
            "strictly_lost_pairs_1_to_0": r["strictly_lost_pairs_1_to_0"],
            "tie_adjusted_recovered_equivalent_pairs": r["tie_adjusted_recovered_equivalent_pairs"],
            "tie_adjusted_lost_equivalent_pairs": r["tie_adjusted_lost_equivalent_pairs"],
            "net_equivalent_pair_improvement": r["net_equivalent_pair_improvement"],
            "correct_rank_flips_count": r["correct_rank_flips_count"],
            "incorrect_rank_flips_count": r["incorrect_rank_flips_count"],
            "comparable_pair_instances_total_15repeated_folds": r["comparable_pair_instances_total_15repeated_folds"],
            "candidate_prediction_tie_statistics": r["candidate_prediction_tie_statistics"],
            "comparator_prediction_tie_statistics": r["comparator_prediction_tie_statistics"],
        }
    return {
        "schema_version": "m28-complementarity-v1", "milestone": "M28", "date": "2026-12-29",
        "config_file_sha256": M28_CONFIG_FILE_SHA256,
        "aggregate_only_no_patient_identifiers": True,
        "direct_comparisons": rows,
        "pair_count_note": "Pair counts sum over 15 repeated outer folds and are descriptive repeated-fold pair instances, not independent patient evidence.",
        "controls_diagnostic_only_not_eligible": True,
    }


def evaluate_decision(
    context: Any,
    config: Mapping[str, Any],
    agg: Mapping[str, Any],
    robustness: Mapping[str, Any],
    transfer: Mapping[str, Any],
    paired: Mapping[str, Any],
    bootstrap: Mapping[str, Any],
    integrity_ok: bool,
    integrity_failures: Sequence[str] = (),
) -> dict[str, Any]:
    scenario_primaries = agg["scenario_primaries"]
    fold_scores = agg["fold_scores"]
    pair_lookup = {f"{r['candidate']}__vs__{r['comparator']}": r for r in paired["comparisons"]}
    route_results: dict[str, Any] = {}
    for cid in ELIGIBLE_IDS:
        matched = MATCHED_CONTROL_MAP[cid]
        clean_delta_ref = float(scenario_primaries[cid]["clean"] - scenario_primaries["REF_K05_P3"]["clean"])
        clean_delta_matched = float(scenario_primaries[cid]["clean"] - scenario_primaries[matched]["clean"])
        repeat_deltas_ref = {}
        repeat_deltas_matched = {}
        for rep in (2027, 2028, 2029):
            c_clean = _repeat_scenario_primary(context, fold_scores, cid, "clean", rep)
            r_clean = _repeat_scenario_primary(context, fold_scores, "REF_K05_P3", "clean", rep)
            m_clean = _repeat_scenario_primary(context, fold_scores, matched, "clean", rep)
            repeat_deltas_ref[str(rep)] = float(c_clean - r_clean)
            repeat_deltas_matched[str(rep)] = float(c_clean - m_clean)
        pos_clean_repeats = int(sum(1 for v in repeat_deltas_ref.values() if v > 0.0))
        tr = transfer["rows"][cid]
        mean_tp_delta_ref = float(tr["mean_transfer_proxy_delta_vs_REF"])
        mean_tp_delta_matched = float(tr["mean_transfer_proxy_delta_vs_matched_control"])
        worst_tp_delta_ref = float(tr["worst_transfer_proxy_delta_vs_REF_min_candidate_minus_min_reference"])
        worst_frozen_delta_ref = float(robustness["row_summaries"][cid]["group_summaries"]["frozen_13"]["worst_score_delta_min_candidate_minus_min_reference"])
        mean_schedule_delta_ref = float(robustness["row_summaries"][cid]["group_summaries"]["schedule_7"]["mean_matched_delta"])
        clean_disagreement = float(pair_lookup[f"{cid}__vs__REF_K05_P3"]["ranking_disagreement_fraction_mean_within_fold"])
        positive_tp_scenarios = int(tr["positive_scenario_delta_count_vs_REF"])
        positive_tp_repeats = int(tr["positive_repeat_transfer_proxy_delta_count_vs_REF"])
        route_a_conditions = {
            "clean_delta_vs_ref_min": {"passed": clean_delta_ref >= 0.001, "observed": clean_delta_ref, "threshold": 0.001},
            "positive_clean_repeat_deltas_min": {"passed": pos_clean_repeats >= 2, "observed": pos_clean_repeats, "threshold": 2},
            "mean_transfer_proxy_delta_vs_ref_min": {"passed": mean_tp_delta_ref >= -0.001, "observed": mean_tp_delta_ref, "threshold": -0.001},
            "worst_frozen_delta_vs_ref_min": {"passed": worst_frozen_delta_ref >= -0.003, "observed": worst_frozen_delta_ref, "threshold": -0.003},
            "mean_schedule_delta_vs_ref_min": {"passed": mean_schedule_delta_ref >= -0.002, "observed": mean_schedule_delta_ref, "threshold": -0.002},
            "positive_clean_delta_vs_matched_control": {"passed": clean_delta_matched > 0.0, "observed": clean_delta_matched, "threshold": ">0"},
        }
        route_a_pass = all(v["passed"] for v in route_a_conditions.values())
        route_b_conditions = {
            "clean_delta_vs_ref_min": {"passed": clean_delta_ref >= -0.003, "observed": clean_delta_ref, "threshold": -0.003},
            "mean_transfer_proxy_delta_vs_ref_min": {"passed": mean_tp_delta_ref >= 0.003, "observed": mean_tp_delta_ref, "threshold": 0.003},
            "positive_mean_transfer_proxy_repeat_deltas_min": {"passed": positive_tp_repeats >= 2, "observed": positive_tp_repeats, "threshold": 2},
            "positive_transfer_proxy_scenario_delta_count_min": {"passed": positive_tp_scenarios >= 5, "observed": positive_tp_scenarios, "threshold": 5},
            "worst_transfer_proxy_delta_vs_ref_min": {"passed": worst_tp_delta_ref >= -0.001, "observed": worst_tp_delta_ref, "threshold": -0.001},
            "worst_frozen_delta_vs_ref_min": {"passed": worst_frozen_delta_ref >= -0.003, "observed": worst_frozen_delta_ref, "threshold": -0.003},
            "mean_schedule_delta_vs_ref_min": {"passed": mean_schedule_delta_ref >= -0.002, "observed": mean_schedule_delta_ref, "threshold": -0.002},
            "positive_mean_transfer_proxy_delta_vs_matched_control": {"passed": mean_tp_delta_matched > 0.0, "observed": mean_tp_delta_matched, "threshold": ">0"},
            "clean_comparable_pair_ranking_disagreement_vs_ref_min": {"passed": clean_disagreement >= 0.02, "observed": clean_disagreement, "threshold": 0.02},
        }
        route_b_pass = all(v["passed"] for v in route_b_conditions.values())
        route_results[cid] = {
            "matched_control": matched,
            "clean_primary": float(scenario_primaries[cid]["clean"]),
            "clean_delta_vs_ref": clean_delta_ref,
            "clean_delta_vs_matched_control": clean_delta_matched,
            "repeat_clean_deltas_vs_ref": repeat_deltas_ref,
            "repeat_clean_deltas_vs_matched_control": repeat_deltas_matched,
            "mean_transfer_proxy_primary": tr["mean_transfer_proxy_primary"],
            "worst_transfer_proxy_primary": tr["worst_transfer_proxy_primary"],
            "mean_transfer_proxy_delta_vs_ref": mean_tp_delta_ref,
            "mean_transfer_proxy_delta_vs_matched_control": mean_tp_delta_matched,
            "worst_transfer_proxy_delta_vs_ref": worst_tp_delta_ref,
            "worst_frozen_delta_vs_ref": worst_frozen_delta_ref,
            "mean_schedule_delta_vs_ref": mean_schedule_delta_ref,
            "clean_comparable_pair_ranking_disagreement_vs_ref": clean_disagreement,
            "route_a_conditions": route_a_conditions,
            "route_b_conditions": route_b_conditions,
            "route_a_passed": bool(route_a_pass),
            "route_b_passed": bool(route_b_pass),
        }
    # Controls diagnostic material-outperformance check (only used if no eligible qualifies).
    eligible_quals = [c for c, v in route_results.items() if v["route_a_passed"] or v["route_b_passed"]]
    max_elig_clean = max(route_results[c]["clean_primary"] for c in ELIGIBLE_IDS)
    max_elig_tp = max(route_results[c]["mean_transfer_proxy_primary"] for c in ELIGIBLE_IDS)
    control_findings = {}
    for ctrl in CONTROL_IDS:
        clean = float(scenario_primaries[ctrl]["clean"])
        tp = float(transfer["rows"][ctrl]["mean_transfer_proxy_primary"])
        # control threshold check without matched control clause (controls cannot be candidates)
        clean_delta_ref = clean - float(scenario_primaries["REF_K05_P3"]["clean"])
        mean_tp_delta_ref = float(transfer["rows"][ctrl]["mean_transfer_proxy_delta_vs_REF"])
        worst_tp_delta_ref = float(transfer["rows"][ctrl]["worst_transfer_proxy_delta_vs_REF_min_candidate_minus_min_reference"])
        worst_frozen = float(robustness["row_summaries"][ctrl]["group_summaries"]["frozen_13"]["worst_score_delta_min_candidate_minus_min_reference"])
        mean_sched = float(robustness["row_summaries"][ctrl]["group_summaries"]["schedule_7"]["mean_matched_delta"])
        ctrl_route_a_other = bool(clean_delta_ref >= 0.001 and mean_tp_delta_ref >= -0.001 and worst_frozen >= -0.003 and mean_sched >= -0.002)
        ctrl_route_b_other = bool(clean_delta_ref >= -0.003 and mean_tp_delta_ref >= 0.003 and worst_tp_delta_ref >= -0.001 and worst_frozen >= -0.003 and mean_sched >= -0.002)
        materially_clean = bool(clean >= max_elig_clean + 0.001)
        materially_tp = bool(tp >= max_elig_tp + 0.003)
        control_findings[ctrl] = {
            "clean_primary": clean, "mean_transfer_proxy_primary": tp,
            "clean_delta_vs_ref": clean_delta_ref,
            "mean_transfer_proxy_delta_vs_ref": mean_tp_delta_ref,
            "materially_outperforms_all_eligible_clean": materially_clean,
            "materially_outperforms_all_eligible_transfer_proxy": materially_tp,
            "meets_route_a_thresholds_except_matched_control": ctrl_route_a_other,
            "meets_route_b_thresholds_except_matched_control": ctrl_route_b_other,
            "diagnostic_improvement_signal": bool(materially_clean or materially_tp or ctrl_route_a_other or ctrl_route_b_other),
        }
    any_diag_signal = any(v["diagnostic_improvement_signal"] for v in control_findings.values())
    if not integrity_ok:
        final_status = "M28_INCOMPLETE_TECHNICAL_OR_INTEGRITY_FAILURE"
    elif len(set(eligible_quals)) >= 2:
        final_status = "M28_MULTIPLE_COMPETITIVE_CANDIDATES_IDENTIFIED"
    elif len(set(eligible_quals)) == 1:
        c = eligible_quals[0]
        if route_results[c]["route_a_passed"]:
            final_status = "M28_CLEAN_COMPETITIVE_CANDIDATE_IDENTIFIED"
        else:
            final_status = "M28_TRANSFER_ROBUST_CANDIDATE_IDENTIFIED"
    elif any_diag_signal:
        final_status = "M28_DIAGNOSTIC_IMPROVEMENT_ONLY"
    else:
        final_status = "M28_NO_COMPETITIVE_CANDIDATE_IDENTIFIED"
    route_a_ranked = sorted(
        [c for c in ELIGIBLE_IDS if route_results[c]["route_a_passed"]],
        key=lambda c: (-route_results[c]["clean_primary"], c),
    )
    route_b_ranked = sorted(
        [c for c in ELIGIBLE_IDS if route_results[c]["route_b_passed"]],
        key=lambda c: (-route_results[c]["mean_transfer_proxy_primary"], c),
    )
    bootstrap_by_key = {}
    for it in bootstrap["intervals"]:
        key = (it.get("comparison_type"), it.get("aggregation"), it["candidate"], it["comparator"])
        bootstrap_by_key[str(key)] = it
    return {
        "schema_version": "m28-decision-v1", "milestone": "M28", "date": "2026-12-29",
        "config_file_sha256": M28_CONFIG_FILE_SHA256,
        "aggregate_only_no_patient_identifiers": True,
        "final_scientific_status": final_status,
        "eligible_candidates": list(ELIGIBLE_IDS),
        "controls_diagnostic_only": list(CONTROL_IDS),
        "normalized_teacher_diagnostic_not_selectable": True,
        "route_results": route_results,
        "qualified_candidates_any_route": sorted(set(eligible_quals)),
        "route_a_qualified_ranked_by_clean_primary": route_a_ranked,
        "route_b_qualified_ranked_by_mean_transfer_proxy": route_b_ranked,
        "diagnostic_control_findings": control_findings,
        "diagnostic_control_material_improvement_signal_any": bool(any_diag_signal),
        "integrity_ok": bool(integrity_ok),
        "integrity_failures": list(integrity_failures),
        "technical_failure_separately_recorded": not bool(integrity_ok),
        "automatic_promotion": False,
        "no_k06_notebook_or_release_generated": True,
        "threshold_relaxation_after_evaluation": False,
        "valid_failed_qualification_not_proof_hypothesis_false": True,
        "practical_deployment_implications": {
            "candidate_requirements": {
                "M28_D1_PURE_DISTILLATION": {
                    "feature_blocks_required_at_inference": ["clinical_baseline", "ecog (compact 30 raw only)"],
                    "teacher_required_at_inference": False,
                    "student_models_required": ["D pure distillation XGBoost reg:squarederror"],
                    "requires_ECDF_references": ["D training-reference ECDF"],
                    "longitudinal_modalities": "ECOG compact longitudinal summaries only; no ECG/QoL/vital-signs/toxicity/prior-history feature dependence",
                },
                "M28_D2_HYBRID_STUDENT": {
                    "feature_blocks_required_at_inference": ["clinical_baseline", "ecog (compact 30 raw only)"],
                    "teacher_required_at_inference": False,
                    "student_models_required": ["S supervised compact XGBoost survival:cox", "D pure distillation XGBoost reg:squarederror"],
                    "requires_ECDF_references": ["S training-reference ECDF", "D training-reference ECDF"],
                    "longitudinal_modalities": "ECOG compact longitudinal summaries only",
                },
                "M28_D3_TEACHER_DISTILLED": {
                    "feature_blocks_required_at_inference": ["REF_K05_P3 teacher full P3 feature contract", "student compact 30"],
                    "teacher_required_at_inference": True,
                    "student_models_required": ["D pure distillation XGBoost reg:squarederror", "REF_K05_P3 teacher complete pipeline"],
                    "requires_ECDF_references": ["T teacher ECDF", "D training-reference ECDF", "teacher component step ECDF references"],
                    "longitudinal_modalities": "Teacher depends on compact ECOG plus prior-history/toxicity/transfer modalities and categorical baseline; student D compact only",
                },
                "M28_D4_TEACHER_HYBRID": {
                    "feature_blocks_required_at_inference": ["REF_K05_P3 teacher full P3 feature contract", "student compact 30"],
                    "teacher_required_at_inference": True,
                    "student_models_required": ["S supervised compact Cox", "D pure distillation regression", "REF_K05_P3 teacher complete pipeline"],
                    "requires_ECDF_references": ["T", "S", "D", "teacher component step ECDF references"],
                    "longitudinal_modalities": "Teacher depends on extended modalities; S/D depend on compact ECOG only",
                },
            },
            "cpu_training_and_inference": "Fixed compact XGBoost models: max_depth=2, 150 rounds, nthread=1; CPU-only; inference on 974 patients is sub-second per model; training tens of seconds per fold including nested teacher. Teacher inference requires complete K05_P3 pipeline (3 components + projection) and ECDF references.",
            "kaggle_native_runtime_compatibility": "Uses standard-library/NumPy/pandas/SciPy/XGBoost CPU APIs already present or permitted via Kaggle Native Runtime First registry; leave native base libraries untouched and Kaggle Install dependencies empty where native XGBoost is sufficient (verify against runtime registry before release).",
            "expected_notebook_source_complexity": "Compact-only D1/D2 deployment would require modest student source plus compact feature factory/preprocessing/ECDF (~small notebook); D3/D4 require embedding full REF_K05_P3 teacher source/provenance and are materially more complex. No K06 notebook generated in M28.",
        },
        "interpretation": "Exploratory competitive-priority research thresholds; intervals crossing zero do not automatically invalidate; no release or promotion authorized; stop after M28 for Architect review and Owner decision.",
    }

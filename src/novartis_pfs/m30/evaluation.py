"""M30 evaluation: CV, bootstrap, robustness, transfer proxy, complementarity, components, decision."""

from __future__ import annotations

import csv
import io
import math
from typing import Any, Mapping, Sequence

import numpy as np
import pandas as pd
from scipy.stats import kendalltau, pearsonr, spearmanr

from novartis_pfs.m23.metrics import aggregate_scores, paired_fold_delta
from novartis_pfs.modeling.bootstrap import build_bootstrap_weights
from novartis_pfs.modeling.m6_models import build_comparable_pairs
from novartis_pfs.m30.config import (
    BOOTSTRAP_CHUNK_SIZE, BOOTSTRAP_REPLICATES, BOOTSTRAP_SEED, CANDIDATE_IDS,
    ENSEMBLE_DEFINITION, ENSEMBLE_IDS, FROZEN_13, HO_8, M12C_6, M21_4, M22_TOX_6,
    M30_DATE, M30_MILESTONE, PANEL_IDS, REF_ID_PRIMARY, REF_ID_SECONDARY,
    REFERENCE_IDS, REPRESENTATION_NAMES, RMST_CANDIDATE_IDS, ROUTE_A, ROUTE_B,
    ROUTE_C, ROUTE_C_ELIGIBLE_IDS, SCHEDULE_7, STATUS_BLOCKED, STATUS_COMPETITIVE,
    STATUS_COMPLEMENTARY, STATUS_MULTIPLE, STATUS_NONE, STATUS_PARTIAL,
    STRESS_STATES, TRANSFER_PROXY_8, TREATMENT_ABLATION_SCENARIO, atomic_write_text,
)
from novartis_pfs.validation.metric import fold_registry_concordance


class M30EvaluationError(RuntimeError):
    """Invalid M30 metric, comparison, bootstrap or decision evaluation."""


def _jsonable(obj: Any) -> Any:
    if isinstance(obj, dict):
        return {str(k): _jsonable(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_jsonable(v) for v in obj]
    if isinstance(obj, np.floating):
        return float(obj)
    if isinstance(obj, np.integer):
        return int(obj)
    if isinstance(obj, np.bool_):
        return bool(obj)
    if isinstance(obj, np.ndarray):
        return _jsonable(obj.tolist())
    if isinstance(obj, float) and not math.isfinite(obj):
        return None
    return obj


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


def extract_panel_arrays(
    context: Any,
    fold_payloads: Mapping[tuple[int, int], Mapping[str, Any]],
    *,
    scenario_key: str = "scenario_panel_predictions",
) -> dict[str, dict[str, dict[tuple[int, int], np.ndarray]]]:
    keys = sorted(context.fold_index)
    if set(fold_payloads) != set(keys):
        raise M30EvaluationError("Expected 15 complete fold payloads")
    if scenario_key == "scenario_panel_predictions":
        states = list(STRESS_STATES)
    else:
        states = [TREATMENT_ABLATION_SCENARIO]
    out: dict[str, dict[str, dict[tuple[int, int], np.ndarray]]] = {
        sid: {rid: {} for rid in PANEL_IDS} for sid in states
    }
    for key in keys:
        val_ids = list(context.fold_index[key]["val_ids"])
        payload = fold_payloads[key]
        src = payload.get(scenario_key)
        if src is None:
            raise M30EvaluationError(f"Missing {scenario_key} in fold {key}")
        for sid in states:
            for rid in PANEL_IDS:
                if scenario_key == "scenario_panel_predictions":
                    raw = src[sid][rid]
                else:
                    raw = src[rid]
                arr = np.asarray(raw, dtype=float).reshape(-1)
                if len(arr) != len(val_ids) or not bool(np.isfinite(arr).all()):
                    raise M30EvaluationError(f"Invalid panel prediction {rid}:{sid}:{key}")
                out[sid][rid][key] = arr
    return out


def fold_scores_for_arrays(
    context: Any,
    arrays: Mapping[str, Mapping[tuple[int, int], np.ndarray]],
) -> dict[str, dict[tuple[int, int], float]]:
    scores: dict[str, dict[tuple[int, int], float]] = {}
    for rid, per_key in arrays.items():
        scores[rid] = {}
        for key in sorted(context.fold_index):
            val_ids = list(context.fold_index[key]["val_ids"])
            events = np.asarray([context.dev_target_lookup[p][0] for p in val_ids], dtype=int)
            times = np.asarray([context.dev_target_lookup[p][1] for p in val_ids], dtype=float)
            sc = fold_registry_concordance(times, per_key[key], events)
            exp = context.fold_index[key]["expected"]
            for field, actual in (("n_patients", sc.n), ("events", sc.events), ("censored", sc.censored), ("comparable_pairs", sc.comparable_pairs)):
                if int(actual) != int(exp[field]):
                    raise M30EvaluationError(f"Fold count mismatch {field}: {rid}:{key}")
            scores[rid][key] = float(sc.c_index)
    return scores


def _primary(scores: Mapping[tuple[int, int], float], fold_index: Mapping[tuple[int, int], Any]) -> float:
    return float(aggregate_scores(scores, fold_index)["primary_c_index"])


def _rank_agreement(context: Any, a_map: Mapping[tuple[int, int], np.ndarray], b_map: Mapping[tuple[int, int], np.ndarray]) -> dict[str, Any]:
    sps, kts = [], []
    for key in sorted(context.fold_index):
        a = a_map[key]
        b = b_map[key]
        sp = _safe_spearman(a, b)
        kt = _safe_kendall(a, b)
        if sp is not None:
            sps.append(sp)
        if kt is not None:
            kts.append(kt)
    return {
        "within_fold_spearman_mean": float(np.mean(sps)) if sps else None,
        "within_fold_spearman_min": float(min(sps)) if sps else None,
        "within_fold_spearman_max": float(max(sps)) if sps else None,
        "within_fold_kendall_tau_b_mean": float(np.mean(kts)) if kts else None,
    }


def _tie_stats(context: Any, arrays: Mapping[tuple[int, int], np.ndarray]) -> dict[str, Any]:
    ties = []
    for key in sorted(context.fold_index):
        val_ids = list(context.fold_index[key]["val_ids"])
        events = np.asarray([context.dev_target_lookup[p][0] for p in val_ids], dtype=int)
        times = np.asarray([context.dev_target_lookup[p][1] for p in val_ids], dtype=float)
        a, b = build_comparable_pairs(events, times)
        arr = arrays[key]
        ties.append(float(np.mean(arr[a] == arr[b])) if len(a) else 0.0)
    return {
        "comparable_prediction_tie_fraction_mean": float(np.mean(ties)),
        "comparable_prediction_tie_fraction_max": float(np.max(ties)),
    }


def build_cv_results(
    context: Any,
    agg: Mapping[str, Any],
    panel_arrays: Mapping[str, Mapping[str, Mapping[tuple[int, int], np.ndarray]]],
    *,
    available_rows: Sequence[str] | None = None,
) -> dict[str, Any]:
    keys = sorted(context.fold_index)
    available = list(available_rows) if available_rows is not None else list(PANEL_IDS)
    fold_scores = agg["fold_scores"]["clean"]
    rows_out = []
    for idx, rid in enumerate(PANEL_IDS, start=1):
        avail = rid in available
        if not avail:
            rows_out.append({
                "panel_row": idx, "candidate_id": rid, "available": False,
                "status": "UNAVAILABLE_SKLEARN_BLOCKER",
            })
            continue
        clean = aggregate_scores(fold_scores[rid], context.fold_index)
        rec: dict[str, Any] = {
            "panel_row": idx, "candidate_id": rid, "available": True,
            "clean_primary": float(clean["primary_c_index"]),
            "repeat_means": clean["repeat_means"],
            "repeat_sd_ddof1": clean["repeat_sd_ddof1"],
            "fold_scores": clean["fold_scores"],
            "fold_sd_ddof1": float(clean["fold_sd_ddof1"]),
            "fold_min": float(clean["fold_min"]), "fold_max": float(clean["fold_max"]),
            "fold_range": float(clean["fold_range"]),
            "pair_count_weighted_within_fold_sensitivity": float(clean["pair_count_weighted_within_fold_sensitivity"]),
            "comparable_pairs_total_15fold": int(clean["comparable_pairs_total_15fold"]),
            "prediction_tie_statistics": _tie_stats(context, panel_arrays["clean"][rid]),
        }
        for ref_id in REFERENCE_IDS:
            if ref_id in available:
                d = paired_fold_delta(fold_scores[rid], fold_scores[ref_id], context.fold_index)
                rec[f"vs_{ref_id}"] = {
                    "observed_primary_delta": float(d["observed_primary_delta"]),
                    "repeat_mean_deltas": d["repeat_mean_deltas"],
                    "positive_repeat_delta_count": int(d["positive_repeat_delta_count"]),
                    "fold_wins": int(d["fold_wins"]), "fold_losses": int(d["fold_losses"]),
                    "fold_ties": int(d["fold_ties"]),
                    "nonnegative_fold_count": int(d["nonnegative_fold_count"]),
                    "fold_deltas": d["fold_deltas"],
                    "min_fold_delta": float(d["min_fold_delta"]),
                    "max_fold_delta": float(d["max_fold_delta"]),
                    "fold_delta_sd_ddof1": float(np.std(list(d["fold_deltas"].values()), ddof=1)),
                    "rank_agreement": _rank_agreement(
                        context, panel_arrays["clean"][rid], panel_arrays["clean"][ref_id]
                    ),
                }
        rows_out.append(rec)
    return {
        "schema_version": "m30-cv-results-v1",
        "milestone": M30_MILESTONE,
        "date": M30_DATE,
        "aggregate_only_no_patient_identifiers": True,
        "primary_metric": "mean over repeats of per-repeat mean outer-fold official Harrell C-index",
        "reference_identities": {
            "REF_K05_P3": "accepted M27B/M29 REF_K05_P3 research comparator",
            "REF_K06": "accepted K06 treatment-neutral T02 scientific definition (primary comparator)",
        },
        "primary_comparator": REF_ID_PRIMARY,
        "secondary_comparator": REF_ID_SECONDARY,
        "rows": rows_out,
        "available_rows": available,
    }


def run_m30_bootstrap(
    context: Any,
    panel_arrays: Mapping[str, Mapping[str, Mapping[tuple[int, int], np.ndarray]]],
    fold_scores: Mapping[str, Mapping[tuple[int, int], float]],
    *,
    available_rows: Sequence[str],
    replicates: int = BOOTSTRAP_REPLICATES,
    seed: int = BOOTSTRAP_SEED,
) -> dict[str, Any]:
    keys = sorted(context.fold_index)
    rows = [r for r in available_rows if r in PANEL_IDS]
    cols: list[tuple[str, str, str]] = []
    for rid in rows:
        cols.append(("clean", rid, "clean"))
    for sid in TRANSFER_PROXY_8:
        for rid in rows:
            cols.append(("transfer", rid, sid))
    col_index = {c: i for i, c in enumerate(cols)}
    n_cols = len(cols)
    sorted_ids, weights = build_bootstrap_weights(
        context.dev_ids, context.dev_target_strata, n_resamples=replicates, seed=seed
    )
    id_to_index = {pid: i for i, pid in enumerate(sorted_ids)}
    fold_c = np.full((replicates, len(keys), n_cols), np.nan, dtype=float)
    valid_mask = np.ones(replicates, dtype=bool)
    denom_zero = {f"{k[0]}:{k[1]}": 0 for k in keys}
    for fi, key in enumerate(keys):
        val_ids = list(context.fold_index[key]["val_ids"])
        dev_idx = np.asarray([id_to_index[p] for p in val_ids], dtype=int)
        events = np.asarray([context.dev_target_lookup[p][0] for p in val_ids], dtype=int)
        times = np.asarray([context.dev_target_lookup[p][1] for p in val_ids], dtype=float)
        a_idx, b_idx = build_comparable_pairs(events, times)
        if len(a_idx) != int(context.fold_index[key]["expected"]["comparable_pairs"]):
            raise M30EvaluationError(f"Bootstrap pair count mismatch at {key}")
        units = np.zeros((len(a_idx), n_cols), dtype=float)
        cache: dict[tuple[str, str], np.ndarray] = {}
        for ci, (kind, rid, sid) in enumerate(cols):
            ck = (rid, sid)
            if ck not in cache:
                arr = panel_arrays[sid][rid][key]
                diff = arr[a_idx] - arr[b_idx]
                cache[ck] = (diff > 0).astype(float) + 0.5 * (diff == 0).astype(float)
            units[:, ci] = cache[ck]
        for start in range(0, replicates, BOOTSTRAP_CHUNK_SIZE):
            end = min(start + BOOTSTRAP_CHUNK_SIZE, replicates)
            w_chunk = weights[start:end, :][:, dev_idx].astype(float)
            pw = w_chunk[:, a_idx] * w_chunk[:, b_idx]
            den = pw.sum(axis=1)
            good = den > 0
            valid_mask[start:end] &= good
            denom_zero[f"{key[0]}:{key[1]}"] += int((~good).sum())
            num = pw @ units
            vals = np.full((end - start, n_cols), np.nan, dtype=float)
            if good.any():
                vals[good] = num[good] / den[good, None]
            fold_c[start:end, fi, :] = vals
    valid_idx = np.where(valid_mask)[0]
    if len(valid_idx) == 0:
        raise M30EvaluationError("All M30 bootstrap replicates degenerate")
    # Repeat-primary replicate arrays per column.
    rep_col = np.zeros((len(valid_idx), n_cols), dtype=float)
    reps = sorted({int(k[0]) for k in keys})
    for ci in range(n_cols):
        rep_means = []
        for rep in reps:
            rkeys = [i for i, k in enumerate(keys) if int(k[0]) == rep]
            rep_means.append(np.nanmean(fold_c[valid_idx][:, rkeys, ci], axis=1))
        rep_col[:, ci] = np.mean(np.stack(rep_means, axis=1), axis=1)

    def _obs_map(row: str, scenario: str) -> float:
        return _primary(fold_scores[row], context.fold_index)

    # Observed scenario primaries and repeat primaries.
    scenario_primary = {
        rid: {sid: _primary(fold_scores[rid], context.fold_index) for sid in ("clean",) + TRANSFER_PROXY_8}
        for rid in rows
    }

    def _summ(vals: np.ndarray, observed: float) -> dict[str, Any]:
        return {
            "observed": float(observed),
            "bootstrap_mean": float(np.mean(vals)),
            "bootstrap_sd": float(np.std(vals, ddof=1)),
            "bootstrap_ci_95_low": float(np.percentile(vals, 2.5)),
            "bootstrap_ci_95_high": float(np.percentile(vals, 97.5)),
            "bootstrap_probability_positive_not_posterior": float(np.mean(vals > 0.0)),
            "valid_replicates": int(len(vals)),
            "invalid_or_skipped_replicates": int(replicates - len(vals)),
            "requested_replicates": int(replicates),
        }

    intervals = []
    # Absolute clean and transfer-mean intervals for every available row.
    for rid in rows:
        ci = col_index[("clean", rid, "clean")]
        intervals.append({
            "comparison_type": "clean_primary_absolute", "candidate": rid, "comparator": None,
            **_summ(rep_col[:, ci], scenario_primary[rid]["clean"]),
        })
        tr_cols = [col_index[("transfer", rid, sid)] for sid in TRANSFER_PROXY_8]
        tr_boot = np.mean(rep_col[:, tr_cols], axis=1)
        tr_obs = float(np.mean([scenario_primary[rid][sid] for sid in TRANSFER_PROXY_8]))
        intervals.append({
            "comparison_type": "transfer_proxy_mean_absolute", "candidate": rid, "comparator": None,
            "scenario_set": list(TRANSFER_PROXY_8), "aggregation": "mean_over_8_scenarios",
            **_summ(tr_boot, tr_obs),
        })
    # Deltas vs both references.
    for rid in rows:
        if rid in REFERENCE_IDS:
            continue
        for ref in REFERENCE_IDS:
            if ref not in rows:
                continue
            ci = col_index[("clean", rid, "clean")]
            ri = col_index[("clean", ref, "clean")]
            clean_boot = rep_col[:, ci] - rep_col[:, ri]
            clean_obs = scenario_primary[rid]["clean"] - scenario_primary[ref]["clean"]
            intervals.append({
                "comparison_type": f"clean_delta_vs_{ref}", "candidate": rid, "comparator": ref,
                **_summ(clean_boot, clean_obs),
            })
            tr_c = np.mean(rep_col[:, [col_index[("transfer", rid, sid)] for sid in TRANSFER_PROXY_8]], axis=1)
            tr_r = np.mean(rep_col[:, [col_index[("transfer", ref, sid)] for sid in TRANSFER_PROXY_8]], axis=1)
            tr_obs = float(np.mean([scenario_primary[rid][s] for s in TRANSFER_PROXY_8]) - np.mean([scenario_primary[ref][s] for s in TRANSFER_PROXY_8]))
            intervals.append({
                "comparison_type": f"transfer_proxy_mean_delta_vs_{ref}", "candidate": rid, "comparator": ref,
                "scenario_set": list(TRANSFER_PROXY_8), "aggregation": "mean_over_8_scenarios",
                **_summ(tr_c - tr_r, tr_obs),
            })
    return {
        "schema_version": "m30-paired-bootstrap-v1",
        "milestone": M30_MILESTONE,
        "date": M30_DATE,
        "aggregate_only_no_patient_identifiers": True,
        "method": "accepted paired patient-level stratified fixed-OOF bootstrap; common patient weights across all candidates, folds, repeats and scenarios; tied-time conventions preserved; weighted denominators recomputed per resample",
        "limitations": "intervals exclude refitting, model-selection and population-transfer uncertainty; bootstrap frequencies are descriptive, not posterior probabilities",
        "replicates": int(replicates),
        "seed": int(seed),
        "valid_replicates": int(len(valid_idx)),
        "invalid_or_skipped_replicates": int(replicates - len(valid_idx)),
        "valid_replicate_fraction": float(len(valid_idx) / replicates),
        "no_comparable_pair_fold_denominator_zero_counts": denom_zero,
        "fixed_oof_no_refit": True,
        "common_weights_across_all_models_scenarios_folds_repeats": True,
        "frequencies_not_posterior_probabilities": True,
        "intervals": intervals,
    }


def build_paired_comparisons(
    context: Any,
    agg: Mapping[str, Any],
    bootstrap: Mapping[str, Any],
    *,
    available_rows: Sequence[str],
) -> dict[str, Any]:
    fold_scores = agg["fold_scores"]["clean"]
    clean_primaries = {rid: _primary(fold_scores[rid], context.fold_index) for rid in fold_scores}
    intervals = bootstrap["intervals"]
    boot_clean = {}
    boot_transfer = {}
    for it in intervals:
        key = (it["candidate"], it["comparator"])
        if it["comparison_type"].startswith("clean_delta_vs_"):
            boot_clean[key] = it
        elif it["comparison_type"].startswith("transfer_proxy_mean_delta_vs_"):
            boot_transfer[key] = it
    comparisons = []
    for cand in [r for r in available_rows if r not in REFERENCE_IDS]:
        for ref in REFERENCE_IDS:
            if ref not in available_rows:
                continue
            d = paired_fold_delta(fold_scores[cand], fold_scores[ref], context.fold_index)
            pair_metrics = _comparison_pair_metrics(context, agg, cand, ref)
            comparisons.append({
                "candidate": cand,
                "comparator": ref,
                "comparison_role": "primary_comparator" if ref == REF_ID_PRIMARY else "secondary_comparator",
                "candidate_clean_primary": float(clean_primaries[cand]),
                "comparator_clean_primary": float(clean_primaries[ref]),
                "observed_primary_delta": float(d["observed_primary_delta"]),
                "repeat_mean_deltas": d["repeat_mean_deltas"],
                "positive_repeat_delta_count": int(d["positive_repeat_delta_count"]),
                "fold_wins": int(d["fold_wins"]), "fold_losses": int(d["fold_losses"]),
                "fold_ties": int(d["fold_ties"]),
                "nonnegative_fold_count": int(d["nonnegative_fold_count"]),
                "min_fold_delta": float(d["min_fold_delta"]),
                "max_fold_delta": float(d["max_fold_delta"]),
                "fold_deltas": d["fold_deltas"],
                "bootstrap_clean_delta": boot_clean.get((cand, ref)),
                "bootstrap_transfer_mean_delta": boot_transfer.get((cand, ref)),
                **pair_metrics,
            })
    return {
        "schema_version": "m30-paired-comparisons-v1",
        "milestone": M30_MILESTONE,
        "date": M30_DATE,
        "aggregate_only_no_patient_identifiers": True,
        "comparisons": comparisons,
        "bootstrap": bootstrap,
    }


def _comparison_pair_metrics(
    context: Any,
    agg: Mapping[str, Any],
    cand: str,
    ref: str,
) -> dict[str, Any]:
    arrays = agg["panel_arrays"]["clean"]
    keys = sorted(context.fold_index)
    sps, kts, pes = [], [], []
    pair_count = dis_count = 0
    rec_eq = lost_eq = 0.0
    cand_units_dis = ref_units_dis = 0.0
    max_abs = 0.0
    sum_abs = 0.0
    changed = total = 0
    for key in keys:
        c = arrays[cand][key]
        r = arrays[ref][key]
        val_ids = list(context.fold_index[key]["val_ids"])
        events = np.asarray([context.dev_target_lookup[p][0] for p in val_ids], dtype=int)
        times = np.asarray([context.dev_target_lookup[p][1] for p in val_ids], dtype=float)
        a, b = build_comparable_pairs(events, times)
        sp = _safe_spearman(c, r)
        kt = _safe_kendall(c, r)
        if sp is not None:
            sps.append(sp)
        if kt is not None:
            kts.append(kt)
        diff = c - r
        max_abs = max(max_abs, float(np.max(np.abs(diff))))
        sum_abs += float(np.sum(np.abs(diff)))
        changed += int(np.sum(np.abs(diff) > 1e-12))
        total += len(c)
        cd = c[a] - c[b]
        rd = r[a] - r[b]
        cu = (cd > 0).astype(float) + 0.5 * (cd == 0).astype(float)
        ru = (rd > 0).astype(float) + 0.5 * (rd == 0).astype(float)
        udiff = cu - ru
        rec_eq += float(np.sum(np.maximum(udiff, 0.0)))
        lost_eq += float(np.sum(np.maximum(-udiff, 0.0)))
        dis = np.sign(cd) != np.sign(rd)
        dis_count += int(dis.sum())
        pair_count += int(len(a))
        cand_units_dis += float(cu[dis].sum())
        ref_units_dis += float(ru[dis].sum())
    return {
        "within_fold_pearson_mean": None,
        "within_fold_spearman_mean": float(np.mean(sps)) if sps else None,
        "within_fold_spearman_min": float(min(sps)) if sps else None,
        "within_fold_spearman_max": float(max(sps)) if sps else None,
        "within_fold_kendall_tau_b_mean": float(np.mean(kts)) if kts else None,
        "comparable_pair_instances_total_15repeated_folds": int(pair_count),
        "pair_count_note": "Sum over 15 repeated outer folds; descriptive repeated-fold pair instances, not independent patient evidence.",
        "tie_adjusted_recovered_equivalent_pairs": float(rec_eq),
        "tie_adjusted_lost_equivalent_pairs": float(lost_eq),
        "net_equivalent_pair_improvement": float(rec_eq - lost_eq),
        "ranking_disagreement_count": int(dis_count),
        "ranking_disagreement_fraction_pooled_repeated_folds": float(dis_count / pair_count) if pair_count else None,
        "disagreement_pair_concordance_candidate": float(cand_units_dis / dis_count) if dis_count else None,
        "disagreement_pair_concordance_comparator": float(ref_units_dis / dis_count) if dis_count else None,
        "max_abs_prediction_difference_clean": float(max_abs),
        "mean_abs_prediction_difference_clean": float(sum_abs / total) if total else None,
        "changed_row_instance_fraction": float(changed / total) if total else None,
        "candidate_prediction_tie_statistics": _tie_stats(context, arrays[cand]),
        "comparator_prediction_tie_statistics": _tie_stats(context, arrays[ref]),
    }


def _group_summary(
    scenario_primaries: Mapping[str, Mapping[str, float]],
    cand: str,
    ref: str,
    sids: Sequence[str],
) -> dict[str, Any]:
    sids = list(sids)
    c = np.asarray([scenario_primaries[cand][s] for s in sids], dtype=float)
    r = np.asarray([scenario_primaries[ref][s] for s in sids], dtype=float)
    deltas = c - r
    return {
        "scenario_count": len(sids),
        "scenarios": sids,
        "candidate_primary_by_scenario": {s: float(scenario_primaries[cand][s]) for s in sids},
        "reference_primary_by_scenario": {s: float(scenario_primaries[ref][s]) for s in sids},
        "matched_candidate_minus_reference_delta_by_scenario": {s: float(scenario_primaries[cand][s] - scenario_primaries[ref][s]) for s in sids},
        "candidate_mean_primary": float(c.mean()),
        "reference_mean_primary": float(r.mean()),
        "mean_matched_delta": float(deltas.mean()),
        "candidate_worst_primary": float(c.min()),
        "candidate_worst_scenario": sids[int(np.argmin(c))],
        "reference_worst_primary": float(r.min()),
        "reference_worst_scenario": sids[int(np.argmin(r))],
        "worst_score_delta_min_candidate_minus_min_reference": float(c.min() - r.min()),
        "minimum_scenario_specific_paired_delta": float(deltas.min()),
        "minimum_scenario_specific_paired_delta_scenario": sids[int(np.argmin(deltas))],
        "positive_scenario_delta_count": int(np.sum(deltas > 1e-12)),
        "nonnegative_scenario_delta_count": int(np.sum(deltas >= -1e-12)),
    }


def build_robustness_results(
    context: Any,
    agg: Mapping[str, Any],
    *,
    available_rows: Sequence[str],
    treatment_fold_scores: Mapping[str, Mapping[tuple[int, int], float]] | None = None,
) -> dict[str, Any]:
    sp = agg["scenario_primaries"]
    keys = sorted(context.fold_index)
    rows = list(available_rows)
    row_summaries: dict[str, Any] = {}
    stability: dict[str, Any] = {}
    for rid in rows:
        clean_primary = float(sp[rid]["clean"])
        groups_vs = {}
        for ref in REFERENCE_IDS:
            if ref not in rows:
                continue
            groups_vs[ref] = {
                "frozen_13": _group_summary(sp, rid, ref, FROZEN_13),
                "schedule_7": _group_summary(sp, rid, ref, SCHEDULE_7),
                "m12c_6": _group_summary(sp, rid, ref, M12C_6),
                "heldout_8": _group_summary(sp, rid, ref, HO_8),
                "all_44": _group_summary(sp, rid, ref, tuple(s for s in STRESS_STATES if s != "clean")),
                "transfer_proxy_8": _group_summary(sp, rid, ref, TRANSFER_PROXY_8),
            }
        row_summaries[rid] = {
            "clean_primary": clean_primary,
            "scenario_primary_by_state": {sid: float(sp[rid][sid]) for sid in STRESS_STATES},
            "absolute_degradation_from_own_clean_by_scenario": {sid: float(sp[rid][sid] - clean_primary) for sid in STRESS_STATES},
            "groups_vs_reference": groups_vs,
            "transfer_proxy_mean_primary": float(np.mean([sp[rid][s] for s in TRANSFER_PROXY_8])),
            "transfer_proxy_worst_primary": float(np.min([sp[rid][s] for s in TRANSFER_PROXY_8])),
        }
        for ref in REFERENCE_IDS:
            if ref in rows:
                row_summaries[rid][f"delta_vs_{ref}"] = {
                    sid: float(sp[rid][sid] - sp[ref][sid]) for sid in STRESS_STATES
                }
                row_summaries[rid][f"mean_transfer_proxy_delta_vs_{ref}"] = float(
                    np.mean([sp[rid][s] - sp[ref][s] for s in TRANSFER_PROXY_8])
                )
        stability[rid] = {}
        for sid in STRESS_STATES:
            sps, rank_disp, abs_diff = [], [], []
            exact_all = True
            for key in keys:
                a = agg["panel_arrays"][sid][rid][key]
                b = agg["panel_arrays"]["clean"][rid][key]
                s = _safe_spearman(a, b)
                if s is not None:
                    sps.append(s)
                ra = pd.Series(a).rank(method="average").to_numpy()
                rb = pd.Series(b).rank(method="average").to_numpy()
                rank_disp.append(float(np.mean(np.abs(ra - rb))))
                abs_diff.append(float(np.mean(np.abs(a - b))))
                if not bool(np.array_equal(a, b)):
                    exact_all = False
            stability[rid][sid] = {
                "mean_abs_rank_displacement": float(np.mean(rank_disp)),
                "spearman_vs_clean_mean": float(np.mean(sps)) if sps else None,
                "mean_abs_prediction_difference_vs_clean": float(np.mean(abs_diff)),
                "exact_prediction_equal_clean_all_folds": bool(exact_all),
            }
    treatment_primary = {}
    if treatment_fold_scores is not None:
        for rid in rows:
            if rid in treatment_fold_scores:
                treatment_primary[rid] = float(_primary(treatment_fold_scores[rid], context.fold_index))
    return {
        "schema_version": "m30-robustness-results-v1",
        "milestone": M30_MILESTONE,
        "date": M30_DATE,
        "aggregate_only_no_patient_identifiers": True,
        "all_45_evaluated_states": list(STRESS_STATES),
        "scenario_groups": {
            "frozen_13": list(FROZEN_13), "schedule_7": list(SCHEDULE_7),
            "m12c_6": list(M12C_6), "m21_4": list(M21_4), "m22_tox_6": list(M22_TOX_6),
            "heldout_8": list(HO_8), "transfer_proxy_8": list(TRANSFER_PROXY_8),
        },
        "scenario_primaries_by_row": {r: dict(sp[r]) for r in rows},
        "row_summaries": row_summaries,
        "prediction_stability_and_rank_displacement": stability,
        "representation_noop": {
            "per_row_exact_prediction_noop_scenarios": {
                rid: [sid for sid in STRESS_STATES if stability[rid][sid]["exact_prediction_equal_clean_all_folds"]]
                for rid in rows
            },
            "definition": "exact prediction equality to clean across all 15 folds for every validation patient",
        },
        "additional_treatment_feature_ablation_diagnostic": {
            "scenario_id": TREATMENT_ABLATION_SCENARIO,
            "scope": "validation-only clean-fitted state with baseline therapy columns set to outer-training medians; REF_K06 treatment-neutral exact no-op; not part of locked 45-state route aggregates",
            "primary_by_row": treatment_primary,
            "delta_vs_clean_by_row": {rid: float(treatment_primary[rid] - sp[rid]["clean"]) for rid in treatment_primary},
            "delta_vs_REF_K06_by_row": {
                rid: float(treatment_primary[rid] - treatment_primary.get("REF_K06", 0.0)) for rid in treatment_primary
            } if "REF_K06" in treatment_primary else None,
        },
        "registry_proxy_only_not_trial_performance": True,
    }


def build_transfer_proxy_results(
    context: Any,
    agg: Mapping[str, Any],
    robustness: Mapping[str, Any],
    *,
    available_rows: Sequence[str],
) -> dict[str, Any]:
    rows = list(available_rows)
    sp = agg["scenario_primaries"]
    rows_out: dict[str, Any] = {}
    keys = sorted(context.fold_index)
    for rid in rows:
        scen = {s: float(sp[rid][s]) for s in TRANSFER_PROXY_8}
        rec = {
            "scenario_primaries": scen,
            "mean_transfer_proxy_primary": float(np.mean(list(scen.values()))),
            "worst_transfer_proxy_primary": float(np.min(list(scen.values()))),
            "worst_transfer_proxy_scenario": min(TRANSFER_PROXY_8, key=lambda s: (scen[s], s)),
        }
        for ref in REFERENCE_IDS:
            if ref not in rows:
                continue
            ref_scen = {s: float(sp[ref][s]) for s in TRANSFER_PROXY_8}
            deltas = {s: scen[s] - ref_scen[s] for s in TRANSFER_PROXY_8}
            rec[f"delta_vs_{ref}"] = {
                "per_scenario": deltas,
                "mean_transfer_proxy_delta": float(np.mean(list(deltas.values()))),
                "worst_transfer_proxy_delta_min_candidate_minus_min_ref": float(min(scen.values()) - min(ref_scen.values())),
                "minimum_scenario_specific_paired_delta": float(min(deltas.values())),
                "positive_scenario_delta_count": int(sum(1 for v in deltas.values() if v > 1e-12)),
            }
            # Per-repeat mean transfer-proxy deltas.
            rep_deltas = {}
            for rep in (2027, 2028, 2029):
                rkeys = [k for k in keys if int(k[0]) == int(rep)]
                cd, rd = [], []
                for sid in TRANSFER_PROXY_8:
                    fs = agg["fold_scores"][sid]
                    cd.append(float(np.mean([fs[rid][k] for k in rkeys])))
                    rd.append(float(np.mean([fs[ref][k] for k in rkeys])))
                rep_deltas[str(rep)] = float(np.mean(cd) - np.mean(rd))
            rec[f"delta_vs_{ref}"]["repeat_mean_transfer_proxy_deltas"] = rep_deltas
            rec[f"delta_vs_{ref}"]["positive_repeat_delta_count"] = int(sum(1 for v in rep_deltas.values() if v > 0.0))
        rows_out[rid] = rec
    # Accepted M8C clinical pseudo-domain diagnostics.
    dev_ids = list(context.dev_ids)
    id_index = {p: i for i, p in enumerate(dev_ids)}
    events_all = np.asarray([context.dev_target_lookup[p][0] for p in dev_ids], dtype=int)
    times_all = np.asarray([context.dev_target_lookup[p][1] for p in dev_ids], dtype=float)
    repeat_preds: dict[int, dict[str, np.ndarray]] = {}
    for rep in (2027, 2028, 2029):
        repeat_preds[rep] = {}
        for rid in rows:
            arr = np.full(len(dev_ids), np.nan, dtype=float)
            for key in keys:
                if int(key[0]) != rep:
                    continue
                val_ids = list(context.fold_index[key]["val_ids"])
                pred = agg["panel_arrays"]["clean"][rid][key]
                for pid, v in zip(val_ids, pred):
                    arr[id_index[pid]] = float(v)
            if bool(np.isnan(arr).any()):
                raise M30EvaluationError(f"Incomplete repeat OOF vector {rid}:{rep}")
            repeat_preds[rep][rid] = arr
    domain_details: dict[str, Any] = {}
    for rec_d in context.m28.m8c_records:
        d = str(rec_d["domain"])
        mask = np.asarray(context.m28.m8c_masks[d], dtype=bool)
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
            c_by_rid = {}
            for rid in rows:
                vals = []
                for rep in (2027, 2028, 2029):
                    try:
                        sc = fold_registry_concordance(times_all[mask], repeat_preds[rep][rid][mask], events_all[mask])
                        vals.append(float(sc.c_index) if int(sc.comparable_pairs) > 0 else None)
                    except Exception:
                        vals.append(None)
                good = [v for v in vals if v is not None]
                c_by_rid[rid] = {
                    "by_repeat": {str(r): v for r, v in zip((2027, 2028, 2029), vals)},
                    "mean_over_repeats": float(np.mean(good)) if good else None,
                }
            detail["panel_metrics"] = c_by_rid
        else:
            detail["status"] = "DESCRIPTIVE_ONLY_SKIPPED_INADEQUATE_ADEQUACY_FLOOR"
        domain_details[d] = detail
    eligible_domains = [d for d, v in domain_details.items() if v["adequacy_status"] == "eligible_for_pseudo_domain_diagnostic"]
    pseudo_summary: dict[str, Any] = {}
    for rid in rows:
        cs = np.asarray([domain_details[d]["panel_metrics"][rid]["mean_over_repeats"] for d in eligible_domains], dtype=float)
        entry = {
            "mean_eligible_domain_c_index": float(cs.mean()),
            "worst_domain_c_index": float(cs.min()),
            "easy_domain_c_index": float(cs.max()),
            "eligible_domain_count": len(eligible_domains),
        }
        for ref in REFERENCE_IDS:
            if ref in rows:
                rs = np.asarray([domain_details[d]["panel_metrics"][ref]["mean_over_repeats"] for d in eligible_domains], dtype=float)
                deltas = cs - rs
                entry[f"mean_eligible_domain_delta_vs_{ref}"] = float(deltas.mean())
                entry[f"worst_domain_delta_vs_{ref}"] = float(deltas.min())
                entry[f"worst_domain_vs_{ref}"] = eligible_domains[int(np.argmin(deltas))]
                entry[f"positive_domain_delta_count_vs_{ref}"] = int(np.sum(deltas > 0.0))
        pseudo_summary[rid] = entry
    return {
        "schema_version": "m30-transfer-proxy-results-v1",
        "milestone": M30_MILESTONE,
        "date": M30_DATE,
        "aggregate_only_no_patient_identifiers": True,
        "transfer_proxy_scenarios": list(TRANSFER_PROXY_8),
        "equal_scenario_weighting": True,
        "scenario_primary_definition": "mean over repeats of mean five outer-fold Harrell C-index within explicit scenario frame",
        "rows": rows_out,
        "pseudo_domain_diagnostics": {
            "source": "accepted M28/M8C clinical pseudo-domains from frozen context",
            "eligible_domains": eligible_domains,
            "inadequate_domains_descriptive_only": [d for d, v in domain_details.items() if v["adequacy_status"] != "eligible_for_pseudo_domain_diagnostic"],
            "domain_details": domain_details,
            "summary_by_panel_row": pseudo_summary,
            "descriptive_only_no_subgroup_selection_or_routing": True,
        },
        "registry_proxy_only_not_trial_performance": True,
    }


def build_complementarity(
    context: Any,
    agg: Mapping[str, Any],
    robustness: Mapping[str, Any],
    *,
    available_rows: Sequence[str],
    treatment_arrays: Mapping[str, Mapping[tuple[int, int], np.ndarray]] | None = None,
    treatment_scores: Mapping[str, Mapping[tuple[int, int], float]] | None = None,
) -> dict[str, Any]:
    rows = [r for r in available_rows]
    comp_rows: dict[str, Any] = {}
    keys = sorted(context.fold_index)
    for cand in [r for r in rows if r not in REFERENCE_IDS]:
        per_ref = {}
        for ref in REFERENCE_IDS:
            if ref not in rows:
                continue
            base = _comparison_pair_metrics(context, agg, cand, ref)
            # Extra pair-stratified diagnostics.
            arrays = agg["panel_arrays"]["clean"]
            sps, kts = [], []
            event_event_c, event_event_r = [], []
            event_censor_c, event_censor_r = [], []
            interval_c = {k: [] for k in ("(99,365]", "(365,730]", "(730,1095]", "(1095,1460]", "(1460,inf]")}
            interval_r = {k: [] for k in interval_c}
            gap_c = {"le_365": [], "gt_365": []}
            gap_r = {"le_365": [], "gt_365": []}
            for key in keys:
                c = arrays[cand][key]
                r = arrays[ref][key]
                sp = _safe_spearman(c, r)
                kt = _safe_kendall(c, r)
                if sp is not None:
                    sps.append(sp)
                if kt is not None:
                    kts.append(kt)
                val_ids = list(context.fold_index[key]["val_ids"])
                events = np.asarray([context.dev_target_lookup[p][0] for p in val_ids], dtype=int)
                times = np.asarray([context.dev_target_lookup[p][1] for p in val_ids], dtype=float)
                a, b = build_comparable_pairs(events, times)
                if len(a) == 0:
                    continue
                cd = c[a] - c[b]
                rd = r[a] - r[b]
                cu = (cd > 0).astype(float) + 0.5 * (cd == 0).astype(float)
                ru = (rd > 0).astype(float) + 0.5 * (rd == 0).astype(float)
                ee = events[b] == 1
                ec = events[b] == 0
                event_event_c.append(float(cu[ee].mean()) if ee.any() else np.nan)
                event_event_r.append(float(ru[ee].mean()) if ee.any() else np.nan)
                event_censor_c.append(float(cu[ec].mean()) if ec.any() else np.nan)
                event_censor_r.append(float(ru[ec].mean()) if ec.any() else np.nan)
                earlier = times[a]
                strata = [
                    ("(99,365]", (earlier > 99.0) & (earlier <= 365.0)),
                    ("(365,730]", (earlier > 365.0) & (earlier <= 730.0)),
                    ("(730,1095]", (earlier > 730.0) & (earlier <= 1095.0)),
                    ("(1095,1460]", (earlier > 1095.0) & (earlier <= 1460.0)),
                    ("(1460,inf]", earlier > 1460.0),
                ]
                for label, mask in strata:
                    interval_c[label].append(float(cu[mask].mean()) if mask.any() else np.nan)
                    interval_r[label].append(float(ru[mask].mean()) if mask.any() else np.nan)
                gap = times[b] - times[a]
                for label, mask in (("le_365", gap <= 365.0), ("gt_365", gap > 365.0)):
                    gap_c[label].append(float(cu[mask].mean()) if mask.any() else np.nan)
                    gap_r[label].append(float(ru[mask].mean()) if mask.any() else np.nan)

            def _nanmean(vals: list[float]) -> float | None:
                arr = np.asarray(vals, dtype=float)
                good = arr[np.isfinite(arr)]
                return float(good.mean()) if len(good) else None

            interval_summary = {}
            for label in interval_c:
                vc = _nanmean(interval_c[label])
                vr = _nanmean(interval_r[label])
                interval_summary[label] = {
                    "candidate": vc, "reference": vr,
                    "delta": float(vc - vr) if vc is not None and vr is not None else None,
                }
            gap_summary = {}
            for label in gap_c:
                vc = _nanmean(gap_c[label])
                vr = _nanmean(gap_r[label])
                gap_summary[label] = {
                    "candidate": vc, "reference": vr,
                    "delta": float(vc - vr) if vc is not None and vr is not None else None,
                }
            # Missing longitudinal/prior modality stability.
            missing_diag = {}
            for sid in ("S05b_qol_absent", "S05c_ecg_and_qol_absent", "S05d_longitudinal_absent", "S05e_prior_history_absent"):
                st = robustness["prediction_stability_and_rank_displacement"][cand][sid]
                pc = float(agg["scenario_primaries"][cand][sid])
                pr = float(agg["scenario_primaries"][ref][sid])
                missing_diag[sid] = {
                    "candidate_stressed_primary": pc,
                    "reference_stressed_primary": pr,
                    "delta_vs_reference": float(pc - pr),
                    "spearman_vs_own_clean_mean": st["spearman_vs_clean_mean"],
                    "mean_abs_rank_displacement_vs_clean": st["mean_abs_rank_displacement"],
                }
            # Treatment-feature ablation diagnostic.
            treatment_diag = None
            if treatment_arrays is not None and treatment_scores is not None:
                t_c = _primary(treatment_scores[cand], context.fold_index)
                t_r = _primary(treatment_scores[ref], context.fold_index)
                sp_list = []
                for key in keys:
                    s = _safe_spearman(treatment_arrays[cand][key], agg["panel_arrays"]["clean"][cand][key])
                    if s is not None:
                        sp_list.append(s)
                treatment_diag = {
                    "candidate_treatment_ablation_primary": float(t_c),
                    "reference_treatment_ablation_primary": float(t_r),
                    "delta_vs_reference": float(t_c - t_r),
                    "candidate_clean_primary": float(agg["scenario_primaries"][cand]["clean"]),
                    "reference_clean_primary": float(agg["scenario_primaries"][ref]["clean"]),
                    "candidate_ablation_displacement": float(t_c - float(agg["scenario_primaries"][cand]["clean"])),
                    "reference_ablation_displacement": float(t_r - float(agg["scenario_primaries"][ref]["clean"])),
                    "spearman_ablation_vs_clean_mean": float(np.mean(sp_list)) if sp_list else None,
                }
            per_ref[ref] = {
                **base,
                "within_fold_spearman_mean": float(np.mean(sps)) if sps else None,
                "within_fold_kendall_tau_b_mean": float(np.mean(kts)) if kts else None,
                "event_event_concordance": {
                    "candidate": _nanmean(event_event_c), "reference": _nanmean(event_event_r),
                    "delta": (float(_nanmean(event_event_c) - _nanmean(event_event_r)) if _nanmean(event_event_c) is not None and _nanmean(event_event_r) is not None else None),
                },
                "event_censor_concordance": {
                    "candidate": _nanmean(event_censor_c), "reference": _nanmean(event_censor_r),
                    "delta": (float(_nanmean(event_censor_c) - _nanmean(event_censor_r)) if _nanmean(event_censor_c) is not None and _nanmean(event_censor_r) is not None else None),
                },
                "performance_by_followup_time_interval": interval_summary,
                "performance_by_observed_gap": gap_summary,
                "missing_longitudinal_prior_modality_stability": missing_diag,
                "treatment_feature_ablation_diagnostic": treatment_diag,
                "transfer_proxy_sensitivity": {
                    "candidate_mean_transfer_primary": float(robustness["row_summaries"][cand]["transfer_proxy_mean_primary"]),
                    "reference_mean_transfer_primary": float(robustness["row_summaries"][ref]["transfer_proxy_mean_primary"]),
                    "mean_delta": float(robustness["row_summaries"][cand][f"mean_transfer_proxy_delta_vs_{ref}"]),
                },
            }
        comp_rows[cand] = per_ref
    return {
        "schema_version": "m30-complementarity-v1",
        "milestone": M30_MILESTONE,
        "date": M30_DATE,
        "aggregate_only_no_patient_identifiers": True,
        "comparison_references": list(REFERENCE_IDS),
        "rows": comp_rows,
        "descriptive_only_no_selection_or_new_ensembles": True,
        "pair_count_note": "Pair counts sum over 15 repeated outer folds; descriptive repeated-fold pair instances, not independent patient evidence.",
    }


def build_component_diagnostics(
    context: Any,
    fold_payloads: Mapping[tuple[int, int], Mapping[str, Any]],
    *,
    available_rows: Sequence[str],
) -> dict[str, Any]:
    keys = sorted(context.fold_index)
    out: dict[str, Any] = {
        "schema_version": "m30-component-diagnostics-v1",
        "milestone": M30_MILESTONE,
        "date": M30_DATE,
        "aggregate_only_no_patient_identifiers": True,
        "descriptive_only_no_regressor_or_horizon_selection": True,
        "representations": {},
    }
    for rep in REPRESENTATION_NAMES:
        metrics: dict[str, dict[str, float]] = {}
        per_fold: dict[str, dict[str, float]] = {}
        for key in keys:
            cd = fold_payloads[key].get("component_diagnostics_clean", {}).get(rep)
            if cd is None:
                continue
            per_fold[f"{key[0]}:{key[1]}"] = cd
        fields = [
            "individual_regressor_c_index", "horizon_mean_c_index", "family_mean_c_index",
            "leave_one_regressor_out_c_index", "leave_one_horizon_out_c_index",
        ]
        for field in fields:
            keys_inner = sorted({k for rec in per_fold.values() for k in rec.get(field, {})})
            metrics[field] = {}
            for k in keys_inner:
                vals = [float(rec[field][k]) for rec in per_fold.values() if k in rec.get(field, {})]
                if vals:
                    metrics[field][k] = {
                        "mean_over_15_folds": float(np.mean(vals)),
                        "min": float(np.min(vals)),
                        "max": float(np.max(vals)),
                        "sd_ddof1": float(np.std(vals, ddof=1)) if len(vals) > 1 else 0.0,
                    }
        full_vals = [float(rec["full_arithmetic_mean_c_index"]) for rec in per_fold.values() if "full_arithmetic_mean_c_index" in rec]
        out["representations"][rep] = {
            "fold_count": len(per_fold),
            "metrics": metrics,
            "full_arithmetic_mean_c_index": {
                "mean_over_15_folds": float(np.mean(full_vals)) if full_vals else None,
                "min": float(np.min(full_vals)) if full_vals else None,
                "max": float(np.max(full_vals)) if full_vals else None,
            },
            "per_fold": per_fold,
            "repressor_and_horizon_labels": {
                "regressor_order": [
                    f"h{int(h)}_{r}" for h in (365, 730, 1095)
                    for r in ("ridge", "extra_trees", "hist_gradient_boosting", "svr")
                ],
                "horizon_labels": ["h365", "h730", "h1095"],
                "family_labels": ["ridge", "extra_trees", "hist_gradient_boosting", "svr"],
            },
        }
    out["note"] = "Metrics are descriptive fold-C-index summaries; no alternative ensemble or horizon selection was performed."
    return out


def _repeat_delta_counts(
    fold_scores: Mapping[str, Mapping[tuple[int, int], float]],
    context: Any,
    cand: str,
    ref: str,
) -> tuple[dict[str, float], int]:
    out = {}
    for rep in (2027, 2028, 2029):
        keys = [k for k in sorted(context.fold_index) if int(k[0]) == int(rep)]
        c = float(np.mean([fold_scores[cand][k] for k in keys]))
        r = float(np.mean([fold_scores[ref][k] for k in keys]))
        out[str(rep)] = c - r
    return out, int(sum(1 for v in out.values() if v > 0.0))


def evaluate_decision(
    context: Any,
    agg: Mapping[str, Any],
    robustness: Mapping[str, Any],
    complementarity: Mapping[str, Any],
    cv_results: Mapping[str, Any],
    *,
    available_rows: Sequence[str],
    integrity_failures: Sequence[str],
) -> dict[str, Any]:
    rows = [r for r in available_rows if r not in REFERENCE_IDS]
    sp = agg["scenario_primaries"]
    fold_scores = agg["fold_scores"]["clean"]
    route_results: dict[str, Any] = {}
    qualified_a = []
    qualified_b = []
    qualified_c = []
    for cand in rows:
        route_results[cand] = {}
        for comparator in REFERENCE_IDS:
            if comparator not in available_rows:
                continue
            clean_delta = float(sp[cand]["clean"] - sp[comparator]["clean"])
            clean_repeat_deltas, pos_rep = _repeat_delta_counts(fold_scores, context, cand, comparator)
            # nonnegative fold count
            fold_d = [float(fold_scores[cand][k] - fold_scores[comparator][k]) for k in sorted(context.fold_index)]
            nonneg_folds = int(sum(1 for v in fold_d if v >= -1e-12))
            mean_tp = float(np.mean([sp[cand][s] - sp[comparator][s] for s in TRANSFER_PROXY_8]))
            worst_frozen = float(min(sp[cand][s] for s in FROZEN_13) - min(sp[comparator][s] for s in FROZEN_13))
            mean_sched = float(np.mean([sp[cand][s] - sp[comparator][s] for s in SCHEDULE_7]))
            # per-repeat transfer-proxy deltas
            tp_rep_deltas = {}
            for rep in (2027, 2028, 2029):
                rkeys = [k for k in sorted(context.fold_index) if int(k[0]) == int(rep)]
                cd = np.mean([np.mean([agg["fold_scores"][s][cand][k] for k in rkeys]) for s in TRANSFER_PROXY_8])
                rd = np.mean([np.mean([agg["fold_scores"][s][comparator][k] for k in rkeys]) for s in TRANSFER_PROXY_8])
                tp_rep_deltas[str(rep)] = float(cd - rd)
            pos_tp_rep = int(sum(1 for v in tp_rep_deltas.values() if v > 0.0))
            comp_rec = complementarity["rows"][cand][comparator]
            disagreement = comp_rec["ranking_disagreement_fraction_pooled_repeated_folds"]
            net_eq = comp_rec["net_equivalent_pair_improvement"]
            route_a_conds = {
                "clean_delta_vs_ref_min": {"passed": bool(clean_delta >= ROUTE_A["clean_delta_vs_k06_min"]), "observed": clean_delta, "threshold": ROUTE_A["clean_delta_vs_k06_min"]},
                "positive_repeat_delta_count_min": {"passed": bool(pos_rep >= ROUTE_A["positive_repeat_delta_min"]), "observed": pos_rep, "threshold": ROUTE_A["positive_repeat_delta_min"]},
                "nonnegative_folds_min": {"passed": bool(nonneg_folds >= ROUTE_A["nonnegative_folds_min"]), "observed": nonneg_folds, "threshold": ROUTE_A["nonnegative_folds_min"]},
                "mean_transfer_proxy_delta_min": {"passed": bool(mean_tp >= ROUTE_A["mean_transfer_proxy_delta_min"]), "observed": mean_tp, "threshold": ROUTE_A["mean_transfer_proxy_delta_min"]},
                "worst_frozen_delta_min": {"passed": bool(worst_frozen >= ROUTE_A["worst_frozen_delta_min"]), "observed": worst_frozen, "threshold": ROUTE_A["worst_frozen_delta_min"]},
                "mean_schedule_delta_min": {"passed": bool(mean_sched >= ROUTE_A["mean_schedule_delta_min"]), "observed": mean_sched, "threshold": ROUTE_A["mean_schedule_delta_min"]},
            }
            route_b_conds = {
                "clean_delta_vs_ref_min": {"passed": bool(clean_delta >= ROUTE_B["clean_delta_vs_k06_min"]), "observed": clean_delta, "threshold": ROUTE_B["clean_delta_vs_k06_min"]},
                "mean_transfer_proxy_delta_min": {"passed": bool(mean_tp >= ROUTE_B["mean_transfer_proxy_delta_min"]), "observed": mean_tp, "threshold": ROUTE_B["mean_transfer_proxy_delta_min"]},
                "worst_frozen_delta_min": {"passed": bool(worst_frozen >= ROUTE_B["worst_frozen_delta_min"]), "observed": worst_frozen, "threshold": ROUTE_B["worst_frozen_delta_min"]},
                "mean_schedule_delta_min": {"passed": bool(mean_sched >= ROUTE_B["mean_schedule_delta_min"]), "observed": mean_sched, "threshold": ROUTE_B["mean_schedule_delta_min"]},
                "positive_transfer_proxy_repeat_delta_count_min": {"passed": bool(pos_tp_rep >= ROUTE_B["positive_transfer_proxy_repeat_delta_min"]), "observed": pos_tp_rep, "threshold": ROUTE_B["positive_transfer_proxy_repeat_delta_min"]},
            }
            route_a_pass = all(v["passed"] for v in route_a_conds.values())
            route_b_pass = all(v["passed"] for v in route_b_conds.values())
            entry = {
                "comparator": comparator,
                "clean_delta": clean_delta,
                "clean_repeat_mean_deltas": clean_repeat_deltas,
                "positive_repeat_delta_count": pos_rep,
                "nonnegative_fold_count": nonneg_folds,
                "mean_transfer_proxy_delta": mean_tp,
                "transfer_proxy_repeat_mean_deltas": tp_rep_deltas,
                "positive_transfer_proxy_repeat_delta_count": pos_tp_rep,
                "worst_frozen_delta": worst_frozen,
                "mean_schedule_delta": mean_sched,
                "clean_comparable_pair_disagreement": disagreement,
                "net_equivalent_pair_improvement": net_eq,
                "route_a": {"conditions": route_a_conds, "passed": bool(route_a_pass)},
                "route_b": {"conditions": route_b_conds, "passed": bool(route_b_pass)},
            }
            # Route C only predeclared ensembles and primary comparator REF_K06.
            if cand in ROUTE_C_ELIGIBLE_IDS and comparator == REF_ID_PRIMARY:
                independent_component = ENSEMBLE_DEFINITION[cand][1]
                comp_metrics = complementarity["rows"][independent_component][comparator]
                indep_disagreement = comp_metrics["ranking_disagreement_fraction_pooled_repeated_folds"]
                conds = {
                    "clean_delta_vs_ref_min": {"passed": bool(clean_delta >= ROUTE_C["clean_delta_vs_k06_min"]), "observed": clean_delta, "threshold": ROUTE_C["clean_delta_vs_k06_min"]},
                    "positive_repeat_delta_count_min": {"passed": bool(pos_rep >= ROUTE_C["positive_repeat_delta_min"]), "observed": pos_rep, "threshold": ROUTE_C["positive_repeat_delta_min"]},
                    "mean_transfer_proxy_delta_min": {"passed": bool(mean_tp >= ROUTE_C["mean_transfer_proxy_delta_min"]), "observed": mean_tp, "threshold": ROUTE_C["mean_transfer_proxy_delta_min"]},
                    "worst_frozen_delta_min": {"passed": bool(worst_frozen >= ROUTE_C["worst_frozen_delta_min"]), "observed": worst_frozen, "threshold": ROUTE_C["worst_frozen_delta_min"]},
                    "positive_net_equivalent_pair_improvement": {"passed": bool(net_eq > 0.0), "observed": float(net_eq), "threshold": 0.0},
                    "independent_component_disagreement_vs_ref_min": {
                        "passed": bool(indep_disagreement is not None and indep_disagreement >= ROUTE_C["independent_component_disagreement_vs_k06_min"]),
                        "observed": indep_disagreement,
                        "threshold": ROUTE_C["independent_component_disagreement_vs_k06_min"],
                        "independent_component": independent_component,
                    },
                }
                entry["route_c"] = {"conditions": conds, "passed": bool(all(v["passed"] for v in conds.values()))}
            route_results[cand][f"vs_{comparator}"] = entry
            if comparator == REF_ID_PRIMARY:
                if route_a_pass:
                    qualified_a.append(cand)
                if route_b_pass:
                    qualified_b.append(cand)
                if entry.get("route_c", {}).get("passed"):
                    qualified_c.append(cand)
    # Status mapping.
    if integrity_failures:
        status = STATUS_BLOCKED
    else:
        qualified_ab = sorted(set(qualified_a + qualified_b))
        if len(qualified_ab) >= 2:
            status = STATUS_MULTIPLE
        elif len(qualified_ab) == 1:
            status = STATUS_COMPETITIVE
        elif qualified_c:
            status = STATUS_COMPLEMENTARY
        else:
            status = STATUS_NONE
    return {
        "schema_version": "m30-decision-v1",
        "milestone": M30_MILESTONE,
        "date": M30_DATE,
        "aggregate_only_no_patient_identifiers": True,
        "primary_comparator": REF_ID_PRIMARY,
        "secondary_comparator": REF_ID_SECONDARY,
        "thresholds_exploratory_not_significance_tests": True,
        "fixed_thresholds": {"route_a": ROUTE_A, "route_b": ROUTE_B, "route_c": ROUTE_C},
        "route_results": route_results,
        "qualified_route_a_primary_comparator": sorted(qualified_a),
        "qualified_route_b_primary_comparator": sorted(qualified_b),
        "qualified_route_c_primary_comparator": sorted(qualified_c),
        "qualified_candidates_any_route": sorted(set(qualified_a + qualified_b + qualified_c)),
        "integrity_failures": list(integrity_failures),
        "final_scientific_status": status,
        "status_token": status,
        "automatic_promotion": False,
        "production_routing_implemented": False,
        "no_notebook_or_submission": True,
        "notes": [
            "Routes A/B are evaluated against primary comparator REF_K06 and every comparison is also reported against REF_K05_P3.",
            "Route C is evaluated only for predeclared ensembles and requires independent-component disagreement >=5% of comparable pairs plus positive net equivalent-pair improvement.",
            "Failing a threshold is not proof that the underlying hypothesis is false; unresolved small effects remain unresolved.",
        ],
    }


def write_candidate_csv(
    path: str,
    cv_results: Mapping[str, Any],
    decision: Mapping[str, Any],
    robustness: Mapping[str, Any],
    complementarity: Mapping[str, Any],
) -> None:
    fields = [
        "Row", "Candidate", "Role", "Available", "Clean C", "Clean delta vs REF_K06",
        "Clean delta vs REF_K05_P3", "Positive repeat deltas vs REF_K06",
        "Nonnegative folds vs REF_K06", "Mean transfer proxy", "Transfer mean delta vs REF_K06",
        "Worst frozen delta vs REF_K06", "Mean schedule delta vs REF_K06",
        "Spearman vs REF_K06", "Pair disagreement vs REF_K06",
        "Net equivalent pair improvement vs REF_K06", "Route A vs K06", "Route B vs K06", "Route C vs K06",
    ]
    by_id = {r["candidate_id"]: r for r in cv_results["rows"]}
    roles = {
        "REF_K05_P3": "reference", "REF_K06": "primary_reference",
        "RMST12_COMPACT": "standalone_candidate", "RMST12_TRANSFER": "standalone_candidate",
        "RMST12_PUBLIC_SAFE": "standalone_candidate", "RMST12_PUBLIC_SAFE_PROBIT": "aggregation_diagnostic",
        "ENS_K05_RMST_COMPACT": "fixed_complementary_ensemble", "ENS_K05_RMST_TRANSFER": "fixed_complementary_ensemble",
        "ENS_K05_RMST_PUBLIC": "fixed_complementary_ensemble", "ENS_K06_RMST_COMPACT": "fixed_complementary_ensemble",
        "ENS_K06_RMST_TRANSFER": "fixed_complementary_ensemble", "ENS_K06_RMST_PUBLIC": "fixed_complementary_ensemble",
    }
    buf = io.StringIO()
    writer = csv.DictWriter(buf, fieldnames=fields, lineterminator="\n")
    writer.writeheader()
    for idx, rid in enumerate(PANEL_IDS, start=1):
        rec = by_id.get(rid)
        if rec is None or not rec.get("available", True):
            writer.writerow({"Row": idx, "Candidate": rid, "Role": roles[rid], "Available": False})
            continue
        vs_k06 = rec.get("vs_REF_K06", {})
        vs_k05 = rec.get("vs_REF_K05_P3", {})
        rr = decision["route_results"].get(rid, {}).get("vs_REF_K06", {})
        rs = robustness["row_summaries"].get(rid, {})
        comp = complementarity["rows"].get(rid, {}).get("REF_K06", {})
        writer.writerow({
            "Row": idx, "Candidate": rid, "Role": roles[rid], "Available": True,
            "Clean C": f"{rec['clean_primary']:.12f}",
            "Clean delta vs REF_K06": f"{vs_k06.get('observed_primary_delta', 0.0):+.12f}" if rid != "REF_K06" else "+0.000000000000",
            "Clean delta vs REF_K05_P3": f"{vs_k05.get('observed_primary_delta', 0.0):+.12f}" if rid != "REF_K05_P3" else "+0.000000000000",
            "Positive repeat deltas vs REF_K06": str(vs_k06.get("positive_repeat_delta_count", "")),
            "Nonnegative folds vs REF_K06": str(vs_k06.get("nonnegative_fold_count", "")),
            "Mean transfer proxy": f"{rs.get('transfer_proxy_mean_primary', float('nan')):.12f}",
            "Transfer mean delta vs REF_K06": f"{rr.get('mean_transfer_proxy_delta', 0.0):+.12f}" if rr else "",
            "Worst frozen delta vs REF_K06": f"{rr.get('worst_frozen_delta', 0.0):+.12f}" if rr else "",
            "Mean schedule delta vs REF_K06": f"{rr.get('mean_schedule_delta', 0.0):+.12f}" if rr else "",
            "Spearman vs REF_K06": f"{comp.get('within_fold_spearman_mean', float('nan')):.6f}" if comp else "1.000000" if rid == "REF_K06" else "",
            "Pair disagreement vs REF_K06": f"{comp.get('ranking_disagreement_fraction_pooled_repeated_folds', float('nan')):.6f}" if comp else "0.000000" if rid == "REF_K06" else "",
            "Net equivalent pair improvement vs REF_K06": f"{comp.get('net_equivalent_pair_improvement', float('nan')):.1f}" if comp else "0.0" if rid == "REF_K06" else "",
            "Route A vs K06": str(rr.get("route_a", {}).get("passed", "REFERENCE/DIAGNOSTIC")) if rr else ("REFERENCE" if rid in REFERENCE_IDS else "DIAGNOSTIC_ONLY"),
            "Route B vs K06": str(rr.get("route_b", {}).get("passed", "REFERENCE/DIAGNOSTIC")) if rr else ("REFERENCE" if rid in REFERENCE_IDS else "DIAGNOSTIC_ONLY"),
            "Route C vs K06": str(rr.get("route_c", {}).get("passed", "NOT_ELIGIBLE")) if rr else ("REFERENCE" if rid in REFERENCE_IDS else "DIAGNOSTIC_ONLY"),
        })
    atomic_write_text(path, buf.getvalue())

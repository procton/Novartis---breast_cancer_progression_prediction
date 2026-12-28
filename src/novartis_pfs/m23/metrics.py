"""M23 aggregate metrics, paired comparisons and common-weight paired bootstrap."""

from __future__ import annotations

import math
from typing import Any, Mapping, Sequence

import numpy as np

from novartis_pfs.modeling.bootstrap import build_bootstrap_weights
from novartis_pfs.modeling.m6_models import build_comparable_pairs
from novartis_pfs.validation.metric import fold_registry_concordance

from .config import (
    ALL_SCENARIOS,
    BOOTSTRAP_CHUNK_SIZE,
    BOOTSTRAP_RESAMPLES,
    BOOTSTRAP_SEED,
)


class M23MetricsError(RuntimeError):
    """Invalid M23 metric, comparison or bootstrap input."""


def aggregate_scores(scores: Mapping[tuple[int, int], float], fold_index: Mapping[tuple[int, int], Mapping[str, Any]]) -> dict[str, Any]:
    keys = sorted(scores)
    if not keys:
        raise M23MetricsError("No fold scores")
    by_rep: dict[int, list[float]] = {}
    for (seed, _f), v in scores.items():
        by_rep.setdefault(int(seed), []).append(float(v))
    rep_means = {str(k): float(np.mean(v)) for k, v in sorted(by_rep.items())}
    vals = np.asarray([float(scores[k]) for k in keys], dtype=np.float64)
    pairs = np.asarray([int(fold_index[k]["expected"]["comparable_pairs"]) for k in keys], dtype=np.float64)
    rep_sds = {str(k): float(np.std(v, ddof=1)) if len(v) > 1 else 0.0 for k, v in sorted(by_rep.items())}
    return {
        "primary_c_index": float(np.mean(list(rep_means.values()))),
        "repeat_means": rep_means,
        "repeat_sd_ddof1": rep_sds,
        "fold_scores": {f"{k[0]}:{k[1]}": float(scores[k]) for k in keys},
        "fold_count": len(keys),
        "repeat_count": len(rep_means),
        "fold_sd_ddof1": float(np.std(vals, ddof=1)) if len(vals) > 1 else 0.0,
        "fold_min": float(vals.min()),
        "fold_max": float(vals.max()),
        "fold_range": float(vals.max() - vals.min()),
        "pair_count_weighted_within_fold_sensitivity": float(np.sum(pairs * vals) / np.sum(pairs)) if pairs.sum() > 0 else None,
        "comparable_pairs_total_15fold": int(pairs.sum()),
        "invalid_prediction_count": 0,
        "failed_fit_count": 0,
    }


def paired_fold_delta(
    cand: Mapping[tuple[int, int], float],
    ref: Mapping[tuple[int, int], float],
    fold_index: Mapping[tuple[int, int], Mapping[str, Any]],
) -> dict[str, Any]:
    keys = sorted(cand)
    if set(keys) != set(ref):
        raise M23MetricsError("Paired fold key mismatch")
    per_fold = {k: float(cand[k] - ref[k]) for k in keys}
    cand_agg = aggregate_scores(cand, fold_index)
    ref_agg = aggregate_scores(ref, fold_index)
    by_rep: dict[str, list[float]] = {}
    for k, v in per_fold.items():
        by_rep.setdefault(str(k[0]), []).append(float(v))
    repeat_means = {s: float(np.mean(v)) for s, v in sorted(by_rep.items())}
    wins = sum(1 for v in per_fold.values() if v > 1e-12)
    losses = sum(1 for v in per_fold.values() if v < -1e-12)
    ties = len(per_fold) - wins - losses
    return {
        "observed_primary_delta": float(cand_agg["primary_c_index"] - ref_agg["primary_c_index"]),
        "candidate_primary": float(cand_agg["primary_c_index"]),
        "reference_primary": float(ref_agg["primary_c_index"]),
        "fold_deltas": {f"{k[0]}:{k[1]}": float(v) for k, v in per_fold.items()},
        "fold_wins": int(wins),
        "fold_losses": int(losses),
        "fold_ties": int(ties),
        "nonnegative_fold_count": int(wins + ties),
        "positive_repeat_delta_count": int(sum(1 for v in repeat_means.values() if v > 1e-12)),
        "repeat_mean_deltas": repeat_means,
        "min_fold_delta": float(min(per_fold.values())),
        "max_fold_delta": float(max(per_fold.values())),
        "fold_delta_mean": float(np.mean(list(per_fold.values()))),
    }


def group_summary(
    cand_prim: Mapping[str, float],
    ref_prim: Mapping[str, float],
    group: Sequence[str],
) -> dict[str, Any]:
    ids = list(group)
    c = np.asarray([cand_prim[s] for s in ids], dtype=np.float64)
    r = np.asarray([ref_prim[s] for s in ids], dtype=np.float64)
    deltas = c - r
    worst_c = min(ids, key=lambda s: (cand_prim[s], s))
    worst_r = min(ids, key=lambda s: (ref_prim[s], s))
    worst_paired = min(range(len(ids)), key=lambda i: (deltas[i], ids[i]))
    return {
        "scenario_count": len(ids),
        "scenarios": ids,
        "candidate_scenario_primaries": {s: float(cand_prim[s]) for s in ids},
        "reference_scenario_primaries": {s: float(ref_prim[s]) for s in ids},
        "matched_candidate_minus_reference_delta_by_scenario": {s: float(cand_prim[s] - ref_prim[s]) for s in ids},
        "worst_candidate_scenario": worst_c,
        "worst_candidate_score": float(cand_prim[worst_c]),
        "worst_reference_scenario": worst_r,
        "worst_reference_score": float(ref_prim[worst_r]),
        "worst_score_delta_candidate_min_minus_reference_min": float(cand_prim[worst_c] - ref_prim[worst_r]),
        "mean_candidate_score": float(np.mean(c)),
        "mean_reference_score": float(np.mean(r)),
        "mean_matched_delta": float(np.mean(deltas)),
        "minimum_scenario_specific_paired_delta": float(deltas[worst_paired]),
        "minimum_scenario_specific_paired_delta_scenario": ids[worst_paired],
        "positive_scenario_delta_count": int(np.sum(deltas > 1e-12)),
        "nonnegative_scenario_delta_count": int(np.sum(deltas >= -1e-12)),
    }


def _units(diff: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    pos = diff > 0.0
    neg = diff < 0.0
    tie = ~(pos | neg)
    return pos.astype(np.float64) + 0.5 * tie.astype(np.float64), tie


def fold_pair_data(context: Any, key: tuple[int, int]) -> dict[str, Any]:
    meta = context.fold_index[key]
    val_ids = list(meta["val_ids"])
    times = np.asarray([context.dev_target_lookup[p][1] for p in val_ids], dtype=np.float64)
    events = np.asarray([context.dev_target_lookup[p][0] for p in val_ids], dtype=int)
    a_idx, b_idx = build_comparable_pairs(events, times)
    if len(a_idx) != int(meta["expected"]["comparable_pairs"]):
        raise M23MetricsError(f"Comparable pair count mismatch at {key}")
    gap = times[b_idx] - times[a_idx]
    event_b = events[b_idx]
    stage_all = getattr(context.m22.base, "stage_classes_by_id", {})
    if stage_all:
        stage_a = np.asarray([stage_all[p] for p in np.asarray(val_ids, dtype=object)[a_idx]], dtype=object)
        stage_b = np.asarray([stage_all[p] for p in np.asarray(val_ids, dtype=object)[b_idx]], dtype=object)
    else:
        stage_a = np.full(len(a_idx), "missing", dtype=object)
        stage_b = np.full(len(a_idx), "missing", dtype=object)
    iv_iv = (stage_a == "IV") & (stage_b == "IV")
    below = (stage_a == "below_IV") & (stage_b == "below_IV")
    cross = ((stage_a == "IV") & (stage_b == "below_IV")) | ((stage_a == "below_IV") & (stage_b == "IV"))
    unclass = ~(iv_iv | below | cross)
    strata = {
        "all": np.ones(len(a_idx), dtype=bool),
        "event_event": event_b == 1,
        "event_censor": event_b == 0,
        "short_observed_gap_le_365": gap <= 365.0,
        "long_observed_gap_gt_365": gap > 365.0,
        "within_initial_stage_iv": iv_iv,
        "within_initial_stage_below_iv": below,
        "cross_initial_stage_supported": cross,
        "initial_stage_unclassified": unclass,
    }
    if not np.array_equal(strata["short_observed_gap_le_365"] | strata["long_observed_gap_gt_365"], strata["all"]):
        raise M23MetricsError("Short/long gap strata not exhaustive")
    if not np.array_equal(strata["event_event"] | strata["event_censor"], strata["all"]):
        raise M23MetricsError("Event strata not exhaustive")
    if not np.array_equal(
        strata["within_initial_stage_iv"] | strata["within_initial_stage_below_iv"]
        | strata["cross_initial_stage_supported"] | strata["initial_stage_unclassified"],
        strata["all"],
    ):
        raise M23MetricsError("Stage strata not exhaustive")
    return {
        "key": key, "val_ids": val_ids, "times": times, "events": events,
        "a_idx": a_idx, "b_idx": b_idx, "gap": gap, "event_b": event_b,
        "stage_a": stage_a, "stage_b": stage_b, "strata": strata,
    }


def _fold_c_index(events: np.ndarray, times: np.ndarray, pred: np.ndarray) -> float:
    return float(fold_registry_concordance(times, pred, events).c_index)


def paired_bootstrap_with_interactions(
    *,
    context: Any,
    clean_arrays: Mapping[str, Mapping[tuple[int, int], np.ndarray]],
    model_ids: Sequence[str],
    comparisons: Sequence[tuple[str, str]],
    interactions: Sequence[Mapping[str, Any]],
    observed_primaries: Mapping[str, float],
) -> dict[str, Any]:
    """Fast common-weight patient bootstrap returning primary arrays and contrasts.

    Uses the accepted M4 stratified weights and fold-level comparable-pair
    structure; resamples fixed OOF predictions without refitting. Each
    interaction uses the same bootstrap replicate weights as every model.
    """
    keys = sorted(context.fold_index)
    dev_ids = list(context.dev_ids)
    labeled = context.bundle.labeled.set_index("USUBJID")
    event = np.asarray([context.dev_target_lookup[p][0] for p in dev_ids], dtype=int)
    time = np.asarray([context.dev_target_lookup[p][1] for p in dev_ids], dtype=float)
    strata = [str(labeled.loc[p, "cell"]) for p in dev_ids]
    sorted_ids, weights = build_bootstrap_weights(
        dev_ids, strata, n_resamples=BOOTSTRAP_RESAMPLES, seed=BOOTSTRAP_SEED
    )
    id_to_index = {pid: idx for idx, pid in enumerate(sorted_ids)}
    model_ids = list(model_ids)
    n_models = len(model_ids)
    n_rep = int(BOOTSTRAP_RESAMPLES)
    fold_records = []
    for key in keys:
        meta = context.fold_index[key]
        val_ids = list(meta["val_ids"])
        dev_indices = np.asarray([id_to_index[p] for p in val_ids], dtype=int)
        times = np.asarray([context.dev_target_lookup[p][1] for p in val_ids], dtype=np.float64)
        events = np.asarray([context.dev_target_lookup[p][0] for p in val_ids], dtype=int)
        a_idx, b_idx = build_comparable_pairs(events, times)
        if len(a_idx) != int(meta["expected"]["comparable_pairs"]):
            raise M23MetricsError(f"Bootstrap pair count mismatch at {key}")
        conc = np.empty((len(a_idx), n_models), dtype=np.float64)
        tie = np.empty_like(conc)
        for m, mid in enumerate(model_ids):
            arr = np.asarray(clean_arrays[mid][key], dtype=np.float64)
            if len(arr) != len(val_ids) or not bool(np.isfinite(arr).all()):
                raise M23MetricsError(f"Bootstrap invalid predictions {mid}:{key}")
            diff = arr[a_idx] - arr[b_idx]
            conc[:, m] = (diff > 0.0).astype(np.float64)
            tie[:, m] = (diff == 0.0).astype(np.float64)
        fold_records.append({
            "key": key, "repeat_index": int(meta["repeat_index"]),
            "outer_fold": int(key[1]), "dev_indices": dev_indices,
            "a_idx": a_idx, "b_idx": b_idx, "conc": conc, "tie": tie,
        })
    fold_c = np.full((n_rep, len(fold_records), n_models), np.nan, dtype=np.float64)
    valid_mask = np.ones(n_rep, dtype=bool)
    for fi, rec in enumerate(fold_records):
        dev_idx = rec["dev_indices"]
        a_idx = rec["a_idx"]
        b_idx = rec["b_idx"]
        for start in range(0, n_rep, BOOTSTRAP_CHUNK_SIZE):
            end = min(start + BOOTSTRAP_CHUNK_SIZE, n_rep)
            w_chunk = weights[start:end, :][:, dev_idx].astype(np.float64)
            pw = w_chunk[:, a_idx] * w_chunk[:, b_idx]
            denom = pw.sum(axis=1)
            valid = denom > 0.0
            valid_mask[start:end] &= valid
            if valid.any():
                conc = pw[valid] @ rec["conc"]
                tie = pw[valid] @ rec["tie"]
                fold_c[start:end, fi, :][valid] = (conc + 0.5 * tie) / denom[valid, None]
    repeat_indices = sorted({rec["repeat_index"] for rec in fold_records})
    # Compute repeat mean then average across repeats per replicate.
    repeat_means = []
    for rep in repeat_indices:
        idxs = [i for i, rec in enumerate(fold_records) if rec["repeat_index"] == rep]
        repeat_means.append(np.mean(fold_c[:, idxs, :], axis=1))
    boot_primary = np.mean(np.stack(repeat_means, axis=1), axis=1)
    valid_indices = np.where(valid_mask)[0]
    valid_replicates = int(len(valid_indices))
    skipped = int(n_rep - valid_replicates)
    if valid_replicates == 0:
        raise M23MetricsError("All bootstrap replicates degenerate")
    boot_primary_valid = boot_primary[valid_indices]

    def summarize_values(values: np.ndarray, observed: float) -> dict[str, Any]:
        low, high = np.percentile(values, [2.5, 97.5])
        return {
            "observed": float(observed),
            "bootstrap_mean": float(np.mean(values)),
            "bootstrap_sd": float(np.std(values, ddof=1)),
            "bootstrap_ci_95_low": float(low),
            "bootstrap_ci_95_high": float(high),
            "bootstrap_probability_positive_not_posterior": float(np.mean(values > 0.0)),
        }

    models_summary = {}
    for m, mid in enumerate(model_ids):
        models_summary[mid] = {
            "observed_primary_c_index": float(observed_primaries[mid]),
            **summarize_values(boot_primary_valid[:, m], float(observed_primaries[mid])),
        }
    comp_results = []
    seen = set()
    for cand, ref in comparisons:
        if (cand, ref) in seen:
            continue
        seen.add((cand, ref))
        if cand not in model_ids or ref not in model_ids:
            raise M23MetricsError(f"Bootstrap comparison references unknown model {cand}/{ref}")
        ci = model_ids.index(cand); ri = model_ids.index(ref)
        observed_delta = float(observed_primaries[cand] - observed_primaries[ref])
        vals = boot_primary_valid[:, ci] - boot_primary_valid[:, ri]
        comp_results.append({
            "candidate": cand, "comparator": ref, "kind": "pair_difference",
            "observed_primary_delta": observed_delta,
            "bootstrap_delta_mean": float(np.mean(vals)),
            "bootstrap_delta_sd": float(np.std(vals, ddof=1)),
            "bootstrap_delta_ci_95_low": float(np.percentile(vals, 2.5)),
            "bootstrap_delta_ci_95_high": float(np.percentile(vals, 97.5)),
            "bootstrap_probability_delta_gt_zero_not_posterior": float(np.mean(vals > 0.0)),
            "valid_replicates": valid_replicates,
            "invalid_or_skipped_replicates": skipped,
            "requested_replicates": n_rep,
        })
    interaction_results = []
    for item in interactions:
        name = str(item["name"])
        formula = str(item["formula"])
        terms = list(item["terms"])  # list of [model_id, coefficient]
        obs = 0.0
        vals = np.zeros(valid_replicates, dtype=np.float64)
        for mid, coef in terms:
            if mid not in model_ids:
                raise M23MetricsError(f"Interaction {name} references unknown model {mid}")
            c = float(coef)
            obs += c * float(observed_primaries[mid])
            vals += c * boot_primary_valid[:, model_ids.index(mid)]
        low, high = np.percentile(vals, [2.5, 97.5])
        interaction_results.append({
            "name": name,
            "formula": formula,
            "terms": [[str(m), float(c)] for m, c in terms],
            "observed_primary_interaction": float(obs),
            "bootstrap_mean": float(np.mean(vals)),
            "bootstrap_sd": float(np.std(vals, ddof=1)),
            "bootstrap_ci_95_low": float(low),
            "bootstrap_ci_95_high": float(high),
            "bootstrap_probability_positive_not_posterior": float(np.mean(vals > 0.0)),
            "valid_replicates": valid_replicates,
            "invalid_or_skipped_replicates": skipped,
            "requested_replicates": n_rep,
        })
    return {
        "method": "m23-accepted-M4-stratified-paired-patient-bootstrap-v1",
        "resampling_unit": "patient within frozen development partition, stratified by event status x five observed-time strata",
        "stratification": "event status x five frozen observed-time strata",
        "bootstrap_replicates": n_rep,
        "seed": BOOTSTRAP_SEED,
        "valid_replicates": valid_replicates,
        "skipped_degenerate_replicates": skipped,
        "common_weights_across_all_models_interactions_and_repeats": True,
        "fixed_oof_no_refitting": True,
        "models": models_summary,
        "comparisons": comp_results,
        "interactions": interaction_results,
        "limitations": [
            "Fixed-OOF patient bootstrap does not refit preprocessing, cross-fitting, projections or models.",
            "Repeated development folds overlap and are not independent confirmation.",
            "Development outcomes have been reused across many prior milestones; accumulated selection uncertainty is not captured.",
            "Multiple comparisons are reported without multiplicity adjustment.",
            "Bootstrap frequencies are not posterior probabilities.",
            "No hidden-trial outcomes or independent confirmation data are locally observable; confirmation partition is consumed.",
        ],
    }

"""M33B scoring, paired bootstrap, controls and qualification decision."""

from __future__ import annotations

import math
from typing import Any, Mapping, Sequence

import numpy as np

from novartis_pfs.m23.metrics import aggregate_scores, paired_fold_delta
from novartis_pfs.modeling.bootstrap import build_bootstrap_weights
from novartis_pfs.modeling.m6_models import build_comparable_pairs
from novartis_pfs.validation.metric import fold_registry_concordance
from novartis_pfs.m31b.evaluation import (
    _comparison_pair_metrics,
    _repeat_fold_metrics,
    _safe_kendall,
    _safe_spearman,
)
from novartis_pfs.m23.metrics import group_summary

from .config import (
    ALL_STATUSES,
    FROZEN_13,
    PANEL_IDS,
    PANEL_ROWS,
    PRIMARY_CANDIDATE,
    REF_ID,
    SCHEDULE_7,
    SECONDARY_CANDIDATES,
    SELECTABLE_CANDIDATE_IDS,
    STATUS_BLOCKED,
    STATUS_CONTROLS,
    STATUS_DISTINCT,
    STATUS_PARTIAL,
    STATUS_PRIMARY,
    STATUS_SECONDARY,
    STRESS_STATES,
    TRANSFER_PROXY_8,
)


class M33BEvaluationError(RuntimeError):
    """Invalid M33B metric, bootstrap, robustness or qualification state."""


def score_fold_exact(
    context: Any,
    key: tuple[int, int],
    pred: np.ndarray,
) -> dict[str, Any]:
    meta = context.fold_index[key]
    val_ids = list(meta["val_ids"])
    arr = np.asarray(pred, dtype=float).reshape(-1)
    if len(arr) != len(val_ids) or not bool(np.isfinite(arr).all()):
        raise M33BEvaluationError(f"Invalid prediction at {key}")
    events = np.asarray([context.dev_target_lookup[p][0] for p in val_ids], dtype=int)
    times = np.asarray([context.dev_target_lookup[p][1] for p in val_ids], dtype=float)
    sc = fold_registry_concordance(times, arr, events)
    exp = meta["expected"]
    for field, actual in (("n_patients", sc.n), ("events", sc.events), ("censored", sc.censored), ("comparable_pairs", sc.comparable_pairs)):
        if int(actual) != int(exp[field]):
            raise M33BEvaluationError(f"Fold count mismatch {field} at {key}")
    return {
        "c_index": float(sc.c_index), "n_patients": int(sc.n), "events": int(sc.events),
        "censored": int(sc.censored), "comparable_pairs": int(sc.comparable_pairs),
    }


def compute_fold_scores_and_primaries(
    context: Any,
    *,
    panel_arrays: Mapping[str, Mapping[str, Mapping[tuple[int, int], np.ndarray]]],
    h_realization_arrays: Mapping[str, Mapping[tuple[int, int], np.ndarray]],
) -> dict[str, Any]:
    keys = sorted(context.fold_index)
    fold_scores: dict[str, dict[str, dict[tuple[int, int], float]]] = {
        sid: {rid: {} for rid in PANEL_IDS} for sid in STRESS_STATES
    }
    h_realization_fold_scores: dict[str, dict[tuple[int, int], list[float]]] = {sid: {} for sid in STRESS_STATES}
    for sid in STRESS_STATES:
        for rid in PANEL_IDS:
            if rid == "CTRL_TEMPORAL_DESTRUCTION":
                continue
            for key in keys:
                arr = panel_arrays[sid][rid][key]
                fold_scores[sid][rid][key] = float(score_fold_exact(context, key, arr)["c_index"])
        for key in keys:
            meta = context.fold_index[key]
            val_ids = list(meta["val_ids"])
            events = np.asarray([context.dev_target_lookup[p][0] for p in val_ids], dtype=int)
            times = np.asarray([context.dev_target_lookup[p][1] for p in val_ids], dtype=float)
            harr = h_realization_arrays[sid][key]
            if harr.ndim != 2 or harr.shape[1] != len(val_ids):
                raise M33BEvaluationError(f"Invalid H realization array shape at {sid}:{key}")
            scores = []
            for k in range(harr.shape[0]):
                scores.append(float(fold_registry_concordance(times, harr[k], events).c_index))
            h_realization_fold_scores[sid][key] = scores
            fold_scores[sid]["CTRL_TEMPORAL_DESTRUCTION"][key] = float(np.mean(scores))
    scenario_primaries: dict[str, dict[str, float]] = {rid: {} for rid in PANEL_IDS}
    for sid in STRESS_STATES:
        for rid in PANEL_IDS:
            scenario_primaries[rid][sid] = float(aggregate_scores(fold_scores[sid][rid], context.fold_index)["primary_c_index"])
    h_clean_real_primaries = []
    nr = int(len(next(iter(h_realization_fold_scores["clean"].values()))))
    for k in range(nr):
        per_rep = []
        for rep in (2027, 2028, 2029):
            rkeys = [key for key in keys if int(key[0]) == rep]
            vals = []
            for key in rkeys:
                vals.append(h_realization_fold_scores["clean"][key][k])
            per_rep.append(float(np.mean(vals)))
        h_clean_real_primaries.append(float(np.mean(per_rep)))
    return {
        "fold_scores": fold_scores,
        "scenario_primaries": scenario_primaries,
        "h_realization_fold_scores": h_realization_fold_scores,
        "h_clean_realization_primaries": h_clean_real_primaries,
    }


def _summ(vals: np.ndarray, observed: float, requested: int) -> dict[str, Any]:
    arr = np.asarray(vals, dtype=float)
    return {
        "observed": float(observed),
        "bootstrap_mean": float(np.mean(arr)),
        "bootstrap_sd": float(np.std(arr, ddof=1)),
        "bootstrap_ci_95_low": float(np.percentile(arr, 2.5)),
        "bootstrap_ci_95_high": float(np.percentile(arr, 97.5)),
        "bootstrap_probability_positive_not_posterior": float(np.mean(arr > 0.0)),
        "valid_replicates": int(len(arr)),
        "invalid_or_skipped_replicates": int(requested - len(arr)),
        "requested_replicates": int(requested),
    }


def _h_unit_average(arr: np.ndarray, a_idx: np.ndarray, b_idx: np.ndarray) -> np.ndarray:
    """Exact mean over realizations of per-realization concordance units.

    For common comparable pairs, mean_k C_k = sum_pairs w_pair mean_k(unit_k)/sum_pair w_pair,
    so averaging per-realization units preserves the predeclared mean-over-realizations metric
    without ever averaging predictions.
    """
    units = np.zeros(len(a_idx), dtype=float)
    for k in range(arr.shape[0]):
        diff = arr[k, a_idx] - arr[k, b_idx]
        units += (diff > 0).astype(float) + 0.5 * (diff == 0).astype(float)
    return units / float(arr.shape[0])


def run_bootstrap(
    context: Any,
    *,
    panel_arrays: Mapping[str, Mapping[str, Mapping[tuple[int, int], np.ndarray]]],
    h_realization_arrays: Mapping[str, Mapping[tuple[int, int], np.ndarray]],
    scenario_primaries: Mapping[str, Mapping[str, float]],
    required_pairs: Sequence[tuple[str, str, str]],
    replicates: int,
    seed: int,
    chunk_size: int,
) -> dict[str, Any]:
    keys = sorted(context.fold_index)
    rows = list(PANEL_IDS)
    cols: list[tuple[str, str, str]] = [("clean", rid, "clean") for rid in rows]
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
            raise M33BEvaluationError(f"Bootstrap pair count mismatch at {key}")
        units_matrix = np.zeros((len(a_idx), n_cols), dtype=float)
        for ci, (kind, rid, sid) in enumerate(cols):
            if rid == "CTRL_TEMPORAL_DESTRUCTION":
                units_matrix[:, ci] = _h_unit_average(h_realization_arrays[sid][key], a_idx, b_idx)
            else:
                arr = panel_arrays[sid][rid][key]
                diff = arr[a_idx] - arr[b_idx]
                units_matrix[:, ci] = (diff > 0).astype(float) + 0.5 * (diff == 0).astype(float)
        for start in range(0, replicates, chunk_size):
            end = min(start + chunk_size, replicates)
            w_chunk = weights[start:end, :][:, dev_idx].astype(float)
            pw = w_chunk[:, a_idx] * w_chunk[:, b_idx]
            den = pw.sum(axis=1)
            good = den > 0
            valid_mask[start:end] &= good
            denom_zero[f"{key[0]}:{key[1]}"] += int((~good).sum())
            num = pw @ units_matrix
            vals = np.full((end - start, n_cols), np.nan, dtype=float)
            if good.any():
                vals[good] = num[good] / den[good, None]
            fold_c[start:end, fi, :] = vals
    valid_idx = np.where(valid_mask)[0]
    if len(valid_idx) == 0:
        raise M33BEvaluationError("All bootstrap replicates degenerate")
    reps = sorted({int(k[0]) for k in keys})
    rep_col = np.zeros((len(valid_idx), n_cols), dtype=float)
    for ci in range(n_cols):
        rep_means = []
        for rep in reps:
            rkeys = [i for i, k in enumerate(keys) if int(k[0]) == int(rep)]
            rep_means.append(np.nanmean(fold_c[valid_idx][:, rkeys, ci], axis=1))
        rep_col[:, ci] = np.mean(np.stack(rep_means, axis=1), axis=1)
    intervals = []
    for rid in rows:
        ci = col_index[("clean", rid, "clean")]
        intervals.append({
            "comparison_type": "clean_primary_absolute", "candidate": rid, "comparator": None,
            **_summ(rep_col[:, ci], scenario_primaries[rid]["clean"], replicates),
        })
        tr_cols = [col_index[("transfer", rid, sid)] for sid in TRANSFER_PROXY_8]
        tr_boot = np.mean(rep_col[:, tr_cols], axis=1)
        tr_obs = float(np.mean([scenario_primaries[rid][s] for s in TRANSFER_PROXY_8]))
        intervals.append({
            "comparison_type": "transfer_proxy_mean_absolute", "candidate": rid, "comparator": None,
            "scenario_set": list(TRANSFER_PROXY_8), "aggregation": "mean_over_8_scenarios",
            **_summ(tr_boot, tr_obs, replicates),
        })
    for cand, comp, role in required_pairs:
        if cand not in rows or comp not in rows:
            continue
        ci = col_index[("clean", cand, "clean")]
        ri = col_index[("clean", comp, "clean")]
        clean_obs = float(scenario_primaries[cand]["clean"] - scenario_primaries[comp]["clean"])
        intervals.append({
            "comparison_type": "clean_delta", "candidate": cand, "comparator": comp,
            "pair_role": role, **_summ(rep_col[:, ci] - rep_col[:, ri], clean_obs, replicates),
        })
        tr_c = np.mean(rep_col[:, [col_index[("transfer", cand, s)] for s in TRANSFER_PROXY_8]], axis=1)
        tr_r = np.mean(rep_col[:, [col_index[("transfer", comp, s)] for s in TRANSFER_PROXY_8]], axis=1)
        tr_obs = float(np.mean([scenario_primaries[cand][s] for s in TRANSFER_PROXY_8])
                       - np.mean([scenario_primaries[comp][s] for s in TRANSFER_PROXY_8]))
        intervals.append({
            "comparison_type": "transfer_proxy_mean_delta", "candidate": cand, "comparator": comp,
            "pair_role": role, "scenario_set": list(TRANSFER_PROXY_8), "aggregation": "mean_over_8_scenarios",
            **_summ(tr_c - tr_r, tr_obs, replicates),
        })
    return {
        "schema_version": "m33b-paired-bootstrap-v1",
        "method": "accepted paired patient-level stratified fixed-OOF bootstrap; common weights across all candidates, folds, repeats and scenarios; H averaged over temporal-destruction realizations via mean-over-realization concordance units, never concordance of averaged predictions",
        "limitations": "intervals exclude refitting, model-selection, repeated-fold dependence and registry-to-trial transportability uncertainty; bootstrap frequencies are descriptive not posterior probabilities",
        "replicates": int(replicates),
        "seed": int(seed),
        "valid_replicates": int(len(valid_idx)),
        "invalid_or_skipped_replicates": int(replicates - len(valid_idx)),
        "valid_replicate_fraction": float(len(valid_idx) / replicates),
        "no_comparable_pair_fold_denominator_zero_counts": denom_zero,
        "fixed_oof_no_refit": True,
        "common_weights_across_all_models_scenarios_folds_repeats": True,
        "scenario_specific_prediction_arrays_verified": True,
        "equal_scenario_weighting": True,
        "frequencies_not_posterior_probabilities": True,
        "intervals": intervals,
    }


def _pair_metrics_for_comparison(
    context: Any,
    *,
    panel_arrays: Mapping[str, Mapping[str, Mapping[tuple[int, int], np.ndarray]]],
    h_realization_arrays: Mapping[str, Mapping[tuple[int, int], np.ndarray]],
    cand: str,
    comp: str,
) -> dict[str, Any]:
    if cand != "CTRL_TEMPORAL_DESTRUCTION" and comp != "CTRL_TEMPORAL_DESTRUCTION":
        return _comparison_pair_metrics(context, panel_arrays["clean"], cand, comp)
    # Average per-realization pair diagnostics for H comparisons.
    nr = int(next(iter(h_realization_arrays["clean"].values())).shape[0])
    recs = []
    for k in range(nr):
        temp = {}
        for rid in (cand, comp):
            temp[rid] = {}
            for key in sorted(context.fold_index):
                if rid == "CTRL_TEMPORAL_DESTRUCTION":
                    temp[rid][key] = h_realization_arrays["clean"][key][k]
                else:
                    temp[rid][key] = panel_arrays["clean"][rid][key]
        recs.append(_comparison_pair_metrics(context, temp, cand, comp))
    keys_numeric = [
        "within_fold_spearman_mean", "within_fold_spearman_min", "within_fold_spearman_max",
        "within_fold_kendall_tau_b_mean", "tie_adjusted_recovered_equivalent_pairs",
        "tie_adjusted_lost_equivalent_pairs", "net_equivalent_pair_improvement",
        "ranking_disagreement_count", "ranking_disagreement_fraction_pooled_repeated_folds",
        "disagreement_pair_concordance_candidate", "disagreement_pair_concordance_reference",
        "high_risk_quartile_jaccard_mean_15folds", "max_abs_prediction_difference_clean",
        "mean_abs_prediction_difference_clean", "changed_row_instance_fraction",
    ]
    out: dict[str, Any] = {
        "candidate": cand, "reference": comp,
        "temporal_destruction_averaged_over_realizations": nr,
        "comparable_pair_instances_total_15repeated_folds": recs[0]["comparable_pair_instances_total_15repeated_folds"],
        "pair_count_note": recs[0]["pair_count_note"],
    }
    for k in keys_numeric:
        vals = [r.get(k) for r in recs if isinstance(r.get(k), (int, float)) and r.get(k) is not None and np.isfinite(r.get(k))]
        out[k] = float(np.mean(vals)) if vals else None
    for k in ("event_event_concordance", "event_censor_concordance"):
        out[k] = {}
        for sk in ("candidate", "reference", "delta"):
            vals = [r[k][sk] for r in recs if r.get(k) and r[k].get(sk) is not None]
            out[k][sk] = float(np.mean(vals)) if vals else None
    return out


def build_paired_comparisons(
    context: Any,
    *,
    agg: Mapping[str, Any],
    bootstrap: Mapping[str, Any],
    panel_arrays: Mapping[str, Mapping[str, Mapping[tuple[int, int], np.ndarray]]],
    h_realization_arrays: Mapping[str, Mapping[tuple[int, int], np.ndarray]],
    config: Mapping[str, Any],
) -> dict[str, Any]:
    fold_scores = agg["fold_scores"]
    clean_primaries = {rid: float(agg["scenario_primaries"][rid]["clean"]) for rid in PANEL_IDS}
    by_type = {
        (str(it["comparison_type"]), str(it["candidate"]), None if it.get("comparator") is None else str(it["comparator"])): it
        for it in bootstrap["intervals"]
    }
    required = dict(config["evaluation"]["required_comparisons"])
    pairs = []
    for role in ("primary", "secondary", "attribution"):
        for cand, comp in required[role]:
            pairs.append((cand, comp, role))
    comparisons = []
    h_real_clean = np.asarray(agg["h_clean_realization_primaries"], dtype=float)
    for cand, comp, role in pairs:
        if cand not in clean_primaries or comp not in clean_primaries:
            continue
        d = paired_fold_delta(fold_scores["clean"][cand], fold_scores["clean"][comp], context.fold_index)
        pm = _pair_metrics_for_comparison(
            context, panel_arrays=panel_arrays, h_realization_arrays=h_realization_arrays,
            cand=cand, comp=comp,
        )
        rec: dict[str, Any] = {
            "candidate": cand, "comparator": comp, "comparison_role": role,
            "observed_primary_delta": float(d["observed_primary_delta"]),
            "repeat_mean_deltas": d["repeat_mean_deltas"],
            "positive_repeat_delta_count": int(d["positive_repeat_delta_count"]),
            "fold_wins": int(d["fold_wins"]),
            "fold_losses": int(d["fold_losses"]),
            "fold_ties": int(d["fold_ties"]),
            "nonnegative_fold_count": int(d["nonnegative_fold_count"]),
            "min_fold_delta": float(d["min_fold_delta"]),
            "max_fold_delta": float(d["max_fold_delta"]),
            "fold_deltas": {str(k): float(v) for k, v in sorted(d["fold_deltas"].items())},
            "candidate_clean_primary": clean_primaries[cand],
            "comparator_clean_primary": clean_primaries[comp],
            "bootstrap_clean_delta": by_type.get(("clean_delta", cand, comp)),
            "bootstrap_transfer_mean_delta": by_type.get(("transfer_proxy_mean_delta", cand, comp)),
            **pm,
        }
        if cand == "CTRL_TEMPORAL_DESTRUCTION" or comp == "CTRL_TEMPORAL_DESTRUCTION":
            # Use clean primary for F-vs-H type comparisons; compute over realizations of H clean primary.
            if comp == "CTRL_TEMPORAL_DESTRUCTION":
                cand_primary = clean_primaries[cand]
                mean_h = float(np.mean(h_real_clean))
                rec["temporal_destruction_comparison"] = {
                    "difference_against_mean_disrupted_control": float(cand_primary - mean_h),
                    "number_control_realizations_exceeded": int(np.sum(cand_primary > h_real_clean)),
                    "control_realizations_total": int(len(h_real_clean)),
                    "control_min": float(np.min(h_real_clean)),
                    "control_median": float(np.median(h_real_clean)),
                    "control_max": float(np.max(h_real_clean)),
                    "control_mean": mean_h,
                    "control_sd": float(np.std(h_real_clean, ddof=1)),
                    "control_dispersion_iqr": float(np.quantile(h_real_clean, 0.75) - np.quantile(h_real_clean, 0.25)),
                }
            else:
                # cand is H, comp is temporal candidate (not used in required panel comparisons)
                pass
        comparisons.append(rec)
    return {
        "schema_version": "m33b-paired-comparisons-v1",
        "aggregate_only_no_patient_identifiers": True,
        "bootstrap": bootstrap,
        "comparisons": comparisons,
        "h_clean_realization_primaries": [float(x) for x in h_real_clean],
        "h_clean_realization_summary": {
            "n": int(len(h_real_clean)),
            "mean": float(np.mean(h_real_clean)),
            "sd": float(np.std(h_real_clean, ddof=1)),
            "min": float(np.min(h_real_clean)),
            "median": float(np.median(h_real_clean)),
            "max": float(np.max(h_real_clean)),
            "iqr": float(np.quantile(h_real_clean, 0.75) - np.quantile(h_real_clean, 0.25)),
        },
    }


def build_robustness(
    context: Any,
    *,
    agg: Mapping[str, Any],
    panel_arrays: Mapping[str, Mapping[str, Mapping[tuple[int, int], np.ndarray]]],
    h_realization_arrays: Mapping[str, Mapping[tuple[int, int], np.ndarray]],
    config: Mapping[str, Any],
) -> dict[str, Any]:
    keys = sorted(context.fold_index)
    sp = agg["scenario_primaries"]
    fs = agg["fold_scores"]
    groups = {
        "frozen_13": list(FROZEN_13),
        "schedule_7": list(SCHEDULE_7),
        "transfer_proxy_8": list(TRANSFER_PROXY_8),
        "all_44": [s for s in STRESS_STATES if s != "clean"],
    }
    row_summaries = {}
    for rid in PANEL_IDS:
        clean = float(sp[rid]["clean"])
        rec = {
            "clean_primary": clean,
            "scenario_primary_by_state": {sid: float(sp[rid][sid]) for sid in STRESS_STATES},
            "absolute_degradation_from_own_clean": {sid: float(sp[rid][sid] - clean) for sid in STRESS_STATES},
            "transfer_proxy_mean_primary": float(np.mean([sp[rid][s] for s in TRANSFER_PROXY_8])),
            "transfer_proxy_worst_primary": float(np.min([sp[rid][s] for s in TRANSFER_PROXY_8])),
            "worst_frozen_primary": float(np.min([sp[rid][s] for s in FROZEN_13])),
            "mean_schedule_primary": float(np.mean([sp[rid][s] for s in SCHEDULE_7])),
            "worst_schedule_primary": float(np.min([sp[rid][s] for s in SCHEDULE_7])),
            "groups_vs_REF_K06": {
                g: group_summary(sp[rid], sp[REF_ID], sids) for g, sids in groups.items()
            },
            "delta_vs_REF_K06": {sid: float(sp[rid][sid] - sp[REF_ID][sid]) for sid in STRESS_STATES},
            "mean_transfer_proxy_delta_vs_REF_K06": float(
                np.mean([sp[rid][s] - sp[REF_ID][s] for s in TRANSFER_PROXY_8])
            ),
            "mean_schedule_delta_vs_REF_K06": float(
                np.mean([sp[rid][s] - sp[REF_ID][s] for s in SCHEDULE_7])
            ),
            "worst_frozen_delta_vs_REF_K06": float(
                min(sp[rid][s] for s in FROZEN_13) - min(sp[REF_ID][s] for s in FROZEN_13)
            ),
        }
        row_summaries[rid] = rec
    return {
        "schema_version": "m33b-robustness-v1",
        "aggregate_only_no_patient_identifiers": True,
        "all_45_evaluated_states": list(STRESS_STATES),
        "scenario_groups": groups,
        "scenario_primaries_by_row": {rid: {sid: float(sp[rid][sid]) for sid in STRESS_STATES} for rid in PANEL_IDS},
        "fold_scores_by_scenario": {
            sid: {rid: {f"{k[0]}:{k[1]}": float(fs[sid][rid][k]) for k in keys} for rid in PANEL_IDS}
            for sid in STRESS_STATES
        },
        "row_summaries": row_summaries,
        "h_realization_fold_scores": {
            sid: {
                f"{k[0]}:{k[1]}": [float(x) for x in agg["h_realization_fold_scores"][sid][k]]
                for k in keys
            }
            for sid in STRESS_STATES
        },
        "registry_proxy_only_not_trial_performance": True,
    }


def evaluate_qualification(
    context: Any,
    *,
    agg: Mapping[str, Any],
    robustness: Mapping[str, Any],
    paired: Mapping[str, Any],
    G_available: bool,
    integrity_failures: Sequence[str],
    partial_campaign: bool,
    config: Mapping[str, Any],
) -> dict[str, Any]:
    sp = agg["scenario_primaries"]
    fs = agg["fold_scores"]
    keys = sorted(context.fold_index)
    criteria = config["decision_criteria"]
    h_real_clean = np.asarray(agg["h_clean_realization_primaries"], dtype=float)
    mean_h = float(np.mean(h_real_clean))

    def repeat_counts(cand: str, comp: str) -> tuple[dict[str, float], int]:
        clean_ref = fs["clean"][comp]
        out = {}
        for rep in (2027, 2028, 2029):
            rkeys = [k for k in keys if int(k[0]) == int(rep)]
            out[str(rep)] = float(np.mean([fs["clean"][cand][k] for k in rkeys]) - np.mean([clean_ref[k] for k in rkeys]))
        return out, int(sum(1 for v in out.values() if v > 1e-12))

    def nonneg_folds(cand: str, comp: str) -> int:
        return int(sum(1 for k in keys if fs["clean"][cand][k] - fs["clean"][comp][k] >= -1e-12))

    def mean_transfer_delta(cand: str, comp: str) -> float:
        return float(np.mean([sp[cand][s] - sp[comp][s] for s in TRANSFER_PROXY_8]))

    def mean_schedule_delta(cand: str, comp: str) -> float:
        return float(np.mean([sp[cand][s] - sp[comp][s] for s in SCHEDULE_7]))

    def worst_frozen_delta(cand: str, comp: str) -> float:
        return float(min(sp[cand][s] for s in FROZEN_13) - min(sp[comp][s] for s in FROZEN_13))

    def comparison_by_pair(cand: str, comp: str) -> dict[str, Any] | None:
        for c in paired["comparisons"]:
            if c["candidate"] == cand and c["comparator"] == comp:
                return c
        return None

    def pair_net(cand: str, comp: str) -> float:
        c = comparison_by_pair(cand, comp)
        if c is None:
            return float("nan")
        return float(c.get("net_equivalent_pair_improvement", float("nan")))

    # Primary F criteria
    pc = criteria["primary_temporal_evidence_for_F"]
    f_delta = float(sp[PRIMARY_CANDIDATE]["clean"] - sp[REF_ID]["clean"])
    f_reps, f_pos_reps = repeat_counts(PRIMARY_CANDIDATE, REF_ID)
    f_nonneg = nonneg_folds(PRIMARY_CANDIDATE, REF_ID)
    primary_checks = {
        "clean_delta_vs_k06_min": {"passed": bool(f_delta >= pc["clean_delta_vs_k06_min"]), "observed": f_delta, "threshold": pc["clean_delta_vs_k06_min"]},
        "positive_clean_repeat_deltas_min": {"passed": bool(f_pos_reps >= pc["positive_clean_repeat_deltas_min"]), "observed": f_pos_reps, "threshold": pc["positive_clean_repeat_deltas_min"]},
        "nonnegative_folds_min": {"passed": bool(f_nonneg >= pc["nonnegative_folds_min"]), "observed": f_nonneg, "threshold": pc["nonnegative_folds_min"]},
        "clean_above_marginal_control": {"passed": bool(sp[PRIMARY_CANDIDATE]["clean"] > sp["CTRL_MARGINAL_CHANGE"]["clean"]), "observed": float(sp[PRIMARY_CANDIDATE]["clean"] - sp["CTRL_MARGINAL_CHANGE"]["clean"]), "threshold": 0.0},
        "clean_above_availability_control": {"passed": bool(sp[PRIMARY_CANDIDATE]["clean"] > sp["CTRL_AVAILABILITY_ONLY"]["clean"]), "observed": float(sp[PRIMARY_CANDIDATE]["clean"] - sp["CTRL_AVAILABILITY_ONLY"]["clean"]), "threshold": 0.0},
        "clean_above_mean_temporal_destruction_control": {"passed": bool(sp[PRIMARY_CANDIDATE]["clean"] > mean_h), "observed": float(sp[PRIMARY_CANDIDATE]["clean"] - mean_h), "threshold": 0.0},
        "outperform_destruction_realizations_min": {"passed": bool(int(np.sum(sp[PRIMARY_CANDIDATE]["clean"] > h_real_clean)) >= pc["outperform_destruction_realizations_min"]), "observed": int(np.sum(sp[PRIMARY_CANDIDATE]["clean"] > h_real_clean)), "threshold": pc["outperform_destruction_realizations_min"]},
        "mean_transfer_proxy_delta_min": {"passed": bool(mean_transfer_delta(PRIMARY_CANDIDATE, REF_ID) >= pc["mean_transfer_proxy_delta_min"]), "observed": mean_transfer_delta(PRIMARY_CANDIDATE, REF_ID), "threshold": pc["mean_transfer_proxy_delta_min"]},
        "mean_schedule_delta_min": {"passed": bool(mean_schedule_delta(PRIMARY_CANDIDATE, REF_ID) >= pc["mean_schedule_delta_min"]), "observed": mean_schedule_delta(PRIMARY_CANDIDATE, REF_ID), "threshold": pc["mean_schedule_delta_min"]},
        "worst_frozen_delta_min": {"passed": bool(worst_frozen_delta(PRIMARY_CANDIDATE, REF_ID) >= pc["worst_frozen_delta_min"]), "observed": worst_frozen_delta(PRIMARY_CANDIDATE, REF_ID), "threshold": pc["worst_frozen_delta_min"]},
    }
    F_passes = bool(all(v["passed"] for v in primary_checks.values()))

    # Secondary D/E/G criteria
    scfg = criteria["secondary_temporal_evidence_for_D_E_G"]
    marginal_cmp = {
        "TEMPORAL_P07": "DIAG_P07_MARGINAL",
        "TEMPORAL_P01": "DIAG_P01_MARGINAL",
        "TEMPORAL_EXCESS": "DIAG_P07_EXPECTED_CONCORDANCE",
    }
    secondary_results = {}
    for cand in SECONDARY_CANDIDATES:
        if cand == "TEMPORAL_EXCESS" and not G_available:
            secondary_results[cand] = {
                "available": False,
                "passed": False,
                "reason": "excess concordance predeclared support gate failed",
                "checks": {},
            }
            continue
        delta = float(sp[cand]["clean"] - sp[REF_ID]["clean"])
        reps, pos_reps = repeat_counts(cand, REF_ID)
        nn = nonneg_folds(cand, REF_ID)
        net = pair_net(cand, REF_ID)
        comp_marg = marginal_cmp[cand]
        checks = {
            "clean_delta_vs_k06_min": {"passed": bool(delta >= scfg["clean_delta_vs_k06_min"]), "observed": delta, "threshold": scfg["clean_delta_vs_k06_min"]},
            "positive_clean_repeat_deltas_min": {"passed": bool(pos_reps >= scfg["positive_clean_repeat_deltas_min"]), "observed": pos_reps, "threshold": scfg["positive_clean_repeat_deltas_min"]},
            "nonnegative_folds_min": {"passed": bool(nn >= scfg["nonnegative_folds_min"]), "observed": nn, "threshold": scfg["nonnegative_folds_min"]},
            "positive_net_equivalent_pair_improvement": {"passed": bool(np.isfinite(net) and net > 0.0), "observed": float(net) if np.isfinite(net) else None, "threshold": 0.0},
            "clean_above_corresponding_marginal_control": {"passed": bool(sp[cand]["clean"] > sp[comp_marg]["clean"]), "observed": float(sp[cand]["clean"] - sp[comp_marg]["clean"]), "threshold": 0.0},
            "clean_above_availability_control": {"passed": bool(sp[cand]["clean"] > sp["CTRL_AVAILABILITY_ONLY"]["clean"]), "observed": float(sp[cand]["clean"] - sp["CTRL_AVAILABILITY_ONLY"]["clean"]), "threshold": 0.0},
            "clean_above_mean_temporal_destruction_control": {"passed": bool(sp[cand]["clean"] > mean_h), "observed": float(sp[cand]["clean"] - mean_h), "threshold": 0.0},
            "mean_transfer_proxy_delta_min": {"passed": bool(mean_transfer_delta(cand, REF_ID) >= scfg["mean_transfer_proxy_delta_min"]), "observed": mean_transfer_delta(cand, REF_ID), "threshold": scfg["mean_transfer_proxy_delta_min"]},
            "mean_schedule_delta_min": {"passed": bool(mean_schedule_delta(cand, REF_ID) >= scfg["mean_schedule_delta_min"]), "observed": mean_schedule_delta(cand, REF_ID), "threshold": scfg["mean_schedule_delta_min"]},
            "worst_frozen_delta_min": {"passed": bool(worst_frozen_delta(cand, REF_ID) >= scfg["worst_frozen_delta_min"]), "observed": worst_frozen_delta(cand, REF_ID), "threshold": scfg["worst_frozen_delta_min"]},
        }
        secondary_results[cand] = {
            "available": True,
            "passed": bool(all(v["passed"] for v in checks.values())),
            "repeat_mean_deltas": reps,
            "checks": checks,
        }
    secondary_passed = [c for c, r in secondary_results.items() if r["passed"]]

    temporal_candidates = ["TEMPORAL_COMBINED", "TEMPORAL_P07", "TEMPORAL_P01"] + (["TEMPORAL_EXCESS"] if G_available else [])
    best_temporal = max(temporal_candidates, key=lambda c: (float(sp[c]["clean"]), c))
    best_temporal_clean = float(sp[best_temporal]["clean"])
    control_max = max(
        float(sp["CTRL_MARGINAL_CHANGE"]["clean"]),
        float(sp["CTRL_AVAILABILITY_ONLY"]["clean"]),
        mean_h,
    )
    explained_by_controls = bool(best_temporal_clean <= control_max)
    if integrity_failures:
        status = STATUS_BLOCKED
    elif partial_campaign:
        status = STATUS_PARTIAL
    elif F_passes:
        status = STATUS_PRIMARY
    elif secondary_passed:
        status = STATUS_SECONDARY
    elif explained_by_controls:
        status = STATUS_CONTROLS
    else:
        status = STATUS_DISTINCT
    assert status in ALL_STATUSES
    return {
        "schema_version": "m33b-qualification-decision-v1",
        "aggregate_only_no_patient_identifiers": True,
        "final_scientific_status": status,
        "status_token": status,
        "G_available": bool(G_available),
        "primary_candidate": PRIMARY_CANDIDATE,
        "primary_candidate_checks": primary_checks,
        "primary_candidate_all_checks_pass": F_passes,
        "secondary_candidates": secondary_results,
        "secondary_candidates_passing": secondary_passed,
        "best_temporal_candidate": best_temporal,
        "best_temporal_clean_primary": best_temporal_clean,
        "control_max_clean_primary": control_max,
        "mean_temporal_destruction_clean_primary": mean_h,
        "temporal_signal_explained_by_controls": explained_by_controls,
        "integrity_failures": list(integrity_failures),
        "partial_campaign": bool(partial_campaign),
        "automatic_k07_authorization": False,
        "no_automatic_promotion": True,
        "no_notebook_or_submission": True,
        "thresholds_exploratory_not_significance_tests": True,
        "negative_result_not_proof_of_equivalence": True,
        "status_precedence": list(config["status_precedence"]),
    }

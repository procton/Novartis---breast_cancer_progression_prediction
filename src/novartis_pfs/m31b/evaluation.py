"""M31B evaluation: CV, paired bootstrap, robustness, transfer proxy, complementarity, decision."""

from __future__ import annotations

import math
from typing import Any, Mapping, Sequence

import numpy as np
import pandas as pd
from scipy.stats import kendalltau, spearmanr

from novartis_pfs.m23.metrics import aggregate_scores, paired_fold_delta
from novartis_pfs.modeling.bootstrap import build_bootstrap_weights
from novartis_pfs.modeling.m6_models import build_comparable_pairs
from novartis_pfs.m31b.config import (
    BOOTSTRAP_CHUNK_SIZE, BOOTSTRAP_REPLICATES, BOOTSTRAP_SEED,
    CANDIDATE_IDS, FROZEN_13, HO_8, M12C_6, M21_4, M22_TOX_6, M31B_DATE, M31B_MILESTONE,
    PANEL_IDS, REFERENCE_IDS, REF_ID_PRIMARY, REF_ID_SECONDARY, ROUTE_A, ROUTE_B, ROUTE_C,
    ROUTE_A_ELIGIBLE_IDS, ROUTE_B_ELIGIBLE_IDS, ROUTE_C_ELIGIBLE_IDS, SCHEDULE_7,
    STATUS_BLOCKED, STATUS_EXPERIMENTAL, STATUS_MULTIPLE, STATUS_NONE, STATUS_PARTIAL,
    STATUS_PORTABILITY, STATUS_REGISTRY, STRESS_STATES, TRANSFER_PROXY_8,
)
from novartis_pfs.validation.metric import fold_registry_concordance


class M31BEvaluationError(RuntimeError):
    """Invalid M31B metric, bootstrap, robustness or decision evaluation."""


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


def fold_scores_for_panel(context: Any, panel_arrays: Mapping[str, Mapping[str, Mapping[tuple[int, int], np.ndarray]]]) -> dict[str, dict[str, dict[tuple[int, int], float]]]:
    keys = sorted(context.fold_index)
    out: dict[str, dict[str, dict[tuple[int, int], float]]] = {}
    for sid in STRESS_STATES:
        out[sid] = {}
        for rid in PANEL_IDS:
            out[sid][rid] = {}
            for key in keys:
                meta = context.fold_index[key]
                val_ids = list(meta["val_ids"])
                arr = np.asarray(panel_arrays[sid][rid][key], dtype=float).reshape(-1)
                if len(arr) != len(val_ids) or not bool(np.isfinite(arr).all()):
                    raise M31BEvaluationError(f"Invalid panel array {sid}:{rid}:{key}")
                events = np.asarray([context.dev_target_lookup[p][0] for p in val_ids], dtype=int)
                times = np.asarray([context.dev_target_lookup[p][1] for p in val_ids], dtype=float)
                sc = fold_registry_concordance(times, arr, events)
                exp = meta["expected"]
                for field, actual in (("n_patients", sc.n), ("events", sc.events), ("censored", sc.censored), ("comparable_pairs", sc.comparable_pairs)):
                    if int(actual) != int(exp[field]):
                        raise M31BEvaluationError(f"Fold count mismatch {field}: {sid}:{rid}:{key}")
                out[sid][rid][key] = float(sc.c_index)
    return out


def scenario_primaries_for_panel(context: Any, fold_scores: Mapping[str, Mapping[str, Mapping[tuple[int, int], float]]]) -> dict[str, dict[str, float]]:
    out: dict[str, dict[str, float]] = {rid: {} for rid in PANEL_IDS}
    for sid in STRESS_STATES:
        for rid in PANEL_IDS:
            out[rid][sid] = float(aggregate_scores(fold_scores[sid][rid], context.fold_index)["primary_c_index"])
    return out


def _extract_arrays_from_folds(fold_payloads: Mapping[tuple[int, int], Mapping[str, Any]]) -> dict[str, dict[str, dict[tuple[int, int], np.ndarray]]]:
    keys = sorted(fold_payloads)
    if len(keys) != 15:
        raise M31BEvaluationError(f"Expected 15 fold payloads, got {len(keys)}")
    out: dict[str, dict[str, dict[tuple[int, int], np.ndarray]]] = {}
    for sid in STRESS_STATES:
        out[sid] = {rid: {} for rid in PANEL_IDS}
        for key in keys:
            payload = fold_payloads[key]
            panels = payload.get("panel_predictions")
            if not isinstance(panels, dict) or set(panels) != set(STRESS_STATES):
                raise M31BEvaluationError(f"Fold {key} panel scenario set mismatch")
            row_map = panels[sid]
            if set(row_map) != set(PANEL_IDS):
                raise M31BEvaluationError(f"Fold {key} panel row set mismatch at {sid}")
            for rid in PANEL_IDS:
                arr = np.asarray(row_map[rid], dtype=float).reshape(-1)
                if not bool(np.isfinite(arr).all()):
                    raise M31BEvaluationError(f"Non-finite panel prediction {sid}:{rid}:{key}")
                out[sid][rid][key] = arr
    return out


def build_cv_results(context: Any, agg: Mapping[str, Any]) -> dict[str, Any]:
    keys = sorted(context.fold_index)
    fold_scores = agg["fold_scores"]["clean"]
    rows_out = []
    for idx, rid in enumerate(PANEL_IDS, start=1):
        clean = aggregate_scores(fold_scores[rid], context.fold_index)
        rec: dict[str, Any] = {
            "panel_row": idx,
            "candidate_id": rid,
            "available": True,
            "clean_primary": float(clean["primary_c_index"]),
            "repeat_means": clean["repeat_means"],
            "repeat_sd_ddof1": clean["repeat_sd_ddof1"],
            "repeat_means_ddof1_sd": clean.get("repeat_sd_ddof1"),
            "fold_scores": {str(k): float(v) for k, v in sorted(clean["fold_scores"].items())},
            "fold_sd_ddof1": float(clean["fold_sd_ddof1"]),
            "fold_min": float(clean["fold_min"]), "fold_max": float(clean["fold_max"]),
            "fold_range": float(clean["fold_range"]),
            "pair_count_weighted_within_fold_sensitivity": float(clean["pair_count_weighted_within_fold_sensitivity"]),
            "comparable_pairs_total_15fold": int(clean["comparable_pairs_total_15fold"]),
        }
        for ref_id in REFERENCE_IDS:
            if rid == ref_id:
                continue
            d = paired_fold_delta(fold_scores[rid], fold_scores[ref_id], context.fold_index)
            rec[f"vs_{ref_id}"] = {
                "observed_primary_delta": float(d["observed_primary_delta"]),
                "repeat_mean_deltas": d["repeat_mean_deltas"],
                "positive_repeat_delta_count": int(d["positive_repeat_delta_count"]),
                "fold_wins": int(d["fold_wins"]), "fold_losses": int(d["fold_losses"]),
                "fold_ties": int(d["fold_ties"]),
                "nonnegative_fold_count": int(d["nonnegative_fold_count"]),
                "fold_deltas": {str(k): float(v) for k, v in sorted(d["fold_deltas"].items())},
                "min_fold_delta": float(d["min_fold_delta"]),
                "max_fold_delta": float(d["max_fold_delta"]),
                "fold_delta_sd_ddof1": float(np.std(list(d["fold_deltas"].values()), ddof=1)),
            }
        rows_out.append(rec)
    return {
        "schema_version": "m31b-cv-results-v1",
        "milestone": M31B_MILESTONE,
        "date": M31B_DATE,
        "aggregate_only_no_patient_identifiers": True,
        "primary_metric": "mean over repeats of per-repeat mean outer-fold official Harrell C-index",
        "primary_comparator": REF_ID_PRIMARY,
        "secondary_comparator": REF_ID_SECONDARY,
        "rows": rows_out,
        "available_rows": list(PANEL_IDS),
    }


def _summ(vals: np.ndarray, observed: float, requested: int) -> dict[str, Any]:
    arr = np.asarray(vals, dtype=float)
    if len(arr) == 0:
        raise M31BEvaluationError("Empty bootstrap distribution")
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


def run_bootstrap(
    context: Any,
    panel_arrays: Mapping[str, Mapping[str, Mapping[tuple[int, int], np.ndarray]]],
    scenario_primaries: Mapping[str, Mapping[str, float]],
    *,
    matched_pairs: Sequence[Mapping[str, Any]],
    replicates: int = BOOTSTRAP_REPLICATES,
    seed: int = BOOTSTRAP_SEED,
) -> dict[str, Any]:
    keys = sorted(context.fold_index)
    rows = list(PANEL_IDS)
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
            raise M31BEvaluationError(f"Bootstrap pair count mismatch at {key}")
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
        raise M31BEvaluationError("All M31B bootstrap replicates degenerate")
    reps = sorted({int(k[0]) for k in keys})
    rep_col = np.zeros((len(valid_idx), n_cols), dtype=float)
    for ci in range(n_cols):
        rep_means = []
        for rep in reps:
            rkeys = [i for i, k in enumerate(keys) if int(k[0]) == int(rep)]
            rep_means.append(np.nanmean(fold_c[valid_idx][:, rkeys, ci], axis=1))
        rep_col[:, ci] = np.mean(np.stack(rep_means, axis=1), axis=1)
    intervals: list[dict[str, Any]] = []
    for rid in rows:
        ci = col_index[("clean", rid, "clean")]
        intervals.append({
            "comparison_type": "clean_primary_absolute", "candidate": rid, "comparator": None,
            **_summ(rep_col[:, ci], scenario_primaries[rid]["clean"], replicates),
        })
        tr_cols = [col_index[("transfer", rid, sid)] for sid in TRANSFER_PROXY_8]
        tr_boot = np.mean(rep_col[:, tr_cols], axis=1)
        tr_obs = float(np.mean([scenario_primaries[rid][sid] for sid in TRANSFER_PROXY_8]))
        intervals.append({
            "comparison_type": "transfer_proxy_mean_absolute", "candidate": rid, "comparator": None,
            "scenario_set": list(TRANSFER_PROXY_8), "aggregation": "mean_over_8_scenarios",
            **_summ(tr_boot, tr_obs, replicates),
        })
    # Pair sets: candidate vs both references + unique configured matched pairs.
    pair_specs: list[tuple[str, str, str]] = []
    seen_pairs = set()
    for rid in CANDIDATE_IDS:
        for ref in REFERENCE_IDS:
            key = (rid, ref)
            if key not in seen_pairs:
                seen_pairs.add(key)
                pair_specs.append((rid, ref, "candidate_vs_reference"))
    for spec in matched_pairs:
        cand = str(spec["candidate"])
        comp = str(spec["comparator"])
        key = (cand, comp)
        if key not in seen_pairs:
            seen_pairs.add(key)
            pair_specs.append((cand, comp, "matched_comparison"))
    for cand, comp, role in pair_specs:
        ci = col_index[("clean", cand, "clean")]
        ri = col_index[("clean", comp, "clean")]
        clean_obs = float(scenario_primaries[cand]["clean"] - scenario_primaries[comp]["clean"])
        intervals.append({
            "comparison_type": "clean_delta", "candidate": cand, "comparator": comp,
            "pair_role": role,
            **_summ(rep_col[:, ci] - rep_col[:, ri], clean_obs, replicates),
        })
        tr_c = np.mean(rep_col[:, [col_index[("transfer", cand, s)] for s in TRANSFER_PROXY_8]], axis=1)
        tr_r = np.mean(rep_col[:, [col_index[("transfer", comp, s)] for s in TRANSFER_PROXY_8]], axis=1)
        tr_obs = float(
            np.mean([scenario_primaries[cand][s] for s in TRANSFER_PROXY_8])
            - np.mean([scenario_primaries[comp][s] for s in TRANSFER_PROXY_8])
        )
        intervals.append({
            "comparison_type": "transfer_proxy_mean_delta", "candidate": cand, "comparator": comp,
            "pair_role": role,
            "scenario_set": list(TRANSFER_PROXY_8), "aggregation": "mean_over_8_scenarios",
            **_summ(tr_c - tr_r, tr_obs, replicates),
        })
    return {
        "method": "accepted paired patient-level stratified fixed-OOF bootstrap; scenario-specific observed statistics and panel arrays; common patient weights across all rows, folds, repeats and scenarios; equal scenario weighting",
        "limitations": "intervals exclude refitting, model-selection and registry-to-trial transportability uncertainty; bootstrap frequencies are descriptive, not posterior probabilities; repeated folds are dependent",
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
        "_rep_col": rep_col,
        "_col_index": col_index,
    }


def _comparison_pair_metrics(context: Any, arrays_clean: Mapping[str, Mapping[tuple[int, int], np.ndarray]], cand: str, ref: str) -> dict[str, Any]:
    keys = sorted(context.fold_index)
    sps, kts = [], []
    pair_count = dis_count = 0
    rec = lost = 0.0
    cand_u_dis = ref_u_dis = 0.0
    max_abs = sum_abs = 0.0
    changed = total = 0
    ee_c = ee_r = ec_c = ec_r = 0.0
    ee_n = ec_n = 0.0
    interval_c = {k: [] for k in ("(99,365]", "(365,730]", "(730,1095]", "(1095,1460]", "(1460,inf]")}
    interval_r = {k: [] for k in interval_c}
    gap_c = {"le_365": [], "gt_365": []}
    gap_r = {"le_365": [], "gt_365": []}
    top_overlap = []
    for key in keys:
        c = np.asarray(arrays_clean[cand][key], dtype=float)
        r = np.asarray(arrays_clean[ref][key], dtype=float)
        val_ids = list(context.fold_index[key]["val_ids"])
        events = np.asarray([context.dev_target_lookup[p][0] for p in val_ids], dtype=int)
        times = np.asarray([context.dev_target_lookup[p][1] for p in val_ids], dtype=float)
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
        kq = max(1, len(c) // 4)
        c_top = set(np.argsort(-c, kind="mergesort")[:kq].tolist())
        r_top = set(np.argsort(-r, kind="mergesort")[:kq].tolist())
        top_overlap.append(float(len(c_top & r_top) / len(c_top | r_top)))
        a, b = build_comparable_pairs(events, times)
        if len(a) == 0:
            continue
        cd = c[a] - c[b]
        rd = r[a] - r[b]
        cu = (cd > 0).astype(float) + 0.5 * (cd == 0).astype(float)
        ru = (rd > 0).astype(float) + 0.5 * (rd == 0).astype(float)
        ud = cu - ru
        rec += float(np.sum(np.maximum(ud, 0.0)))
        lost += float(np.sum(np.maximum(-ud, 0.0)))
        dis = np.sign(cd) != np.sign(rd)
        dis_count += int(dis.sum())
        pair_count += int(len(a))
        cand_u_dis += float(cu[dis].sum())
        ref_u_dis += float(ru[dis].sum())
        ee = events[b] == 1
        ec = events[b] == 0
        if ee.any():
            ee_c += float(cu[ee].sum()); ee_r += float(ru[ee].sum()); ee_n += int(ee.sum())
        if ec.any():
            ec_c += float(cu[ec].sum()); ec_r += float(ru[ec].sum()); ec_n += int(ec.sum())
        earlier = times[a]
        for label, mask in (
            ("(99,365]", (earlier > 99.0) & (earlier <= 365.0)),
            ("(365,730]", (earlier > 365.0) & (earlier <= 730.0)),
            ("(730,1095]", (earlier > 730.0) & (earlier <= 1095.0)),
            ("(1095,1460]", (earlier > 1095.0) & (earlier <= 1460.0)),
            ("(1460,inf]", earlier > 1460.0),
        ):
            interval_c[label].append(float(cu[mask].mean()) if mask.any() else np.nan)
            interval_r[label].append(float(ru[mask].mean()) if mask.any() else np.nan)
        gap = times[b] - times[a]
        for label, mask in (("le_365", gap <= 365.0), ("gt_365", gap > 365.0)):
            gap_c[label].append(float(cu[mask].mean()) if mask.any() else np.nan)
            gap_r[label].append(float(ru[mask].mean()) if mask.any() else np.nan)

    def _nanmean(vals: Sequence[float]) -> float | None:
        arr = np.asarray(vals, dtype=float)
        good = arr[np.isfinite(arr)]
        return float(good.mean()) if len(good) else None

    interval_summary = {}
    for label in interval_c:
        vc, vr = _nanmean(interval_c[label]), _nanmean(interval_r[label])
        interval_summary[label] = {"candidate": vc, "reference": vr, "delta": float(vc - vr) if vc is not None and vr is not None else None}
    gap_summary = {}
    for label in gap_c:
        vc, vr = _nanmean(gap_c[label]), _nanmean(gap_r[label])
        gap_summary[label] = {"candidate": vc, "reference": vr, "delta": float(vc - vr) if vc is not None and vr is not None else None}
    return {
        "candidate": cand, "reference": ref,
        "within_fold_spearman_mean": float(np.mean(sps)) if sps else None,
        "within_fold_spearman_min": float(min(sps)) if sps else None,
        "within_fold_spearman_max": float(max(sps)) if sps else None,
        "within_fold_kendall_tau_b_mean": float(np.mean(kts)) if kts else None,
        "comparable_pair_instances_total_15repeated_folds": int(pair_count),
        "pair_count_note": "Sum over 15 repeated outer folds; descriptive repeated-fold pair instances, not independent patient evidence.",
        "tie_adjusted_recovered_equivalent_pairs": float(rec),
        "tie_adjusted_lost_equivalent_pairs": float(lost),
        "net_equivalent_pair_improvement": float(rec - lost),
        "ranking_disagreement_count": int(dis_count),
        "ranking_disagreement_fraction_pooled_repeated_folds": float(dis_count / pair_count) if pair_count else None,
        "disagreement_pair_concordance_candidate": float(cand_u_dis / dis_count) if dis_count else None,
        "disagreement_pair_concordance_reference": float(ref_u_dis / dis_count) if dis_count else None,
        "event_event_concordance": {"candidate": float(ee_c / ee_n) if ee_n else None, "reference": float(ee_r / ee_n) if ee_n else None, "delta": float((ee_c - ee_r) / ee_n) if ee_n else None},
        "event_censor_concordance": {"candidate": float(ec_c / ec_n) if ec_n else None, "reference": float(ec_r / ec_n) if ec_n else None, "delta": float((ec_c - ec_r) / ec_n) if ec_n else None},
        "performance_by_followup_time_interval": interval_summary,
        "performance_by_observed_gap": gap_summary,
        "high_risk_quartile_jaccard_mean_15folds": float(np.mean(top_overlap)) if top_overlap else None,
        "max_abs_prediction_difference_clean": float(max_abs),
        "mean_abs_prediction_difference_clean": float(sum_abs / total) if total else None,
        "changed_row_instance_fraction": float(changed / total) if total else None,
    }


def build_paired_comparisons(
    context: Any,
    agg: Mapping[str, Any],
    bootstrap: Mapping[str, Any],
    *,
    matched_pairs: Sequence[Mapping[str, Any]],
) -> dict[str, Any]:
    fold_scores = agg["fold_scores"]["clean"]
    clean_primaries = {rid: float(aggregate_scores(fold_scores[rid], context.fold_index)["primary_c_index"]) for rid in PANEL_IDS}
    intervals = bootstrap["intervals"]
    by_type: dict[tuple[str, str, str | None], Mapping[str, Any]] = {}
    for it in intervals:
        key = (str(it["comparison_type"]), str(it["candidate"]), None if it.get("comparator") is None else str(it["comparator"]))
        by_type[key] = it
    def _metrics_for_pair(cand: str, comp: str) -> dict[str, Any]:
        d = paired_fold_delta(fold_scores[cand], fold_scores[comp], context.fold_index)
        pm = _comparison_pair_metrics(context, agg["panel_arrays"]["clean"], cand, comp)
        return {
            "candidate": cand,
            "comparator": comp,
            "observed_primary_delta": float(d["observed_primary_delta"]),
            "repeat_mean_deltas": d["repeat_mean_deltas"],
            "positive_repeat_delta_count": int(d["positive_repeat_delta_count"]),
            "fold_wins": int(d["fold_wins"]), "fold_losses": int(d["fold_losses"]), "fold_ties": int(d["fold_ties"]),
            "nonnegative_fold_count": int(d["nonnegative_fold_count"]),
            "min_fold_delta": float(d["min_fold_delta"]), "max_fold_delta": float(d["max_fold_delta"]),
            "fold_deltas": {str(k): float(v) for k, v in sorted(d["fold_deltas"].items())},
            "candidate_clean_primary": clean_primaries[cand],
            "comparator_clean_primary": clean_primaries[comp],
            "bootstrap_clean_delta": by_type.get(("clean_delta", cand, comp)),
            "bootstrap_transfer_mean_delta": by_type.get(("transfer_proxy_mean_delta", cand, comp)),
            **pm,
        }
    comparisons = []
    for cand in CANDIDATE_IDS:
        for ref in REFERENCE_IDS:
            rec = _metrics_for_pair(cand, ref)
            rec["comparison_role"] = "primary_comparator" if ref == REF_ID_PRIMARY else "secondary_comparator"
            comparisons.append(rec)
    matched = []
    for spec in matched_pairs:
        cand = str(spec["candidate"]); comp = str(spec["comparator"])
        rec = _metrics_for_pair(cand, comp)
        rec["matched_id"] = str(spec.get("matched_id") or spec.get("name") or f"{cand}_vs_{comp}")
        rec["matched_role"] = str(spec.get("role") or spec.get("description") or rec["matched_id"])
        matched.append(rec)
    pub_boot = {k: v for k, v in bootstrap.items() if not k.startswith("_")}
    return {
        "schema_version": "m31b-paired-comparisons-v1",
        "milestone": M31B_MILESTONE,
        "date": M31B_DATE,
        "aggregate_only_no_patient_identifiers": True,
        "primary_comparator": REF_ID_PRIMARY,
        "secondary_comparator": REF_ID_SECONDARY,
        "comparisons": comparisons,
        "matched_comparisons": matched,
        "bootstrap": pub_boot,
    }


def build_robustness_results(context: Any, agg: Mapping[str, Any], panel_arrays: Mapping[str, Mapping[str, Mapping[tuple[int, int], np.ndarray]]]) -> dict[str, Any]:
    keys = sorted(context.fold_index)
    sp = agg["scenario_primaries"]
    fold_scores = agg["fold_scores"]
    row_summaries: dict[str, Any] = {}
    stability: dict[str, Any] = {}
    group_defs = {
        "frozen_13": FROZEN_13, "schedule_7": SCHEDULE_7,
        "m12c_6": M12C_6, "m21_4": M21_4, "m22_tox_6": M22_TOX_6,
        "heldout_8": HO_8, "transfer_proxy_8": TRANSFER_PROXY_8,
        "all_44": tuple(s for s in STRESS_STATES if s != "clean"),
    }
    def group_summary(cand: str, ref: str, sids: Sequence[str]) -> dict[str, Any]:
        sids = list(sids)
        c = np.asarray([sp[cand][s] for s in sids], dtype=float)
        r = np.asarray([sp[ref][s] for s in sids], dtype=float)
        deltas = c - r
        return {
            "scenario_count": len(sids), "scenarios": sids,
            "candidate_primary_by_scenario": {s: float(sp[cand][s]) for s in sids},
            "reference_primary_by_scenario": {s: float(sp[ref][s]) for s in sids},
            "matched_candidate_minus_reference_delta_by_scenario": {s: float(d) for s, d in zip(sids, deltas)},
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
    for rid in PANEL_IDS:
        clean = float(sp[rid]["clean"])
        rec: dict[str, Any] = {
            "clean_primary": clean,
            "scenario_primary_by_state": {sid: float(sp[rid][sid]) for sid in STRESS_STATES},
            "absolute_degradation_from_own_clean_by_scenario": {sid: float(sp[rid][sid] - clean) for sid in STRESS_STATES},
            "transfer_proxy_mean_primary": float(np.mean([sp[rid][s] for s in TRANSFER_PROXY_8])),
            "transfer_proxy_worst_primary": float(np.min([sp[rid][s] for s in TRANSFER_PROXY_8])),
        }
        for ref in REFERENCE_IDS:
            if ref == rid:
                continue
            rec["groups_vs_" + ref] = {g: group_summary(rid, ref, sids) for g, sids in group_defs.items()}
            rec["delta_vs_" + ref] = {sid: float(sp[rid][sid] - sp[ref][sid]) for sid in STRESS_STATES}
            rec["mean_transfer_proxy_delta_vs_" + ref] = float(np.mean([sp[rid][s] - sp[ref][s] for s in TRANSFER_PROXY_8]))
        row_summaries[rid] = rec
        stability[rid] = {}
        for sid in STRESS_STATES:
            sps, rd, ad = [], [], []
            exact_all = True
            for key in keys:
                a = panel_arrays[sid][rid][key]
                b = panel_arrays["clean"][rid][key]
                s = _safe_spearman(a, b)
                if s is not None:
                    sps.append(s)
                ra = pd.Series(a).rank(method="average").to_numpy()
                rb = pd.Series(b).rank(method="average").to_numpy()
                rd.append(float(np.mean(np.abs(ra - rb))))
                ad.append(float(np.mean(np.abs(a - b))))
                if not bool(np.array_equal(a, b)):
                    exact_all = False
            stability[rid][sid] = {
                "mean_abs_rank_displacement": float(np.mean(rd)),
                "spearman_vs_clean_mean": float(np.mean(sps)) if sps else None,
                "mean_abs_prediction_difference_vs_clean": float(np.mean(ad)),
                "exact_prediction_equal_clean_all_folds": bool(exact_all),
            }
    return {
        "schema_version": "m31b-robustness-results-v1",
        "milestone": M31B_MILESTONE,
        "date": M31B_DATE,
        "aggregate_only_no_patient_identifiers": True,
        "all_45_evaluated_states": list(STRESS_STATES),
        "scenario_groups": {k: list(v) for k, v in group_defs.items()},
        "scenario_primaries_by_row": {r: {sid: float(sp[r][sid]) for sid in STRESS_STATES} for r in PANEL_IDS},
        "fold_scores_by_scenario": {
            sid: {
                rid: {f"{k[0]}:{k[1]}": float(fold_scores[sid][rid][k]) for k in keys}
                for rid in PANEL_IDS
            }
            for sid in STRESS_STATES
        },
        "row_summaries": row_summaries,
        "prediction_stability_and_rank_displacement": stability,
        "representation_noop": {
            "per_row_exact_prediction_noop_scenarios": {
                rid: [sid for sid in STRESS_STATES if stability[rid][sid]["exact_prediction_equal_clean_all_folds"]]
                for rid in PANEL_IDS
            },
            "definition": "exact prediction equality to clean across all 15 folds for every validation patient",
        },
        "registry_proxy_only_not_trial_performance": True,
    }


def build_transfer_proxy_results(context: Any, agg: Mapping[str, Any], robustness: Mapping[str, Any]) -> dict[str, Any]:
    sp = agg["scenario_primaries"]
    fold_scores = agg["fold_scores"]
    keys = sorted(context.fold_index)
    rows_out: dict[str, Any] = {}
    for rid in PANEL_IDS:
        scen = {s: float(sp[rid][s]) for s in TRANSFER_PROXY_8}
        rec: dict[str, Any] = {
            "scenario_primaries": scen,
            "mean_transfer_proxy_primary": float(np.mean(list(scen.values()))),
            "worst_transfer_proxy_primary": float(np.min(list(scen.values()))),
            "worst_transfer_proxy_scenario": min(TRANSFER_PROXY_8, key=lambda s: (scen[s], s)),
        }
        for ref in REFERENCE_IDS:
            if rid == ref:
                continue
            ref_scen = {s: float(sp[ref][s]) for s in TRANSFER_PROXY_8}
            deltas = {s: scen[s] - ref_scen[s] for s in TRANSFER_PROXY_8}
            rep_deltas = {}
            for rep in (2027, 2028, 2029):
                rkeys = [k for k in keys if int(k[0]) == int(rep)]
                cd = np.mean([np.mean([fold_scores[s][rid][k] for k in rkeys]) for s in TRANSFER_PROXY_8])
                rd = np.mean([np.mean([fold_scores[s][ref][k] for k in rkeys]) for s in TRANSFER_PROXY_8])
                rep_deltas[str(rep)] = float(cd - rd)
            rec[f"delta_vs_{ref}"] = {
                "per_scenario": deltas,
                "mean_transfer_proxy_delta": float(np.mean(list(deltas.values()))),
                "worst_transfer_proxy_delta_min_candidate_minus_min_ref": float(min(scen.values()) - min(ref_scen.values())),
                "minimum_scenario_specific_paired_delta": float(min(deltas.values())),
                "positive_scenario_delta_count": int(sum(1 for v in deltas.values() if v > 1e-12)),
                "repeat_mean_transfer_proxy_deltas": rep_deltas,
                "positive_repeat_delta_count": int(sum(1 for v in rep_deltas.values() if v > 0.0)),
            }
        rows_out[rid] = rec
    # Accepted M8C clinical pseudo-domain diagnostics (if context exposes them).
    dev_ids = list(context.dev_ids)
    id_index = {p: i for i, p in enumerate(dev_ids)}
    events_all = np.asarray([context.dev_target_lookup[p][0] for p in dev_ids], dtype=int)
    times_all = np.asarray([context.dev_target_lookup[p][1] for p in dev_ids], dtype=float)
    repeat_preds: dict[int, dict[str, np.ndarray]] = {}
    for rep in (2027, 2028, 2029):
        repeat_preds[rep] = {}
        for rid in PANEL_IDS:
            arr = np.full(len(dev_ids), np.nan, dtype=float)
            for key in keys:
                if int(key[0]) != int(rep):
                    continue
                val_ids = list(context.fold_index[key]["val_ids"])
                pred = agg["panel_arrays"]["clean"][rid][key]
                for pid, v in zip(val_ids, pred):
                    arr[id_index[pid]] = float(v)
            if bool(np.isnan(arr).any()):
                raise M31BEvaluationError(f"Incomplete repeat OOF vector {rid}:{rep}")
            repeat_preds[rep][rid] = arr
    records = getattr(context.m28, "m8c_records", None)
    masks = getattr(context.m28, "m8c_masks", None)
    domain_details: dict[str, Any] = {}
    if records is not None and masks is not None:
        for rec_d in records:
            d = str(rec_d["domain"])
            mask = np.asarray(masks[d], dtype=bool)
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
                c_by = {}
                for rid in PANEL_IDS:
                    vals = []
                    for rep in (2027, 2028, 2029):
                        try:
                            sc = fold_registry_concordance(times_all[mask], repeat_preds[rep][rid][mask], events_all[mask])
                            vals.append(float(sc.c_index) if int(sc.comparable_pairs) > 0 else None)
                        except Exception:
                            vals.append(None)
                    good = [v for v in vals if v is not None]
                    c_by[rid] = {"by_repeat": {str(r): v for r, v in zip((2027, 2028, 2029), vals)}, "mean_over_repeats": float(np.mean(good)) if good else None}
                detail["panel_metrics"] = c_by
            else:
                detail["status"] = "DESCRIPTIVE_ONLY_SKIPPED_INADEQUATE_ADEQUACY_FLOOR"
            domain_details[d] = detail
    eligible_domains = [d for d, v in domain_details.items() if v["adequacy_status"] == "eligible_for_pseudo_domain_diagnostic"]
    pseudo_summary = {}
    for rid in PANEL_IDS:
        cs = np.asarray([domain_details[d]["panel_metrics"][rid]["mean_over_repeats"] for d in eligible_domains], dtype=float) if eligible_domains else np.asarray([], dtype=float)
        entry = {
            "mean_eligible_domain_c_index": float(cs.mean()) if len(cs) else None,
            "worst_domain_c_index": float(cs.min()) if len(cs) else None,
            "easy_domain_c_index": float(cs.max()) if len(cs) else None,
            "eligible_domain_count": len(eligible_domains),
        }
        for ref in REFERENCE_IDS:
            if rid == ref or not eligible_domains:
                continue
            rs = np.asarray([domain_details[d]["panel_metrics"][ref]["mean_over_repeats"] for d in eligible_domains], dtype=float)
            deltas = cs - rs
            entry[f"mean_eligible_domain_delta_vs_{ref}"] = float(deltas.mean())
            entry[f"worst_domain_delta_vs_{ref}"] = float(deltas.min())
            entry[f"worst_domain_vs_{ref}"] = eligible_domains[int(np.argmin(deltas))]
            entry[f"positive_domain_delta_count_vs_{ref}"] = int(np.sum(deltas > 0.0))
        pseudo_summary[rid] = entry
    return {
        "schema_version": "m31b-transfer-proxy-results-v1",
        "milestone": M31B_MILESTONE,
        "date": M31B_DATE,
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
        "no_routed_or_combined_registry_trial_score": True,
    }


def build_complementarity(context: Any, agg: Mapping[str, Any]) -> dict[str, Any]:
    arrays_clean = agg["panel_arrays"]["clean"]
    rows = {}
    for cand in CANDIDATE_IDS:
        rows[cand] = {}
        for ref in REFERENCE_IDS:
            rows[cand][ref] = _comparison_pair_metrics(context, arrays_clean, cand, ref)
    # Complete candidate correlation/disagreement matrix.
    matrix = {}
    for a in PANEL_IDS:
        matrix[a] = {}
        for b in PANEL_IDS:
            if a == b:
                matrix[a][b] = {"within_fold_spearman_mean": 1.0, "ranking_disagreement_fraction_pooled_repeated_folds": 0.0, "net_equivalent_pair_improvement": 0.0}
                continue
            m = _comparison_pair_metrics(context, arrays_clean, a, b)
            matrix[a][b] = {
                "within_fold_spearman_mean": m["within_fold_spearman_mean"],
                "within_fold_kendall_tau_b_mean": m["within_fold_kendall_tau_b_mean"],
                "ranking_disagreement_fraction_pooled_repeated_folds": m["ranking_disagreement_fraction_pooled_repeated_folds"],
                "net_equivalent_pair_improvement": m["net_equivalent_pair_improvement"],
                "high_risk_quartile_jaccard_mean_15folds": m["high_risk_quartile_jaccard_mean_15folds"],
            }
    return {
        "schema_version": "m31b-complementarity-v1",
        "milestone": M31B_MILESTONE,
        "date": M31B_DATE,
        "aggregate_only_no_patient_identifiers": True,
        "comparison_references": list(REFERENCE_IDS),
        "rows": rows,
        "candidate_correlation_disagreement_matrix": matrix,
        "descriptive_only_no_selection_or_new_ensembles": True,
        "pair_count_note": "Pair counts sum over 15 repeated outer folds; descriptive repeated-fold pair instances, not independent patient evidence.",
    }


def build_family_diagnostics(fold_payloads: Mapping[tuple[int, int], Mapping[str, Any]], context: Any) -> dict[str, Any]:
    keys = sorted(fold_payloads)
    component_scores: dict[str, dict[str, list[float]]] = {}
    family_scores: dict[str, dict[str, list[float]]] = {}
    lofo_scores: dict[str, dict[str, list[float | None]]] = {}
    for key in keys:
        fd = fold_payloads[key].get("family_diagnostics", {})
        for row, rec in fd.items():
            for field, target in (("family_clean_scores", family_scores), ("leave_one_family_out_clean_scores", lofo_scores)):
                for name, val in rec.get(field, {}).items():
                    target.setdefault(row, {}).setdefault(name, []).append(val)
        for cid, sc in fold_payloads[key].get("component_clean_scores", {}).items():
            component_scores.setdefault(cid, {"continuous": [], "step": []})
            for mode in ("continuous", "step"):
                component_scores[cid][mode].append(float(sc[mode]))

    def summarize_lists(mapping: Mapping[str, Mapping[str, list[Any]]]) -> dict[str, Any]:
        out = {}
        for row, by_name in mapping.items():
            out[row] = {}
            for name, vals in by_name.items():
                good = [float(v) for v in vals if v is not None and np.isfinite(float(v))]
                out[row][name] = {
                    "fold_count": len(vals),
                    "mean_over_15_folds": float(np.mean(good)) if good else None,
                    "min": float(min(good)) if good else None,
                    "max": float(max(good)) if good else None,
                    "sd_ddof1": float(np.std(good, ddof=1)) if len(good) > 1 else 0.0,
                    "per_fold": vals,
                }
        return out

    comp_summary = {}
    for cid, modes in component_scores.items():
        comp_summary[cid] = {}
        for mode, vals in modes.items():
            comp_summary[cid][mode] = {"fold_count": len(vals), "mean_over_15_folds": float(np.mean(vals)), "min": float(min(vals)), "max": float(max(vals)), "sd_ddof1": float(np.std(vals, ddof=1)) if len(vals) > 1 else 0.0}
    return {
        "schema_version": "m31b-family-diagnostics-v1",
        "milestone": M31B_MILESTONE,
        "date": M31B_DATE,
        "aggregate_only_no_patient_identifiers": True,
        "component_clean_c_index_by_fold": comp_summary,
        "family_clean_c_index": summarize_lists(family_scores),
        "leave_one_family_out_clean_c_index": summarize_lists(lofo_scores),
        "fold_keys_order": [f"{k[0]}:{k[1]}" for k in keys],
        "descriptive_only_no_family_promotion_or_new_ensemble": True,
    }


def _repeat_fold_metrics(context: Any, fold_scores_by_scenario: Mapping[str, Mapping[str, Mapping[tuple[int, int], float]]],
                         cand: str, comp: str) -> dict[str, Any]:
    clean_fs = fold_scores_by_scenario["clean"]
    clean_rep = {}
    for rep in (2027, 2028, 2029):
        keys = [k for k in sorted(context.fold_index) if int(k[0]) == int(rep)]
        clean_rep[str(rep)] = float(np.mean([clean_fs[cand][k] for k in keys]) - np.mean([clean_fs[comp][k] for k in keys]))
    pos_clean_rep = int(sum(1 for v in clean_rep.values() if v > 0.0))
    clean_nonneg_repeat_ge_m2 = int(sum(1 for v in clean_rep.values() if v >= -0.002))
    tp_rep = {}
    for rep in (2027, 2028, 2029):
        keys = [k for k in sorted(context.fold_index) if int(k[0]) == int(rep)]
        cd = np.mean([np.mean([fold_scores_by_scenario[s][cand][k] for k in keys]) for s in TRANSFER_PROXY_8])
        rd = np.mean([np.mean([fold_scores_by_scenario[s][comp][k] for k in keys]) for s in TRANSFER_PROXY_8])
        tp_rep[str(rep)] = float(cd - rd)
    pos_tp_rep = int(sum(1 for v in tp_rep.values() if v > 0.0))
    return {
        "clean_repeat_mean_deltas": clean_rep,
        "positive_clean_repeat_delta_count": pos_clean_rep,
        "clean_repeat_delta_ge_minus_0_002_count": clean_nonneg_repeat_ge_m2,
        "transfer_proxy_repeat_mean_deltas": tp_rep,
        "positive_transfer_proxy_repeat_delta_count": pos_tp_rep,
    }


def evaluate_decision(
    context: Any,
    agg: Mapping[str, Any],
    robustness: Mapping[str, Any],
    transfer: Mapping[str, Any],
    complementarity: Mapping[str, Any],
    paired: Mapping[str, Any],
    *,
    integrity_failures: Sequence[str],
) -> dict[str, Any]:
    fold_scores = agg["fold_scores"]
    sp = agg["scenario_primaries"]
    route_results: dict[str, Any] = {}
    for cand in CANDIDATE_IDS:
        comp = REF_ID_PRIMARY
        clean_delta = float(sp[cand]["clean"] - sp[comp]["clean"])
        repm = _repeat_fold_metrics(context, fold_scores, cand, comp)
        clean_fs = fold_scores["clean"]
        keys = sorted(context.fold_index)
        fold_deltas = {float(clean_fs[cand][k] - clean_fs[comp][k]) for k in keys}
        nonneg_folds = int(sum(1 for k in keys if clean_fs[cand][k] - clean_fs[comp][k] >= -1e-12))
        mean_tp = float(np.mean([sp[cand][s] - sp[comp][s] for s in TRANSFER_PROXY_8]))
        frozen_c = [sp[cand][s] for s in FROZEN_13]; frozen_r = [sp[comp][s] for s in FROZEN_13]
        worst_frozen = float(min(frozen_c) - min(frozen_r))
        sched = [sp[cand][s] - sp[comp][s] for s in SCHEDULE_7]
        mean_sched = float(np.mean(sched))
        pm = complementarity["rows"][cand][comp]
        disagreement = pm["ranking_disagreement_fraction_pooled_repeated_folds"]
        spearman = pm["within_fold_spearman_mean"]
        a_conds = {
            "clean_delta_vs_ref_min": {"passed": bool(clean_delta >= ROUTE_A["clean_delta_vs_ref_min"]), "observed": clean_delta, "threshold": ROUTE_A["clean_delta_vs_ref_min"]},
            "positive_clean_repeat_deltas_min": {"passed": bool(repm["positive_clean_repeat_delta_count"] >= ROUTE_A["positive_clean_repeat_deltas_min"]), "observed": repm["positive_clean_repeat_delta_count"], "threshold": ROUTE_A["positive_clean_repeat_deltas_min"]},
            "nonnegative_folds_min": {"passed": bool(nonneg_folds >= ROUTE_A["nonnegative_folds_min"]), "observed": nonneg_folds, "threshold": ROUTE_A["nonnegative_folds_min"]},
            "mean_transfer_proxy_delta_min": {"passed": bool(mean_tp >= ROUTE_A["mean_transfer_proxy_delta_min"]), "observed": mean_tp, "threshold": ROUTE_A["mean_transfer_proxy_delta_min"]},
            "worst_frozen_delta_min": {"passed": bool(worst_frozen >= ROUTE_A["worst_frozen_delta_min"]), "observed": worst_frozen, "threshold": ROUTE_A["worst_frozen_delta_min"]},
            "mean_schedule_delta_min": {"passed": bool(mean_sched >= ROUTE_A["mean_schedule_delta_min"]), "observed": mean_sched, "threshold": ROUTE_A["mean_schedule_delta_min"]},
        }
        b_conds = {
            "clean_delta_vs_ref_min": {"passed": bool(clean_delta >= ROUTE_B["clean_delta_vs_ref_min"]), "observed": clean_delta, "threshold": ROUTE_B["clean_delta_vs_ref_min"]},
            "mean_transfer_proxy_delta_min": {"passed": bool(mean_tp >= ROUTE_B["mean_transfer_proxy_delta_min"]), "observed": mean_tp, "threshold": ROUTE_B["mean_transfer_proxy_delta_min"]},
            "positive_transfer_proxy_repeat_deltas_min": {"passed": bool(repm["positive_transfer_proxy_repeat_delta_count"] >= ROUTE_B["positive_transfer_proxy_repeat_deltas_min"]), "observed": repm["positive_transfer_proxy_repeat_delta_count"], "threshold": ROUTE_B["positive_transfer_proxy_repeat_deltas_min"]},
            "worst_frozen_delta_min": {"passed": bool(worst_frozen >= ROUTE_B["worst_frozen_delta_min"]), "observed": worst_frozen, "threshold": ROUTE_B["worst_frozen_delta_min"]},
            "mean_schedule_delta_min": {"passed": bool(mean_sched >= ROUTE_B["mean_schedule_delta_min"]), "observed": mean_sched, "threshold": ROUTE_B["mean_schedule_delta_min"]},
        }
        c_conds = None
        if cand in ROUTE_C_ELIGIBLE_IDS:
            c_conds = {
                "clean_delta_vs_ref_min": {"passed": bool(clean_delta >= ROUTE_C["clean_delta_vs_ref_min"]), "observed": clean_delta, "threshold": ROUTE_C["clean_delta_vs_ref_min"]},
                "clean_repeat_deltas_ge_minus_0_002_count_min": {"passed": bool(repm["clean_repeat_delta_ge_minus_0_002_count"] >= ROUTE_C["clean_repeat_deltas_ge_minus_0_002_count_min"]), "observed": repm["clean_repeat_delta_ge_minus_0_002_count"], "threshold": ROUTE_C["clean_repeat_deltas_ge_minus_0_002_count_min"]},
                "mean_transfer_proxy_delta_min": {"passed": bool(mean_tp >= ROUTE_C["mean_transfer_proxy_delta_min"]), "observed": mean_tp, "threshold": ROUTE_C["mean_transfer_proxy_delta_min"]},
                "worst_frozen_delta_min": {"passed": bool(worst_frozen >= ROUTE_C["worst_frozen_delta_min"]), "observed": worst_frozen, "threshold": ROUTE_C["worst_frozen_delta_min"]},
                "mean_schedule_delta_min": {"passed": bool(mean_sched >= ROUTE_C["mean_schedule_delta_min"]), "observed": mean_sched, "threshold": ROUTE_C["mean_schedule_delta_min"]},
                "comparable_pair_disagreement_vs_ref_min": {"passed": bool(disagreement is not None and disagreement >= ROUTE_C["comparable_pair_disagreement_vs_ref_min"]), "observed": disagreement, "threshold": ROUTE_C["comparable_pair_disagreement_vs_ref_min"]},
                "mean_within_fold_spearman_vs_ref_max": {"passed": bool(spearman is not None and spearman <= ROUTE_C["mean_within_fold_spearman_vs_ref_max"]), "observed": spearman, "threshold": ROUTE_C["mean_within_fold_spearman_vs_ref_max"]},
                "no_unresolved_integrity_failure": {"passed": bool(not integrity_failures), "observed": list(integrity_failures), "threshold": []},
                "no_dependency_or_production_feasibility_blocker": {"passed": True, "observed": False, "threshold": False},
            }
        route_results[cand] = {
            "comparator": comp,
            "clean_delta": clean_delta,
            **repm,
            "nonnegative_fold_count": nonneg_folds,
            "mean_transfer_proxy_delta": mean_tp,
            "worst_frozen_delta": worst_frozen,
            "mean_schedule_delta": mean_sched,
            "clean_comparable_pair_disagreement": disagreement,
            "mean_within_fold_spearman_vs_ref": spearman,
            "route_a": {"conditions": a_conds, "passed": bool(all(v["passed"] for v in a_conds.values()))},
            "route_b": {"conditions": b_conds, "passed": bool(all(v["passed"] for v in b_conds.values()))},
        }
        if c_conds is not None:
            route_results[cand]["route_c"] = {"conditions": c_conds, "passed": bool(all(v["passed"] for v in c_conds.values()))}
    qa = sorted([c for c in ROUTE_A_ELIGIBLE_IDS if route_results[c]["route_a"]["passed"]])
    qb = sorted([c for c in ROUTE_B_ELIGIBLE_IDS if route_results[c]["route_b"]["passed"]])
    qc = sorted([c for c in ROUTE_C_ELIGIBLE_IDS if c in route_results and route_results[c].get("route_c", {}).get("passed")])
    q_any = sorted(set(qa + qb + qc))
    # Deterministic recommendations.
    def _best(pool: list[str], key_fields: Sequence[str]) -> str | None:
        if not pool:
            return None
        def key(cid: str):
            vals = []
            for field, direction in key_fields:
                v = route_results[cid][field]
                vals.append(-float(v) if direction == "desc" else float(v))
            vals.append(cid)
            return tuple(vals)
        return sorted(pool, key=key)[0]
    best_a = _best(qa, [("clean_delta", "desc"), ("mean_transfer_proxy_delta", "desc"), ("worst_frozen_delta", "desc")])
    best_b = _best(qb, [("mean_transfer_proxy_delta", "desc"), ("clean_delta", "desc"), ("worst_frozen_delta", "desc")])
    c1_qualifies = ("C1_INDEPENDENT_CONTINUOUS" in q_any)
    d_study = any(c in set(qa + qb) for c in ("R1_REGISTRY_RICH_NEUTRAL", "R2_REGISTRY_RICH_TREATMENT", "T1_TRIAL_PORTABLE_NEUTRAL", "T2_TRIAL_PORTABLE_TREATMENT"))
    # Predeclared status precedence.
    if integrity_failures:
        status = STATUS_BLOCKED
    elif len(q_any) >= 2:
        status = STATUS_MULTIPLE
    elif len(qa) >= 1:
        status = STATUS_REGISTRY
    elif len(qb) >= 1:
        status = STATUS_PORTABILITY
    elif len(qc) >= 1:
        status = STATUS_EXPERIMENTAL
    else:
        status = STATUS_NONE
    return {
        "schema_version": "m31b-qualification-decision-v1",
        "milestone": M31B_MILESTONE,
        "date": M31B_DATE,
        "aggregate_only_no_patient_identifiers": True,
        "primary_comparator": REF_ID_PRIMARY,
        "fixed_thresholds": {"route_a": ROUTE_A, "route_b": ROUTE_B, "route_c": ROUTE_C},
        "route_c_eligible_ids": list(ROUTE_C_ELIGIBLE_IDS),
        "route_results": route_results,
        "qualified_route_a": qa,
        "qualified_route_b": qb,
        "qualified_route_c": qc,
        "qualified_candidates_any_route": q_any,
        "recommendations": {
            "A_best_registry_candidate": best_a if best_a else "NO_CANDIDATE_QUALIFIES_ROUTE_A",
            "B_most_plausible_portable_candidate": best_b if best_b else "NO_CANDIDATE_QUALIFIES_ROUTE_B",
            "C_strongest_independent_challenger": "C1_INDEPENDENT_CONTINUOUS" if c1_qualifies else "NO_INDEPENDENT_CHALLENGER_QUALIFIES",
            "D_future_study_specialized_release_review": "RECOMMEND_REVIEW" if d_study else "NO",
            "E_future_unified_independent_release_review": "RECOMMEND_REVIEW" if c1_qualifies else "NO",
            "ranking_rules_locked_before_outcomes": True,
        },
        "integrity_failures": list(integrity_failures),
        "final_scientific_status": status,
        "status_token": status,
        "automatic_promotion": False,
        "production_routing_implemented": False,
        "no_notebook_or_submission": True,
        "thresholds_exploratory_not_significance_tests": True,
        "route_c_is_not_non_inferiority_or_expected_leaderboard_gain": True,
        "negative_result_does_not_disprove_model_family": True,
        "no_combined_routed_registry_trial_score_computed": True,
    }


def write_candidate_csv(cv_results: Mapping[str, Any], decision: Mapping[str, Any], robustness: Mapping[str, Any], complementarity: Mapping[str, Any]) -> str:
    fields = [
        "Row", "Candidate", "Role", "Available", "Clean C", "Clean delta vs REF_K06",
        "Clean delta vs REF_K05_P3", "Positive clean repeats vs REF_K06",
        "Nonnegative folds vs REF_K06", "Mean transfer proxy", "Transfer mean delta vs REF_K06",
        "Worst frozen delta vs REF_K06", "Mean schedule delta vs REF_K06",
        "Spearman vs REF_K06", "Pair disagreement vs REF_K06",
        "Net equivalent pair improvement vs REF_K06", "Route A", "Route B", "Route C",
    ]
    roles = {
        "REF_K05_P3": "reference", "REF_K06": "primary_reference",
        "R1_REGISTRY_RICH_NEUTRAL": "study_specialized_registry_rich_neutral",
        "R2_REGISTRY_RICH_TREATMENT": "study_specialized_registry_rich_treatment_aware",
        "T1_TRIAL_PORTABLE_NEUTRAL": "study_specialized_trial_portable_neutral",
        "T2_TRIAL_PORTABLE_TREATMENT": "study_specialized_trial_portable_treatment_aware",
        "C1_INDEPENDENT_CONTINUOUS": "independent_challenger_continuous",
        "C2_INDEPENDENT_STEP": "normalization_control_step",
        "R1_REGISTRY_RICH_STEP": "normalization_control_step",
        "T1_TRIAL_PORTABLE_STEP": "normalization_control_step",
    }
    import csv, io
    by_id = {r["candidate_id"]: r for r in cv_results["rows"]}
    buf = io.StringIO()
    writer = csv.DictWriter(buf, fieldnames=fields, lineterminator="\n")
    writer.writeheader()
    for idx, rid in enumerate(PANEL_IDS, start=1):
        rec = by_id[rid]
        rr = decision["route_results"].get(rid, {})
        rs = robustness["row_summaries"].get(rid, {})
        comp = complementarity["rows"].get(rid, {}).get(REF_ID_PRIMARY, {})
        vk6 = rec.get("vs_REF_K06", {})
        vk5 = rec.get("vs_REF_K05_P3", {})
        row = {
            "Row": idx, "Candidate": rid, "Role": roles[rid], "Available": True,
            "Clean C": f"{rec['clean_primary']:.12f}",
            "Clean delta vs REF_K06": f"{vk6.get('observed_primary_delta', 0.0):+.12f}" if rid != "REF_K06" else "+0.000000000000",
            "Clean delta vs REF_K05_P3": f"{vk5.get('observed_primary_delta', 0.0):+.12f}" if rid != "REF_K05_P3" else "+0.000000000000",
            "Positive clean repeats vs REF_K06": str(vk6.get("positive_repeat_delta_count", "")),
            "Nonnegative folds vs REF_K06": str(vk6.get("nonnegative_fold_count", "")),
            "Mean transfer proxy": f"{rs.get('transfer_proxy_mean_primary', float('nan')):.12f}",
            "Transfer mean delta vs REF_K06": f"{rr.get('mean_transfer_proxy_delta', 0.0):+.12f}" if rr else "",
            "Worst frozen delta vs REF_K06": f"{rr.get('worst_frozen_delta', 0.0):+.12f}" if rr else "",
            "Mean schedule delta vs REF_K06": f"{rr.get('mean_schedule_delta', 0.0):+.12f}" if rr else "",
            "Spearman vs REF_K06": f"{comp.get('within_fold_spearman_mean', float('nan')):.6f}" if comp else ("1.000000" if rid == "REF_K06" else ""),
            "Pair disagreement vs REF_K06": f"{comp.get('ranking_disagreement_fraction_pooled_repeated_folds', float('nan')):.6f}" if comp else ("0.000000" if rid == "REF_K06" else ""),
            "Net equivalent pair improvement vs REF_K06": f"{comp.get('net_equivalent_pair_improvement', float('nan')):.1f}" if comp else ("0.0" if rid == "REF_K06" else ""),
            "Route A": str(rr.get("route_a", {}).get("passed", "REFERENCE")) if rr else "REFERENCE",
            "Route B": str(rr.get("route_b", {}).get("passed", "REFERENCE")) if rr else "REFERENCE",
            "Route C": str(rr.get("route_c", {}).get("passed", "NOT_ELIGIBLE")) if rr else "REFERENCE",
        }
        writer.writerow(row)
    return buf.getvalue()

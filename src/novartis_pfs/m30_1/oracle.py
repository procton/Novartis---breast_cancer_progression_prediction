"""Independent numerical oracle for M30.1 scenario-specific statistics and bootstrap."""

from __future__ import annotations

import hashlib
import math
from typing import Any, Mapping, Sequence

import numpy as np

from .config import (
    BOOTSTRAP_CHUNK_SIZE,
    BOOTSTRAP_REPLICATES,
    BOOTSTRAP_SEED,
    ENSEMBLE_DEFINITION,
    FROZEN_13,
    PANEL_IDS,
    REFERENCE_IDS,
    REF_ID_PRIMARY,
    REF_ID_SECONDARY,
    ROUTE_A,
    ROUTE_B,
    ROUTE_C,
    ROUTE_C_ELIGIBLE_IDS,
    SCHEDULE_7,
    STRESS_STATES,
    TRANSFER_PROXY_8,
)
from .scenario import M301ScenarioError


class M301OracleError(RuntimeError):
    """Independent oracle calculation or cross-check failure."""


def independent_admissible_pairs(events: Sequence[int], times: Sequence[float]) -> tuple[np.ndarray, np.ndarray]:
    """Independent Harrell admissible pair enumeration (vectorized, no M30/metric imports)."""
    e = np.asarray(events, dtype=int)
    t = np.asarray(times, dtype=float)
    if e.ndim != 1 or t.ndim != 1 or len(e) != len(t):
        raise M301OracleError("Outcome arrays malformed")
    if not bool(np.isfinite(t).all()):
        raise M301OracleError("Non-finite outcome time")
    if not bool(((e == 0) | (e == 1)).all()):
        raise M301OracleError("Non-binary event indicator")
    event_a = e == 1
    event_b = e == 1
    admissible = (
        event_a[:, None]
        & (
            (event_b[None, :] & (t[None, :] > t[:, None]))
            | ((~event_b[None, :]) & (t[None, :] >= t[:, None]))
        )
    )
    np.fill_diagonal(admissible, False)
    a_idx, b_idx = np.nonzero(admissible)
    return a_idx.astype(int), b_idx.astype(int)


def independent_fold_concordance(
    events: Sequence[int],
    times: Sequence[float],
    prediction: Sequence[float],
) -> tuple[float, int]:
    """Independently compute Harrell C-index and comparable pair count."""
    pred = np.asarray(prediction, dtype=float).reshape(-1)
    e = np.asarray(events, dtype=int).reshape(-1)
    t = np.asarray(times, dtype=float).reshape(-1)
    if len(pred) != len(e) or len(pred) != len(t) or len(pred) == 0:
        raise M301OracleError("Concordance input lengths mismatch")
    if not bool(np.isfinite(pred).all()):
        raise M301OracleError("Non-finite prediction")
    a, b = independent_admissible_pairs(e, t)
    if len(a) == 0:
        raise M301OracleError("No comparable pairs in fold")
    diff = pred[a] - pred[b]
    units = (diff > 0.0).astype(float) + 0.5 * (diff == 0.0).astype(float)
    return float(units.sum() / len(a)), int(len(a))


def independent_fold_scores(
    context: Any,
    arrays: Mapping[str, Mapping[tuple[int, int], np.ndarray]],
    *,
    scenario_id: str = "clean",
) -> dict[str, dict[tuple[int, int], float]]:
    keys = sorted(context.fold_index)
    out: dict[str, dict[tuple[int, int], float]] = {}
    for rid in PANEL_IDS:
        if rid not in arrays:
            raise M301OracleError(f"Missing candidate row {rid} in scenario {scenario_id}")
        out[rid] = {}
        for key in keys:
            meta = context.fold_index[key]
            val_ids = list(meta["val_ids"])
            pred = np.asarray(arrays[rid][key], dtype=float)
            if len(pred) != len(val_ids):
                raise M301OracleError(f"Row alignment mismatch {scenario_id}:{rid}:{key}")
            events = np.asarray([context.dev_target_lookup[p][0] for p in val_ids], dtype=int)
            times = np.asarray([context.dev_target_lookup[p][1] for p in val_ids], dtype=float)
            cval, npairs = independent_fold_concordance(events, times, pred)
            exp = meta["expected"]
            if npairs != int(exp["comparable_pairs"]):
                raise M301OracleError(f"Independent pair count mismatch {scenario_id}:{rid}:{key}")
            out[rid][key] = cval
    return out


def independent_repeat_primary(
    fold_scores: Mapping[tuple[int, int], float],
    fold_index: Mapping[tuple[int, int], Any],
) -> float:
    reps = sorted({int(k[0]) for k in fold_index})
    rep_means = []
    for rep in reps:
        keys = sorted(k for k in fold_index if int(k[0]) == int(rep))
        if not keys:
            raise M301OracleError("Empty repeat in fold index")
        rep_means.append(float(np.mean([float(fold_scores[k]) for k in keys])))
    return float(np.mean(rep_means))


def independent_scenario_primaries(
    context: Any,
    arrays_by_scenario: Mapping[str, Mapping[str, Mapping[tuple[int, int], np.ndarray]]],
    scenario_ids: Sequence[str],
) -> dict[str, dict[str, float]]:
    """Return scenario_id -> row -> repeat-averaged primary C-index."""
    out: dict[str, dict[str, float]] = {}
    for sid in scenario_ids:
        fs = independent_fold_scores(context, arrays_by_scenario[sid], scenario_id=sid)
        out[sid] = {rid: independent_repeat_primary(fs[rid], context.fold_index) for rid in PANEL_IDS}
    return out


def transfer_mean_independent(primaries: Mapping[str, float]) -> float:
    return float(np.mean([float(primaries[s]) for s in TRANSFER_PROXY_8]))


def independent_bootstrap_weights(
    patient_ids: Sequence[str],
    strata: Sequence[str],
    *,
    n_resamples: int = BOOTSTRAP_REPLICATES,
    seed: int = BOOTSTRAP_SEED,
) -> tuple[list[str], np.ndarray]:
    """Independent Stratified patient bootstrap implementation (does not import build_bootstrap_weights)."""
    ids = [str(x) for x in patient_ids]
    st = [str(x) for x in strata]
    if len(ids) != len(st) or len(set(ids)) != len(ids) or not ids:
        raise M301OracleError("Bootstrap patient/strata malformed")
    if n_resamples <= 0:
        raise M301OracleError("Bootstrap replicates must be positive")
    order = sorted(range(len(ids)), key=lambda i: ids[i])
    sorted_ids = [ids[i] for i in order]
    sorted_strata = [st[i] for i in order]
    rng = np.random.default_rng(int(seed))
    weights = np.zeros((int(n_resamples), len(sorted_ids)), dtype=np.int32)
    for stratum in sorted(set(sorted_strata)):
        idx = np.asarray([i for i, s in enumerate(sorted_strata) if s == stratum], dtype=int)
        size = len(idx)
        for b in range(int(n_resamples)):
            draws = rng.integers(0, size, size=size)
            weights[b, idx] += np.bincount(draws, minlength=size).astype(np.int32)
    return sorted_ids, weights


def _summary(values: np.ndarray, observed: float, requested: int) -> dict[str, Any]:
    vals = np.asarray(values, dtype=float)
    return {
        "observed": float(observed),
        "bootstrap_mean": float(np.mean(vals)),
        "bootstrap_sd": float(np.std(vals, ddof=1)),
        "bootstrap_ci_95_low": float(np.percentile(vals, 2.5)),
        "bootstrap_ci_95_high": float(np.percentile(vals, 97.5)),
        "bootstrap_probability_positive_not_posterior": float(np.mean(vals > 0.0)),
        "valid_replicates": int(len(vals)),
        "invalid_or_skipped_replicates": int(requested - len(vals)),
        "requested_replicates": int(requested),
    }


def independent_bootstrap(
    context: Any,
    arrays_by_scenario: Mapping[str, Mapping[str, Mapping[tuple[int, int], np.ndarray]]],
    scenario_primaries: Mapping[str, Mapping[str, float]],
    *,
    replicates: int = BOOTSTRAP_REPLICATES,
    seed: int = BOOTSTRAP_SEED,
) -> dict[str, Any]:
    """Independent full paired patient-level bootstrap for M30.1 intervals."""
    keys = sorted(context.fold_index)
    rows = list(PANEL_IDS)
    cols: list[tuple[str, str, str]] = [("clean", rid, "clean") for rid in rows]
    for sid in TRANSFER_PROXY_8:
        for rid in rows:
            cols.append(("transfer", rid, sid))
    col_index = {c: i for i, c in enumerate(cols)}
    n_cols = len(cols)
    sorted_ids, weights = independent_bootstrap_weights(
        context.dev_ids, context.dev_target_strata, n_resamples=replicates, seed=seed
    )
    id_to_index = {pid: i for i, pid in enumerate(sorted_ids)}
    fold_c = np.full((replicates, len(keys), n_cols), np.nan, dtype=float)
    valid_mask = np.ones(replicates, dtype=bool)
    denom_zero = 0
    for fi, key in enumerate(keys):
        meta = context.fold_index[key]
        val_ids = list(meta["val_ids"])
        dev_idx = np.asarray([id_to_index[p] for p in val_ids], dtype=int)
        events = np.asarray([context.dev_target_lookup[p][0] for p in val_ids], dtype=int)
        times = np.asarray([context.dev_target_lookup[p][1] for p in val_ids], dtype=float)
        a_idx, b_idx = independent_admissible_pairs(events, times)
        if len(a_idx) != int(meta["expected"]["comparable_pairs"]):
            raise M301OracleError(f"Bootstrap independent pair count mismatch at {key}")
        units = np.zeros((len(a_idx), n_cols), dtype=float)
        for ci, (kind, rid, sid) in enumerate(cols):
            arr = np.asarray(arrays_by_scenario[sid][rid][key], dtype=float)
            if len(arr) != len(val_ids) or not bool(np.isfinite(arr).all()):
                raise M301OracleError(f"Invalid bootstrap array {sid}:{rid}:{key}")
            diff = arr[a_idx] - arr[b_idx]
            units[:, ci] = (diff > 0.0).astype(float) + 0.5 * (diff == 0.0).astype(float)
        for start in range(0, replicates, BOOTSTRAP_CHUNK_SIZE):
            end = min(start + BOOTSTRAP_CHUNK_SIZE, replicates)
            w_chunk = weights[start:end, :][:, dev_idx].astype(float)
            pw = w_chunk[:, a_idx] * w_chunk[:, b_idx]
            den = pw.sum(axis=1)
            good = den > 0.0
            valid_mask[start:end] &= good
            denom_zero += int((~good).sum())
            num = pw @ units
            vals = np.full((end - start, n_cols), np.nan, dtype=float)
            if good.any():
                vals[good] = num[good] / den[good, None]
            fold_c[start:end, fi, :] = vals
    valid_idx = np.where(valid_mask)[0]
    if len(valid_idx) == 0:
        raise M301OracleError("All independent bootstrap replicates degenerate")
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
            **_summary(rep_col[:, ci], scenario_primaries["clean"][rid], replicates),
        })
        tr_cols = [col_index[("transfer", rid, sid)] for sid in TRANSFER_PROXY_8]
        tr_boot = np.mean(rep_col[:, tr_cols], axis=1)
        tr_obs = float(np.mean([scenario_primaries[sid][rid] for sid in TRANSFER_PROXY_8]))
        intervals.append({
            "comparison_type": "transfer_proxy_mean_absolute", "candidate": rid, "comparator": None,
            "scenario_set": list(TRANSFER_PROXY_8), "aggregation": "mean_over_8_scenarios",
            **_summary(tr_boot, tr_obs, replicates),
        })
    for rid in rows:
        if rid in REFERENCE_IDS:
            continue
        for ref in REFERENCE_IDS:
            ci = col_index[("clean", rid, "clean")]
            ri = col_index[("clean", ref, "clean")]
            clean_obs = scenario_primaries["clean"][rid] - scenario_primaries["clean"][ref]
            intervals.append({
                "comparison_type": f"clean_delta_vs_{ref}", "candidate": rid, "comparator": ref,
                **_summary(rep_col[:, ci] - rep_col[:, ri], clean_obs, replicates),
            })
            tr_c = np.mean(rep_col[:, [col_index[("transfer", rid, s)] for s in TRANSFER_PROXY_8]], axis=1)
            tr_r = np.mean(rep_col[:, [col_index[("transfer", ref, s)] for s in TRANSFER_PROXY_8]], axis=1)
            tr_obs = float(
                np.mean([scenario_primaries[s][rid] for s in TRANSFER_PROXY_8])
                - np.mean([scenario_primaries[s][ref] for s in TRANSFER_PROXY_8])
            )
            intervals.append({
                "comparison_type": f"transfer_proxy_mean_delta_vs_{ref}",
                "candidate": rid, "comparator": ref,
                "scenario_set": list(TRANSFER_PROXY_8), "aggregation": "mean_over_8_scenarios",
                **_summary(tr_c - tr_r, tr_obs, replicates),
            })
    return {
        "replicates": int(replicates),
        "seed": int(seed),
        "valid_replicates": int(len(valid_idx)),
        "invalid_or_skipped_replicates": int(replicates - len(valid_idx)),
        "denominator_zero_count": int(denom_zero),
        "intervals": intervals,
        "rep_col": rep_col,
        "col_index": col_index,
    }


def independent_pair_metrics(
    context: Any,
    clean_arrays: Mapping[str, Mapping[tuple[int, int], np.ndarray]],
    cand: str,
    ref: str,
) -> dict[str, float]:
    keys = sorted(context.fold_index)
    rec = lost = 0.0
    dis = pairs = 0
    for key in keys:
        val_ids = list(context.fold_index[key]["val_ids"])
        events = np.asarray([context.dev_target_lookup[p][0] for p in val_ids], dtype=int)
        times = np.asarray([context.dev_target_lookup[p][1] for p in val_ids], dtype=float)
        a, b = independent_admissible_pairs(events, times)
        c = np.asarray(clean_arrays[cand][key], dtype=float)
        r = np.asarray(clean_arrays[ref][key], dtype=float)
        cd = c[a] - c[b]
        rd = r[a] - r[b]
        cu = (cd > 0.0).astype(float) + 0.5 * (cd == 0.0).astype(float)
        ru = (rd > 0.0).astype(float) + 0.5 * (rd == 0.0).astype(float)
        u = cu - ru
        rec += float(np.maximum(u, 0.0).sum())
        lost += float(np.maximum(-u, 0.0).sum())
        dis += int((np.sign(cd) != np.sign(rd)).sum())
        pairs += int(len(a))
    return {
        "ranking_disagreement_fraction_pooled_repeated_folds": float(dis / pairs) if pairs else float("nan"),
        "net_equivalent_pair_improvement": float(rec - lost),
        "recovered_equivalent_pairs": float(rec),
        "lost_equivalent_pairs": float(lost),
        "disagreement_count": int(dis),
        "comparable_pair_instances": int(pairs),
    }


def independent_route_decision(
    context: Any,
    scenario_primaries: Mapping[str, Mapping[str, float]],
    arrays_by_scenario: Mapping[str, Mapping[str, Mapping[tuple[int, int], np.ndarray]]],
) -> dict[str, Any]:
    """Recompute all locked route conditions from independent scenario primaries."""
    keys = sorted(context.fold_index)
    needed_states = sorted(set(STRESS_STATES) & ({"clean"} | set(FROZEN_13) | set(SCHEDULE_7) | set(TRANSFER_PROXY_8)))
    fold_scores_by_scenario: dict[str, dict[str, dict[tuple[int, int], float]]] = {}
    for sid in needed_states:
        fold_scores_by_scenario[sid] = independent_fold_scores(context, arrays_by_scenario[sid], scenario_id=sid)
    # Re-verify scenario primaries from independently computed fold scores.
    primaries: dict[str, dict[str, float]] = {}
    for sid in needed_states:
        primaries[sid] = {
            rid: independent_repeat_primary(fold_scores_by_scenario[sid][rid], context.fold_index)
            for rid in PANEL_IDS
        }
    clean_scores = fold_scores_by_scenario["clean"]
    rows = [r for r in PANEL_IDS if r not in REFERENCE_IDS]
    pair_cache: dict[tuple[str, str], dict[str, float]] = {}
    for cand in PANEL_IDS:
        if cand == REF_ID_PRIMARY:
            continue
        pair_cache[(cand, REF_ID_PRIMARY)] = independent_pair_metrics(
            context, arrays_by_scenario["clean"], cand, REF_ID_PRIMARY
        )
    route_results: dict[str, Any] = {}
    qa: list[str] = []
    qb: list[str] = []
    qc: list[str] = []
    for cand in rows:
        route_results[cand] = {}
        for comparator in REFERENCE_IDS:
            clean_delta = float(primaries["clean"][cand] - primaries["clean"][comparator])
            rep_deltas: dict[str, float] = {}
            for rep in (2027, 2028, 2029):
                rkeys = [k for k in keys if int(k[0]) == int(rep)]
                c = float(np.mean([clean_scores[cand][k] for k in rkeys]))
                r = float(np.mean([clean_scores[comparator][k] for k in rkeys]))
                rep_deltas[str(rep)] = c - r
            pos_rep = int(sum(1 for v in rep_deltas.values() if v > 0.0))
            nonneg_folds = int(
                sum(1 for k in keys if clean_scores[cand][k] - clean_scores[comparator][k] >= -1e-12)
            )
            mean_tp = float(
                np.mean([primaries[s][cand] - primaries[s][comparator] for s in TRANSFER_PROXY_8])
            )
            worst_frozen = float(
                min(primaries[s][cand] for s in FROZEN_13)
                - min(primaries[s][comparator] for s in FROZEN_13)
            )
            mean_sched = float(
                np.mean([primaries[s][cand] - primaries[s][comparator] for s in SCHEDULE_7])
            )
            tp_rep_deltas: dict[str, float] = {}
            for rep in (2027, 2028, 2029):
                rkeys = [k for k in keys if int(k[0]) == int(rep)]
                cd = np.mean(
                    [
                        np.mean([fold_scores_by_scenario[s][cand][k] for k in rkeys])
                        for s in TRANSFER_PROXY_8
                    ]
                )
                rd = np.mean(
                    [
                        np.mean([fold_scores_by_scenario[s][comparator][k] for k in rkeys])
                        for s in TRANSFER_PROXY_8
                    ]
                )
                tp_rep_deltas[str(rep)] = float(cd - rd)
            pos_tp_rep = int(sum(1 for v in tp_rep_deltas.values() if v > 0.0))
            pm = (
                pair_cache[(cand, comparator)]
                if (cand, comparator) in pair_cache
                else independent_pair_metrics(context, arrays_by_scenario["clean"], cand, comparator)
            )
            disagreement = pm["ranking_disagreement_fraction_pooled_repeated_folds"]
            net_eq = pm["net_equivalent_pair_improvement"]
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
            entry: dict[str, Any] = {
                "comparator": comparator,
                "clean_delta": clean_delta,
                "clean_repeat_mean_deltas": rep_deltas,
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
            if cand in ROUTE_C_ELIGIBLE_IDS and comparator == REF_ID_PRIMARY:
                independent_component = ENSEMBLE_DEFINITION[cand][1]
                comp_metrics = independent_pair_metrics(
                    context, arrays_by_scenario["clean"], independent_component, comparator
                )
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
                    qa.append(cand)
                if route_b_pass:
                    qb.append(cand)
                if entry.get("route_c", {}).get("passed"):
                    qc.append(cand)
    qualified_ab = sorted(set(qa + qb))
    if len(qualified_ab) >= 2:
        status = "M30_MULTIPLE_COMPETITIVE_CANDIDATES_IDENTIFIED"
    elif len(qualified_ab) == 1:
        status = "M30_COMPETITIVE_CANDIDATE_IDENTIFIED"
    elif qc:
        status = "M30_COMPLEMENTARY_SIGNAL_REQUIRES_ARCHITECT_REVIEW"
    else:
        status = "M30_NO_COMPETITIVE_CANDIDATE_IDENTIFIED"
    return {
        "primary_comparator": REF_ID_PRIMARY,
        "secondary_comparator": REF_ID_SECONDARY,
        "fixed_thresholds": {"route_a": ROUTE_A, "route_b": ROUTE_B, "route_c": ROUTE_C},
        "route_results": route_results,
        "qualified_route_a_primary_comparator": sorted(qa),
        "qualified_route_b_primary_comparator": sorted(qb),
        "qualified_route_c_primary_comparator": sorted(qc),
        "qualified_candidates_any_route": sorted(set(qa + qb + qc)),
        "final_scientific_status": status,
        "status_token": status,
        "automatic_promotion": False,
        "production_routing_implemented": False,
        "no_notebook_or_submission": True,
    }

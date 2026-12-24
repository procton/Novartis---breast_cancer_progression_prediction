"""Pure support functions for M9.1 normalization, fixed ensembles, complementarity and assessment."""

from __future__ import annotations

import math
from typing import Any, Mapping, Sequence

import numpy as np
from scipy.stats import spearmanr

from novartis_pfs.modeling.m6_models import build_comparable_pairs
from novartis_pfs.modeling.m7_models import TrainingReferenceECDF


class M9SupportError(ValueError):
    """Invalid M9.1 calculation or contract."""


def ecdf_reference_diagnostics(
    reference_scores: Sequence[float] | np.ndarray,
    *,
    quantile_levels: Sequence[float] = (0.0, 0.01, 0.05, 0.25, 0.5, 0.75, 0.95, 0.99, 1.0),
) -> dict[str, Any]:
    arr = np.asarray(reference_scores, dtype=float).reshape(-1)
    if arr.size == 0 or not bool(np.isfinite(arr).all()):
        raise M9SupportError("ECDF reference scores must be non-empty and finite")
    uniq = np.unique(arr)
    n = int(arr.size)
    tie_pairs = int(n - len(uniq))
    quantiles = {
        f"q{int(round(float(q) * 100)):02d}": float(np.quantile(arr, float(q)))
        for q in quantile_levels
    }
    return {
        "reference_size": n,
        "finite": True,
        "unique_count": int(len(uniq)),
        "exact_tie_entry_count_n_minus_unique": tie_pairs,
        "exact_tie_fraction_of_reference_entries": float(tie_pairs / n),
        "reference_min": float(np.min(arr)),
        "reference_max": float(np.max(arr)),
        "reference_mean": float(np.mean(arr)),
        "reference_sd_ddof1": float(np.std(arr, ddof=1)) if n > 1 else 0.0,
        "reference_quantiles": quantiles,
        "formula": "F(x) = (count(ref < x) + 0.5*count(ref == x)) / n_ref",
    }


def fit_and_apply_ecdf(
    reference_scores: Sequence[float] | np.ndarray,
    query_scores: Sequence[float] | np.ndarray,
) -> tuple[np.ndarray, TrainingReferenceECDF, dict[str, Any]]:
    ref_arr = np.asarray(reference_scores, dtype=float).reshape(-1)
    qry_arr = np.asarray(query_scores, dtype=float).reshape(-1)
    if not bool(np.isfinite(ref_arr).all()) or not bool(np.isfinite(qry_arr).all()):
        raise M9SupportError("ECDF reference/query scores must be finite")
    normalizer = TrainingReferenceECDF.fit(ref_arr)
    normalized = np.asarray(normalizer.transform(qry_arr), dtype=float)
    if not bool(np.isfinite(normalized).all()):
        raise M9SupportError("ECDF-normalized scores contain non-finite values")
    if bool(np.any(normalized < -1e-15)) or bool(np.any(normalized > 1.0 + 1e-15)):
        raise M9SupportError("ECDF-normalized scores fall outside [0,1]")
    # Monotonic nondecreasing verification on sorted query scores.
    order = np.argsort(qry_arr, kind="mergesort")
    if np.any(np.diff(normalized[order]) < -1e-15):
        raise M9SupportError("ECDF transformation is not monotonic nondecreasing")
    diagnostics = ecdf_reference_diagnostics(ref_arr)
    diagnostics["query_count"] = int(len(qry_arr))
    diagnostics["query_min_normalized"] = float(np.min(normalized)) if len(normalized) else None
    diagnostics["query_max_normalized"] = float(np.max(normalized)) if len(normalized) else None
    diagnostics["monotonic_nondecreasing"] = True
    diagnostics["numerical_stability_passed"] = True
    return normalized, normalizer, diagnostics


def fixed_panel_predictions(
    panel_specs: Mapping[str, Mapping[str, Any]],
    *,
    k03: Sequence[float] | np.ndarray,
    tabicl730: Sequence[float] | np.ndarray,
    tabicl1095: Sequence[float] | np.ndarray,
) -> dict[str, np.ndarray]:
    a = np.asarray(k03, dtype=float).reshape(-1)
    b = np.asarray(tabicl730, dtype=float).reshape(-1)
    c = np.asarray(tabicl1095, dtype=float).reshape(-1)
    if not (len(a) == len(b) == len(c)) or len(a) == 0:
        raise M9SupportError("Panel component prediction lengths differ or are empty")
    for label, arr in (("K03", a), ("T730", b), ("T1095", c)):
        if not bool(np.isfinite(arr).all()):
            raise M9SupportError(f"Panel component {label} contains non-finite values")
    out: dict[str, np.ndarray] = {}
    for cid, spec in panel_specs.items():
        w = spec["weights"]
        w0, w1, w2 = float(w["K03"]), float(w["TABICL730"]), float(w["TABICL1095"])
        if abs(w0 + w1 + w2 - 1.0) > 1e-12 or min(w0, w1, w2) < 0.0:
            raise M9SupportError(f"Invalid fixed weights for {cid}: {w}")
        pred = w0 * a + w1 * b + w2 * c
        if not bool(np.isfinite(pred).all()):
            raise M9SupportError(f"Fixed panel prediction non-finite for {cid}")
        out[str(cid)] = pred
    return out


def within_fold_spearman(candidate: Sequence[float] | np.ndarray, reference: Sequence[float] | np.ndarray) -> float | None:
    c = np.asarray(candidate, dtype=float).reshape(-1)
    r = np.asarray(reference, dtype=float).reshape(-1)
    if len(c) != len(r) or len(c) < 2:
        raise M9SupportError("Spearman input length mismatch or too short")
    if float(np.std(c)) == 0.0 or float(np.std(r)) == 0.0:
        return None
    value = float(spearmanr(c, r).statistic)
    return value if math.isfinite(value) else None


def pair_complementarity_metrics(
    *,
    candidate: Sequence[float] | np.ndarray,
    reference: Sequence[float] | np.ndarray,
    event: Sequence[int] | np.ndarray,
    time: Sequence[float] | np.ndarray,
) -> dict[str, Any]:
    """Official comparable-pair concordance, disagreement and recovered/lost pair metrics."""

    cand = np.asarray(candidate, dtype=float).reshape(-1)
    ref = np.asarray(reference, dtype=float).reshape(-1)
    ev = np.asarray(event, dtype=int).reshape(-1)
    tm = np.asarray(time, dtype=float).reshape(-1)
    if not (len(cand) == len(ref) == len(ev) == len(tm)):
        raise M9SupportError("Pair complementarity input length mismatch")
    if not bool(np.isfinite(cand).all()) or not bool(np.isfinite(ref).all()):
        raise M9SupportError("Pair complementarity predictions must be finite")
    a_idx, b_idx = build_comparable_pairs(ev, tm)
    if len(a_idx) == 0:
        raise M9SupportError("Pair complementarity requires at least one comparable pair")
    dc = cand[a_idx] - cand[b_idx]
    dr = ref[a_idx] - ref[b_idx]

    def scores(diff: np.ndarray) -> np.ndarray:
        return (diff > 0.0).astype(float) + 0.5 * (diff == 0.0).astype(float)

    sc = scores(dc)
    sr = scores(dr)
    sign_c = np.sign(dc)
    sign_r = np.sign(dr)
    sign_disagree = sign_c != sign_r
    n_pairs = int(len(a_idx))
    recovered_equiv = float(np.sum(np.maximum(sc - sr, 0.0)))
    lost_equiv = float(np.sum(np.maximum(sr - sc, 0.0)))
    strict_recovered = int(np.sum((sc == 1.0) & (sr == 0.0)))
    strict_lost = int(np.sum((sc == 0.0) & (sr == 1.0)))
    disagree_count = int(np.sum(sign_disagree))
    if disagree_count > 0:
        cand_conc_dis = float(np.mean(sc[sign_disagree]))
        ref_conc_dis = float(np.mean(sr[sign_disagree]))
    else:
        cand_conc_dis = None
        ref_conc_dis = None
    return {
        "total_comparable_pairs": n_pairs,
        "candidate_concordant_equivalent_pairs": float(np.sum(sc)),
        "reference_concordant_equivalent_pairs": float(np.sum(sr)),
        "candidate_c_index_comparable_pairs": float(np.mean(sc)),
        "reference_c_index_comparable_pairs": float(np.mean(sr)),
        "pair_ranking_disagreement_count": disagree_count,
        "pair_ranking_disagreement_fraction": float(disagree_count / n_pairs),
        "strict_opposite_order_disagreement_count": int(
            np.sum((sc > 0) & (sr < 1) | (sc < 1) & (sr > 0))
        ),
        "concordant_pairs_recovered_equivalent": recovered_equiv,
        "concordant_pairs_lost_equivalent": lost_equiv,
        "net_concordance_change_equivalent_pairs": float(recovered_equiv - lost_equiv),
        "strictly_recovered_pairs": strict_recovered,
        "strictly_lost_pairs": strict_lost,
        "candidate_concordance_on_ranking_disagreement_pairs": cand_conc_dis,
        "reference_concordance_on_ranking_disagreement_pairs": ref_conc_dis,
        "definition": "pair score = 1 concordant, 0.5 tied, 0 discordant; recovered/lost equivalent pairs use max(score_candidate - score_reference, 0) / max(reverse,0); net = recovered - lost = candidate concordant-equivalent minus reference concordant-equivalent.",
    }


def assess_candidate_routes(
    *,
    clean_delta: float,
    worst_frozen_delta: float,
    mean_frozen_delta: float,
    schedule_mean_delta: float,
    pseudo_domain_mean_delta: float | None,
    criteria: Mapping[str, Any],
) -> dict[str, Any]:
    ra = criteria["route_a_clean_improvement"]
    rb = criteria["route_b_robustness_improvement"]
    route_a_reasons = []
    ok_a = True
    if clean_delta < float(ra["clean_delta_vs_k03_min"]):
        ok_a = False
        route_a_reasons.append("clean_delta_below_+0.003")
    else:
        route_a_reasons.append("clean_delta_meets_>=+0.003")
    if worst_frozen_delta < float(ra["worst_frozen_stress_delta_vs_k03_min"]):
        ok_a = False
        route_a_reasons.append("worst_frozen_stress_deterioration_exceeds_0.002")
    else:
        route_a_reasons.append("worst_frozen_stress_within_0.002")
    if mean_frozen_delta < float(ra["mean_frozen_stress_delta_vs_k03_min"]):
        ok_a = False
        route_a_reasons.append("mean_frozen_stress_deterioration_exceeds_0.002")
    else:
        route_a_reasons.append("mean_frozen_stress_within_0.002")

    route_b_reasons = []
    ok_b = True
    if worst_frozen_delta < float(rb["worst_frozen_stress_delta_vs_k03_min"]):
        ok_b = False
        route_b_reasons.append("worst_frozen_stress_improvement_below_+0.005")
    else:
        route_b_reasons.append("worst_frozen_stress_improvement_meets_>=+0.005")
    if mean_frozen_delta < float(rb["mean_frozen_stress_delta_vs_k03_min"]):
        ok_b = False
        route_b_reasons.append("mean_frozen_stress_worse_than_k03")
    else:
        route_b_reasons.append("mean_frozen_stress_not_worse_than_k03")
    if clean_delta < float(rb["clean_delta_vs_k03_min"]):
        ok_b = False
        route_b_reasons.append("clean_degradation_exceeds_0.002")
    else:
        route_b_reasons.append("clean_degradation_within_0.002")
    if schedule_mean_delta < float(rb["mean_schedule_stress_delta_vs_k03_min"]):
        ok_b = False
        route_b_reasons.append("schedule_mean_stress_contradicts_materially")
    else:
        route_b_reasons.append("schedule_mean_stress_within_contradiction_bound")
    if pseudo_domain_mean_delta is None or pseudo_domain_mean_delta < float(rb["mean_eligible_within_domain_delta_vs_k03_min"]):
        ok_b = False
        route_b_reasons.append("pseudo_domain_mean_missing_or_contradicts_materially")
    else:
        route_b_reasons.append("pseudo_domain_mean_within_contradiction_bound")
    return {
        "route_a_clean_improvement": bool(ok_a),
        "route_a_reasons": route_a_reasons,
        "route_b_robustness_improvement": bool(ok_b),
        "route_b_reasons": route_b_reasons,
        "meets_either_route": bool(ok_a or ok_b),
    }


def paired_fold_delta_summary(
    candidate_values: Mapping[tuple[int, int], float],
    reference_values: Mapping[tuple[int, int], float],
) -> dict[str, Any]:
    keys = sorted(candidate_values)
    if set(keys) != set(reference_values):
        raise M9SupportError("Paired fold keys mismatch")
    diffs = {k: float(candidate_values[k] - reference_values[k]) for k in keys}
    # repeat means of deltas and win/loss counts
    seeds = sorted({int(k[0]) for k in keys})
    repeat_deltas = []
    for seed in seeds:
        vals = [diffs[k] for k in keys if int(k[0]) == seed]
        repeat_deltas.append(float(np.mean(vals)))
    return {
        "fold_count": len(keys),
        "mean_fold_delta": float(np.mean(list(diffs.values()))),
        "primary_paired_delta": float(np.mean(repeat_deltas)),
        "fold_sd_ddof1": float(np.std(list(diffs.values()), ddof=1)) if len(diffs) > 1 else 0.0,
        "min_fold_delta": float(min(diffs.values())),
        "max_fold_delta": float(max(diffs.values())),
        "fold_wins": int(sum(1 for v in diffs.values() if v > 0.0)),
        "fold_losses": int(sum(1 for v in diffs.values() if v < 0.0)),
        "fold_ties": int(sum(1 for v in diffs.values() if v == 0.0)),
        "per_fold": [
            {"repeat_seed": int(k[0]), "outer_fold": int(k[1]), "delta_candidate_minus_reference": float(diffs[k])}
            for k in keys
        ],
        "repeat_means": [
            {"repeat_seed": seed, "mean_delta": rep_d}
            for seed, rep_d in zip(seeds, repeat_deltas)
        ],
    }

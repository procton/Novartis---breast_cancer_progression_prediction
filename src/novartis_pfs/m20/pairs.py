"""M20 pair reconstruction, stratum evaluation and complementarity diagnostics."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Mapping, Sequence

import numpy as np

from novartis_pfs.modeling.m6_models import build_comparable_pairs
from novartis_pfs.validation.metric import fold_registry_concordance

from .config import PAIR_CATEGORY_ORDER

GAP_BINS = ("gap_0_180", "gap_181_365", "gap_366_730", "gap_gt_730")
EVENT_STATUS_CATEGORIES = ("event_event", "event_censor")
STAGE_DISJOINT_CATEGORIES = (
    "within_initial_stage_iv",
    "within_initial_stage_below_iv",
    "cross_initial_stage_supported",
    "initial_stage_unclassified",
)
EVENT_STATUS_X_GAP = tuple(f"{e}__{g}" for e in EVENT_STATUS_CATEGORIES for g in GAP_BINS)
STAGE_X_GAP = tuple(f"{s}__{g}" for s in STAGE_DISJOINT_CATEGORIES for g in GAP_BINS)
ALL_PAIR_CATEGORIES = tuple(PAIR_CATEGORY_ORDER) + EVENT_STATUS_X_GAP + STAGE_X_GAP

DISJOINT_PARTITIONS = {
    "event_status": EVENT_STATUS_CATEGORIES,
    "observed_gap": GAP_BINS,
    "initial_stage": STAGE_DISJOINT_CATEGORIES,
    "event_status_x_observed_gap": EVENT_STATUS_X_GAP,
    "stage_class_x_observed_gap": STAGE_X_GAP,
}
OVERLAPPING_CATEGORIES = (
    "observed_gap_le_365",
    "short_event_event_le_365",
    "within_initial_stage_supported",
    "event_censor_equal_time",
    "event_event",
    "event_censor",
    "within_initial_stage_iv",
    "within_initial_stage_below_iv",
    "cross_initial_stage_supported",
    "initial_stage_unclassified",
    "gap_0_180",
    "gap_181_365",
    "gap_366_730",
    "gap_gt_730",
)


class M20PairError(RuntimeError):
    """Invalid pair reconstruction or diagnostic contract."""


@dataclass
class FoldPairData:
    key: tuple[int, int]
    val_ids: list[str]
    times: np.ndarray
    events: np.ndarray
    a_idx: np.ndarray
    b_idx: np.ndarray
    gap: np.ndarray
    event_b: np.ndarray
    stage_a: np.ndarray
    stage_b: np.ndarray
    masks: dict[str, np.ndarray]
    primary_fold_c_cache: dict[str, float] | None = None


def _category_masks(
    gap: np.ndarray,
    event_b: np.ndarray,
    stage_a: np.ndarray,
    stage_b: np.ndarray,
) -> dict[str, np.ndarray]:
    all_mask = np.ones(len(gap), dtype=bool)
    event_event = event_b == 1
    event_censor = event_b == 0
    gap_0_180 = gap <= 180.0
    gap_181_365 = (gap > 180.0) & (gap <= 365.0)
    gap_366_730 = (gap > 365.0) & (gap <= 730.0)
    gap_gt_730 = gap > 730.0
    observed_le_365 = gap <= 365.0
    within_iv = (stage_a == "IV") & (stage_b == "IV")
    within_below = (stage_a == "below_IV") & (stage_b == "below_IV")
    within_supported = within_iv | within_below
    cross_supported = (
        ((stage_a == "IV") & (stage_b == "below_IV"))
        | ((stage_a == "below_IV") & (stage_b == "IV"))
    )
    unclassified = ~(within_iv | within_below | cross_supported)
    base = {
        "all": all_mask,
        "event_event": event_event,
        "event_censor": event_censor,
        "event_censor_equal_time": event_censor & (gap == 0.0),
        "gap_0_180": gap_0_180,
        "gap_181_365": gap_181_365,
        "gap_366_730": gap_366_730,
        "gap_gt_730": gap_gt_730,
        "observed_gap_le_365": observed_le_365,
        "short_event_event_le_365": observed_le_365 & event_event,
        "within_initial_stage_iv": within_iv,
        "within_initial_stage_below_iv": within_below,
        "within_initial_stage_supported": within_supported,
        "cross_initial_stage_supported": cross_supported,
        "initial_stage_unclassified": unclassified,
    }
    gap_by_name = {
        "gap_0_180": gap_0_180,
        "gap_181_365": gap_181_365,
        "gap_366_730": gap_366_730,
        "gap_gt_730": gap_gt_730,
    }
    for event_name, event_mask in (("event_event", event_event), ("event_censor", event_censor)):
        for gap_name, gap_mask in gap_by_name.items():
            base[f"{event_name}__{gap_name}"] = event_mask & gap_mask
    stage_by_name = {
        "within_initial_stage_iv": within_iv,
        "within_initial_stage_below_iv": within_below,
        "cross_initial_stage_supported": cross_supported,
        "initial_stage_unclassified": unclassified,
    }
    for stage_name, stage_mask in stage_by_name.items():
        for gap_name, gap_mask in gap_by_name.items():
            base[f"{stage_name}__{gap_name}"] = stage_mask & gap_mask
    # Validate exhaustive partitions.
    for partition_name, members in DISJOINT_PARTITIONS.items():
        union = np.zeros(len(gap), dtype=bool)
        total = 0
        for member in members:
            mask = base[member]
            if np.any(union & mask):
                raise M20PairError(f"Disjoint partition overlap: {partition_name}:{member}")
            union |= mask
            total += int(mask.sum())
        if not np.array_equal(union, all_mask) or total != len(gap):
            raise M20PairError(f"Disjoint partition does not reconstruct all pairs: {partition_name}")
    return {name: base[name] for name in ALL_PAIR_CATEGORIES}


def build_fold_pair_data(context: Any, key: tuple[int, int]) -> FoldPairData:
    meta = context.fold_index[key]
    val_ids = list(meta["val_ids"])
    times = np.asarray([context.dev_target_lookup[p][1] for p in val_ids], dtype=float)
    events = np.asarray([context.dev_target_lookup[p][0] for p in val_ids], dtype=int)
    a_idx, b_idx = build_comparable_pairs(events, times)
    if len(a_idx) != int(meta["expected"]["comparable_pairs"]):
        raise M20PairError(f"Fold pair count mismatch at {key}")
    gap = times[b_idx] - times[a_idx]
    event_b = events[b_idx]
    stage_a = np.asarray([context.stage_classes_by_id[val_ids[i]] for i in a_idx], dtype=object)
    stage_b = np.asarray([context.stage_classes_by_id[val_ids[i]] for i in b_idx], dtype=object)
    if not np.all(events[a_idx] == 1):
        raise M20PairError("Comparable pair anchor is not an observed event")
    if not np.all((event_b == 1) & (times[b_idx] > times[a_idx]) | ((event_b == 0) & (times[b_idx] >= times[a_idx]))):
        raise M20PairError("Comparable pair orientation violation")
    masks = _category_masks(gap, event_b, stage_a, stage_b)
    return FoldPairData(
        key=key,
        val_ids=val_ids,
        times=times,
        events=events,
        a_idx=a_idx,
        b_idx=b_idx,
        gap=gap,
        event_b=event_b,
        stage_a=stage_a,
        stage_b=stage_b,
        masks=masks,
    )


def _pair_scores(pred: np.ndarray, a_idx: np.ndarray, b_idx: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    diff = pred[a_idx] - pred[b_idx]
    units = (diff > 0.0).astype(float) + 0.5 * (diff == 0.0).astype(float)
    ties = diff == 0.0
    return units, ties


def evaluate_pair_strata(
    *,
    fold_data: Sequence[FoldPairData],
    predictions_by_fold: Mapping[tuple[int, int], Mapping[str, Sequence[float]]],
    model_ids: Sequence[str],
    comparisons: Sequence[tuple[str, str]],
    categories: Sequence[str] = ALL_PAIR_CATEGORIES,
) -> dict[str, Any]:
    """Compute aggregate per-model stratum diagnostics and paired comparisons."""

    ids = list(model_ids)
    cats = list(categories)
    if any(cat not in ALL_PAIR_CATEGORIES for cat in cats):
        raise M20PairError("Unknown pair category requested")
    total_pairs_all = int(sum(len(fd.a_idx) for fd in fold_data))
    # Validate predictions.
    preds: dict[tuple[int, int], dict[str, np.ndarray]] = {}
    for fd in fold_data:
        fold_preds = predictions_by_fold[fd.key]
        preds[fd.key] = {}
        for mid in ids:
            arr = np.asarray(fold_preds[mid], dtype=float).reshape(-1)
            if len(arr) != len(fd.val_ids) or not np.isfinite(arr).all():
                raise M20PairError(f"Invalid prediction array for {mid}:{fd.key}")
            preds[fd.key][mid] = arr

    model_acc: dict[str, dict[str, dict[str, Any]]] = {
        mid: {
            cat: {
                "pair_count": 0,
                "concordance_units": 0.0,
                "tied_pairs": 0,
                "unique_patients": set(),
                "fold_unique_patient_counts": [],
                "fold_pair_counts": [],
                "fold_units": [],
            }
            for cat in cats
        }
        for mid in ids
    }
    comp_acc: dict[tuple[str, str], dict[str, dict[str, Any]]] = {
        comp: {
            cat: {
                "eligible_pair_count": 0,
                "candidate_concordance_units": 0.0,
                "reference_concordance_units": 0.0,
                "recovered_equivalent_pairs": 0.0,
                "lost_equivalent_pairs": 0.0,
                "candidate_tied_pairs": 0,
                "reference_tied_pairs": 0,
                "disagreement_count": 0,
                "candidate_units_on_disagreement": 0.0,
                "reference_units_on_disagreement": 0.0,
                "strict_opposite_order_disagreement_count": 0,
            }
            for cat in cats
        }
        for comp in comparisons
    }
    per_fold_overall: dict[str, list[dict[str, Any]]] = {mid: [] for mid in ids}
    global_units_by_model: dict[str, float] = {}

    for fd in fold_data:
        n_pair = len(fd.a_idx)
        units_by_model: dict[str, np.ndarray] = {}
        ties_by_model: dict[str, np.ndarray] = {}
        diff_sign_by_model: dict[str, np.ndarray] = {}
        for mid in ids:
            pred = preds[fd.key][mid]
            units, ties = _pair_scores(pred, fd.a_idx, fd.b_idx)
            units_by_model[mid] = units
            ties_by_model[mid] = ties
            # Positive diff means anchor risk > survivor risk (concordant direction).
            diff_sign_by_model[mid] = np.sign(pred[fd.a_idx] - pred[fd.b_idx])
        for cat in cats:
            mask = fd.masks[cat]
            count = int(mask.sum())
            if count == 0:
                continue
            endpoints = np.unique(np.concatenate([fd.a_idx[mask], fd.b_idx[mask]]))
            endpoint_ids = {fd.val_ids[i] for i in endpoints.tolist()}
            for mid in ids:
                acc = model_acc[mid][cat]
                units_sum = float(units_by_model[mid][mask].sum())
                ties_count = int(ties_by_model[mid][mask].sum())
                acc["pair_count"] += count
                acc["concordance_units"] += units_sum
                acc["tied_pairs"] += ties_count
                acc["unique_patients"].update(endpoint_ids)
                acc["fold_unique_patient_counts"].append(len(endpoint_ids))
                acc["fold_pair_counts"].append(count)
                acc["fold_units"].append(units_sum)
            for comp in comparisons:
                cand, ref = comp
                cac = comp_acc[comp][cat]
                uc = units_by_model[cand][mask]
                ur = units_by_model[ref][mask]
                sc = diff_sign_by_model[cand][mask]
                sr = diff_sign_by_model[ref][mask]
                disagree = sc != sr
                cac["eligible_pair_count"] += count
                cac["candidate_concordance_units"] += float(uc.sum())
                cac["reference_concordance_units"] += float(ur.sum())
                cac["recovered_equivalent_pairs"] += float(np.maximum(uc - ur, 0.0).sum())
                cac["lost_equivalent_pairs"] += float(np.maximum(ur - uc, 0.0).sum())
                cac["candidate_tied_pairs"] += int(ties_by_model[cand][mask].sum())
                cac["reference_tied_pairs"] += int(ties_by_model[ref][mask].sum())
                cac["disagreement_count"] += int(disagree.sum())
                if disagree.any():
                    cac["candidate_units_on_disagreement"] += float(uc[disagree].sum())
                    cac["reference_units_on_disagreement"] += float(ur[disagree].sum())
                cac["strict_opposite_order_disagreement_count"] += int(
                    np.sum(((uc > 0.0) & (ur < 1.0)) | ((uc < 1.0) & (ur > 0.0)))
                )
        for mid in ids:
            c_all = float(np.asarray(preds[fd.key][mid], dtype=float).sum() * 0.0)  # no-op keeps dtype explicit
            units_all = units_by_model[mid]
            score = fold_registry_concordance(fd.times, preds[fd.key][mid], fd.events)
            if int(score.comparable_pairs) != n_pair:
                raise M20PairError("Fold pair count mismatch in concordance scoring")
            per_fold_overall[mid].append(
                {
                    "repeat_seed": int(fd.key[0]),
                    "outer_fold": int(fd.key[1]),
                    "c_index": float(score.c_index),
                    "comparable_pairs": int(score.comparable_pairs),
                    "concordant_units": float(units_all.sum()),
                    "prediction_tied_pairs": int(ties_by_model[mid].sum()),
                }
            )
            global_units_by_model[mid] = global_units_by_model.get(mid, 0.0) + float(units_all.sum())

    # Build model diagnostics.
    model_diag: dict[str, Any] = {}
    for mid in ids:
        by_cat: dict[str, Any] = {}
        for cat in cats:
            acc = model_acc[mid][cat]
            n = int(acc["pair_count"])
            units = float(acc["concordance_units"])
            mean_fold_cs = [
                (u / c) for u, c in zip(acc["fold_units"], acc["fold_pair_counts"]) if c > 0
            ]
            by_cat[cat] = {
                "eligible_pair_count_15fold_instances": n,
                "concordance_units": units,
                "aggregate_15fold_pair_instance_weighted_concordance": (float(units / n) if n > 0 else None),
                "prediction_tied_pairs": int(acc["tied_pairs"]),
                "prediction_tied_pair_fraction": (float(acc["tied_pairs"] / n) if n > 0 else None),
                "mean_within_fold_concordance_for_stratum": (float(np.mean(mean_fold_cs)) if mean_fold_cs else None),
                "unique_contributing_development_patients_any_repeat": int(len(acc["unique_patients"])),
                "mean_unique_contributing_patients_per_fold": (
                    float(np.mean(acc["fold_unique_patient_counts"])) if acc["fold_unique_patient_counts"] else None
                ),
                "fold_count_with_positive_stratum_pairs": int(sum(1 for c in acc["fold_pair_counts"] if c > 0)),
            }
        fold_scores = per_fold_overall[mid]
        repeat_means = {}
        for seed in sorted({row["repeat_seed"] for row in fold_scores}):
            vals = [row["c_index"] for row in fold_scores if row["repeat_seed"] == seed]
            repeat_means[str(seed)] = float(np.mean(vals))
        primary = float(np.mean(list(repeat_means.values())))
        model_diag[mid] = {
            "model_id": mid,
            "primary_mean_outer_fold_c_index": primary,
            "primary_repeat_means": repeat_means,
            "fold_rows": fold_scores,
            "aggregate_15fold_pair_instance_weighted_concordance": float(
                global_units_by_model[mid] / total_pairs_all
            ) if total_pairs_all else None,
            "categories": by_cat,
        }

    comparison_diag: dict[str, Any] = {}
    for comp in comparisons:
        cand, ref = comp
        ckey = f"{cand}__minus__{ref}"
        by_cat: dict[str, Any] = {}
        total_overall_pairs = int(model_acc[cand]["all"]["pair_count"])
        for cat in cats:
            acc = comp_acc[comp][cat]
            n = int(acc["eligible_pair_count"])
            cand_units = float(acc["candidate_concordance_units"])
            ref_units = float(acc["reference_concordance_units"])
            cand_c = cand_units / n if n > 0 else None
            ref_c = ref_units / n if n > 0 else None
            net = float(cand_units - ref_units)
            disagree = int(acc["disagreement_count"])
            by_cat[cat] = {
                "eligible_pair_count_15fold_instances": n,
                "candidate_concordance": cand_c,
                "reference_concordance": ref_c,
                "absolute_concordance_delta": (None if cand_c is None or ref_c is None else float(cand_c - ref_c)),
                "recovered_equivalent_pairs": float(acc["recovered_equivalent_pairs"]),
                "lost_equivalent_pairs": float(acc["lost_equivalent_pairs"]),
                "net_equivalent_pair_change": net,
                "contribution_to_aggregate_pair_weighted_improvement": (
                    float(net / total_overall_pairs) if total_overall_pairs > 0 else None
                ),
                "candidate_prediction_tied_pairs": int(acc["candidate_tied_pairs"]),
                "reference_prediction_tied_pairs": int(acc["reference_tied_pairs"]),
                "pair_ranking_disagreement_count": disagree,
                "pair_ranking_disagreement_fraction": float(disagree / n) if n > 0 else None,
                "candidate_concordance_on_disagreement_pairs": (
                    float(acc["candidate_units_on_disagreement"] / disagree) if disagree > 0 else None
                ),
                "reference_concordance_on_disagreement_pairs": (
                    float(acc["reference_units_on_disagreement"] / disagree) if disagree > 0 else None
                ),
                "strict_opposite_order_disagreement_count": int(acc["strict_opposite_order_disagreement_count"]),
                "unique_contributing_development_patients_any_repeat": int(
                    len(model_acc[cand][cat]["unique_patients"])
                ),
                "overlaps_other_categories": cat in OVERLAPPING_CATEGORIES,
            }
        comparison_diag[ckey] = by_cat

    # Reconciliation of exhaustive disjoint partitions against overall.
    reconciliation: dict[str, Any] = {
        "total_pair_instances_15fold": total_pairs_all,
        "partitions": {},
        "per_model_all_vs_partition": {},
    }
    for pname, members in DISJOINT_PARTITIONS.items():
        counts = {m: int(model_acc[ids[0]][m]["pair_count"]) for m in members}
        if abs(sum(counts.values()) - total_pairs_all) > 0:
            raise M20PairError(f"Pair count partition does not sum to total: {pname}")
        reconciliation["partitions"][pname] = {
            "members": list(members),
            "pair_counts": counts,
            "sum_pair_counts": int(sum(counts.values())),
            "reconstructs_total_pair_instances": int(sum(counts.values())) == total_pairs_all,
        }
    for mid in ids:
        all_units = model_acc[mid]["all"]["concordance_units"]
        checks = {}
        for pname, members in DISJOINT_PARTITIONS.items():
            units_sum = float(sum(model_acc[mid][m]["concordance_units"] for m in members))
            count_sum = int(sum(model_acc[mid][m]["pair_count"] for m in members))
            checks[pname] = {
                "units_sum": units_sum,
                "all_units": float(all_units),
                "units_abs_diff": float(abs(units_sum - all_units)),
                "pair_count_reconstructs_all": count_sum == int(model_acc[mid]["all"]["pair_count"]),
                "concordance_reconstructs_all_within_1e-12": abs(units_sum - float(all_units)) <= 1e-12 * max(1.0, abs(float(all_units))),
            }
        reconciliation["per_model_all_vs_partition"][mid] = checks

    return {
        "total_pair_instances_15fold": total_pairs_all,
        "disjoint_partitions": {k: list(v) for k, v in DISJOINT_PARTITIONS.items()},
        "overlapping_category_definitions": (
            "Categories such as observed_gap_le_365, short_event_event_le_365 and within_initial_stage_supported overlap the gap/stage partitions and must not be summed as if disjoint."
        ),
        "model_diagnostics": model_diag,
        "comparison_diagnostics": comparison_diag,
        "disjoint_partition_reconciliation": reconciliation,
    }


def build_pair_strata_audit(context: Any, reference_folds: Mapping[tuple[int, int], Mapping[str, Any]]) -> dict[str, Any]:
    """Stage C independent K03 pair reconstruction audit."""

    fold_data = [build_fold_pair_data(context, key) for key in sorted(context.fold_index)]
    pred_by_fold = {
        key: {"REF_K03": np.asarray(reference_folds[key]["clean"], dtype=float)}
        for key in sorted(context.fold_index)
    }
    evaluation = evaluate_pair_strata(
        fold_data=fold_data,
        predictions_by_fold=pred_by_fold,
        model_ids=["REF_K03"],
        comparisons=[],
        categories=ALL_PAIR_CATEGORIES,
    )
    k03 = evaluation["model_diagnostics"]["REF_K03"]
    expected = context.config["expected_k03_reference"]
    cats = k03["categories"]
    both_missing = int(sum(np.sum((fd.stage_a == "missing") & (fd.stage_b == "missing")) for fd in fold_data))
    one_missing = int(sum(np.sum((fd.stage_a == "missing") ^ (fd.stage_b == "missing")) for fd in fold_data))
    cross_supported_plus_one_missing = int(
        sum(np.sum(
            (((fd.stage_a == "IV") & (fd.stage_b == "below_IV"))
             | ((fd.stage_a == "below_IV") & (fd.stage_b == "IV")))
        ) for fd in fold_data)
    ) + one_missing

    def count(name: str) -> int:
        return int(cats[name]["eligible_pair_count_15fold_instances"])

    def units(name: str) -> float:
        return float(cats[name]["concordance_units"])

    def conc(name: str) -> float | None:
        return cats[name]["aggregate_15fold_pair_instance_weighted_concordance"]

    # Exact count reconciliation.
    count_checks = {
        "total_equals_expected": count("all") == int(expected["pair_instances_15fold_total"]),
        "event_event_equals_expected": count("event_event") == int(expected["event_event_pair_instances"]),
        "event_censor_equals_expected": count("event_censor") == int(expected["event_censor_pair_instances"]),
        "stage_partition_sums_to_total": sum(count(m) for m in STAGE_DISJOINT_CATEGORIES) == count("all"),
        "gap_partition_sums_to_total": sum(count(m) for m in GAP_BINS) == count("all"),
        "event_status_partition_sums_to_total": sum(count(m) for m in EVENT_STATUS_CATEGORIES) == count("all"),
        "within_iv_equals_expected": count("within_initial_stage_iv") == int(expected["within_initial_stage_iv_pairs"]),
        "within_below_iv_equals_expected": count("within_initial_stage_below_iv") == int(expected["within_initial_stage_below_iv_pairs"]),
        "cross_stage_supported_equals_expected": count("cross_initial_stage_supported") == int(expected["cross_initial_stage_supported_pairs"]),
        "stage_unclassified_equals_expected": count("initial_stage_unclassified") == int(expected["initial_stage_unclassified_pairs"]),
        "one_missing_stage_equals_expected": one_missing == int(expected["initial_stage_missing_supported_pairs"]),
        "both_missing_stage_equals_expected": both_missing == int(expected["initial_stage_both_missing_pairs"]),
        "m19r_cross_group_reconciles_as_supported_cross_plus_one_missing": (
            cross_supported_plus_one_missing == 93926
        ),
        "reported_m19r_stage_sum_explained_by_unclassified_pairs": (
            count("within_initial_stage_iv")
            + count("within_initial_stage_below_iv")
            + count("cross_initial_stage_supported")
            + count("initial_stage_unclassified")
            == count("all")
        ),
    }
    if not all(count_checks.values()):
        raise M20PairError(f"Stage C pair count reconciliation failed: {count_checks}")
    # Prediction ties/half-credit summary.
    all_units_plus_half_ties = units("all")
    reconciliation = {
        "total_comparable_pair_instances": count("all"),
        "event_event_pair_instances": count("event_event"),
        "event_censor_pair_instances": count("event_censor"),
        "event_censor_equal_time_pair_instances": count("event_censor_equal_time"),
        "observed_gap_bin_counts": {m: count(m) for m in GAP_BINS},
        "initial_stage_disjoint_counts": {m: count(m) for m in STAGE_DISJOINT_CATEGORIES},
        "initial_stage_unclassified_pair_instances": count("initial_stage_unclassified"),
        "initial_stage_unclassified_breakdown": {
            "one_endpoint_missing_stage": one_missing,
            "both_endpoints_missing_stage": both_missing,
            "sum": one_missing + both_missing,
        },
        "initial_stage_reconciliation": (
            "M19R displayed initial-stage groups within-IV, within-below-IV, and cross-group totals "
            f"{count('within_initial_stage_iv')}, {count('within_initial_stage_below_iv')}, 93926 summing to 183165 "
            f"(371 short of 183536). The M19R cross-group total 93926 equals supported cross-group pairs "
            f"{count('cross_initial_stage_supported')} plus {one_missing} pairs with exactly one missing/unclassified stage; "
            f"the omitted 371 were missing-missing pairs. M20 separates supported cross ({count('cross_initial_stage_supported')}) "
            f"from total unclassified ({count('initial_stage_unclassified')} = {one_missing} + {both_missing}); no missing stage is assigned to below-IV."
        ),
        "count_checks": count_checks,
        "disjoint_units_reconstruct_overall_for_k03": all(
            v["concordance_reconstructs_all_within_1e-12"]
            for v in evaluation["disjoint_partition_reconciliation"]["per_model_all_vs_partition"]["REF_K03"].values()
        ),
        "concordance_units_total": units("all"),
        "prediction_tied_pairs_total": int(cats["all"]["prediction_tied_pairs"]),
        "prediction_tied_pair_fraction": float(cats["all"]["prediction_tied_pair_fraction"]),
        "half_credit_tied_prediction_equivalent_pairs": 0.5 * float(cats["all"]["prediction_tied_pairs"]),
        "pair_weighted_concordance_from_units": conc("all"),
        "mean_outer_fold_c_primary": k03["primary_mean_outer_fold_c_index"],
        "primary_minus_pair_weighted_concordance": float(
            k03["primary_mean_outer_fold_c_index"] - conc("all")
        ),
    }
    return {
        "schema_version": "m20-pair-strata-audit-v1",
        "aggregate_only_no_patient_identifiers": True,
        "milestone": "M20",
        "config_sha256": context.config_sha,
        "scope": {
            "development_patients": 974,
            "frozen_outer_folds": 15,
            "confirmation_partition_accessed": False,
            "independent_pair_reconstruction": True,
            "official_metric_reference": "lifelines.utils.concordance_index(PROGRESSDAY, -prediction, PROGRESS); exact oracle pair convention cross-checked",
        },
        "comparison_definitions": {
            "primary_metric": "mean over repeats of per-repeat mean outer-fold C-index",
            "pair_count_weighted_within_fold_sensitivity": "sum_fold(pair_count_fold * C_fold) / sum_fold(pair_count_fold); equals aggregate pair-instance weighted concordance",
            "aggregate_diagnostic_concordance_within_stratum": "sum over 15 folds of concordance units / sum over 15 folds of eligible pair instances",
            "weights_semantics": "pair score 1 concordant, 0.5 tied, 0 discordant",
            "overlap_warning": "Only listed disjoint partitions reconstruct overall totals; overlapping categories must not be summed.",
        },
        "reference_k03_pair_audit": {
            "reconciliation": reconciliation,
            "categories": cats,
            "per_fold_rows": k03["fold_rows"],
            "fold_weighted_concordance_reconstructed": k03["aggregate_15fold_pair_instance_weighted_concordance"],
        },
        "disjoint_partition_reconciliation": evaluation["disjoint_partition_reconciliation"],
        "reconstructed_expected_pair_counts": {
            "pair_instances_15fold_total": count("all"),
            "event_event_pair_instances": count("event_event"),
            "event_censor_pair_instances": count("event_censor"),
            "within_initial_stage_iv_pairs": count("within_initial_stage_iv"),
            "within_initial_stage_below_iv_pairs": count("within_initial_stage_below_iv"),
            "cross_initial_stage_supported_pairs": count("cross_initial_stage_supported"),
            "initial_stage_unclassified_pairs": count("initial_stage_unclassified"),
            "initial_stage_one_endpoint_missing_pairs": one_missing,
            "initial_stage_both_endpoints_missing_pairs": both_missing,
            "prediction_tied_pairs": int(cats["all"]["prediction_tied_pairs"]),
            "concordance_units_total": units("all"),
        },
    }

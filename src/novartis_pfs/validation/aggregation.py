"""Repeated-fold metric aggregation and paired candidate-versus-champion deltas."""

from __future__ import annotations

import math
from typing import Any, Mapping, Sequence


class AggregationError(ValueError):
    """Invalid fold/repeat score structure."""


def _ensure_finite_number(value: Any, name: str) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise AggregationError(f"{name} must be a finite numeric value")
    numeric = float(value)
    if not math.isfinite(numeric):
        raise AggregationError(f"{name} must be finite")
    return numeric


def _validate_fold(fold: Mapping[str, Any]) -> dict[str, Any]:
    required = ("outer_fold", "c_index", "comparable_pairs", "n", "events", "censored")
    missing = [key for key in required if key not in fold]
    if missing:
        raise AggregationError(f"Fold record missing fields: {', '.join(missing)}")
    c_value = _ensure_finite_number(fold["c_index"], "c_index")
    if not 0.0 <= c_value <= 1.0:
        raise AggregationError("c_index must lie in [0, 1]")
    pairs = int(fold["comparable_pairs"])
    if pairs <= 0:
        raise AggregationError("Every evaluated fold must have positive comparable pairs")
    n_patients = int(fold["n"])
    events = int(fold["events"])
    censored = int(fold["censored"])
    if events < 0 or censored < 0 or events + censored != n_patients or n_patients <= 0:
        raise AggregationError("Fold event/censoring counts inconsistent with n")
    return {
        "outer_fold": int(fold["outer_fold"]),
        "c_index": c_value,
        "comparable_pairs": pairs,
        "n": n_patients,
        "events": events,
        "censored": censored,
    }


def _sample_sd(values: Sequence[float]) -> float:
    if len(values) < 2:
        return 0.0
    mean = sum(values) / len(values)
    variance = sum((value - mean) ** 2 for value in values) / (len(values) - 1)
    return math.sqrt(variance)


def summarize_repeated_cv(repeat_results: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    """Summarize per-repeat outer-fold results without pooling raw predictions.

    Expected input shape: list of repeats with ``repeat_index``, ``repeat_seed`` and
    ``folds`` (each with outer_fold/c_index/comparable_pairs/n/events/censored).
    Primary summary: mean over repeats of each repeat's mean outer-fold C-index.
    Sensitivity: comparable-pair-count-weighted mean of within-fold C-indices.
    """

    if not repeat_results:
        raise AggregationError("At least one repeat is required")
    repeat_summaries: list[dict[str, Any]] = []
    all_fold_records: list[dict[str, Any]] = []
    repeat_keys: set[tuple[int, int]] = set()
    repeat_means: list[float] = []
    for repeat in repeat_results:
        for key in ("repeat_index", "repeat_seed", "folds"):
            if key not in repeat:
                raise AggregationError(f"Repeat record missing field: {key}")
        repeat_index = int(repeat["repeat_index"])
        repeat_seed = int(repeat["repeat_seed"])
        if (repeat_index, repeat_seed) in repeat_keys:
            raise AggregationError("Duplicate repeat_index/repeat_seed record")
        repeat_keys.add((repeat_index, repeat_seed))
        folds_raw = list(repeat["folds"])
        if not folds_raw:
            raise AggregationError("Each repeat must contain outer folds")
        folds = [_validate_fold(fold) for fold in folds_raw]
        fold_ids = [fold["outer_fold"] for fold in folds]
        if len(set(fold_ids)) != len(fold_ids):
            raise AggregationError("Duplicate outer_fold in repeat")
        c_values = [fold["c_index"] for fold in folds]
        repeat_mean = sum(c_values) / len(c_values)
        repeat_means.append(repeat_mean)
        pairs_values = [fold["comparable_pairs"] for fold in folds]
        repeat_summaries.append(
            {
                "repeat_index": repeat_index,
                "repeat_seed": repeat_seed,
                "fold_count": len(folds),
                "mean_outer_fold_c_index": round(repeat_mean, 12),
                "sd_outer_fold_c_index_ddof1": round(_sample_sd(c_values), 12),
                "fold_min_c_index": min(c_values),
                "fold_max_c_index": max(c_values),
                "total_comparable_pairs": sum(pairs_values),
                "folds": [
                    {**fold, "repeat_index": repeat_index, "repeat_seed": repeat_seed}
                    for fold in folds
                ],
            }
        )
        all_fold_records.extend(repeat_summaries[-1]["folds"])

    all_c = [fold["c_index"] for fold in all_fold_records]
    total_pairs = sum(fold["comparable_pairs"] for fold in all_fold_records)
    pair_weighted = (
        sum(fold["comparable_pairs"] * fold["c_index"] for fold in all_fold_records)
        / total_pairs
    )
    primary = sum(repeat_means) / len(repeat_means)
    return {
        "schema_version": "m3-repeated-cv-summary-v1",
        "repeat_count": len(repeat_summaries),
        "fold_count": len(all_fold_records),
        "primary_mean_outer_fold_c_index": round(primary, 12),
        "primary_definition": "mean over repeats of per-repeat mean outer-fold registry C-index",
        "per_repeat": repeat_summaries,
        "all_outer_fold_c_indices": all_fold_records,
        "fold_sd_ddof1": round(_sample_sd(all_c), 12),
        "fold_min_c_index": min(all_c),
        "fold_max_c_index": max(all_c),
        "fold_range": round(max(all_c) - min(all_c), 12),
        "total_comparable_pairs": total_pairs,
        "pair_count_weighted_within_fold_c_index": round(pair_weighted, 12),
        "sensitivity_definition": (
            "sum(comparable_pairs_fold * c_index_fold) / sum(comparable_pairs_fold) "
            "across all outer validation folds; within-fold C-indices only, never pooled raw predictions"
        ),
        "pooled_global_oof_c_index_computed": False,
        "dependence_note": (
            "Repeated 5-fold partitions overlap across seeds; fold scores are not 15 independent "
            "observations. Use repeat-level variability and paired patient-level resampling "
            "(documented protocol) rather than naive independent-fold confidence intervals."
        ),
    }


def repeat_level_registry_summary(
    repeat_results: Sequence[Mapping[str, Any]],
) -> dict[str, Any]:
    """Explicit repeat-level evaluation interface (alias of summarize_repeated_cv)."""

    return summarize_repeated_cv(repeat_results)


def _fold_map(repeat_results: Sequence[Mapping[str, Any]]) -> dict[tuple[int, int], dict[str, Any]]:
    mapping: dict[tuple[int, int], dict[str, Any]] = {}
    for repeat in repeat_results:
        repeat_seed = int(repeat["repeat_seed"])
        for raw_fold in repeat["folds"]:
            fold = _validate_fold(raw_fold)
            key = (repeat_seed, fold["outer_fold"])
            if key in mapping:
                raise AggregationError("Duplicate repeat_seed/outer_fold entry")
            mapping[key] = fold
    if not mapping:
        raise AggregationError("At least one fold is required")
    return mapping


def paired_fold_deltas(
    candidate_repeats: Sequence[Mapping[str, Any]],
    champion_repeats: Sequence[Mapping[str, Any]],
) -> dict[str, Any]:
    """Compute paired candidate-minus-champion fold/repeat deltas on matched folds."""

    candidate = _fold_map(candidate_repeats)
    champion = _fold_map(champion_repeats)
    if set(candidate) != set(champion):
        missing_c = len(set(champion) - set(candidate))
        missing_ch = len(set(candidate) - set(champion))
        raise AggregationError(
            f"Fold keys differ between candidate and champion "
            f"(candidate_missing={missing_c}, champion_missing={missing_ch})"
        )
    per_fold: list[dict[str, Any]] = []
    deltas_by_seed: dict[int, list[float]] = {}
    for key in sorted(candidate):
        repeat_seed, outer_fold = key
        cand = candidate[key]
        champ = champion[key]
        delta = cand["c_index"] - champ["c_index"]
        deltas_by_seed.setdefault(repeat_seed, []).append(delta)
        per_fold.append(
            {
                "repeat_seed": repeat_seed,
                "outer_fold": outer_fold,
                "candidate_c_index": cand["c_index"],
                "champion_c_index": champ["c_index"],
                "delta_candidate_minus_champion": round(delta, 12),
                "candidate_comparable_pairs": cand["comparable_pairs"],
                "champion_comparable_pairs": champ["comparable_pairs"],
            }
        )
    per_repeat = [
        {
            "repeat_seed": seed,
            "mean_paired_fold_delta": round(sum(values) / len(values), 12),
        }
        for seed, values in sorted(deltas_by_seed.items())
    ]
    repeat_means = [item["mean_paired_fold_delta"] for item in per_repeat]
    all_deltas = [fold["delta_candidate_minus_champion"] for fold in per_fold]
    return {
        "schema_version": "m3-paired-fold-deltas-v1",
        "direction": "candidate minus champion",
        "fold_count": len(per_fold),
        "per_repeat": per_repeat,
        "mean_paired_fold_delta": round(
            sum(repeat_means) / len(repeat_means), 12
        ),
        "primary_definition": (
            "mean over repeats of per-repeat mean paired fold delta (candidate - champion)"
        ),
        "paired_fold_delta_sd_ddof1": round(_sample_sd(all_deltas), 12),
        "per_fold": per_fold,
        "uncertainty_note": (
            "Descriptive paired deltas only; repeated folds overlap. Confirmatory uncertainty "
            "must use predeclared paired patient-level resampling with documented limitations."
        ),
    }

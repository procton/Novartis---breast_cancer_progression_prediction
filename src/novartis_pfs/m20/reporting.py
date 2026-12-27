"""M20 aggregate report construction from verified private fold checkpoints."""

from __future__ import annotations

import csv
import json
import math
from pathlib import Path
from typing import Any, Mapping, Sequence

import numpy as np
from scipy.stats import spearmanr

from novartis_pfs.validation.metric import fold_registry_concordance, pairwise_diagnostics

from .bootstrap_m20 import run_primary_bootstrap_m20, run_targeted_stratum_bootstrap_m20
from .config import (
    ALL_SCENARIOS,
    ENSEMBLE_ORDER,
    ENSEMBLE_TO_COMPARATOR,
    ENSEMBLE_TO_REFERENCE,
    EXPECTED_OBJECTIVE_WEIGHTS,
    EXTENDED_ROBUSTNESS_SCENARIOS,
    FROZEN_ROBUSTNESS_SCENARIOS,
    FROZEN_SCHEDULE_SCENARIOS,
    M20_REPORT_PREFIX,
    OBJECTIVE_ORDER,
    PAIR_CATEGORY_ORDER,
    PRIMARY_COMPARISONS,
    RANKER_ORDER,
    RANKER_TO_COMPARATOR,
    RANKER_TO_REFERENCE,
    canonical_json,
    sha256_text,
)
from .fold import validate_cached_fold_against_reference
from .objective import gini_coefficient
from .pairs import (
    ALL_PAIR_CATEGORIES,
    DISJOINT_PARTITIONS,
    GAP_BINS,
    STAGE_DISJOINT_CATEGORIES,
    build_fold_pair_data,
    evaluate_pair_strata,
)
from .store import M20Store, atomic_write_text


class M20ReportingError(RuntimeError):
    """Invalid checkpoint or report aggregation failure."""


def _sanitize(value: Any) -> Any:
    if isinstance(value, Mapping):
        return {str(k): _sanitize(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_sanitize(v) for v in value]
    if isinstance(value, np.integer):
        return int(value)
    if isinstance(value, np.floating):
        value = float(value)
        return value if math.isfinite(value) else None
    if isinstance(value, np.bool_):
        return bool(value)
    if isinstance(value, np.ndarray):
        return _sanitize(value.tolist())
    return value


def write_json_report(path: Path, payload: Mapping[str, Any]) -> str:
    text = canonical_json(_sanitize(payload))
    atomic_write_text(path, text)
    return sha256_text(text)


def write_csv_report(path: Path, rows: Sequence[Mapping[str, Any]], columns: Sequence[str]) -> str:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    with tmp.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(columns), extrasaction="ignore", lineterminator="\n")
        writer.writeheader()
        for row in rows:
            writer.writerow({c: row.get(c) for c in columns})
    tmp.replace(path)
    return __import__("hashlib").sha256(path.read_bytes()).hexdigest()


def load_and_validate_checkpoints(context: Any, store: M20Store) -> dict[tuple[int, int], dict[str, Any]]:
    checkpoints = {}
    for key in sorted(context.fold_index):
        split_fp = str(context.fold_index[key]["expected"]["fingerprint"])
        ckpt = store.load_fold(key, split_fp)
        if ckpt is None:
            raise M20ReportingError(f"Missing private fold checkpoint at {key}")
        validate_cached_fold_against_reference(context, ckpt, key)
        checkpoints[key] = ckpt
    return checkpoints


def collect_predictions_and_scores(
    context: Any, checkpoints: Mapping[tuple[int, int], Mapping[str, Any]]
) -> dict[str, Any]:
    clean_pred: dict[tuple[int, int], dict[str, np.ndarray]] = {}
    scenario_pred: dict[tuple[int, int], dict[str, dict[str, np.ndarray]]] = {}
    clean_scores: dict[str, dict[tuple[int, int], float]] = {m: {} for m in OBJECTIVE_ORDER}
    scenario_scores: dict[str, dict[str, dict[tuple[int, int], float]]] = {
        m: {sid: {} for sid in ALL_SCENARIOS} for m in OBJECTIVE_ORDER
    }
    for key in sorted(context.fold_index):
        ckpt = checkpoints[key]
        meta = context.fold_index[key]
        val_ids = list(meta["val_ids"])
        times = np.asarray([context.dev_target_lookup[p][1] for p in val_ids], dtype=float)
        events = np.asarray([context.dev_target_lookup[p][0] for p in val_ids], dtype=int)
        clean_pred[key] = {}
        scenario_pred[key] = {}
        for rid in RANKER_ORDER:
            clean_pred[key][rid] = np.asarray(ckpt["ranker_clean_predictions"][rid], dtype=float)
            scenario_pred[key][rid] = {
                sid: np.asarray(ckpt["ranker_scenario_predictions"][rid][sid], dtype=float)
                for sid in ALL_SCENARIOS
            }
        for eid in ENSEMBLE_ORDER:
            clean_pred[key][eid] = np.asarray(ckpt["ensemble_clean_predictions"][eid], dtype=float)
            scenario_pred[key][eid] = {
                sid: np.asarray(ckpt["ensemble_scenario_predictions"][eid][sid], dtype=float)
                for sid in ALL_SCENARIOS
            }
        for mid in OBJECTIVE_ORDER:
            arr = clean_pred[key][mid]
            if len(arr) != len(val_ids) or not bool(np.isfinite(arr).all()):
                raise M20ReportingError(f"Invalid clean predictions for {mid}:{key}")
            score = fold_registry_concordance(times, arr, events)
            if int(score.comparable_pairs) != int(meta["expected"]["comparable_pairs"]):
                raise M20ReportingError(f"Comparable-pair count mismatch for {mid}:{key}")
            clean_scores[mid][key] = float(score.c_index)
            for sid in ALL_SCENARIOS:
                sarr = scenario_pred[key][mid][sid]
                if len(sarr) != len(val_ids) or not bool(np.isfinite(sarr).all()):
                    raise M20ReportingError(f"Invalid scenario predictions for {mid}:{sid}:{key}")
                scenario_scores[mid][sid][key] = float(
                    fold_registry_concordance(times, sarr, events).c_index
                )
    return {
        "clean_predictions": clean_pred,
        "scenario_predictions": scenario_pred,
        "clean_scores": clean_scores,
        "scenario_scores": scenario_scores,
    }


def _repeat_means(context: Any, scores: Mapping[tuple[int, int], float]) -> dict[str, float]:
    out: dict[str, list[float]] = {}
    for key, value in scores.items():
        out.setdefault(str(key[0]), []).append(float(value))
    return {seed: float(np.mean(vals)) for seed, vals in sorted(out.items())}


def aggregate_primary_m20(context: Any, scores: Mapping[tuple[int, int], float]) -> dict[str, Any]:
    fold_values = [float(scores[key]) for key in sorted(scores)]
    repeat_means = _repeat_means(context, scores)
    primary = float(np.mean(list(repeat_means.values())))
    fold_sd = float(np.std(fold_values, ddof=1)) if len(fold_values) > 1 else 0.0
    pairs = np.asarray(
        [int(context.fold_index[key]["expected"]["comparable_pairs"]) for key in sorted(scores)],
        dtype=float,
    )
    scores_arr = np.asarray(fold_values, dtype=float)
    weighted = float(np.sum(pairs * scores_arr) / np.sum(pairs)) if pairs.sum() > 0 else None
    return {
        "primary_c_index": primary,
        "repeat_means": repeat_means,
        "fold_count": len(scores),
        "fold_scores": {f"{k[0]}:{k[1]}": float(scores[k]) for k in sorted(scores)},
        "fold_sd_ddof1": fold_sd,
        "fold_min": float(np.min(scores_arr)),
        "fold_max": float(np.max(scores_arr)),
        "fold_range": float(np.max(scores_arr) - np.min(scores_arr)),
        "comparable_pairs_total_15fold": int(pairs.sum()),
        "pair_count_weighted_within_fold_sensitivity": weighted,
    }


def paired_fold_delta_m20(
    context: Any,
    candidate_scores: Mapping[tuple[int, int], float],
    reference_scores: Mapping[tuple[int, int], float],
) -> dict[str, Any]:
    if set(candidate_scores) != set(reference_scores):
        raise M20ReportingError("Paired fold key mismatch")
    keys = sorted(candidate_scores)
    per_fold = {key: float(candidate_scores[key] - reference_scores[key]) for key in keys}
    cand_primary = aggregate_primary_m20(context, candidate_scores)["primary_c_index"]
    ref_primary = aggregate_primary_m20(context, reference_scores)["primary_c_index"]
    repeat_deltas: dict[str, list[float]] = {}
    for key in keys:
        repeat_deltas.setdefault(str(key[0]), []).append(per_fold[key])
    repeat_mean_deltas = {seed: float(np.mean(vals)) for seed, vals in sorted(repeat_deltas.items())}
    wins = sum(1 for v in per_fold.values() if v > 1e-12)
    losses = sum(1 for v in per_fold.values() if v < -1e-12)
    ties = len(per_fold) - wins - losses
    return {
        "observed_primary_delta": float(cand_primary - ref_primary),
        "candidate_primary": float(cand_primary),
        "reference_primary": float(ref_primary),
        "fold_deltas": {f"{k[0]}:{k[1]}": float(per_fold[k]) for k in keys},
        "fold_wins": wins,
        "fold_losses": losses,
        "fold_ties": ties,
        "nonnegative_fold_count": wins + ties,
        "positive_repeat_delta_count": sum(1 for v in repeat_mean_deltas.values() if v > 1e-12),
        "repeat_mean_deltas": repeat_mean_deltas,
        "min_fold_delta": float(min(per_fold.values())),
        "max_fold_delta": float(max(per_fold.values())),
    }


def _scenario_primary(context: Any, scores: Mapping[tuple[int, int], float]) -> dict[str, Any]:
    return {
        "primary_c_index": aggregate_primary_m20(context, scores)["primary_c_index"],
        "repeat_means": aggregate_primary_m20(context, scores)["repeat_means"],
        "fold_scores": {f"{k[0]}:{k[1]}": float(scores[k]) for k in sorted(scores)},
    }


def build_cv_results(
    context: Any,
    scores: Mapping[str, Mapping[tuple[int, int], float]],
    *,
    panel_type: str,
) -> dict[str, Any]:
    order = RANKER_ORDER if panel_type == "ranker" else ENSEMBLE_ORDER
    comparator_map = RANKER_TO_COMPARATOR if panel_type == "ranker" else ENSEMBLE_TO_COMPARATOR
    rows = {}
    for mid in order:
        agg = aggregate_primary_m20(context, scores[mid])
        comp_id = comparator_map[mid]
        delta = None
        if comp_id is not None:
            delta = paired_fold_delta_m20(context, scores[mid], scores[comp_id])
        formula = (
            EXPECTED_OBJECTIVE_WEIGHTS[mid]
            if panel_type == "ranker"
            else {
                "component_a": 1.0 / 3.0,
                "component_b": 1.0 / 3.0,
                "component_c_ranker": ENSEMBLE_ORDER.index(mid),
            }
        )
        rows[mid] = {
            "candidate_id": mid,
            "panel_type": panel_type,
            "role": "reference" if comp_id is None else "candidate",
            "formula_or_weights": formula,
            "primary_comparator_id": comp_id,
            **agg,
            "paired_delta_vs_primary_comparator": delta,
        }
    return {
        "schema_version": f"m20-{panel_type}-cv-results-v1",
        "aggregate_only_no_patient_identifiers": True,
        "milestone": "M20",
        "config_sha256": context.config_sha,
        "experiment_fingerprint": context.fingerprint,
        "scope": {
            "development_patients": 974,
            "frozen_outer_folds": 15,
            "repeat_seeds": [2027, 2028, 2029],
            "confirmation_partition_accessed": False,
            "primary_metric": "mean over repeats of per-repeat mean within-outer-fold registry Harrell C-index",
            "no_pooled_raw_risk_c_index": True,
        },
        "candidates": rows,
    }


def _group_summary(
    scenario_primary_candidate: Mapping[str, float],
    scenario_primary_reference: Mapping[str, float],
    group_ids: Sequence[str],
) -> dict[str, Any]:
    cand = [float(scenario_primary_candidate[s]) for s in group_ids]
    ref = [float(scenario_primary_reference[s]) for s in group_ids]
    deltas = [c - r for c, r in zip(cand, ref)]
    worst_cand_sid = min(group_ids, key=lambda s: (scenario_primary_candidate[s], s))
    worst_ref_sid = min(group_ids, key=lambda s: (scenario_primary_reference[s], s))
    min_delta_idx = int(np.argmin(np.asarray(deltas)))
    return {
        "scenario_count": len(group_ids),
        "scenarios": list(group_ids),
        "candidate_scenario_primaries": {s: float(scenario_primary_candidate[s]) for s in group_ids},
        "reference_scenario_primaries": {s: float(scenario_primary_reference[s]) for s in group_ids},
        "matched_candidate_minus_reference_delta_by_scenario": {s: float(c - r) for s, c, r in zip(group_ids, cand, ref)},
        "worst_candidate_scenario": worst_cand_sid,
        "worst_candidate_score": float(scenario_primary_candidate[worst_cand_sid]),
        "worst_reference_scenario": worst_ref_sid,
        "worst_reference_score": float(scenario_primary_reference[worst_ref_sid]),
        "worst_score_delta_definition": "candidate_minimum_scenario_score_minus_reference_minimum_scenario_score",
        "worst_score_delta": float(scenario_primary_candidate[worst_cand_sid] - scenario_primary_reference[worst_ref_sid]),
        "worst_paired_scenario_delta_scenario": group_ids[min_delta_idx],
        "worst_paired_scenario_delta": float(min(deltas)),
        "mean_matched_scenario_delta": float(np.mean(deltas)),
        "mean_candidate_score": float(np.mean(cand)),
        "mean_reference_score": float(np.mean(ref)),
        "positive_matched_scenario_delta_count": int(sum(1 for d in deltas if d > 1e-12)),
        "nonnegative_matched_scenario_delta_count": int(sum(1 for d in deltas if d >= -1e-12)),
    }


def build_robustness_and_schedule(
    context: Any,
    scenario_scores: Mapping[str, Mapping[str, Mapping[tuple[int, int], float]]],
    clean_predictions: Mapping[tuple[int, int], Mapping[str, np.ndarray]],
    scenario_predictions: Mapping[tuple[int, int], Mapping[str, Mapping[str, np.ndarray]]],
) -> tuple[dict[str, Any], dict[str, Any]]:
    primaries: dict[str, dict[str, dict[str, Any]]] = {}
    for mid in OBJECTIVE_ORDER:
        primaries[mid] = {}
        for sid in ALL_SCENARIOS:
            primaries[mid][sid] = _scenario_primary(context, scenario_scores[mid][sid])
    model_reference = {**RANKER_TO_REFERENCE, **ENSEMBLE_TO_REFERENCE}
    comparator_map = {**RANKER_TO_COMPARATOR, **ENSEMBLE_TO_COMPARATOR}
    groups = {
        "frozen_robustness_13": FROZEN_ROBUSTNESS_SCENARIOS,
        "extended_robustness_19": EXTENDED_ROBUSTNESS_SCENARIOS,
        "schedule_7": FROZEN_SCHEDULE_SCENARIOS,
        "all_26": ALL_SCENARIOS,
    }
    by_model: dict[str, Any] = {}
    for mid in OBJECTIVE_ORDER:
        ref_id = model_reference[mid]
        ref_primaries = {sid: primaries[ref_id][sid]["primary_c_index"] for sid in ALL_SCENARIOS}
        cand_primaries = {sid: primaries[mid][sid]["primary_c_index"] for sid in ALL_SCENARIOS}
        group_by_name = {
            gname: _group_summary(cand_primaries, ref_primaries, sids)
            for gname, sids in groups.items()
        }
        # Representation-invariant scenarios: scenario predictions exactly equal clean predictions all folds.
        invariant = []
        max_abs_diff_by_scenario = {}
        for sid in ALL_SCENARIOS:
            max_diff = 0.0
            for key in sorted(context.fold_index):
                d = float(
                    np.max(
                        np.abs(
                            np.asarray(scenario_predictions[key][mid][sid], dtype=float)
                            - np.asarray(clean_predictions[key][mid], dtype=float)
                        )
                    )
                )
                max_diff = max(max_diff, d)
            max_abs_diff_by_scenario[sid] = max_diff
            if max_diff <= 1e-12:
                invariant.append(sid)
        by_model[mid] = {
            "candidate_id": mid,
            "reference_id": ref_id,
            "scenario_primaries": cand_primaries,
            "scenario_repeat_means": {sid: primaries[mid][sid]["repeat_means"] for sid in ALL_SCENARIOS},
            "scenario_matched_deltas_vs_reference": {
                sid: float(cand_primaries[sid] - ref_primaries[sid]) for sid in ALL_SCENARIOS
            },
            "groups": group_by_name,
            "representation_invariant_scenarios_exact_prediction_equality_to_clean": invariant,
            "max_abs_prediction_difference_vs_clean_by_scenario": max_abs_diff_by_scenario,
            "reference_scenario_primaries": ref_primaries,
        }
    robustness = {
        "schema_version": "m20-robustness-results-v1",
        "aggregate_only_no_patient_identifiers": True,
        "milestone": "M20",
        "config_sha256": context.config_sha,
        "experiment_fingerprint": context.fingerprint,
        "scope": {
            "validation_only_perturbations": True,
            "outcomes_unchanged_all_stresses": True,
            "same_clean_fitted_state_reused": True,
            "no_stressed_preprocessing_refit": True,
            "all_26_scenarios": list(ALL_SCENARIOS),
            "frozen_robustness_13": list(FROZEN_ROBUSTNESS_SCENARIOS),
            "extended_robustness_19": list(EXTENDED_ROBUSTNESS_SCENARIOS),
            "schedule_7": list(FROZEN_SCHEDULE_SCENARIOS),
            "pseudo_domain_analysis": "Included in build_and_write_all_reports as separate descriptive output.",
        },
        "definitions": {
            "scenario_primary": "mean over repeats of per-repeat mean outer-fold C-index on stressed validation features",
            "matched_candidate_minus_reference_delta": "candidate scenario primary minus reference scenario primary in the same scenario",
            "worst_score_delta": "candidate minimum scenario score minus reference minimum scenario score; minima may come from different scenarios",
            "worst_paired_scenario_delta": "minimum over scenarios of same-scenario candidate-minus-reference delta",
            "mean_matched_delta": "mean over scenarios of same-scenario candidate-minus-reference delta",
        },
        "by_model": by_model,
        "limitations": [
            "Hypothetical registry validation perturbations only; not clinical-trial performance and not independent confirmation.",
            "Feature-block scenarios that do not affect a representation are reported as exact prediction-equality/invariant rather than independent stress evidence.",
        ],
    }
    schedule_by_model = {}
    for mid in OBJECTIVE_ORDER:
        rows = {}
        for sid in FROZEN_SCHEDULE_SCENARIOS:
            rows[sid] = {
                "primary_c_index": primaries[mid][sid]["primary_c_index"],
                "repeat_means": primaries[mid][sid]["repeat_means"],
                "fold_scores": primaries[mid][sid]["fold_scores"],
                "matched_delta_vs_reference": float(
                    primaries[mid][sid]["primary_c_index"]
                    - primaries[model_reference[mid]][sid]["primary_c_index"]
                ),
            }
        schedule_by_model[mid] = {
            "candidate_id": mid,
            "reference_id": model_reference[mid],
            "scenarios": rows,
            "group_summary": by_model[mid]["groups"]["schedule_7"],
        }
    schedule = {
        "schema_version": "m20-schedule-results-v1",
        "aggregate_only_no_patient_identifiers": True,
        "milestone": "M20",
        "config_sha256": context.config_sha,
        "experiment_fingerprint": context.fingerprint,
        "scope": {
            "schedule_scenarios": list(FROZEN_SCHEDULE_SCENARIOS),
            "validation_only_perturbations": True,
            "outcomes_unchanged": True,
            "same_clean_fitted_state_reused": True,
        },
        "by_model": schedule_by_model,
    }
    return robustness, schedule


def build_effective_weight_report(
    context: Any, checkpoints: Mapping[tuple[int, int], Mapping[str, Any]]
) -> dict[str, Any]:
    by_ranker: dict[str, Any] = {}
    for rid in RANKER_ORDER:
        per_fold = {}
        optimization_by_fold = {}
        for key in sorted(context.fold_index):
            per_fold[f"{key[0]}:{key[1]}"] = dict(checkpoints[key]["effective_weight_diagnostics"][rid])
            objective = checkpoints[key]["objective_diagnostics"][rid]
            optimization_by_fold[f"{key[0]}:{key[1]}"] = {
                "objective_value_recomputed": objective.get("objective_value_recomputed"),
                "objective_value_recomputed_or_optimizer": objective.get("objective_value_recomputed"),
                "optimizer_success": objective.get("optimizer_success"),
                "convergence_status": objective.get("convergence_status"),
                "iterations": objective.get("iterations"),
                "nit": objective.get("nit"),
                "nfev": objective.get("nfev"),
                "gradient_inf_norm": objective.get("gradient_inf_norm"),
                "gradient_l2_norm": objective.get("gradient_l2_norm"),
                "optimizer_message": objective.get("optimizer_message"),
                "fit_path": objective.get("fit_path"),
                "n_pairs_total": objective.get("n_pairs_total"),
                "pair_counts_by_component": objective.get("pair_counts_by_component"),
                "l2": objective.get("l2"),
                "max_iter": objective.get("max_iter"),
            }
        values = list(per_fold.values())
        def _mean(field: str) -> float:
            return float(np.mean([float(v[field]) for v in values]))
        def _min(field: str) -> float:
            return float(np.min([float(v[field]) for v in values]))
        def _max(field: str) -> float:
            return float(np.max([float(v[field]) for v in values]))
        summary = {
            "fold_count": len(per_fold),
            "pair_count_total_mean_min_max": [_mean("pair_count_total"), _min("pair_count_total"), _max("pair_count_total")],
            "effective_pair_sample_size_mean_min_max": [
                _mean("effective_pair_sample_size"), _min("effective_pair_sample_size"), _max("effective_pair_sample_size")
            ],
            "effective_pair_sample_size_fraction_mean_min_max": [
                _mean("effective_pair_sample_size_fraction_of_unweighted_pairs"),
                _min("effective_pair_sample_size_fraction_of_unweighted_pairs"),
                _max("effective_pair_sample_size_fraction_of_unweighted_pairs"),
            ],
            "patient_influence_gini_mean_max": [
                float(np.mean([v["patient_cumulative_pair_influence"]["gini_coefficient"] for v in values])),
                float(np.max([v["patient_cumulative_pair_influence"]["gini_coefficient"] for v in values])),
            ],
            "top_1pct_patient_share_mean_max": [
                float(np.mean([v["patient_cumulative_pair_influence"]["top_1pct_patient_influence_share"] for v in values])),
                float(np.max([v["patient_cumulative_pair_influence"]["top_1pct_patient_influence_share"] for v in values])),
            ],
            "top_5pct_patient_share_mean_max": [
                float(np.mean([v["patient_cumulative_pair_influence"]["top_5pct_patient_influence_share"] for v in values])),
                float(np.max([v["patient_cumulative_pair_influence"]["top_5pct_patient_influence_share"] for v in values])),
            ],
            "event_event_weight_share_mean_min_max": [
                float(np.mean([v["event_event_total_pair_weight_share"] for v in values])),
                float(np.min([v["event_event_total_pair_weight_share"] for v in values])),
                float(np.max([v["event_event_total_pair_weight_share"] for v in values])),
            ],
            "event_censor_weight_share_mean_min_max": [
                float(np.mean([v["event_censor_total_pair_weight_share"] for v in values])),
                float(np.min([v["event_censor_total_pair_weight_share"] for v in values])),
                float(np.max([v["event_censor_total_pair_weight_share"] for v in values])),
            ],
            "stage_weight_shares_mean": {
                key: float(np.mean([v[key] for v in values]))
                for key in (
                    "within_initial_stage_iv_weight_share",
                    "within_initial_stage_below_iv_weight_share",
                    "cross_initial_stage_supported_weight_share",
                    "initial_stage_unclassified_weight_share",
                )
            },
            "locked_component_owned_weight_sums": dict(values[0]["component_owned_effective_weight_sums"]),
            "component_pair_counts_mean": {
                key: float(np.mean([v["component_pair_counts"][key] for v in values]))
                for key in values[0]["component_pair_counts"]
            },
            "relative_effective_pair_weight_quantiles_mean": {
                q: float(np.mean([v["relative_effective_pair_weight_distribution_vs_uniform"]["quantiles"][q] for v in values]))
                for q in values[0]["relative_effective_pair_weight_distribution_vs_uniform"]["quantiles"]
            },
        }
        by_ranker[rid] = {
            "summary": summary,
            "optimization_convergence_summary": {
                "all_folds_optimizer_success": all(bool(v["optimizer_success"]) for v in optimization_by_fold.values()),
                "all_folds_convergence_status_converged": all(v["convergence_status"] == "converged" for v in optimization_by_fold.values()),
                "iterations_mean_min_max": [
                    float(np.mean([float(v["iterations"]) for v in optimization_by_fold.values()])),
                    int(min(int(v["iterations"]) for v in optimization_by_fold.values())),
                    int(max(int(v["iterations"]) for v in optimization_by_fold.values())),
                ],
                "gradient_inf_norm_mean_max": [
                    float(np.mean([float(v["gradient_inf_norm"]) for v in optimization_by_fold.values()])),
                    float(max(float(v["gradient_inf_norm"]) for v in optimization_by_fold.values())),
                ],
                "objective_value_mean_min_max": [
                    float(np.mean([float(v["objective_value_recomputed"]) for v in optimization_by_fold.values()])),
                    float(min(float(v["objective_value_recomputed"]) for v in optimization_by_fold.values())),
                    float(max(float(v["objective_value_recomputed"]) for v in optimization_by_fold.values())),
                ],
                "per_fold": optimization_by_fold,
            },
            "per_fold": per_fold,
        }
    return {
        "schema_version": "m20-effective-weight-diagnostics-v1",
        "aggregate_only_no_patient_identifiers": True,
        "milestone": "M20",
        "config_sha256": context.config_sha,
        "experiment_fingerprint": context.fingerprint,
        "definitions": {
            "pair_weight_sum": "one across optional pairs; each active component coefficient is divided by that component's eligible pair count",
            "effective_pair_sample_size": "1 / sum(pair_weight^2); concentration diagnostic only, never independent sample size",
            "patient_cumulative_pair_influence": "sum of incident pair weights; each pair weight contributes to both endpoints; total across patients = 2; top shares and Gini over all training patients",
            "event_event_weight_share": "sum of pair weights for observed-event -> later observed-event pairs",
            "stage_weight_shares": "disjoint categories within-IV, within-below-IV, cross-supported, unclassified; sum to one",
            "overlapping_conditional_components": "component-owned weight sums sum to one; mask-total weights can exceed one because pair may receive contributions from multiple conditional losses, but effective pair-weight vector already sums to one",
        },
        "by_ranker": by_ranker,
    }


def build_coefficient_stability(
    context: Any, checkpoints: Mapping[tuple[int, int], Mapping[str, Any]]
) -> dict[str, Any]:
    keys = sorted(context.fold_index)
    feature_names_by_fold = {
        key: [str(v) for v in checkpoints[key]["transfer_encoded_feature_names"]] for key in keys
    }
    for key in keys:
        expected_len = len(feature_names_by_fold[key])
        for rid in RANKER_ORDER:
            if len(checkpoints[key]["ranker_coefficients"][rid]) != expected_len:
                raise M20ReportingError("Ranker coefficient/name length mismatch within fold")
    coefs: dict[str, dict[tuple[int, int], dict[str, float]]] = {
        rid: {
            key: {
                name: float(value)
                for name, value in zip(feature_names_by_fold[key], checkpoints[key]["ranker_coefficients"][rid])
            }
            for key in keys
        }
        for rid in RANKER_ORDER
    }
    feature_counts_per_fold = {f"{k[0]}:{k[1]}": len(feature_names_by_fold[k]) for k in keys}
    common_features_all_folds = sorted(
        set.intersection(*(set(feature_names_by_fold[k]) for k in keys))
    )

    def _aligned(rid: str, key: tuple[int, int], names: Sequence[str]) -> np.ndarray:
        return np.asarray([coefs[rid][key][n] for n in names], dtype=float)

    def corr(a: np.ndarray, b: np.ndarray) -> tuple[float | None, float | None]:
        if len(a) < 2 or float(np.std(a)) == 0.0 or float(np.std(b)) == 0.0:
            return None, None
        p = float(np.corrcoef(a, b)[0, 1])
        s = float(spearmanr(a, b).statistic)
        return (p if math.isfinite(p) else None, s if math.isfinite(s) else None)

    fold_corr_vs_r0 = {}
    for rid in RANKER_ORDER:
        fold_corr_vs_r0[rid] = {}
        for key in keys:
            names = feature_names_by_fold[key]
            vec = _aligned(rid, key, names)
            r0_vec = _aligned("R0_UNIFORM", key, names)
            p, s = corr(vec, r0_vec)
            fold_corr_vs_r0[rid][f"{key[0]}:{key[1]}"] = {
                "pearson": p,
                "spearman": s,
                "max_abs_coefficient_difference": float(np.max(np.abs(vec - r0_vec))),
                "coefficient_l2_norm": float(np.linalg.norm(vec)),
                "coefficient_l1_norm": float(np.sum(np.abs(vec))),
                "encoded_feature_count": len(names),
            }
    fold_to_fold = {}
    for rid in RANKER_ORDER:
        pears = []
        spears = []
        common_counts = []
        for i in range(len(keys)):
            for j in range(i + 1, len(keys)):
                common_i_j = sorted(set(feature_names_by_fold[keys[i]]) & set(feature_names_by_fold[keys[j]]))
                p, s = corr(_aligned(rid, keys[i], common_i_j), _aligned(rid, keys[j], common_i_j))
                if p is not None:
                    pears.append(p)
                    spears.append(s)
                    common_counts.append(len(common_i_j))
        arr = np.stack([_aligned(rid, key, common_features_all_folds) for key in keys], axis=0)
        sign_mean = np.sign(arr)
        sign_consistency = []
        for k in range(arr.shape[1]):
            signs = sign_mean[:, k]
            nonzero = signs[signs != 0]
            if len(nonzero) == 0:
                sign_consistency.append(1.0)
            else:
                max_frac = max(np.mean(nonzero > 0), np.mean(nonzero < 0))
                sign_consistency.append(float(max_frac))
        fold_to_fold[rid] = {
            "fold_count": len(keys),
            "pairwise_fold_count": len(pears),
            "pairwise_fold_common_feature_count_min": int(min(common_counts)) if common_counts else 0,
            "pairwise_fold_common_feature_count_max": int(max(common_counts)) if common_counts else 0,
            "common_features_present_all_15_folds_count": len(common_features_all_folds),
            "pairwise_fold_coefficient_pearson_mean": float(np.mean(pears)) if pears else None,
            "pairwise_fold_coefficient_pearson_min": float(np.min(pears)) if pears else None,
            "pairwise_fold_coefficient_pearson_max": float(np.max(pears)) if pears else None,
            "pairwise_fold_coefficient_spearman_mean": float(np.mean(spears)) if spears else None,
            "pairwise_fold_coefficient_spearman_min": float(np.min(spears)) if spears else None,
            "pairwise_fold_coefficient_spearman_max": float(np.max(spears)) if spears else None,
            "mean_abs_coefficient_across_common_all_fold_features": float(np.mean(np.abs(arr))),
            "coefficient_std_across_folds_common_all_fold_features_mean": float(np.mean(np.std(arr, axis=0, ddof=1))),
            "features_sign_consistent_fraction_mean": float(np.mean(sign_consistency)) if sign_consistency else None,
            "features_sign_consistency_at_least_80pct_count": int(sum(1 for v in sign_consistency if v >= 0.8)),
            "common_features_present_all_folds_count": len(common_features_all_folds),
            "coefficient_l2_norm_fold_mean": float(np.mean([fold_corr_vs_r0[rid][f"{k[0]}:{k[1]}"]["coefficient_l2_norm"] for k in keys])),
        }
    return {
        "schema_version": "m20-coefficient-stability-v1",
        "aggregate_only_no_patient_identifiers": True,
        "milestone": "M20",
        "config_sha256": context.config_sha,
        "experiment_fingerprint": context.fingerprint,
        "encoded_feature_count_by_fold": feature_counts_per_fold,
        "encoded_feature_count_min": int(min(feature_counts_per_fold.values())),
        "encoded_feature_count_max": int(max(feature_counts_per_fold.values())),
        "common_encoded_features_present_all_15_folds_count": len(common_features_all_folds),
        "common_encoded_features_present_all_15_folds_sha256": sha256_text("\n".join(common_features_all_folds) + "\n"),
        "definitions": {
            "fold_to_fold": "pairwise correlation across all 15 outer-fold coefficient vectors for each ranker on common encoded feature order",
            "coefficient_correlation_against_R0": "within-fold Pearson and Spearman coefficient correlation against uniform R0",
        },
        "fold_coefficient_correlation_against_R0": fold_corr_vs_r0,
        "fold_to_fold_stability": fold_to_fold,
    }


def build_targeted_pair_results(
    context: Any, clean_predictions: Mapping[tuple[int, int], Mapping[str, Sequence[float]]]
) -> dict[str, Any]:
    fold_data = [build_fold_pair_data(context, key) for key in sorted(context.fold_index)]
    comparisons = list(PRIMARY_COMPARISONS)
    evaluation = evaluate_pair_strata(
        fold_data=fold_data,
        predictions_by_fold=clean_predictions,
        model_ids=OBJECTIVE_ORDER,
        comparisons=comparisons,
        categories=ALL_PAIR_CATEGORIES,
    )
    return {
        "schema_version": "m20-targeted-pair-results-v1",
        "aggregate_only_no_patient_identifiers": True,
        "milestone": "M20",
        "config_sha256": context.config_sha,
        "experiment_fingerprint": context.fingerprint,
        "scope": {
            "development_patients": 974,
            "frozen_outer_folds": 15,
            "clean_oof_predictions_only": True,
            "outcomes_used_only_for_pair_scoring": True,
            "pair_instance_counts_repeat_development_patients_across_three_repeats": True,
            "later_censor_gap_lower_bound_note": "For event/censor pairs, observed gap is a lower bound on latent progression-time separation and is not called a known progression-time difference.",
            "metric_conventions": "exact Harrell admissible pairs; prediction ties contribute half credit; event/event equal-time ties excluded; event/censor equal-time pairs included",
        },
        "definitions": {
            "aggregate_15fold_pair_instance_weighted_concordance": "concordance units / eligible pair instances across all 15 folds",
            "unique_contributing_development_patients_any_repeat": "number of distinct development patients appearing in that stratum in at least one of the three repeats",
            "recovered_equivalent_pairs": "sum over pairs of max(score_candidate - score_reference, 0), pair score in {0,0.5,1}",
            "lost_equivalent_pairs": "sum over pairs of max(score_reference - score_candidate, 0)",
            "net_equivalent_pair_change": "recovered minus lost; equals candidate units minus reference units",
            "contribution_to_aggregate_pair_weighted_improvement": "net equivalent pair change divided by total all-pair instances across 15 folds",
            "pair_ranking_disagreement": "sign of candidate risk difference differs from sign of reference risk difference on the same comparable pair",
            "overlap_warning": "Many strata overlap and must not be summed; only listed disjoint partitions reconstruct overall pair counts and units.",
            "targeted_pair_metric": "targeted improvement uses aggregate_15fold_pair_instance_weighted_concordance",
        },
        "disjoint_partitions": {k: list(v) for k, v in DISJOINT_PARTITIONS.items()},
        "overlapping_categories": sorted(
            {
                "observed_gap_le_365", "short_event_event_le_365", "within_initial_stage_supported",
                "event_censor_equal_time", "event_event", "event_censor",
                "within_initial_stage_iv", "within_initial_stage_below_iv",
                "cross_initial_stage_supported", "initial_stage_unclassified",
                "gap_0_180", "gap_181_365", "gap_366_730", "gap_gt_730",
            }
        ),
        "panel_targeted_strata_by_ranker": {
            row["ranker_id"]: list(row["targeted_pair_strata"])
            for row in context.config["objective_panel"]
        },
        "model_diagnostics": evaluation["model_diagnostics"],
        "comparison_diagnostics": evaluation["comparison_diagnostics"],
        "disjoint_partition_reconciliation": evaluation["disjoint_partition_reconciliation"],
        "total_pair_instances_15fold": evaluation["total_pair_instances_15fold"],
    }


def build_domain_diagnostics(
    context: Any,
    clean_predictions: Mapping[tuple[int, int], Mapping[str, Sequence[float]]],
) -> dict[str, Any]:
    keys = sorted(context.fold_index)
    dev_index = {pid: i for i, pid in enumerate(context.dev_ids)}
    comparator_map = {**RANKER_TO_COMPARATOR, **ENSEMBLE_TO_COMPARATOR}
    # Within-domain descriptive scores.
    within_scores: dict[str, dict[str, dict[str, float]]] = {
        domain: {mid: {} for mid in OBJECTIVE_ORDER} for domain in context.domain_names
    }
    for key in keys:
        val_ids = list(context.fold_index[key]["val_ids"])
        idx = np.asarray([dev_index[p] for p in val_ids], dtype=int)
        times = np.asarray([context.dev_target_lookup[p][1] for p in val_ids], dtype=float)
        events = np.asarray([context.dev_target_lookup[p][0] for p in val_ids], dtype=int)
        for domain in context.domain_names:
            mask = np.asarray(context.domain_masks[domain][idx], dtype=bool)
            if int(mask.sum()) == 0:
                continue
            for mid in OBJECTIVE_ORDER:
                pred = np.asarray(clean_predictions[key][mid], dtype=float)
                diag = pairwise_diagnostics(times[mask], pred[mask], events[mask])
                if diag.comparable_pairs > 0 and diag.c_index is not None:
                    within_scores[domain][mid][key] = float(diag.c_index)
    within_out = {}
    for domain in context.domain_names:
        rec = context.domain_records[domain]
        by_model = {}
        for mid in OBJECTIVE_ORDER:
            fold_scores = within_scores[domain][mid]
            if not fold_scores:
                by_model[mid] = {"valid_fold_count": 0, "primary_mean_over_valid_folds": None}
                continue
            repeat_vals: dict[str, list[float]] = {}
            for (seed, _fold), value in fold_scores.items():
                repeat_vals.setdefault(str(seed), []).append(float(value))
            repeat_means = {s: float(np.mean(v)) for s, v in sorted(repeat_vals.items())}
            comp_id = comparator_map[mid]
            delta = None
            if comp_id is not None:
                common = sorted(set(fold_scores) & set(within_scores[domain][comp_id]))
                if common:
                    delta = float(
                        np.mean([fold_scores[k] - within_scores[domain][comp_id][k] for k in common])
                    )
            by_model[mid] = {
                "valid_fold_count": len(fold_scores),
                "primary_mean_over_repeats": float(np.mean(list(repeat_means.values()))),
                "repeat_means": repeat_means,
                "mean_paired_fold_delta_vs_comparator": delta,
                "fold_scores": {f"{k[0]}:{k[1]}": float(v) for k, v in sorted(fold_scores.items())},
            }
        within_out[domain] = {
            "axis_id": context.domain_axis[domain],
            "adequacy_status": rec.get("adequacy_status"),
            "support": {
                "n_patients": rec.get("n_patients"),
                "events": rec.get("events"),
                "censored": rec.get("censored"),
                "comparable_pairs": rec.get("comparable_pairs"),
            },
            "by_model": by_model,
        }
    # Cross-domain pair behavior for opposite domains on each axis.
    fold_data = {key: build_fold_pair_data(context, key) for key in keys}
    cross_units: dict[str, dict[str, dict[str, float]]] = {
        axis: {mid: {"units": 0.0, "pairs": 0.0} for mid in OBJECTIVE_ORDER} for axis in context.axis_domains
    }
    for key in keys:
        fd = fold_data[key]
        val_idx = np.asarray([dev_index[p] for p in fd.val_ids], dtype=int)
        for axis, (d1, d2) in context.axis_domains.items():
            m1 = np.asarray(context.domain_masks[d1][val_idx], dtype=bool)
            m2 = np.asarray(context.domain_masks[d2][val_idx], dtype=bool)
            mask = (m1[fd.a_idx] & m2[fd.b_idx]) | (m2[fd.a_idx] & m1[fd.b_idx])
            count = int(mask.sum())
            if count == 0:
                continue
            for mid in OBJECTIVE_ORDER:
                pred = np.asarray(clean_predictions[key][mid], dtype=float)
                diff = pred[fd.a_idx[mask]] - pred[fd.b_idx[mask]]
                units = float(np.sum((diff > 0.0).astype(float) + 0.5 * (diff == 0.0).astype(float)))
                cross_units[axis][mid]["units"] += units
                cross_units[axis][mid]["pairs"] += count
    cross_out = {}
    for axis, (d1, d2) in context.axis_domains.items():
        by_model = {}
        for mid in OBJECTIVE_ORDER:
            pairs = cross_units[axis][mid]["pairs"]
            units = cross_units[axis][mid]["units"]
            conc = float(units / pairs) if pairs > 0 else None
            comp_id = comparator_map[mid]
            ref = None
            if comp_id is not None and cross_units[axis][comp_id]["pairs"] > 0:
                ref = float(cross_units[axis][comp_id]["units"] / cross_units[axis][comp_id]["pairs"])
            by_model[mid] = {
                "eligible_pair_count_15fold_instances": int(pairs),
                "aggregate_cross_domain_pair_weighted_concordance": conc,
                "delta_vs_comparator": (None if conc is None or ref is None else float(conc - ref)),
            }
        cross_out[axis] = {
            "domains": [d1, d2],
            "by_model": by_model,
        }
    return {
        "schema_version": "m20-domain-diagnostics-v1",
        "aggregate_only_no_patient_identifiers": True,
        "milestone": "M20",
        "config_sha256": context.config_sha,
        "experiment_fingerprint": context.fingerprint,
        "scope": {
            "accepted_pseudo_domain_definitions_only": True,
            "descriptive_only_no_subgroup_optimization_or_selection": True,
            "overlapping_axes_are_not_independent_replicates": True,
            "registry_proxies_not_trial_populations": True,
        },
        "within_domain_descriptive": within_out,
        "cross_domain_pair_behavior_descriptive": cross_out,
    }


def build_paired_comparisons_m20(
    context: Any,
    clean_predictions: Mapping[tuple[int, int], Mapping[str, Sequence[float]]],
    clean_scores: Mapping[str, Mapping[tuple[int, int], float]],
    primary_metrics: Mapping[str, Mapping[str, Any]],
) -> dict[str, Any]:
    observed_primary = {mid: float(primary_metrics[mid]["primary_c_index"]) for mid in OBJECTIVE_ORDER}
    primary = run_primary_bootstrap_m20(
        context=context,
        clean_predictions=clean_predictions,
        observed_primary_by_model=observed_primary,
        comparisons=PRIMARY_COMPARISONS,
    )
    # Add fold/repeat summaries to each primary comparison.
    for entry in primary["comparisons"]:
        cand = entry["candidate"]
        ref = entry["champion"]
        fold_summary = paired_fold_delta_m20(context, clean_scores[cand], clean_scores[ref])
        entry.update(
            {
                "fold_wins": fold_summary["fold_wins"],
                "fold_losses": fold_summary["fold_losses"],
                "fold_ties": fold_summary["fold_ties"],
                "nonnegative_fold_count": fold_summary["nonnegative_fold_count"],
                "positive_repeat_delta_count": fold_summary["positive_repeat_delta_count"],
                "repeat_mean_deltas": fold_summary["repeat_mean_deltas"],
                "min_fold_delta": fold_summary["min_fold_delta"],
                "max_fold_delta": fold_summary["max_fold_delta"],
                "valid_replicates": primary["valid_replicates"],
                "skipped_degenerate_replicates": primary["skipped_degenerate_replicates"],
            }
        )
    targeted = run_targeted_stratum_bootstrap_m20(
        context=context,
        clean_predictions=clean_predictions,
        strata_to_evaluate=(
            "observed_gap_le_365",
            "short_event_event_le_365",
            "within_initial_stage_supported",
        ),
        comparisons=PRIMARY_COMPARISONS,
    )
    return {
        "schema_version": "m20-paired-comparisons-v1",
        "aggregate_only_no_patient_identifiers": True,
        "milestone": "M20",
        "config_sha256": context.config_sha,
        "experiment_fingerprint": context.fingerprint,
        "scope": {
            "bootstrap_replicates": 2000,
            "seed": 3201,
            "paired_patient_level": True,
            "common_patient_weights_across_models_and_repeats": True,
            "fixed_oof_predictions_no_refitting": True,
            "stratification": "event status x five frozen observed-time strata",
            "bootstrap_frequencies_not_posterior_probabilities": True,
            "primary_comparisons": [list(x) for x in PRIMARY_COMPARISONS],
            "targeted_stratum_definitions": {
                "observed_gap_le_365": "aggregate 15-fold pair-instance weighted concordance on all comparable pairs with observed time gap <=365 days",
                "short_event_event_le_365": "same, restricted to event/event pairs with observed gap <=365 days",
                "within_initial_stage_supported": "same, within initial stage IV or within initial stage below IV; missing/unclassified excluded",
            },
        },
        "accepted_primary_bootstrap": primary,
        "targeted_stratum_bootstrap": targeted,
        "limitations": [
            "Fixed-OOF bootstrap does not include model refitting, preprocessing estimation, feature/representation choice or campaign-selection uncertainty.",
            "Repeated folds overlap; bootstrap resamples cannot make repeats independent.",
            "Development outcomes have been adaptively reused across M1-M19R and M20; these are exploratory intervals, not independent confirmation.",
            "Multiple comparisons are performed; no multiplicity-adjusted significance claims or posterior probabilities are made.",
            "Trial-domain distribution and trial outcomes are unobserved locally.",
            "No independent confirmation partition remains after K04; intervals do not substitute for independent registry or clinical-trial validation.",
        ],
    }


def _ge(x: float, threshold: float) -> bool:
    return float(x) >= float(threshold) - 1e-12


def build_decision_assessment(
    context: Any,
    ranker_cv: Mapping[str, Any],
    ensemble_cv: Mapping[str, Any],
    robustness: Mapping[str, Any],
    targeted: Mapping[str, Any],
) -> dict[str, Any]:
    rules = context.config["decision_rules"]
    mq = rules["mechanism_qualification"]
    ra = rules["ensemble_route_a_clean_improvement"]
    rb = rules["ensemble_route_b_robustness_improvement"]
    panel = {row["ranker_id"]: row for row in context.config["objective_panel"]}
    mechanisms = {}
    for rid in RANKER_ORDER[1:]:
        delta = ranker_cv["candidates"][rid]["paired_delta_vs_primary_comparator"]
        targeted_list = panel[rid]["targeted_pair_strata"]
        comp_key = f"{rid}__minus__R0_UNIFORM"
        targeted_deltas = {
            s: targeted["comparison_diagnostics"][comp_key][s]["absolute_concordance_delta"]
            for s in targeted_list
        }
        targeted_pass = any(
            value is not None and float(value) >= float(mq["targeted_pair_stratum_delta_min"]) - 1e-12
            for value in targeted_deltas.values()
        )
        checks = {
            "clean_standalone_delta_gate": _ge(delta["observed_primary_delta"], mq["clean_standalone_delta_min"]),
            "nonnegative_fold_gate": int(delta["nonnegative_fold_count"]) >= int(mq["minimum_nonnegative_clean_folds"]),
            "positive_repeat_gate": int(delta["positive_repeat_delta_count"]) >= int(mq["minimum_positive_repeat_deltas"]),
            "targeted_stratum_gate": targeted_pass,
        }
        mechanisms[rid] = {
            "clean_primary_delta_vs_R0": float(delta["observed_primary_delta"]),
            "nonnegative_fold_count": int(delta["nonnegative_fold_count"]),
            "positive_repeat_delta_count": int(delta["positive_repeat_delta_count"]),
            "targeted_pair_strata": list(targeted_list),
            "targeted_stratum_deltas_vs_R0": targeted_deltas,
            "checks": checks,
            "mechanism_promising": all(checks.values()),
            "reasons": [k for k, v in checks.items() if not v],
        }
    ensembles = {}
    for eid in ENSEMBLE_ORDER[1:]:
        delta = ensemble_cv["candidates"][eid]["paired_delta_vs_primary_comparator"]
        groups = robustness["by_model"][eid]["groups"]
        frozen = groups["frozen_robustness_13"]
        schedule = groups["schedule_7"]
        route_a_checks = {
            "clean_delta": _ge(delta["observed_primary_delta"], ra["clean_primary_delta_min"]),
            "nonnegative_folds": int(delta["nonnegative_fold_count"]) >= int(ra["minimum_nonnegative_clean_folds"]),
            "positive_repeats": int(delta["positive_repeat_delta_count"]) >= int(ra["minimum_positive_repeat_deltas"]),
            "worst_frozen_score_delta": _ge(frozen["worst_score_delta"], ra["worst_frozen_delta_min"]),
            "mean_frozen": _ge(frozen["mean_matched_scenario_delta"], ra["mean_frozen_delta_min"]),
            "worst_schedule_score_delta": _ge(schedule["worst_score_delta"], ra["worst_schedule_delta_min"]),
            "mean_schedule": _ge(schedule["mean_matched_scenario_delta"], ra["mean_schedule_delta_min"]),
        }
        route_b_checks = {
            "worst_frozen_score_delta": _ge(frozen["worst_score_delta"], rb["worst_frozen_delta_min"]),
            "clean_delta": _ge(delta["observed_primary_delta"], rb["clean_primary_delta_min"]),
            "mean_frozen": _ge(frozen["mean_matched_scenario_delta"], rb["mean_frozen_delta_min"]),
            "worst_schedule_score_delta": _ge(schedule["worst_score_delta"], rb["worst_schedule_delta_min"]),
            "mean_schedule": _ge(schedule["mean_matched_scenario_delta"], rb["mean_schedule_delta_min"]),
        }
        route_a_pass = all(route_a_checks.values())
        route_b_pass = all(route_b_checks.values())
        ensembles[eid] = {
            "clean_primary_delta_vs_E0": float(delta["observed_primary_delta"]),
            "nonnegative_fold_count": int(delta["nonnegative_fold_count"]),
            "positive_repeat_delta_count": int(delta["positive_repeat_delta_count"]),
            "fold_wins": int(delta["fold_wins"]),
            "fold_losses": int(delta["fold_losses"]),
            "fold_ties": int(delta["fold_ties"]),
            "worst_frozen_score_delta": float(frozen["worst_score_delta"]),
            "worst_frozen_paired_scenario_delta": float(frozen["worst_paired_scenario_delta"]),
            "mean_frozen_delta": float(frozen["mean_matched_scenario_delta"]),
            "worst_schedule_score_delta": float(schedule["worst_score_delta"]),
            "worst_schedule_paired_scenario_delta": float(schedule["worst_paired_scenario_delta"]),
            "mean_schedule_delta": float(schedule["mean_matched_scenario_delta"]),
            "route_a_checks": route_a_checks,
            "route_b_checks": route_b_checks,
            "route_a_pass": bool(route_a_pass),
            "route_b_pass": bool(route_b_pass),
            "ensemble_research_route_pass": bool(route_a_pass or route_b_pass),
            "route_a_failed_checks": [k for k, v in route_a_checks.items() if not v],
            "route_b_failed_checks": [k for k, v in route_b_checks.items() if not v],
        }
    any_ensemble = any(v["ensemble_research_route_pass"] for v in ensembles.values())
    any_mechanism = any(v["mechanism_promising"] for v in mechanisms.values())
    if any_ensemble:
        principal = "M20_ENSEMBLE_RESEARCH_ROUTE_PASSED"
    elif any_mechanism:
        principal = "M20_MECHANISM_PROMISING_ENSEMBLE_INCONCLUSIVE"
    else:
        principal = "M20_NEGATIVE_SCREENING_RESULT"
    return {
        "schema_version": "m20-decision-assessment-v1",
        "aggregate_only_no_patient_identifiers": True,
        "milestone": "M20",
        "config_sha256": context.config_sha,
        "principal_status": principal,
        "mechanisms": mechanisms,
        "ensembles": ensembles,
        "any_mechanism_promising": bool(any_mechanism),
        "any_ensemble_route_passed": bool(any_ensemble),
        "automatic_deployment_authorized": False,
        "decision_rule_source": "locked configs/m20_pair_stratified_ranking.json decision_rules",
        "no_threshold_weakening_after_results": True,
    }


def build_candidate_comparison_rows(
    context: Any,
    ranker_cv: Mapping[str, Any],
    ensemble_cv: Mapping[str, Any],
    robustness: Mapping[str, Any],
    decisions: Mapping[str, Any],
) -> list[dict[str, Any]]:
    rows = []
    for mid in RANKER_ORDER:
        cv = ranker_cv["candidates"][mid]
        delta = cv["paired_delta_vs_primary_comparator"]
        mechanism = decisions["mechanisms"].get(mid)
        groups = robustness["by_model"][mid]["groups"]
        rows.append(
            {
                "candidate_id": mid,
                "panel_type": "ranker",
                "role": cv["role"],
                "primary_comparator_id": cv["primary_comparator_id"],
                "clean_primary_c_index": cv["primary_c_index"],
                "delta_vs_primary_comparator": None if delta is None else delta["observed_primary_delta"],
                "nonnegative_folds": None if delta is None else delta["nonnegative_fold_count"],
                "total_folds": 15,
                "positive_repeat_delta_count": None if delta is None else delta["positive_repeat_delta_count"],
                "fold_wins": None if delta is None else delta["fold_wins"],
                "fold_losses": None if delta is None else delta["fold_losses"],
                "fold_ties": None if delta is None else delta["fold_ties"],
                "min_fold_delta": None if delta is None else delta["min_fold_delta"],
                "max_fold_delta": None if delta is None else delta["max_fold_delta"],
                "worst_frozen_score_delta": groups["frozen_robustness_13"]["worst_score_delta"],
                "worst_paired_frozen_delta": groups["frozen_robustness_13"]["worst_paired_scenario_delta"],
                "mean_frozen_delta": groups["frozen_robustness_13"]["mean_matched_scenario_delta"],
                "worst_schedule_score_delta": groups["schedule_7"]["worst_score_delta"],
                "worst_paired_schedule_delta": groups["schedule_7"]["worst_paired_scenario_delta"],
                "mean_schedule_delta": groups["schedule_7"]["mean_matched_scenario_delta"],
                "targeted_strata_deltas": None if mechanism is None else mechanism["targeted_stratum_deltas_vs_R0"],
                "mechanism_promising": None if mechanism is None else mechanism["mechanism_promising"],
                "route_a_pass": None,
                "route_b_pass": None,
                "ensemble_research_route_pass": None,
                "decision_note": "authoritative reference" if mid == "R0_UNIFORM" else ("mechanism_promising" if mechanism and mechanism["mechanism_promising"] else "mechanism_not_promising"),
            }
        )
    for eid in ENSEMBLE_ORDER:
        cv = ensemble_cv["candidates"][eid]
        delta = cv["paired_delta_vs_primary_comparator"]
        dec = decisions["ensembles"].get(eid)
        groups = robustness["by_model"][eid]["groups"]
        rows.append(
            {
                "candidate_id": eid,
                "panel_type": "ensemble",
                "role": cv["role"],
                "primary_comparator_id": cv["primary_comparator_id"],
                "clean_primary_c_index": cv["primary_c_index"],
                "delta_vs_primary_comparator": None if delta is None else delta["observed_primary_delta"],
                "nonnegative_folds": None if delta is None else delta["nonnegative_fold_count"],
                "total_folds": 15,
                "positive_repeat_delta_count": None if delta is None else delta["positive_repeat_delta_count"],
                "fold_wins": None if delta is None else delta["fold_wins"],
                "fold_losses": None if delta is None else delta["fold_losses"],
                "fold_ties": None if delta is None else delta["fold_ties"],
                "min_fold_delta": None if delta is None else delta["min_fold_delta"],
                "max_fold_delta": None if delta is None else delta["max_fold_delta"],
                "worst_frozen_score_delta": groups["frozen_robustness_13"]["worst_score_delta"],
                "worst_paired_frozen_delta": groups["frozen_robustness_13"]["worst_paired_scenario_delta"],
                "mean_frozen_delta": groups["frozen_robustness_13"]["mean_matched_scenario_delta"],
                "worst_schedule_score_delta": groups["schedule_7"]["worst_score_delta"],
                "worst_paired_schedule_delta": groups["schedule_7"]["worst_paired_scenario_delta"],
                "mean_schedule_delta": groups["schedule_7"]["mean_matched_scenario_delta"],
                "targeted_strata_deltas": None,
                "mechanism_promising": None,
                "route_a_pass": None if dec is None else dec["route_a_pass"],
                "route_b_pass": None if dec is None else dec["route_b_pass"],
                "ensemble_research_route_pass": None if dec is None else dec["ensemble_research_route_pass"],
                "decision_note": "authoritative reference" if eid == "E0_REF_K03" else ("ensemble_route_passed" if dec and dec["ensemble_research_route_pass"] else "ensemble_route_not_passed"),
            }
        )
    return rows


CANDIDATE_COMPARISON_COLUMNS = [
    "candidate_id", "panel_type", "role", "primary_comparator_id", "clean_primary_c_index",
    "delta_vs_primary_comparator", "nonnegative_folds", "total_folds", "positive_repeat_delta_count",
    "fold_wins", "fold_losses", "fold_ties", "min_fold_delta", "max_fold_delta",
    "worst_frozen_score_delta", "worst_paired_frozen_delta", "mean_frozen_delta",
    "worst_schedule_score_delta", "worst_paired_schedule_delta", "mean_schedule_delta",
    "targeted_strata_deltas", "mechanism_promising", "route_a_pass", "route_b_pass",
    "ensemble_research_route_pass", "decision_note",
]


def _fmt(value: Any, digits: int = 6) -> str:
    if value is None:
        return "NA"
    if isinstance(value, bool):
        return "PASS" if value else "FAIL"
    if isinstance(value, (int, np.integer)):
        return str(int(value))
    if isinstance(value, (float, np.floating)):
        return f"{float(value):+.{digits}f}" if digits > 0 else f"{float(value):+.0f}"
    return str(value)


def _fmt_plain(value: Any, digits: int = 12) -> str:
    if value is None:
        return "NA"
    return f"{float(value):.{digits}f}"


def build_markdown_report(
    context: Any,
    *,
    reference_report: Mapping[str, Any],
    pair_audit: Mapping[str, Any],
    objective_verification: Mapping[str, Any],
    ranker_cv: Mapping[str, Any],
    ensemble_cv: Mapping[str, Any],
    targeted: Mapping[str, Any],
    paired: Mapping[str, Any],
    robustness: Mapping[str, Any],
    schedule: Mapping[str, Any],
    effective_weights: Mapping[str, Any],
    coefficient_stability: Mapping[str, Any],
    domain_diagnostics: Mapping[str, Any],
    decisions: Mapping[str, Any],
    runtime_context: Mapping[str, Any],
) -> str:
    lines = [
        "# M20 — Pair-stratified survival ranking and validation protocol revision",
        "",
        f"**Principal status:** `{decisions['principal_status']}`",
        "",
        f"**Starting checkpoint:** `{context.config['starting_checkpoint']}`",
        "",
        f"**Config SHA-256:** `{context.config_sha}`",
        "",
        f"**Experiment fingerprint:** `{context.fingerprint}`",
        "",
        "**Deployment disposition:** K03/K04.1a remain unchanged; no automatic promotion, notebook or submission",
        "",
        "## 1. Executive summary",
        "",
        f"- Reference reconstruction: **{reference_report['status']}**; K03 clean `{reference_report['reconstructed']['clean_primary']:.12f}`, repeat-2027 `{reference_report['reconstructed']['clean_repeat_means']['2027']:.12f}`, worst frozen `{reference_report['reconstructed']['worst_frozen_primary']:.12f}` (`{reference_report['reconstructed']['worst_frozen_scenario']}`), worst schedule `{reference_report['reconstructed']['worst_schedule_primary']:.12f}` (`{reference_report['reconstructed']['worst_schedule_scenario']}`).",
        f"- Objective verification: **PASS** ({len(objective_verification['checks'])} synthetic checks plus real 15-fold R0/E0 parity recorded separately).",
        f"- Stage C pair audit: 15-fold total **{pair_audit['reference_k03_pair_audit']['reconciliation']['total_comparable_pair_instances']}** comparable-pair instances; event/event **{pair_audit['reference_k03_pair_audit']['reconciliation']['event_event_pair_instances']}**, event/censor **{pair_audit['reference_k03_pair_audit']['reconciliation']['event_censor_pair_instances']}**; initial-stage unclassified **{pair_audit['reference_k03_pair_audit']['reconciliation']['initial_stage_unclassified_pair_instances']}**.",
        f"- Panel: six standalone rankers and six corresponding equal-weight K03 ensembles evaluated on all 15 frozen outer folds.",
        f"- Mechanism promising (standalone): {sum(1 for v in decisions['mechanisms'].values() if v['mechanism_promising'])}/5.",
        f"- Ensemble Route A/B passed: {sum(1 for v in decisions['ensembles'].values() if v['ensemble_research_route_pass'])}/5.",
        f"- Final principal status: **`{decisions['principal_status']}`**.",
        "",
        "## 2. Scope, preservation and validation governance",
        "",
        "- CPU-only; frozen 974-patient development partition; 15 frozen outer folds (three repeats × five folds); no confirmation/hidden-test access, full-1,146 diagnostic/refit, external data, GPU, new dependencies, notebook or submission.",
        "- Accepted M3 partitions, K03/K04.1a artifacts, raw data and all M1–M19R historical detached evidence remain unchanged.",
        "- `reports/m18_1_comparison_matrix_erratum.md` and `reports/m18_1_corrected_comparison_matrix.csv` version the M18 comparator-label correction without modifying historical files.",
        "- Prospective validation governance revision (ADR-075) requires full 15-fold evaluation for bounded affordable panels; single-repeat screening remains only for separately justified expensive experiments; no historical branch reopened and no threshold modified retrospectively.",
        "- Repeated development validation remains exploratory and cannot recover independent confirmation status.",
        "",
        "## 3. Objective definitions",
        "",
        "For exact comparable training pair sets from the accepted Harrell/M6 convention, with score `r_i = beta^T x_i`, each pair loss is `l_ij = log(1 + exp(-(r_i - r_j))) = logaddexp(0, r_j - r_i)`.",
        "",
        "- `L_global = mean_{P} l_ij`.",
        "- `L_short = mean_{P_short} l_ij`, where observed gap `d_ij = PROGRESSDAY_j - PROGRESSDAY_i <= 365`.",
        "- `L_short_EE = mean_{P_short_EE} l_ij`, restricting to event/event pairs of observed gap `<=365`.",
        "- `L_within = mean_{P_within} l_ij`, where both patients have supported initial stage and are both stage IV or both below IV; missing/unclassified remain in global only.",
        "",
        "For an event/censor pair, the observed gap is a lower bound on latent progression-time separation and is never a known progression-time difference. No censored outcome is converted to an event.",
        "",
        "Each locked objective is `L = sum_k w_k L_k + 0.5 * 1.0 * ||beta||^2`, with component weights summing to one and each conditional loss averaged over its own eligible pair set. External verification: convex weighted logistic objective, analytic gradient finite-difference error recorded, deterministic L-BFGS-B, identical L2=1.0 and max_iter=400 as accepted component C.",
        "",
        "| Ranker | Global | Short observed | Short event/event | Within initial stage | Targeted strata |",
        "|---|---:|---:|---:|---:|---|",
    ]
    panel = {row["ranker_id"]: row for row in context.config["objective_panel"]}
    for rid in RANKER_ORDER:
        row = panel[rid]
        w = row["weights"]
        lines.append(
            f"| {rid} | {w['global']:.2f} | {w['short_observed']:.2f} | {w['short_event_event']:.2f} | {w['within_initial_stage_supported']:.2f} | {', '.join(row['targeted_pair_strata']) or 'none (baseline)'} |"
        )
    lines.extend(
        [
            "",
            "## 4. Reference and pair-stratification evidence",
            "",
            "### 4.1 K03 reference reconstruction",
            "",
            "| Repeat / aggregate | C-index |",
            "|---|---:|",
            f"| Clean primary | {_fmt_plain(reference_report['reconstructed']['clean_primary'])} |",
            f"| Repeat 2027 | {_fmt_plain(reference_report['reconstructed']['clean_repeat_means']['2027'])} |",
            f"| Repeat 2028 | {_fmt_plain(reference_report['reconstructed']['clean_repeat_means']['2028'])} |",
            f"| Repeat 2029 | {_fmt_plain(reference_report['reconstructed']['clean_repeat_means']['2029'])} |",
            f"| Worst frozen (`{reference_report['reconstructed']['worst_frozen_scenario']}`) | {_fmt_plain(reference_report['reconstructed']['worst_frozen_primary'])} |",
            f"| Mean frozen | {_fmt_plain(reference_report['reconstructed']['mean_frozen_primary'])} |",
            f"| Worst schedule (`{reference_report['reconstructed']['worst_schedule_scenario']}`) | {_fmt_plain(reference_report['reconstructed']['worst_schedule_primary'])} |",
            f"| Mean schedule | {_fmt_plain(reference_report['reconstructed']['mean_schedule_primary'])} |",
            "",
            f"All checks passed: **{reference_report['all_checks_passed']}**. Accepted K03 reference component standalone primaries A/B/C (normalized component scores) are `{_fmt_plain(reference_report['reconstructed']['component_standalone_primaries']['component_a_aft_ecog']['primary'])}` / `{_fmt_plain(reference_report['reconstructed']['component_standalone_primaries']['component_b_xgbcox_ecog']['primary'])}` / `{_fmt_plain(reference_report['reconstructed']['component_standalone_primaries']['component_c_rank_transfer']['primary'])}`.",
            "",
            f"Note on standalone R0: M20 evaluates the standalone linear ranker on its raw risk score, giving R0 primary `{_fmt_plain(ranker_cv['candidates']['R0_UNIFORM']['primary_c_index'])}`. This matches the historical M7 raw candidate-C primary, whereas the accepted reference component-C standalone primary `{_fmt_plain(reference_report['reconstructed']['component_standalone_primaries']['component_c_rank_transfer']['primary'])}` is computed after the accepted step-ECDF normalization. R0 raw predictions, training reference and all-scenario normalized component-C predictions match accepted checkpoints with 0.0 differences; the E0 K03 ensemble is evaluated on the accepted normalized component and matches K03 exactly.",
            "",
            "### 4.2 Pair reconstruction reconciliation",
            "",
            "| Pair category | 15-fold pair instances | K03 aggregate pair-weighted concordance |",
            "|---|---:|---:|",
        ]
    )
    for cat in (
        "all", "event_event", "event_censor", "event_censor_equal_time",
        "gap_0_180", "gap_181_365", "gap_366_730", "gap_gt_730",
        "within_initial_stage_iv", "within_initial_stage_below_iv",
        "cross_initial_stage_supported", "initial_stage_unclassified",
    ):
        row = pair_audit["reference_k03_pair_audit"]["categories"][cat]
        lines.append(
            f"| {cat} | {row['eligible_pair_count_15fold_instances']} | {_fmt_plain(row['aggregate_15fold_pair_instance_weighted_concordance'])} |"
        )
    rec = pair_audit["reference_k03_pair_audit"]["reconciliation"]
    lines.extend(
        [
            "",
            f"Reconciliation: within-IV ({rec['initial_stage_disjoint_counts']['within_initial_stage_iv']}) + within-below-IV ({rec['initial_stage_disjoint_counts']['within_initial_stage_below_iv']}) + supported cross-IV/below-IV ({rec['initial_stage_disjoint_counts']['cross_initial_stage_supported']}) = {rec['initial_stage_disjoint_counts']['within_initial_stage_iv'] + rec['initial_stage_disjoint_counts']['within_initial_stage_below_iv'] + rec['initial_stage_disjoint_counts']['cross_initial_stage_supported']}. M19R's displayed cross-group total 93,926 combined the {rec['initial_stage_disjoint_counts']['cross_initial_stage_supported']} supported cross pairs with **{rec['initial_stage_unclassified_breakdown']['one_endpoint_missing_stage']}** pairs having exactly one missing stage; the remaining **{rec['initial_stage_unclassified_breakdown']['both_endpoints_missing_stage']}** missing-missing pairs were omitted from M19R's stage subtotals. M20 reports total stage-unclassified **{rec['initial_stage_unclassified_pair_instances']}** ({rec['initial_stage_unclassified_breakdown']['one_endpoint_missing_stage']} + {rec['initial_stage_unclassified_breakdown']['both_endpoints_missing_stage']}), never assigning missing stage to below-IV; total = **{rec['total_comparable_pair_instances']}**. K03 aggregate pair-weighted concordance `0.650063...` differs from primary mean-of-fold C `0.649927...` by `{rec['primary_minus_pair_weighted_concordance']:+.12f}` because the accepted primary is mean over outer-fold C-indices; the pair-count-weighted sensitivity equals the aggregate pair-instance weighted ratio.",
            "",
            f"K03 clean prediction ties on comparable pairs: **{rec['prediction_tied_pairs_total']}** / {rec['total_comparable_pair_instances']} (`{rec['prediction_tied_pair_fraction']:.12f}`), half-credit accounted. Event/censor equal-time pairs: **{rec['event_censor_equal_time_pair_instances']}**; event/event equal-time pairs excluded by exact convention.",
            "",
            "## 5. Complete 12-row clean validation comparison",
            "",
            "| ID | Clean primary | Δ vs comparator | Folds W/L/T (nonneg) | Worst frozen score Δ | Mean frozen Δ | Worst schedule score Δ | Mean schedule Δ | Decision |",
            "|---|---:|---:|---|---:|---:|---:|---:|---|",
        ]
    )
    for row in build_candidate_comparison_rows(context, ranker_cv, ensemble_cv, robustness, decisions):
        delta = row["delta_vs_primary_comparator"]
        nonneg = row["nonnegative_folds"]
        wlt = "NA" if delta is None else f"{row['fold_wins']}/{row['fold_losses']}/{row['fold_ties']} ({nonneg}/15)"
        dec = row["decision_note"]
        lines.append(
            f"| {row['candidate_id']} | {_fmt_plain(row['clean_primary_c_index'])} | {_fmt(delta,6) if delta is not None else 'NA'} | {wlt} | {_fmt(row['worst_frozen_score_delta'],6)} | {_fmt(row['mean_frozen_delta'],6)} | {_fmt(row['worst_schedule_score_delta'],6)} | {_fmt(row['mean_schedule_delta'],6)} | {dec} |"
        )
    lines.extend(
        [
            "",
            "All 15 outer-fold scores for each row are in `m20_ranker_cv_results.json` and `m20_ensemble_cv_results.json`; `m20_candidate_comparison.csv` is the compact panel table.",
            "",
            "## 6. Targeted pair-level diagnostics",
            "",
            "Selected targeted comparisons (aggregate over 15 folds of pair-instance weighted concordance; overlapping categories not summed):",
            "",
            "| Comparison | Stratum | Pairs | Δ concordance | Net equivalent pairs | Contribution to aggregate | Disagreement fraction | Candidate/ref on disagreed pairs |",
            "|---|---|---:|---:|---:|---:|---:|---|",
        ]
    )
    selected_comparisons = [
        "R1_SHORT_OBSERVED__minus__R0_UNIFORM",
        "R2_SHORT_EVENT_EVENT__minus__R0_UNIFORM",
        "R3_WITHIN_STAGE__minus__R0_UNIFORM",
        "R4_JOINT_OBSERVED__minus__R0_UNIFORM",
        "R5_JOINT_EVENT_EVENT__minus__R0_UNIFORM",
        "E1_K03_SHORT_OBSERVED__minus__E0_REF_K03",
        "E2_K03_SHORT_EVENT_EVENT__minus__E0_REF_K03",
        "E3_K03_WITHIN_STAGE__minus__E0_REF_K03",
        "E4_K03_JOINT_OBSERVED__minus__E0_REF_K03",
        "E5_K03_JOINT_EVENT_EVENT__minus__E0_REF_K03",
        "R4_JOINT_OBSERVED__minus__R5_JOINT_EVENT_EVENT",
        "E4_K03_JOINT_OBSERVED__minus__E5_K03_JOINT_EVENT_EVENT",
    ]
    strat_cols = ["observed_gap_le_365", "short_event_event_le_365", "within_initial_stage_supported"]
    for comp in selected_comparisons:
        for s in strat_cols:
            row = targeted["comparison_diagnostics"][comp][s]
            lines.append(
                f"| {comp} | {s} | {row['eligible_pair_count_15fold_instances']} | {_fmt(row['absolute_concordance_delta'],6)} | {row['net_equivalent_pair_change']:+.1f} | {_fmt(row['contribution_to_aggregate_pair_weighted_improvement'],8)} | {_fmt(row['pair_ranking_disagreement_fraction'],6)} | {_fmt(row['candidate_concordance_on_disagreement_pairs'],4)}/{_fmt(row['reference_concordance_on_disagreement_pairs'],4)} |"
            )
    lines.extend(
        [
            "",
            "Full per-model and comparison diagnostics for all base and cross-decompositions (event/event × gap, event/censor × gap, within-stage × gap) are in `m20_targeted_pair_results.json`. Exhaustive disjoint partitions reconstruct overall pair counts and concordance for every model (see `disjoint_partition_reconciliation`).",
            "",
            "## 7. Bootstrap uncertainty",
            "",
            "| Comparison | Observed Δ | Bootstrap mean | SD | 95% CI | P(Δ>0) | Folds W/L/T | Valid replicates |",
            "|---|---:|---:|---:|---|---:|---|---:|",
        ]
    )
    for entry in paired["accepted_primary_bootstrap"]["comparisons"]:
        lines.append(
            f"| {entry['candidate']} − {entry['champion']} | {entry['observed_primary_delta']:+.12f} | {entry['bootstrap_delta_mean']:+.12f} | {entry['bootstrap_delta_sd']:.12f} | [{entry['bootstrap_delta_ci_95_low']:+.12f}, {entry['bootstrap_delta_ci_95_high']:+.12f}] | {entry['bootstrap_probability_delta_gt_zero']:.4f} | {entry['fold_wins']}/{entry['fold_losses']}/{entry['fold_ties']} | {entry['valid_replicates']}/{paired['accepted_primary_bootstrap']['bootstrap_replicates']} |"
        )
    lines.extend(
        [
            "",
            f"Paired patient-level stratified bootstrap: B={paired['accepted_primary_bootstrap']['bootstrap_replicates']}, seed={paired['accepted_primary_bootstrap']['seed']}, valid/skipped frozen-fold replicates `{paired['accepted_primary_bootstrap']['valid_replicates']}/{paired['accepted_primary_bootstrap']['skipped_degenerate_replicates']}`; common patient weights across models/repeats; fixed OOF predictions; frequencies are not posterior probabilities. Targeted-stratum bootstrap intervals and valid replicate counts are in `m20_paired_comparisons.json`.",
            "",
            "## 8. Effective pair weights and coefficient stability",
            "",
            "| Ranker | Mean pairs | ESS mean / fraction of pairs | Patient Gini mean | Top 1% share mean | Top 5% share mean | Event/event weight share | Stage IV within share |",
            "|---|---:|---|---:|---:|---:|---:|---:|",
        ]
    )
    for rid in RANKER_ORDER:
        s = effective_weights["by_ranker"][rid]["summary"]
        lines.append(
            f"| {rid} | {s['pair_count_total_mean_min_max'][0]:.1f} | {s['effective_pair_sample_size_mean_min_max'][0]:.1f} / {s['effective_pair_sample_size_fraction_mean_min_max'][0]:.6f} | {s['patient_influence_gini_mean_max'][0]:.6f} | {s['top_1pct_patient_share_mean_max'][0]:.6f} | {s['top_5pct_patient_share_mean_max'][0]:.6f} | {s['event_event_weight_share_mean_min_max'][0]:.6f} | {s['stage_weight_shares_mean']['within_initial_stage_iv_weight_share']:.6f} |"
        )
    lines.extend(
        [
            "",
            "Effective sample size is a concentration diagnostic only and is not an independent sample size. All pair weights are nonnegative and sum to one; each conditional loss is separately normalized; component-owned weight sums sum to one.",
            "",
            "| Ranker | Coefficient L2 mean | Fold-to-fold Pearson mean/min/max | Fold-to-fold Spearman mean/min/max | Features ≥80% sign consistent |",
            "|---|---:|---|---|---:|",
        ]
    )
    for rid in RANKER_ORDER:
        s = coefficient_stability["fold_to_fold_stability"][rid]
        lines.append(
            f"| {rid} | {s['coefficient_l2_norm_fold_mean']:.6f} | {_fmt(s['pairwise_fold_coefficient_pearson_mean'],6)} / {_fmt(s['pairwise_fold_coefficient_pearson_min'],6)} / {_fmt(s['pairwise_fold_coefficient_pearson_max'],6)} | {_fmt(s['pairwise_fold_coefficient_spearman_mean'],6)} / {_fmt(s['pairwise_fold_coefficient_spearman_min'],6)} / {_fmt(s['pairwise_fold_coefficient_spearman_max'],6)} | {s['features_sign_consistency_at_least_80pct_count']}/{coefficient_stability['common_encoded_features_present_all_15_folds_count']} |"
        )
    lines.extend(
        [
            "",
            "Per-fold coefficient correlations against R0, norms and detailed optimization convergence/gradient diagnostics are in `m20_coefficient_stability.json` and `m20_effective_weight_diagnostics.json`.",
            "",
            "## 9. Robustness, schedule and pseudo-domain summaries",
            "",
            "Worst-score deltas use candidate minimum scenario score minus reference minimum scenario score; minima may come from different scenarios. Paired minimum scenario-specific deltas are reported separately in `m20_robustness_results.json` and `m20_schedule_results.json`.",
            "",
            "| Model | Worst frozen score Δ | Worst paired frozen Δ | Mean frozen Δ | Worst schedule score Δ | Worst paired schedule Δ | Mean schedule Δ | Invariant scenario count |",
            "|---|---:|---:|---:|---:|---:|---:|---:|",
        ]
    )
    for mid in OBJECTIVE_ORDER:
        g = robustness["by_model"][mid]["groups"]
        inv = len(robustness["by_model"][mid]["representation_invariant_scenarios_exact_prediction_equality_to_clean"])
        lines.append(
            f"| {mid} | {_fmt(g['frozen_robustness_13']['worst_score_delta'],6)} | {_fmt(g['frozen_robustness_13']['worst_paired_scenario_delta'],6)} | {_fmt(g['frozen_robustness_13']['mean_matched_scenario_delta'],6)} | {_fmt(g['schedule_7']['worst_score_delta'],6)} | {_fmt(g['schedule_7']['worst_paired_scenario_delta'],6)} | {_fmt(g['schedule_7']['mean_matched_scenario_delta'],6)} | {inv}/26 |"
        )
    lines.extend(
        [
            "",
            "Pseudo-domain descriptive analysis is in `m20_domain_diagnostics.json`; within-domain C and opposite-domain cross-pair concordance are reported separately and are not independent trial populations or selection targets.",
            "",
            "## 10. Locked decision assessment",
            "",
            "### 10.1 Standalone mechanism qualification (R1–R5 vs R0)",
            "",
            "| Ranker | Clean Δ | Nonneg folds | Positive repeats | Targeted strata Δ | Mechanism promising | Failed checks |",
            "|---|---:|---:|---:|---|---|---|",
        ]
    )
    for rid, d in decisions["mechanisms"].items():
        td = "; ".join(f"{k}={_fmt(v,6)}" for k, v in d["targeted_stratum_deltas_vs_R0"].items())
        lines.append(
            f"| {rid} | {d['clean_primary_delta_vs_R0']:+.12f} | {d['nonnegative_fold_count']}/15 | {d['positive_repeat_delta_count']}/3 | {td} | {d['mechanism_promising']} | {', '.join(d['reasons']) or 'none'} |"
        )
    lines.extend(
        [
            "",
            "### 10.2 Ensemble qualification (E1–E5 vs E0)",
            "",
            "| Ensemble | Clean Δ | Folds nonneg | Positive repeats | Worst frozen score Δ | Mean frozen Δ | Worst schedule score Δ | Mean schedule Δ | Route A | Route B | Route passed |",
            "|---|---:|---:|---:|---:|---:|---:|---:|---|---|---|",
        ]
    )
    for eid, d in decisions["ensembles"].items():
        lines.append(
            f"| {eid} | {d['clean_primary_delta_vs_E0']:+.12f} | {d['nonnegative_fold_count']}/15 | {d['positive_repeat_delta_count']}/3 | {d['worst_frozen_score_delta']:+.12f} | {d['mean_frozen_delta']:+.12f} | {d['worst_schedule_score_delta']:+.12f} | {d['mean_schedule_delta']:+.12f} | {d['route_a_pass']} | {d['route_b_pass']} | {d['ensemble_research_route_pass']} |"
        )
    lines.extend(
        [
            "",
            f"**Principal status:** `{decisions['principal_status']}`. No status authorizes deployment, submission or promotion.",
            "",
            "## 11. Resources, limitations and next action",
            "",
            f"- Measured campaign context: prepare `{runtime_context.get('prepare_seconds', 0):.2f}` s, verification `{runtime_context.get('verification_seconds', 0):.2f}` s, Stage 0/reference `{runtime_context.get('stage0_seconds', 0):.2f}` s, fold execution `{runtime_context.get('fold_loop_seconds', 0):.2f}` s; first complete fold `{runtime_context.get('first_probe_wall_seconds', 0):.2f}` s.",
            "- CPU-only, one worker, BLAS/OpenMP threads capped; entire private checkpoints under ignored `artifacts/m20/`; committed reports aggregate-only with no patient identifiers.",
            "- Limitations: post-hoc exploratory hypothesis; adaptive development reuse; fixed-OOF bootstrap excludes refitting and selection uncertainty; no trial outcomes or trial distribution; stresses are hypothetical registry perturbations; repeated folds are not independent; no independent confirmation remains after K04; multiple comparisons are disclosed; no clinical/causal claim.",
            "- Recommended next action: Architect review and separate Owner authorization. If negative, do not tune thresholds or expand panel; the next separately authorized question would be a materially different representation (H2/H3) or normalization (H4), not another pair-weight sweep.",
            "",
        ]
    )
    return "\n".join(lines)


def build_and_write_all_reports(
    context: Any,
    store: M20Store,
    *,
    reference_report: Mapping[str, Any],
    pair_audit: Mapping[str, Any],
    objective_verification: Mapping[str, Any],
    runtime_context: Mapping[str, Any],
) -> dict[str, Any]:
    reports = context.repo_root / "reports"
    checkpoints = load_and_validate_checkpoints(context, store)
    collected = collect_predictions_and_scores(context, checkpoints)
    clean_pred = collected["clean_predictions"]
    scen_pred = collected["scenario_predictions"]
    clean_scores = collected["clean_scores"]
    scenario_scores = collected["scenario_scores"]
    primary_metrics = {mid: aggregate_primary_m20(context, clean_scores[mid]) for mid in OBJECTIVE_ORDER}
    ranker_cv = build_cv_results(context, clean_scores, panel_type="ranker")
    ensemble_cv = build_cv_results(context, clean_scores, panel_type="ensemble")
    targeted = build_targeted_pair_results(context, clean_pred)
    robustness, schedule = build_robustness_and_schedule(
        context, scenario_scores, clean_pred, scen_pred
    )
    effective_weights = build_effective_weight_report(context, checkpoints)
    coefficient_stability = build_coefficient_stability(context, checkpoints)
    domain_diagnostics = build_domain_diagnostics(context, clean_pred)
    paired = build_paired_comparisons_m20(
        context, clean_pred, clean_scores, primary_metrics
    )
    decisions = build_decision_assessment(
        context, ranker_cv, ensemble_cv, robustness, targeted
    )
    candidate_rows = build_candidate_comparison_rows(
        context, ranker_cv, ensemble_cv, robustness, decisions
    )

    hashes = {}
    def write_json(name: str, payload: Mapping[str, Any]) -> None:
        path = reports / name
        hashes[name] = write_json_report(path, payload)

    write_json("m20_ranker_cv_results.json", ranker_cv)
    write_json("m20_ensemble_cv_results.json", ensemble_cv)
    write_json("m20_targeted_pair_results.json", targeted)
    write_json("m20_paired_comparisons.json", paired)
    write_json("m20_robustness_results.json", robustness)
    write_json("m20_schedule_results.json", schedule)
    write_json("m20_effective_weight_diagnostics.json", effective_weights)
    write_json("m20_coefficient_stability.json", coefficient_stability)
    write_json("m20_domain_diagnostics.json", domain_diagnostics)
    write_json("m20_decision_assessment.json", decisions)
    hashes["m20_candidate_comparison.csv"] = write_csv_report(
        reports / "m20_candidate_comparison.csv", candidate_rows, CANDIDATE_COMPARISON_COLUMNS
    )
    markdown = build_markdown_report(
        context,
        reference_report=reference_report,
        pair_audit=pair_audit,
        objective_verification=objective_verification,
        ranker_cv=ranker_cv,
        ensemble_cv=ensemble_cv,
        targeted=targeted,
        paired=paired,
        robustness=robustness,
        schedule=schedule,
        effective_weights=effective_weights,
        coefficient_stability=coefficient_stability,
        domain_diagnostics=domain_diagnostics,
        decisions=decisions,
        runtime_context=runtime_context,
    )
    md_path = reports / "M20_pair_stratified_survival_ranking.md"
    atomic_write_text(md_path, markdown)
    hashes[md_path.name] = sha256_text(markdown)
    return {
        "principal_status": decisions["principal_status"],
        "decisions": decisions,
        "primary_metrics": primary_metrics,
        "report_hashes": hashes,
        "fold_runtime_seconds_total": float(sum(float(c["runtime_seconds"]) for c in checkpoints.values())),
        "fold_count": len(checkpoints),
    }

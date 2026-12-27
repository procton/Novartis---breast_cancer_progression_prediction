"""M21.1 aggregate scoring, robustness, bootstrap and pair diagnostics."""

from __future__ import annotations

from typing import Any, Mapping, Sequence

import numpy as np

from novartis_pfs.modeling.bootstrap import paired_patient_bootstrap
from novartis_pfs.m20.pairs import build_fold_pair_data, evaluate_pair_strata
from novartis_pfs.validation.metric import fold_registry_concordance

from .config import (
    ALL_MANDATORY_COMPARISONS,
    ALL_MODEL_IDS,
    ALL_SCENARIOS,
    BOOTSTRAP_CHUNK_SIZE,
    BOOTSTRAP_RESAMPLES,
    BOOTSTRAP_SEED,
    ENSEMBLE_IDS,
    ENSEMBLE_TO_RANKER,
    EXPECTED_REFERENCE,
    EXTENDED_ROBUSTNESS_SCENARIOS,
    FROZEN_ROBUSTNESS_SCENARIOS,
    FROZEN_SCHEDULE_SCENARIOS,
    M12C_FEATURE_BLOCK_SCENARIOS,
    M21_INVARIANT_SCENARIOS_EXPECTED,
    M21_REPRESENTATION_STRESSES,
    PRIMARY_DEPLOYMENT_CONTRAST,
    PRIMARY_SCIENTIFIC_CONTRASTS,
    RANKER_IDS,
    RANKER_TO_ENSEMBLE,
    REFERENCE_ENSEMBLE_ID,
    REFERENCE_RANKER_ID,
    RESEARCH_ENSEMBLES,
)


class M21_1ScoringError(RuntimeError):
    """Invalid checkpoint predictions or scoring contract."""


def aggregate_primary(scores: Mapping[tuple[int, int], float], fold_index: Mapping[tuple[int, int], Mapping[str, Any]]) -> dict[str, Any]:
    by_rep: dict[int, list[float]] = {}
    for (seed, _f), v in scores.items():
        by_rep.setdefault(int(seed), []).append(float(v))
    repeat_means = {str(seed): float(np.mean(vals)) for seed, vals in sorted(by_rep.items())}
    primary = float(np.mean(list(repeat_means.values())))
    keys = sorted(scores)
    vals = np.asarray([float(scores[k]) for k in keys], dtype=float)
    pairs = np.asarray([int(fold_index[k]["expected"]["comparable_pairs"]) for k in keys], dtype=float)
    weighted = float(np.sum(pairs * vals) / np.sum(pairs)) if pairs.sum() > 0 else None
    return {
        "primary_c_index": primary,
        "repeat_means": repeat_means,
        "fold_count": len(keys),
        "fold_scores": {f"{k[0]}:{k[1]}": float(scores[k]) for k in keys},
        "fold_sd_ddof1": float(np.std(vals, ddof=1)) if len(vals) > 1 else 0.0,
        "fold_min": float(vals.min()),
        "fold_max": float(vals.max()),
        "fold_range": float(vals.max() - vals.min()),
        "comparable_pairs_total_15fold": int(pairs.sum()),
        "pair_count_weighted_within_fold_sensitivity": weighted,
    }


def paired_fold_delta(
    cand: Mapping[tuple[int, int], float],
    ref: Mapping[tuple[int, int], float],
    fold_index: Mapping[tuple[int, int], Mapping[str, Any]],
) -> dict[str, Any]:
    keys = sorted(cand)
    if set(keys) != set(ref):
        raise M21_1ScoringError("Paired fold key mismatch")
    per_fold = {k: float(cand[k] - ref[k]) for k in keys}
    cand_primary = float(aggregate_primary(cand, fold_index)["primary_c_index"])
    ref_primary = float(aggregate_primary(ref, fold_index)["primary_c_index"])
    by_rep: dict[str, list[float]] = {}
    for k, v in per_fold.items():
        by_rep.setdefault(str(k[0]), []).append(float(v))
    repeat_means = {s: float(np.mean(v)) for s, v in sorted(by_rep.items())}
    wins = sum(1 for v in per_fold.values() if v > 1e-12)
    losses = sum(1 for v in per_fold.values() if v < -1e-12)
    ties = len(per_fold) - wins - losses
    return {
        "observed_primary_delta": float(cand_primary - ref_primary),
        "candidate_primary": cand_primary,
        "reference_primary": ref_primary,
        "fold_deltas": {f"{k[0]}:{k[1]}": float(v) for k, v in per_fold.items()},
        "fold_wins": wins,
        "fold_losses": losses,
        "fold_ties": ties,
        "nonnegative_fold_count": wins + ties,
        "positive_repeat_delta_count": sum(1 for v in repeat_means.values() if v > 1e-12),
        "repeat_mean_deltas": repeat_means,
        "min_fold_delta": float(min(per_fold.values())),
        "max_fold_delta": float(max(per_fold.values())),
    }


def primary_mode(model_id: str) -> str:
    if model_id in RANKER_IDS:
        return "raw_standalone_linear_risk"
    if model_id in ENSEMBLE_IDS:
        return "training_reference_step_ecdf_ensemble_average"
    if model_id == "AB_DIAGNOSTIC":
        return "diagnostic_ab_average_norm_reference"
    raise M21_1ScoringError(f"Unknown model id: {model_id}")


def primary_prediction_from_checkpoint(ckpt: Mapping[str, Any], model_id: str, sid: str) -> np.ndarray:
    if model_id in RANKER_IDS:
        return np.asarray(ckpt["ranker_predictions"]["raw"][model_id][sid], dtype=np.float64)
    if model_id in ENSEMBLE_IDS:
        return np.asarray(ckpt["ensemble_predictions"][model_id][sid], dtype=np.float64)
    raise M21_1ScoringError(f"Unknown checkpoint model id: {model_id}")


def collect_clean_and_scenario_scores(context: Any, checkpoints: Mapping[tuple[int, int], Mapping[str, Any]]) -> dict[str, Any]:
    keys = sorted(context.fold_index)
    clean_scores: dict[str, dict[tuple[int, int], float]] = {m: {} for m in ALL_MODEL_IDS}
    raw_clean_scores: dict[str, dict[tuple[int, int], float]] = {r: {} for r in RANKER_IDS}
    norm_clean_scores: dict[str, dict[tuple[int, int], float]] = {r: {} for r in RANKER_IDS}
    scenario_scores: dict[str, dict[str, dict[tuple[int, int], float]]] = {
        m: {sid: {} for sid in ALL_SCENARIOS} for m in ALL_MODEL_IDS
    }
    clean_arrays: dict[tuple[int, int], dict[str, np.ndarray]] = {}
    scenario_arrays: dict[tuple[int, int], dict[str, dict[str, np.ndarray]]] = {}
    ab_clean_scores: dict[tuple[int, int], float] = {}
    ab_clean_arrays: dict[tuple[int, int], np.ndarray] = {}
    for key in keys:
        ck = checkpoints[key]
        meta = context.fold_index[key]
        val_ids = list(meta["val_ids"])
        times = np.asarray([context.dev_target_lookup[p][1] for p in val_ids], dtype=float)
        events = np.asarray([context.dev_target_lookup[p][0] for p in val_ids], dtype=int)
        clean_arrays[key] = {}
        scenario_arrays[key] = {}
        for mid in ALL_MODEL_IDS:
            pred = primary_prediction_from_checkpoint(ck, mid, "clean")
            if len(pred) != len(val_ids) or not bool(np.isfinite(pred).all()):
                raise M21_1ScoringError(f"Invalid clean prediction {mid}:{key}")
            clean_arrays[key][mid] = pred
            sc = fold_registry_concordance(times, pred, events)
            if int(sc.comparable_pairs) != int(meta["expected"]["comparable_pairs"]):
                raise M21_1ScoringError(f"Comparable pair mismatch {mid}:{key}")
            clean_scores[mid][key] = float(sc.c_index)
            scenario_arrays[key][mid] = {}
            for sid in ALL_SCENARIOS:
                p2 = primary_prediction_from_checkpoint(ck, mid, sid)
                if len(p2) != len(val_ids) or not bool(np.isfinite(p2).all()):
                    raise M21_1ScoringError(f"Invalid scenario prediction {mid}:{key}:{sid}")
                scenario_arrays[key][mid][sid] = p2
                scenario_scores[mid][sid][key] = float(fold_registry_concordance(times, p2, events).c_index)
        for rid in RANKER_IDS:
            raw = np.asarray(ck["ranker_predictions"]["raw"][rid]["clean"], dtype=np.float64)
            norm = np.asarray(ck["ranker_predictions"]["normalized"][rid]["clean"], dtype=np.float64)
            raw_clean_scores[rid][key] = float(fold_registry_concordance(times, raw, events).c_index)
            norm_clean_scores[rid][key] = float(fold_registry_concordance(times, norm, events).c_index)
        A = np.asarray(ck["ab_norm_clean"]["A_norm_clean"], dtype=np.float64)
        B = np.asarray(ck["ab_norm_clean"]["B_norm_clean"], dtype=np.float64)
        AB = 0.5 * (A + B)
        ab_clean_arrays[key] = AB
        ab_clean_scores[key] = float(fold_registry_concordance(times, AB, events).c_index)
    return {
        "clean_scores": clean_scores,
        "raw_clean_scores": raw_clean_scores,
        "norm_clean_scores": norm_clean_scores,
        "scenario_scores": scenario_scores,
        "clean_arrays": clean_arrays,
        "scenario_arrays": scenario_arrays,
        "ab_clean_scores": ab_clean_scores,
        "ab_clean_arrays": ab_clean_arrays,
    }


def build_ranker_cv(context: Any, config: Mapping[str, Any], config_sha: str, fingerprint: str, collected: Mapping[str, Any]) -> dict[str, Any]:
    rows = {}
    ref = REFERENCE_RANKER_ID
    for rid in RANKER_IDS:
        raw_agg = aggregate_primary(collected["raw_clean_scores"][rid], context.fold_index)
        norm_agg = aggregate_primary(collected["norm_clean_scores"][rid], context.fold_index)
        delta_raw = None if rid == ref else paired_fold_delta(
            collected["raw_clean_scores"][rid], collected["raw_clean_scores"][ref], context.fold_index
        )
        delta_norm = None if rid == ref else paired_fold_delta(
            collected["norm_clean_scores"][rid], collected["norm_clean_scores"][ref], context.fold_index
        )
        rows[rid] = {
            "candidate_id": rid,
            "primary_metric_mode": "raw_standalone_linear_risk",
            "raw_standalone_primary": raw_agg,
            "normalized_standalone_primary": norm_agg,
            "primary_comparator_id": None if rid == ref else ref,
            "paired_delta_raw_vs_primary_comparator": delta_raw,
            "paired_delta_normalized_vs_primary_comparator": delta_norm,
        }
    return {
        "schema_version": "m21-1-ranker-cv-results-v1",
        "aggregate_only_no_patient_identifiers": True,
        "milestone": "M21.1",
        "config_sha256": config_sha,
        "experiment_fingerprint": fingerprint,
        "scope": {
            "development_patients": 974,
            "frozen_outer_folds": 15,
            "repeat_seeds": [2027, 2028, 2029],
            "confirmation_partition_accessed": False,
            "primary_metric": "mean of five outer-fold registry C-indices within repeat, then mean across three repeats",
            "standalone_primary_mode": "raw linear risk score",
            "secondary_mode": "training-reference step-ECDF normalized standalone risk",
        },
        "candidates": rows,
    }


def build_ensemble_cv(context: Any, config: Mapping[str, Any], config_sha: str, fingerprint: str, collected: Mapping[str, Any]) -> dict[str, Any]:
    rows = {}
    ref = REFERENCE_ENSEMBLE_ID
    for eid in ENSEMBLE_IDS:
        agg = aggregate_primary(collected["clean_scores"][eid], context.fold_index)
        delta = None if eid == ref else paired_fold_delta(
            collected["clean_scores"][eid], collected["clean_scores"][ref], context.fold_index
        )
        delta_e01 = None if eid in (ref, "E01") else paired_fold_delta(
            collected["clean_scores"][eid], collected["clean_scores"]["E01"], context.fold_index
        )
        role = (
            "reference_unchanged_K03" if eid == "E00" else
            "historical_reproduction_C01" if eid == "E01" else
            "equivalence_control" if eid in ("E04", "E05") else
            "research_ensemble"
        )
        rows[eid] = {
            "candidate_id": eid,
            "role": role,
            "component_c_ranker": ENSEMBLE_TO_RANKER[eid],
            "formula": "(ECDF_A(raw_A)+ECDF_B(raw_B)+ECDF_R(raw_R))/3",
            "primary_metric_mode": "training_reference_step_ecdf_ensemble_average",
            "primary_comparator_id": None if eid == ref else ref,
            **agg,
            "paired_delta_vs_primary_comparator": delta,
            "paired_delta_vs_E01": delta_e01,
        }
    return {
        "schema_version": "m21-1-ensemble-cv-results-v1",
        "aggregate_only_no_patient_identifiers": True,
        "milestone": "M21.1",
        "config_sha256": config_sha,
        "experiment_fingerprint": fingerprint,
        "scope": {
            "development_patients": 974,
            "frozen_outer_folds": 15,
            "repeat_seeds": [2027, 2028, 2029],
            "confirmation_partition_accessed": False,
            "weights": "fixed equal one-third",
            "normalization": "accepted training-reference step ECDF with independent reference per component",
            "no_validation_rank_normalization": True,
            "no_second_normalization": True,
        },
        "candidates": rows,
    }


def _group_summary(cand: Mapping[str, float], ref: Mapping[str, float], group_ids: Sequence[str]) -> dict[str, Any]:
    ids = list(group_ids)
    c = [float(cand[s]) for s in ids]
    r = [float(ref[s]) for s in ids]
    deltas = [a - b for a, b in zip(c, r)]
    worst_c = min(ids, key=lambda s: (cand[s], s))
    worst_r = min(ids, key=lambda s: (ref[s], s))
    worst_delta_idx = min(range(len(ids)), key=lambda i: (deltas[i], ids[i]))
    return {
        "scenario_count": len(ids),
        "scenarios": ids,
        "candidate_scenario_primaries": {s: float(cand[s]) for s in ids},
        "reference_scenario_primaries": {s: float(ref[s]) for s in ids},
        "matched_candidate_minus_reference_delta_by_scenario": {s: float(a - b) for s, a, b in zip(ids, c, r)},
        "worst_candidate_scenario": worst_c,
        "worst_candidate_score": float(cand[worst_c]),
        "worst_reference_scenario": worst_r,
        "worst_reference_score": float(ref[worst_r]),
        "worst_score_delta": float(cand[worst_c] - ref[worst_r]),
        "worst_paired_scenario_delta_scenario": ids[worst_delta_idx],
        "worst_paired_scenario_delta": float(deltas[worst_delta_idx]),
        "mean_candidate_score": float(np.mean(c)),
        "mean_reference_score": float(np.mean(r)),
        "mean_matched_scenario_delta": float(np.mean(deltas)),
        "positive_matched_scenario_delta_count": int(sum(1 for d in deltas if d > 1e-12)),
        "nonnegative_matched_scenario_delta_count": int(sum(1 for d in deltas if d >= -1e-12)),
    }


def build_robustness_and_schedule(
    context: Any,
    config: Mapping[str, Any],
    config_sha: str,
    fingerprint: str,
    collected: Mapping[str, Any],
    checkpoints: Mapping[tuple[int, int], Mapping[str, Any]],
) -> tuple[dict[str, Any], dict[str, Any]]:
    keys = sorted(context.fold_index)
    primaries = {
        m: {sid: aggregate_primary(collected["scenario_scores"][m][sid], context.fold_index) for sid in ALL_SCENARIOS}
        for m in ALL_MODEL_IDS
    }
    ref_map = {
        m: (REFERENCE_RANKER_ID if m in RANKER_IDS else REFERENCE_ENSEMBLE_ID) for m in ALL_MODEL_IDS
    }
    groups = {
        "frozen_robustness_13": FROZEN_ROBUSTNESS_SCENARIOS,
        "extended_robustness_19": EXTENDED_ROBUSTNESS_SCENARIOS,
        "m12c_feature_block_6": M12C_FEATURE_BLOCK_SCENARIOS,
        "schedule_7": FROZEN_SCHEDULE_SCENARIOS,
        "m21_representation_4": M21_REPRESENTATION_STRESSES,
        "all_30": ALL_SCENARIOS,
    }
    tol_inv = float(config["numerical_tolerances"]["invariant_prediction_equality_tol"])
    expected_inv = sorted(M21_INVARIANT_SCENARIOS_EXPECTED)
    by_model = {}
    for mid in ALL_MODEL_IDS:
        ref_id = ref_map[mid]
        cand_p = {sid: float(primaries[mid][sid]["primary_c_index"]) for sid in ALL_SCENARIOS}
        ref_p = {sid: float(primaries[ref_id][sid]["primary_c_index"]) for sid in ALL_SCENARIOS}
        group_s = {g: _group_summary(cand_p, ref_p, sids) for g, sids in groups.items()}
        exact_inv = []
        exact_inv_raw = []
        exact_inv_norm = []
        max_diff_sid: dict[str, float] = {}
        for sid in ALL_SCENARIOS:
            maxdiff = 0.0
            for k in keys:
                ck = checkpoints[k]
                arr_s = primary_prediction_from_checkpoint(ck, mid, sid)
                arr_0 = primary_prediction_from_checkpoint(ck, mid, "clean")
                maxdiff = max(maxdiff, float(np.max(np.abs(arr_s - arr_0))))
            max_diff_sid[sid] = maxdiff
            if maxdiff <= tol_inv:
                exact_inv.append(sid)
            if mid in RANKER_IDS:
                mraw = 0.0
                mnorm = 0.0
                for k in keys:
                    ck = checkpoints[k]
                    mraw = max(mraw, float(np.max(np.abs(
                        np.asarray(ck["ranker_predictions"]["raw"][mid][sid]) - np.asarray(ck["ranker_predictions"]["raw"][mid]["clean"])
                    ))))
                    mnorm = max(mnorm, float(np.max(np.abs(
                        np.asarray(ck["ranker_predictions"]["normalized"][mid][sid]) - np.asarray(ck["ranker_predictions"]["normalized"][mid]["clean"])
                    ))))
                if mraw <= tol_inv:
                    exact_inv_raw.append(sid)
                if mnorm <= tol_inv:
                    exact_inv_norm.append(sid)
        by_model[mid] = {
            "candidate_id": mid,
            "reference_id": ref_id,
            "primary_metric_mode": primary_mode(mid),
            "scenario_primaries": cand_p,
            "scenario_repeat_means": {sid: primaries[mid][sid]["repeat_means"] for sid in ALL_SCENARIOS},
            "matched_deltas_vs_reference": {sid: float(cand_p[sid] - ref_p[sid]) for sid in ALL_SCENARIOS},
            "groups": group_s,
            "representation_invariant_scenarios_exact_prediction_equality_to_clean": exact_inv,
            "raw_standalone_invariant_scenarios": exact_inv_raw if mid in RANKER_IDS else None,
            "normalized_standalone_invariant_scenarios": exact_inv_norm if mid in RANKER_IDS else None,
            "max_abs_prediction_difference_vs_clean_by_scenario": max_diff_sid,
            "reference_scenario_primaries": ref_p,
        }
    ref_inv_check = {}
    for mid in ("R00_ORIGINAL", "R01_CATEGORICAL_FULL", "E00", "E01"):
        actual = by_model[mid]["representation_invariant_scenarios_exact_prediction_equality_to_clean"]
        ref_inv_check[mid] = {
            "expected_scenarios": expected_inv,
            "actual_scenarios": actual,
            "match": sorted(actual) == expected_inv,
        }
    if not all(v["match"] for v in ref_inv_check.values()):
        raise M21_1ScoringError(f"M20/M21 invariant classification verification failed: {ref_inv_check}")
    robustness = {
        "schema_version": "m21-1-robustness-results-v1",
        "aggregate_only_no_patient_identifiers": True,
        "milestone": "M21.1",
        "config_sha256": config_sha,
        "experiment_fingerprint": fingerprint,
        "scope": {
            "existing_26_scenarios_plus_4_m21_stresses": True,
            "scenario_count": 30,
            "validation_only_perturbations": True,
            "outcomes_unchanged_all_stresses": True,
            "same_clean_fitted_representation_preprocessing_projection_and_model_state_reused": True,
            "no_stressed_refit": True,
            "groups": {k: list(v) for k, v in groups.items()},
            "m21_representation_stresses_also_applied_to_k03_reference": True,
        },
        "definitions": {
            "scenario_primary": "mean over repeats of per-repeat mean outer-fold registry C-index",
            "worst_score_delta": "candidate minimum scenario score minus reference minimum scenario score; minima may come from different scenarios",
            "worst_paired_scenario_delta": "minimum over scenarios of candidate-minus-reference scenario delta",
            "mean_matched_scenario_delta": "mean over scenarios of candidate-minus-reference paired deltas",
            "invariant_scenarios": "derived from actual prediction equality to clean (tolerance 1e-12), never from scenario labels; invariant scenarios are not independent stress evidence",
        },
        "m20_m21_invariant_classification_verification": ref_inv_check,
        "m21_representation_stress_reference_k03": {
            "source": "ENS_00 clean-fitted refit; M21 representation stresses applied validation-only",
            "scenarios": {
                sid: {
                    "primary_c_index": primaries["E00"][sid]["primary_c_index"],
                    "repeat_means": primaries["E00"][sid]["repeat_means"],
                    "fold_scores": primaries["E00"][sid]["fold_scores"],
                } for sid in M21_REPRESENTATION_STRESSES
            },
        },
        "by_model": by_model,
        "limitations": [
            "Hypothetical registry perturbations only; not trial performance or independent confirmation.",
            "Exact-invariance scenarios are representation/feature-invariant for a given candidate and are not independent robustness evidence.",
        ],
    }
    schedule = {
        "schema_version": "m21-1-schedule-results-v1",
        "aggregate_only_no_patient_identifiers": True,
        "milestone": "M21.1",
        "config_sha256": config_sha,
        "experiment_fingerprint": fingerprint,
        "scope": {
            "schedule_scenarios": list(FROZEN_SCHEDULE_SCENARIOS),
            "validation_only": True,
            "outcomes_unchanged": True,
            "same_clean_fitted_states": True,
        },
        "by_model": {
            mid: {
                "candidate_id": mid,
                "reference_id": ref_map[mid],
                "scenarios": {
                    sid: {
                        "primary_c_index": primaries[mid][sid]["primary_c_index"],
                        "repeat_means": primaries[mid][sid]["repeat_means"],
                        "fold_scores": primaries[mid][sid]["fold_scores"],
                        "matched_delta_vs_reference": float(
                            primaries[mid][sid]["primary_c_index"] - primaries[ref_map[mid]][sid]["primary_c_index"]
                        ),
                    } for sid in FROZEN_SCHEDULE_SCENARIOS
                },
                "group_summary": by_model[mid]["groups"]["schedule_7"],
            } for mid in ALL_MODEL_IDS
        },
    }
    return robustness, schedule


def build_targeted_pair_results(
    context: Any,
    config_sha: str,
    fingerprint: str,
    checkpoints: Mapping[tuple[int, int], Mapping[str, Any]],
    collected: Mapping[str, Any],
) -> tuple[dict[str, Any], list[Any]]:
    keys = sorted(context.fold_index)
    fold_data = [build_fold_pair_data(context, key) for key in keys]
    predictions_by_fold = {
        key: {mid: collected["clean_arrays"][key][mid] for mid in ALL_MODEL_IDS}
        for key in keys
    }
    evaluation = evaluate_pair_strata(
        fold_data=fold_data,
        predictions_by_fold=predictions_by_fold,
        model_ids=ALL_MODEL_IDS,
        comparisons=ALL_MANDATORY_COMPARISONS,
    )
    total_pairs = int(evaluation["total_pair_instances_15fold"])
    if total_pairs != int(EXPECTED_REFERENCE["pair_instances_15fold_total"]):
        raise M21_1ScoringError(f"Pair total mismatch: {total_pairs}")
    out = {
        "schema_version": "m21-1-targeted-pair-results-v1",
        "aggregate_only_no_patient_identifiers": True,
        "milestone": "M21.1",
        "config_sha256": config_sha,
        "experiment_fingerprint": fingerprint,
        "scope": {
            "development_patients": 974,
            "frozen_outer_folds": 15,
            "confirmation_partition_accessed": False,
            "pair_framework": "corrected M20 exact comparable-pair framework",
            "primary_predictions": "clean primary predictions: raw ranker risk for R00-R08; accepted ECDF-normalized ensemble risk for E00-E08",
            "fixed_comparison_set": [f"{a}__minus__{b}" for a, b in ALL_MANDATORY_COMPARISONS],
        },
        **evaluation,
    }
    return out, fold_data


def build_paired_comparisons(
    context: Any,
    config: Mapping[str, Any],
    config_sha: str,
    fingerprint: str,
    collected: Mapping[str, Any],
    checkpoints: Mapping[tuple[int, int], Mapping[str, Any]],
) -> dict[str, Any]:
    keys = sorted(context.fold_index)
    dev_ids = list(context.dev_ids)
    labeled = context.bundle.labeled.set_index("USUBJID")
    event = np.asarray([context.dev_target_lookup[p][0] for p in dev_ids], dtype=int)
    time = np.asarray([context.dev_target_lookup[p][1] for p in dev_ids], dtype=float)
    strata = [str(labeled.loc[p, "cell"]) for p in dev_ids]
    fold_specs = []
    for key in keys:
        meta = context.fold_index[key]
        val_ids = list(meta["val_ids"])
        preds = {}
        for mid in ALL_MODEL_IDS:
            preds[mid] = [float(v) for v in collected["clean_arrays"][key][mid]]
        A = np.asarray(checkpoints[key]["ab_norm_clean"]["A_norm_clean"], dtype=np.float64)
        B = np.asarray(checkpoints[key]["ab_norm_clean"]["B_norm_clean"], dtype=np.float64)
        preds["AB_DIAGNOSTIC"] = [float(v) for v in (0.5 * (A + B))]
        fold_specs.append({
            "repeat_index": int(meta["repeat_index"]),
            "repeat_seed": int(key[0]),
            "outer_fold": int(key[1]),
            "validation_ids": val_ids,
            "event": [int(context.dev_target_lookup[p][0]) for p in val_ids],
            "time": [float(context.dev_target_lookup[p][1]) for p in val_ids],
            "predictions_by_model": preds,
        })
    model_ids = list(ALL_MODEL_IDS) + ["AB_DIAGNOSTIC"]
    observed = {
        mid: float(aggregate_primary(collected["clean_scores"][mid], context.fold_index)["primary_c_index"])
        for mid in ALL_MODEL_IDS
    }
    observed["AB_DIAGNOSTIC"] = float(aggregate_primary(collected["ab_clean_scores"], context.fold_index)["primary_c_index"])
    comparisons: list[dict[str, str]] = [
        {"candidate": a, "champion": b} for a, b in ALL_MANDATORY_COMPARISONS
    ]
    for a, b in (("E04", "E00"), ("E05", "E00")):
        comparisons.append({"candidate": a, "champion": b})
    for eid in ENSEMBLE_IDS:
        comparisons.append({"candidate": eid, "champion": "AB_DIAGNOSTIC"})
    chosen = []
    seen = set()
    for c in comparisons:
        k = (c["candidate"], c["champion"])
        if k not in seen:
            seen.add(k)
            chosen.append(c)
    res = paired_patient_bootstrap(
        development_ids=dev_ids,
        event=event,
        time=time,
        strata=strata,
        fold_specs=fold_specs,
        observed_primary_by_model=observed,
        comparisons=chosen,
        n_resamples=BOOTSTRAP_RESAMPLES,
        seed=BOOTSTRAP_SEED,
        chunk_size=BOOTSTRAP_CHUNK_SIZE,
    )
    primary_sci = [tuple(x) for x in PRIMARY_SCIENTIFIC_CONTRASTS]
    primary_dep = tuple(PRIMARY_DEPLOYMENT_CONTRAST)
    for entry in res["comparisons"]:
        cand, ref = entry["candidate"], entry["champion"]
        if cand in collected["clean_scores"] and ref in collected["clean_scores"]:
            delta_info = paired_fold_delta(
                collected["clean_scores"][cand], collected["clean_scores"][ref], context.fold_index
            )
        elif ref == "AB_DIAGNOSTIC":
            # Score delta info computed by comparing ensemble clean to AB arrays via helper scores.
            ab_scores = collected["ab_clean_scores"]
            # Recompute c-index arrays already stored in collected["ab_clean_scores"] only per fold primary.
            delta_info = paired_fold_delta(
                collected["clean_scores"][cand], ab_scores, context.fold_index
            )
        else:
            raise M21_1ScoringError(f"Unsupported bootstrap comparison {cand} vs {ref}")
        entry.update({
            "candidate_primary_mode": primary_mode(cand),
            "reference_primary_mode": primary_mode(ref),
            "fold_wins": delta_info["fold_wins"],
            "fold_losses": delta_info["fold_losses"],
            "fold_ties": delta_info["fold_ties"],
            "nonnegative_fold_count": delta_info["nonnegative_fold_count"],
            "positive_repeat_delta_count": delta_info["positive_repeat_delta_count"],
            "repeat_mean_deltas": delta_info["repeat_mean_deltas"],
            "min_fold_delta": delta_info["min_fold_delta"],
            "max_fold_delta": delta_info["max_fold_delta"],
            "valid_replicates": res["valid_replicates"],
            "invalid_or_skipped_replicates": res["skipped_degenerate_replicates"],
            "is_primary_scientific_contrast": (cand, ref) in primary_sci,
            "is_primary_deployment_contrast": (cand, ref) == primary_dep,
            "is_equivalence_control_supplementary": (cand, ref) in (("E04", "E00"), ("E05", "E00")),
            "is_diagnostic_ab_marginal": ref == "AB_DIAGNOSTIC",
            "is_secondary_exploratory": (
                (cand, ref) not in primary_sci and (cand, ref) != primary_dep
                and ref != "AB_DIAGNOSTIC" and (cand, ref) not in (("E04", "E00"), ("E05", "E00"))
            ),
        })
    res.update({
        "schema_version": "m21-1-paired-comparisons-v1",
        "aggregate_only_no_patient_identifiers": True,
        "milestone": "M21.1",
        "config_sha256": config_sha,
        "experiment_fingerprint": fingerprint,
        "primary_scientific_contrasts": [list(x) for x in PRIMARY_SCIENTIFIC_CONTRASTS],
        "primary_deployment_contrast": list(PRIMARY_DEPLOYMENT_CONTRAST),
        "diagnostic_ab_model_id": "AB_DIAGNOSTIC",
        "bootstrap_frequencies_not_posterior_probabilities": True,
        "limitations": list(config["bootstrap"]["limitations"]),
        "ab_diagnostic_reference_note": "AB_DIAGNOSTIC=(A_norm+B_norm)/2 is a diagnostic reference only and is not a deployment candidate; AB comparisons are supplemental marginal-contribution diagnostics.",
    })
    return res

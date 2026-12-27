"""M21.2 aggregate scoring, robustness, schedule and bootstrap helpers."""

from __future__ import annotations

from typing import Any, Mapping, Sequence

import numpy as np

from novartis_pfs.modeling.bootstrap import paired_patient_bootstrap
from novartis_pfs.modeling.m6_models import build_comparable_pairs
from novartis_pfs.validation.metric import fold_registry_concordance

from .config import (
    ALL_MODEL_IDS,
    ALL_SCENARIOS,
    BOOTSTRAP_CHUNK_SIZE,
    BOOTSTRAP_RESAMPLES,
    BOOTSTRAP_SEED,
    ENSEMBLE_IDS,
    ENSEMBLE_TO_RANKER,
    EXTENDED_ROBUSTNESS_SCENARIOS,
    FROZEN_ROBUSTNESS_SCENARIOS,
    FROZEN_SCHEDULE_SCENARIOS,
    M12C_FEATURE_BLOCK_SCENARIOS,
    M21_INVARIANT_SCENARIOS_EXPECTED,
    M21_REPRESENTATION_STRESSES,
    RANKER_IDS,
    RANKER_TO_ENSEMBLE,
    SCENARIO_ORDER_ALL,
)


class M21_2ScoringError(RuntimeError):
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
        "pair_count_weighted_within_fold_sensitivity": float(np.sum(pairs * vals) / np.sum(pairs)) if pairs.sum() > 0 else None,
        "invalid_prediction_count": 0,
        "optimization_failure_count": 0,
    }


def paired_fold_delta(
    cand: Mapping[tuple[int, int], float],
    ref: Mapping[tuple[int, int], float],
    fold_index: Mapping[tuple[int, int], Mapping[str, Any]],
) -> dict[str, Any]:
    keys = sorted(cand)
    if set(keys) != set(ref):
        raise M21_2ScoringError("Paired fold key mismatch")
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
    raise M21_2ScoringError(f"Unknown model id: {model_id}")


def primary_prediction_from_checkpoint(ckpt: Mapping[str, Any], model_id: str, sid: str) -> np.ndarray:
    if model_id in RANKER_IDS:
        return np.asarray(ckpt["ranker_predictions"]["raw"][model_id][sid], dtype=float)
    if model_id in ENSEMBLE_IDS:
        return np.asarray(ckpt["ensemble_predictions"][model_id][sid], dtype=float)
    raise M21_2ScoringError(f"Unknown checkpoint model id: {model_id}")


def normalized_ranker_prediction_from_checkpoint(ckpt: Mapping[str, Any], rid: str, sid: str) -> np.ndarray:
    return np.asarray(ckpt["ranker_predictions"]["normalized"][rid][sid], dtype=float)


def collect_predictions_and_scores(context: Any, checkpoints: Mapping[tuple[int, int], Mapping[str, Any]]) -> dict[str, Any]:
    keys = sorted(context.fold_index)
    clean_scores: dict[str, dict[tuple[int, int], float]] = {m: {} for m in ALL_MODEL_IDS}
    raw_clean_scores: dict[str, dict[tuple[int, int], float]] = {m: {} for m in RANKER_IDS}
    norm_clean_scores: dict[str, dict[tuple[int, int], float]] = {m: {} for m in RANKER_IDS}
    scenario_scores: dict[str, dict[str, dict[tuple[int, int], float]]] = {
        m: {sid: {} for sid in ALL_SCENARIOS} for m in ALL_MODEL_IDS
    }
    clean_arrays: dict[tuple[int, int], dict[str, np.ndarray]] = {}
    scenario_arrays: dict[tuple[int, int], dict[str, dict[str, np.ndarray]]] = {}
    ab_clean_scores: dict[tuple[int, int], float] = {}
    ab_clean_arrays: dict[tuple[int, int], np.ndarray] = {}
    ab_by_sid_arrays: dict[tuple[int, int], dict[str, dict[str, np.ndarray]]] = {}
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
                raise M21_2ScoringError(f"Invalid clean prediction {mid}:{key}")
            clean_arrays[key][mid] = pred
            sc = fold_registry_concordance(times, pred, events)
            if int(sc.comparable_pairs) != int(meta["expected"]["comparable_pairs"]):
                raise M21_2ScoringError(f"Comparable pair mismatch {mid}:{key}")
            clean_scores[mid][key] = float(sc.c_index)
            scenario_arrays[key][mid] = {}
            for sid in ALL_SCENARIOS:
                p2 = primary_prediction_from_checkpoint(ck, mid, sid)
                if len(p2) != len(val_ids) or not bool(np.isfinite(p2).all()):
                    raise M21_2ScoringError(f"Invalid scenario prediction {mid}:{key}:{sid}")
                scenario_arrays[key][mid][sid] = p2
                scenario_scores[mid][sid][key] = float(fold_registry_concordance(times, p2, events).c_index)
        for rid in RANKER_IDS:
            raw = primary_prediction_from_checkpoint(ck, rid, "clean")
            norm = normalized_ranker_prediction_from_checkpoint(ck, rid, "clean")
            raw_clean_scores[rid][key] = float(fold_registry_concordance(times, raw, events).c_index)
            norm_clean_scores[rid][key] = float(fold_registry_concordance(times, norm, events).c_index)
        ab_by_sid_arrays[key] = {}
        for sid in SCENARIO_ORDER_ALL:
            A = np.asarray(ck["ab_norm_by_sid"][sid]["A"], dtype=float)
            B = np.asarray(ck["ab_norm_by_sid"][sid]["B"], dtype=float)
            if len(A) != len(val_ids) or len(B) != len(val_ids) or not bool(np.isfinite(A).all()) or not bool(np.isfinite(B).all()):
                raise M21_2ScoringError(f"Invalid A/B normalized predictions at {key}:{sid}")
            ab_by_sid_arrays[key][sid] = {"A": A, "B": B}
        A = ab_by_sid_arrays[key]["clean"]["A"]
        B = ab_by_sid_arrays[key]["clean"]["B"]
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
        "ab_by_sid_arrays": ab_by_sid_arrays,
    }


PRIMARY_COMPARATOR_BY_MODEL = {
    "F0_FULL_ORIGINAL": None,
    "F7_FULL_PROJECTED": "F0_FULL_ORIGINAL",
    "F8_FULL_CLINICAL": "F0_FULL_ORIGINAL",
    "M0_MATCHED_ORIGINAL": "F0_FULL_ORIGINAL",
    "M7_MATCHED_PROJECTED": "F7_FULL_PROJECTED",
    "M8_MATCHED_CLINICAL": "F8_FULL_CLINICAL",
    "C0_COMPLEMENTARY_ORIGINAL": "M0_MATCHED_ORIGINAL",
    "C7_COMPLEMENTARY_PROJECTED": "M7_MATCHED_PROJECTED",
    "C8_COMPLEMENTARY_CLINICAL": "M8_MATCHED_CLINICAL",
    "P0_PERMUTED_ORIGINAL": "M0_MATCHED_ORIGINAL",
    "P7_PERMUTED_PROJECTED": "M7_MATCHED_PROJECTED",
    "P8_PERMUTED_CLINICAL": "M8_MATCHED_CLINICAL",
    "E_F0": None,
    "E_F7": "E_F0",
    "E_F8": "E_F0",
    "E_M0": "E_F0",
    "E_M7": "E_F7",
    "E_M8": "E_F8",
    "E_C0": "E_M0",
    "E_C7": "E_M7",
    "E_C8": "E_M8",
    "E_P0": "E_M0",
    "E_P7": "E_M7",
    "E_P8": "E_M8",
}


def build_ranker_cv(context: Any, config: Mapping[str, Any], config_sha: str, fingerprint: str, collected: Mapping[str, Any]) -> dict[str, Any]:
    rows = {}
    for rid in RANKER_IDS:
        raw_agg = aggregate_primary(collected["raw_clean_scores"][rid], context.fold_index)
        norm_agg = aggregate_primary(collected["norm_clean_scores"][rid], context.fold_index)
        comp = PRIMARY_COMPARATOR_BY_MODEL[rid]
        delta_raw = None if comp is None else paired_fold_delta(
            collected["raw_clean_scores"][rid], collected["raw_clean_scores"][comp], context.fold_index
        )
        delta_norm = None if comp is None else paired_fold_delta(
            collected["norm_clean_scores"][rid], collected["norm_clean_scores"][comp], context.fold_index
        )
        rows[rid] = {
            "candidate_id": rid,
            "role": rid.split("_", 1)[0][0],
            "geometry": rid.split("_", 1)[0][1],
            "panel_type": "ranker",
            "primary_metric_mode": "raw_standalone_linear_risk",
            "raw_standalone_primary": raw_agg,
            "normalized_standalone_primary": norm_agg,
            "primary_comparator_id": comp,
            "paired_delta_raw_vs_primary_comparator": delta_raw,
            "paired_delta_normalized_vs_primary_comparator": delta_norm,
        }
    return {
        "schema_version": "m21-2-ranker-cv-results-v1",
        "aggregate_only_no_patient_identifiers": True,
        "milestone": "M21.2",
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
            "secondary_pair_weighted_metric": "comparable-pair-count-weighted within-fold sensitivity",
            "no_first_repeat_terminal_screening": True,
        },
        "candidates": rows,
    }


def build_ensemble_cv(context: Any, config: Mapping[str, Any], config_sha: str, fingerprint: str, collected: Mapping[str, Any]) -> dict[str, Any]:
    rows = {}
    for eid in ENSEMBLE_IDS:
        agg = aggregate_primary(collected["clean_scores"][eid], context.fold_index)
        comp = PRIMARY_COMPARATOR_BY_MODEL[eid]
        delta = None if comp is None else paired_fold_delta(
            collected["clean_scores"][eid], collected["clean_scores"][comp], context.fold_index
        )
        delta_f0 = None if eid == "E_F0" else paired_fold_delta(
            collected["clean_scores"][eid], collected["clean_scores"]["E_F0"], context.fold_index
        )
        rid = ENSEMBLE_TO_RANKER[eid]
        label = eid[2:]
        rows[eid] = {
            "candidate_id": eid,
            "role": label[0],
            "geometry": label[1],
            "panel_type": "ensemble",
            "component_c_ranker_id": rid,
            "formula": "(ECDF_A(raw_A)+ECDF_B(raw_B)+ECDF_R(raw_R))/3",
            "primary_metric_mode": "training_reference_step_ecdf_ensemble_average",
            "primary_comparator_id": comp,
            **agg,
            "paired_delta_vs_primary_comparator": delta,
            "paired_delta_vs_E_F0": delta_f0,
        }
    return {
        "schema_version": "m21-2-ensemble-cv-results-v1",
        "aggregate_only_no_patient_identifiers": True,
        "milestone": "M21.2",
        "config_sha256": config_sha,
        "experiment_fingerprint": fingerprint,
        "scope": {
            "development_patients": 974,
            "frozen_outer_folds": 15,
            "repeat_seeds": [2027, 2028, 2029],
            "confirmation_partition_accessed": False,
            "weights": "fixed equal one-third",
            "normalization": "accepted training-reference step-ECDF fitted independently on real outer-training predictions",
            "no_inner_validation_offsets_used_for_outer_predictions": True,
            "no_validation_rank_normalization": True,
            "no_second_normalization": True,
            "no_ensemble_model_fitted_or_weight_optimized": True,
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


def _pair_net_change(cand: np.ndarray, ref: np.ndarray, a_idx: np.ndarray, b_idx: np.ndarray) -> dict[str, float]:
    dc = cand[a_idx] - cand[b_idx]
    dr = ref[a_idx] - ref[b_idx]
    uc = (dc > 0.0).astype(float) + 0.5 * (dc == 0.0).astype(float)
    ur = (dr > 0.0).astype(float) + 0.5 * (dr == 0.0).astype(float)
    rec = float(np.maximum(uc - ur, 0.0).sum())
    lost = float(np.maximum(ur - uc, 0.0).sum())
    return {
        "recovered_equivalent_pairs": rec,
        "lost_equivalent_pairs": lost,
        "net_equivalent_pair_change": float(rec - lost),
        "prediction_tie_change": float(np.sum(dc == 0.0) - np.sum(dr == 0.0)),
    }


def build_robustness_and_schedule(
    *,
    context: Any,
    config: Mapping[str, Any],
    config_sha: str,
    fingerprint: str,
    collected: Mapping[str, Any],
    mandatory_comparisons: Sequence[Sequence[str]],
) -> tuple[dict[str, Any], dict[str, Any]]:
    keys = sorted(context.fold_index)
    primaries = {
        m: {sid: aggregate_primary(collected["scenario_scores"][m][sid], context.fold_index) for sid in ALL_SCENARIOS}
        for m in ALL_MODEL_IDS
    }
    # Primary robustness reference: F0 for standalone rankers, E_F0 (K03) for ensembles.
    ref_map = {m: ("F0_FULL_ORIGINAL" if m in RANKER_IDS else "E_F0") for m in ALL_MODEL_IDS}
    group_ids = {
        "frozen_robustness_13": FROZEN_ROBUSTNESS_SCENARIOS,
        "extended_robustness_19": EXTENDED_ROBUSTNESS_SCENARIOS,
        "m12c_feature_block_6": M12C_FEATURE_BLOCK_SCENARIOS,
        "schedule_7": FROZEN_SCHEDULE_SCENARIOS,
        "m21_representation_4": M21_REPRESENTATION_STRESSES,
        "all_30": ALL_SCENARIOS,
    }
    tol_inv = float(config["numerical_tolerances"]["invariant_prediction_equality_tol"])
    expected_inv = sorted(M21_INVARIANT_SCENARIOS_EXPECTED)
    by_model: dict[str, Any] = {}
    # Precompute pair indices per fold for scenario equivalent-pair changes.
    pair_indices = {}
    for key in keys:
        val_ids = list(context.fold_index[key]["val_ids"])
        ev = np.asarray([context.dev_target_lookup[p][0] for p in val_ids], dtype=int)
        tm = np.asarray([context.dev_target_lookup[p][1] for p in val_ids], dtype=float)
        pair_indices[key] = build_comparable_pairs(ev, tm)
    for mid in ALL_MODEL_IDS:
        ref_id = ref_map[mid]
        cand_p = {sid: float(primaries[mid][sid]["primary_c_index"]) for sid in ALL_SCENARIOS}
        ref_p = {sid: float(primaries[ref_id][sid]["primary_c_index"]) for sid in ALL_SCENARIOS}
        group_s = {g: _group_summary(cand_p, ref_p, sids) for g, sids in group_ids.items()}
        exact_inv = []
        max_diff_sid: dict[str, float] = {}
        for sid in ALL_SCENARIOS:
            maxdiff = 0.0
            for key in keys:
                arr_s = collected["scenario_arrays"][key][mid][sid]
                arr_0 = collected["clean_arrays"][key][mid]
                maxdiff = max(maxdiff, float(np.max(np.abs(arr_s - arr_0))))
            max_diff_sid[sid] = maxdiff
            if maxdiff <= tol_inv:
                exact_inv.append(sid)
        # Scenario-specific equivalent-pair changes vs primary reference.
        scen_eq = {}
        for sid in ALL_SCENARIOS:
            rec = 0.0
            lost = 0.0
            tie_change = 0.0
            for key in keys:
                a_idx, b_idx = pair_indices[key]
                cand = collected["scenario_arrays"][key][mid][sid]
                ref = collected["scenario_arrays"][key][ref_id][sid]
                ch = _pair_net_change(cand, ref, a_idx, b_idx)
                rec += ch["recovered_equivalent_pairs"]
                lost += ch["lost_equivalent_pairs"]
                tie_change += ch["prediction_tie_change"]
            scen_eq[sid] = {
                "recovered_equivalent_pairs_vs_reference": float(rec),
                "lost_equivalent_pairs_vs_reference": float(lost),
                "net_equivalent_pair_change_vs_reference": float(rec - lost),
                "prediction_tie_change_vs_reference": float(tie_change),
            }
        by_model[mid] = {
            "candidate_id": mid,
            "reference_id": ref_id,
            "primary_metric_mode": primary_mode(mid),
            "scenario_primaries": cand_p,
            "scenario_repeat_means": {sid: primaries[mid][sid]["repeat_means"] for sid in ALL_SCENARIOS},
            "matched_deltas_vs_reference": {sid: float(cand_p[sid] - ref_p[sid]) for sid in ALL_SCENARIOS},
            "groups": group_s,
            "reference_scenario_primaries": ref_p,
            "representation_invariant_scenarios_exact_prediction_equality_to_clean": exact_inv,
            "max_abs_prediction_difference_vs_clean_by_scenario": max_diff_sid,
            "scenario_equivalent_pair_changes_vs_reference": scen_eq,
        }
    # Pairwise group summaries for all mandatory comparisons using same group definitions.
    pairwise: dict[str, Any] = {}
    for comp in mandatory_comparisons:
        cand, ref = str(comp[0]), str(comp[1])
        if cand not in primaries or ref not in primaries:
            raise M21_2ScoringError(f"Mandatory comparison unknown model: {cand} vs {ref}")
        c_p = {sid: float(primaries[cand][sid]["primary_c_index"]) for sid in ALL_SCENARIOS}
        r_p = {sid: float(primaries[ref][sid]["primary_c_index"]) for sid in ALL_SCENARIOS}
        key = f"{cand}__minus__{ref}"
        pairwise[key] = {
            "candidate": cand,
            "reference": ref,
            "groups": {g: _group_summary(c_p, r_p, sids) for g, sids in group_ids.items()},
            "clean_primary_delta": float(
                aggregate_primary(collected["clean_scores"][cand], context.fold_index)["primary_c_index"]
                - aggregate_primary(collected["clean_scores"][ref], context.fold_index)["primary_c_index"]
            ),
        }
    # Reference invariant verification for historical full references and K03 family.
    ref_inv_check = {}
    for mid in ("F0_FULL_ORIGINAL", "F7_FULL_PROJECTED", "F8_FULL_CLINICAL", "E_F0", "E_F7", "E_F8"):
        actual = by_model[mid]["representation_invariant_scenarios_exact_prediction_equality_to_clean"]
        ref_inv_check[mid] = {
            "expected_scenarios": expected_inv,
            "actual_scenarios": actual,
            "match": sorted(actual) == expected_inv,
        }
    if not all(v["match"] for v in ref_inv_check.values()):
        raise M21_2ScoringError(f"Invariant scenario classification failed: {ref_inv_check}")
    robustness = {
        "schema_version": "m21-2-robustness-results-v1",
        "aggregate_only_no_patient_identifiers": True,
        "milestone": "M21.2",
        "config_sha256": config_sha,
        "experiment_fingerprint": fingerprint,
        "scope": {
            "scenario_count": 30,
            "frozen_robustness_13": list(FROZEN_ROBUSTNESS_SCENARIOS),
            "m12c_feature_block_6": list(M12C_FEATURE_BLOCK_SCENARIOS),
            "schedule_7": list(FROZEN_SCHEDULE_SCENARIOS),
            "m21_representation_4": list(M21_REPRESENTATION_STRESSES),
            "validation_only_perturbations": True,
            "outcomes_unchanged_all_stresses": True,
            "clean_fitted_states_reused": True,
            "no_training_offset_regeneration_under_stress": True,
            "no_stressed_refit": True,
            "primary_robustness_reference": {"rankers": "F0_FULL_ORIGINAL", "ensembles": "E_F0"},
        },
        "definitions": {
            "worst_score_delta": "candidate minimum scenario score minus reference minimum scenario score; minima may come from different scenarios",
            "worst_paired_scenario_delta": "minimum over scenarios of paired candidate-minus-reference scenario delta",
            "mean_matched_scenario_delta": "mean over scenarios of paired candidate-minus-reference scenario deltas",
            "invariant_scenarios": "derived from actual prediction equality to clean (tolerance 1e-12), never from scenario labels; invariant scenarios are not independent robustness evidence",
        },
        "reference_invariant_classification_verification": ref_inv_check,
        "by_model": by_model,
        "pairwise_group_summaries": pairwise,
        "limitations": [
            "Hypothetical registry-only validation perturbations; not trial performance, clinical utility or independent confirmation.",
            "Exact-invariance scenarios are representation-invariant for a candidate and are not independent robustness evidence.",
            "Scenario stresses are applied at validation only; no re-fitting and no training offset regeneration.",
        ],
    }
    schedule = {
        "schema_version": "m21-2-schedule-results-v1",
        "aggregate_only_no_patient_identifiers": True,
        "milestone": "M21.2",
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
        "pairwise_group_summaries": {
            k: {"candidate": v["candidate"], "reference": v["reference"], "schedule_7": v["groups"]["schedule_7"]}
            for k, v in pairwise.items()
        },
    }
    return robustness, schedule


def build_paired_comparisons(
    *,
    context: Any,
    config: Mapping[str, Any],
    config_sha: str,
    fingerprint: str,
    collected: Mapping[str, Any],
    mandatory_comparisons: Sequence[Sequence[str]],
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
        A = collected["ab_by_sid_arrays"][key]["clean"]["A"]
        B = collected["ab_by_sid_arrays"][key]["clean"]["B"]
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
    observed = {
        mid: float(aggregate_primary(collected["clean_scores"][mid], context.fold_index)["primary_c_index"])
        for mid in ALL_MODEL_IDS
    }
    observed["AB_DIAGNOSTIC"] = float(aggregate_primary(collected["ab_clean_scores"], context.fold_index)["primary_c_index"])
    comparisons = [{"candidate": str(a), "champion": str(b)} for a, b in mandatory_comparisons]
    seen = set()
    chosen = []
    for c in comparisons:
        k = (c["candidate"], c["champion"])
        if k not in seen:
            seen.add(k)
            chosen.append(c)
    # Add diagnostic AB contrasts for all ensembles? Prompt mandatory comparisons do not require, but
    # supplemental diagnostics helpful; keep bootstrap bounded to mandatory + AB marginal for 12 ensembles.
    for eid in ENSEMBLE_IDS:
        k = (eid, "AB_DIAGNOSTIC")
        if k not in seen:
            seen.add(k)
            chosen.append({"candidate": eid, "champion": "AB_DIAGNOSTIC"})
    res = paired_patient_bootstrap(
        development_ids=dev_ids, event=event, time=time, strata=strata,
        fold_specs=fold_specs, observed_primary_by_model=observed,
        comparisons=chosen, n_resamples=BOOTSTRAP_RESAMPLES,
        seed=BOOTSTRAP_SEED, chunk_size=BOOTSTRAP_CHUNK_SIZE,
    )
    # Category mapping from config.
    cat_map: dict[tuple[str, str], list[str]] = {}
    for cat, pairs_list in config["panel"]["comparison_categories"].items():
        for pair in pairs_list:
            cat_map.setdefault((str(pair[0]), str(pair[1])), []).append(cat)
    primary_sci = set(tuple(x) for x in config["panel"]["comparison_categories"].get("primary_scientific", []))
    primary_dep = set(tuple(x) for x in config["panel"]["comparison_categories"].get("primary_deployment", []))
    secondary_conf = set(tuple(x) for x in config["panel"]["comparison_categories"].get("secondary_confirmatory", []))
    for entry in res["comparisons"]:
        cand, ref = entry["candidate"], entry["champion"]
        if ref == "AB_DIAGNOSTIC":
            delta_info = paired_fold_delta(collected["clean_scores"][cand], collected["ab_clean_scores"], context.fold_index)
        else:
            delta_info = paired_fold_delta(collected["clean_scores"][cand], collected["clean_scores"][ref], context.fold_index)
        categories = list(cat_map.get((cand, ref), []))
        if ref == "AB_DIAGNOSTIC":
            categories.append("diagnostic_ab_marginal")
        if not categories:
            categories = ["other_mandatory"]
        entry.update({
            "candidate_primary_mode": primary_mode(cand),
            "reference_primary_mode": primary_mode(ref),
            "categories": categories,
            "is_primary_scientific_contrast": (cand, ref) in primary_sci,
            "is_primary_deployment_contrast": (cand, ref) in primary_dep,
            "is_secondary_confirmatory_contrast": (cand, ref) in secondary_conf,
            "fold_wins": delta_info["fold_wins"],
            "fold_losses": delta_info["fold_losses"],
            "fold_ties": delta_info["fold_ties"],
            "nonnegative_fold_count": delta_info["nonnegative_fold_count"],
            "positive_repeat_delta_count": delta_info["positive_repeat_delta_count"],
            "repeat_mean_deltas": delta_info["repeat_mean_deltas"],
            "fold_deltas": delta_info["fold_deltas"],
            "min_fold_delta": delta_info["min_fold_delta"],
            "max_fold_delta": delta_info["max_fold_delta"],
            "valid_replicates": res["valid_replicates"],
            "invalid_or_skipped_replicates": res["skipped_degenerate_replicates"],
            "bootstrap_frequencies_not_posterior_probabilities": True,
        })
    res.update({
        "schema_version": "m21-2-paired-comparisons-v1",
        "aggregate_only_no_patient_identifiers": True,
        "milestone": "M21.2",
        "config_sha256": config_sha,
        "experiment_fingerprint": fingerprint,
        "primary_scientific_contrast": list(config["panel"]["primary_scientific_contrast"]),
        "primary_deployment_contrast": list(config["panel"]["primary_deployment_contrast"]),
        "secondary_confirmatory_contrast": list(config["panel"]["secondary_confirmatory_contrast"]),
        "diagnostic_ab_model_id": "AB_DIAGNOSTIC",
        "bootstrap_frequencies_not_posterior_probabilities": True,
        "limitations": list(config["bootstrap"]["limitations"]),
        "mandatory_comparison_count": len(mandatory_comparisons),
        "all_mandatory_comparisons_included": all(
            any(c["candidate"] == str(a) and c["champion"] == str(b) for c in res["comparisons"])
            for a, b in mandatory_comparisons
        ),
    })
    return res


def collect_ab_primary_margin_pairs(
    context: Any,
    checkpoints: Mapping[tuple[int, int], Mapping[str, Any]],
) -> tuple[float, dict[tuple[int, int], Any], dict[tuple[int, int], np.ndarray]]:
    """Helper for AB primary score and comparable-pair payloads."""
    from novartis_pfs.m20.pairs import build_fold_pair_data

    keys = sorted(context.fold_index)
    fold_data = {key: build_fold_pair_data(context, key) for key in keys}
    ab_arrays: dict[tuple[int, int], np.ndarray] = {}
    scores: dict[tuple[int, int], float] = {}
    for key in keys:
        meta = context.fold_index[key]
        val_ids = list(meta["val_ids"])
        times = np.asarray([context.dev_target_lookup[p][1] for p in val_ids], dtype=float)
        events = np.asarray([context.dev_target_lookup[p][0] for p in val_ids], dtype=int)
        A = np.asarray(checkpoints[key]["ab_norm_by_sid"]["clean"]["A"], dtype=float)
        B = np.asarray(checkpoints[key]["ab_norm_by_sid"]["clean"]["B"], dtype=float)
        AB = 0.5 * (A + B)
        ab_arrays[key] = AB
        scores[key] = float(fold_registry_concordance(times, AB, events).c_index)
    return float(aggregate_primary(scores, context.fold_index)["primary_c_index"]), fold_data, ab_arrays

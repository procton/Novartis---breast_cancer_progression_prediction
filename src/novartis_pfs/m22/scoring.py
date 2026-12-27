"""M22 aggregate CV, robustness and paired-bootstrap scoring helpers."""

from __future__ import annotations

import math
from typing import Any, Mapping, Sequence

import numpy as np

from novartis_pfs.modeling.bootstrap import paired_patient_bootstrap
from novartis_pfs.validation.metric import fold_registry_concordance

from .config import (
    ALL_MODEL_IDS,
    ALL_SCENARIOS,
    BOOTSTRAP_CHUNK_SIZE,
    BOOTSTRAP_RESAMPLES,
    BOOTSTRAP_SEED,
    B00, B01, B02, B03, B04, B05, B06, B07, B08, B09, B10, B_TO_E, D01,
    COMPLETE_DETAIL_ABSENCE_SCENARIO,
    COMPLETE_TOXICITY_ABSENCE_SCENARIO,
    DIAGNOSTIC_ONLY_ROWS,
    E_TO_B,
    ELIGIBLE_ENSEMBLES,
    ELIGIBLE_STANDALONE,
    ENSEMBLE_IDS,
    FROZEN_ROBUSTNESS_SCENARIOS,
    FROZEN_SCHEDULE_SCENARIOS,
    M12C_FEATURE_BLOCK_SCENARIOS,
    M21_REPRESENTATION_STRESSES,
    STANDALONE_IDS,
    TOXICITY_SPECIFIC_SCENARIOS,
)


class M22ScoringError(RuntimeError):
    """Invalid M22 scoring inputs or aggregation contract."""


def collect_all(context: Any, checkpoints: Mapping[tuple[int, int], Mapping[str, Any]]) -> dict[str, Any]:
    keys = sorted(context.fold_index)
    if set(keys) != set(checkpoints):
        raise M22ScoringError("Checkpoint fold set mismatch")
    clean_scores = {mid: {} for mid in ALL_MODEL_IDS}
    raw_clean_scores = {mid: {} for mid in STANDALONE_IDS}
    scenario_scores = {mid: {sid: {} for sid in ALL_SCENARIOS} for mid in ALL_MODEL_IDS}
    clean_arrays = {mid: {} for mid in ALL_MODEL_IDS}
    raw_arrays = {mid: {} for mid in STANDALONE_IDS}
    reference_a = {}
    reference_c = {}
    reference_c_raw = {}
    ac_scores = {}
    ac_arrays = {}
    invariance = {mid: {} for mid in ALL_MODEL_IDS}
    for key in keys:
        ck = checkpoints[key]
        val_ids = list(context.fold_index[key]["val_ids"])
        for mid in ALL_MODEL_IDS:
            if mid not in ck["clean_scores"]:
                raise M22ScoringError(f"Checkpoint missing clean score {mid}:{key}")
            clean_scores[mid][key] = float(ck["clean_scores"][mid])
            arrkey = "clean_arrays_ensemble" if mid in ENSEMBLE_IDS else "clean_arrays_normalized_standalone"
            arr = np.asarray(ck[arrkey][mid], dtype=float)
            if len(arr) != len(val_ids) or not bool(np.isfinite(arr).all()):
                raise M22ScoringError(f"Invalid clean array {mid}:{key}")
            clean_arrays[mid][key] = arr
            for sid in ALL_SCENARIOS:
                if mid not in ck["scenario_scores"] or sid not in ck["scenario_scores"][mid]:
                    raise M22ScoringError(f"Checkpoint missing scenario score {mid}:{sid}:{key}")
                scenario_scores[mid][sid][key] = float(ck["scenario_scores"][mid][sid])
                inv = float(ck["scenario_invariance_max_abs_diff"][mid][sid])
                if not math.isfinite(inv):
                    raise M22ScoringError(f"Non-finite invariance diagnostic {mid}:{sid}:{key}")
                invariance[mid][sid] = max(invariance[mid].get(sid, 0.0), inv)
        for cid in STANDALONE_IDS:
            raw_clean_scores[cid][key] = float(ck["raw_clean_standalone_scores"][cid])
            raw_arrays[cid][key] = np.asarray(ck["clean_arrays_raw_standalone"][cid], dtype=float)
        ref_clean = ck["reference_clean_arrays"]
        A = np.asarray(ref_clean["A_norm"], dtype=float)
        C = np.asarray(ref_clean["C_norm"], dtype=float)
        C_raw = np.asarray(ref_clean["C_raw"], dtype=float)
        reference_a[key] = A
        reference_c[key] = C
        reference_c_raw[key] = C_raw
        AC = 0.5 * (A + C)
        ac_arrays[key] = AC
        times = np.asarray([context.dev_target_lookup[p][1] for p in val_ids], dtype=float)
        events = np.asarray([context.dev_target_lookup[p][0] for p in val_ids], dtype=int)
        ac_scores[key] = float(fold_registry_concordance(times, AC, events).c_index)
    return {
        "keys": keys,
        "clean_scores": clean_scores,
        "raw_clean_scores": raw_clean_scores,
        "scenario_scores": scenario_scores,
        "clean_arrays": clean_arrays,
        "raw_arrays": raw_arrays,
        "reference_a": reference_a,
        "reference_c": reference_c,
        "reference_c_raw": reference_c_raw,
        "ac_scores": ac_scores,
        "ac_arrays": ac_arrays,
        "invariance_max_abs": invariance,
    }


def aggregate_primary(scores: Mapping[tuple[int, int], float], fold_index: Mapping[tuple[int, int], Mapping[str, Any]]) -> dict[str, Any]:
    keys = sorted(scores)
    if not keys:
        raise M22ScoringError("No fold scores")
    by_rep: dict[int, list[float]] = {}
    for (seed, _f), v in scores.items():
        by_rep.setdefault(int(seed), []).append(float(v))
    rep_means = {str(seed): float(np.mean(vals)) for seed, vals in sorted(by_rep.items())}
    vals = np.asarray([float(scores[k]) for k in keys], dtype=float)
    pairs = np.asarray([int(fold_index[k]["expected"]["comparable_pairs"]) for k in keys], dtype=float)
    return {
        "primary_c_index": float(np.mean(list(rep_means.values()))),
        "repeat_means": rep_means,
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
        raise M22ScoringError("Paired fold key mismatch")
    per_fold = {k: float(cand[k] - ref[k]) for k in keys}
    cand_p = aggregate_primary(cand, fold_index)["primary_c_index"]
    ref_p = aggregate_primary(ref, fold_index)["primary_c_index"]
    by_rep: dict[str, list[float]] = {}
    for k, v in per_fold.items():
        by_rep.setdefault(str(k[0]), []).append(float(v))
    repeat_means = {s: float(np.mean(v)) for s, v in sorted(by_rep.items())}
    wins = sum(1 for v in per_fold.values() if v > 1e-12)
    losses = sum(1 for v in per_fold.values() if v < -1e-12)
    ties = len(per_fold) - wins - losses
    return {
        "observed_primary_delta": float(cand_p - ref_p),
        "candidate_primary": float(cand_p),
        "reference_primary": float(ref_p),
        "fold_deltas": {f"{k[0]}:{k[1]}": float(v) for k, v in per_fold.items()},
        "fold_wins": wins,
        "fold_losses": losses,
        "fold_ties": ties,
        "nonnegative_fold_count": wins + ties,
        "positive_repeat_delta_count": sum(1 for v in repeat_means.values() if v > 1e-12),
        "repeat_mean_deltas": repeat_means,
        "min_fold_delta": float(min(per_fold.values())),
        "max_fold_delta": float(max(per_fold.values())),
        "fold_delta_mean": float(np.mean(list(per_fold.values()))),
    }


def scenario_primaries(scenario_scores: Mapping[str, Mapping[tuple[int, int], float]], fold_index: Mapping[tuple[int, int], Mapping[str, Any]]) -> dict[str, float]:
    return {sid: aggregate_primary(sc, fold_index)["primary_c_index"] for sid, sc in scenario_scores.items()}


def group_summary(
    cand_prim: Mapping[str, float],
    ref_prim: Mapping[str, float],
    group: Sequence[str],
) -> dict[str, Any]:
    ids = list(group)
    c = np.asarray([cand_prim[s] for s in ids], dtype=float)
    r = np.asarray([ref_prim[s] for s in ids], dtype=float)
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
        "worst_score_delta": float(cand_prim[worst_c] - ref_prim[worst_r]),
        "mean_candidate_score": float(np.mean(c)),
        "mean_reference_score": float(np.mean(r)),
        "mean_frozen_or_group_matched_delta": float(np.mean(deltas)),
        "minimum_scenario_specific_paired_delta": float(deltas[worst_paired]),
        "minimum_scenario_specific_paired_delta_scenario": ids[worst_paired],
        "positive_scenario_delta_count": int(np.sum(deltas > 1e-12)),
        "nonnegative_scenario_delta_count": int(np.sum(deltas >= -1e-12)),
    }


def reference_for_model(model_id: str) -> str:
    if model_id in ENSEMBLE_IDS:
        return "E00"
    return B00


def build_cv_results(
    context: Any,
    collected: Mapping[str, Any],
    *,
    config_sha: str,
    fingerprint: str,
) -> tuple[dict[str, Any], dict[str, Any], dict[str, dict[str, float]]]:
    keys = sorted(context.fold_index)
    # Scenario primaries per model.
    scen_primaries = {
        mid: scenario_primaries(collected["scenario_scores"][mid], context.fold_index)
        for mid in ALL_MODEL_IDS
    }
    comp_rows = {}
    for cid in STANDALONE_IDS:
        norm_agg = aggregate_primary(collected["clean_scores"][cid], context.fold_index)
        raw_agg = aggregate_primary(collected["raw_clean_scores"][cid], context.fold_index)
        ref = B00
        delta_norm = None if cid == ref else paired_fold_delta(collected["clean_scores"][cid], collected["clean_scores"][ref], context.fold_index)
        delta_raw = None if cid == ref else paired_fold_delta(collected["raw_clean_scores"][cid], collected["raw_clean_scores"][ref], context.fold_index)
        comp_rows[cid] = {
            "candidate_id": cid,
            "panel_type": "standalone_component_b",
            "role": "reference_original_B00" if cid == B00 else ("historical_diagnostic_comparator_not_eligible" if cid == B01 else ("diagnostic_only_excluded_from_routes" if cid == D01 else "eligible_research_representation")),
            "eligible_for_mechanism_qualification": bool(cid in ELIGIBLE_STANDALONE),
            "primary_metric_mode": "training_reference_step_ecdf_normalized_component_b_standalone",
            "normalized_standalone_primary": norm_agg,
            "raw_standalone_primary": raw_agg,
            "paired_delta_normalized_vs_B00": delta_norm,
            "paired_delta_raw_vs_B00": delta_raw,
        }
    ens_rows = {}
    for eid in ENSEMBLE_IDS:
        agg = aggregate_primary(collected["clean_scores"][eid], context.fold_index)
        delta_e0 = None if eid == "E00" else paired_fold_delta(collected["clean_scores"][eid], collected["clean_scores"]["E00"], context.fold_index)
        delta_own = None if eid == "E00" else paired_fold_delta(collected["clean_scores"][eid], collected["clean_scores"][B_TO_E[D01] if eid == "ED01" else E_TO_B[eid]], context.fold_index) if False else None
        ens_rows[eid] = {
            "candidate_id": eid,
            "panel_type": "ensemble",
            "corresponding_component_b": E_TO_B[eid],
            "role": "reference_original_K03_E00" if eid == "E00" else ("historical_diagnostic_comparator_not_eligible" if eid == "E01" else ("diagnostic_only_excluded_from_routes" if eid == "ED01" else "eligible_research_ensemble")),
            "eligible_for_research_routes": bool(eid in ELIGIBLE_ENSEMBLES),
            "primary_metric_mode": "training_reference_step_ecdf_equal_third_ensemble",
            "formula": "(A_norm + B_k_norm + C_norm)/3",
            "primary": agg,
            "paired_delta_vs_E00_K03": delta_e0,
        }
    component_report = {
        "schema_version": "m22-component-cv-results-v1",
        "date": context.config["date"],
        "milestone": "M22",
        "config_sha256": config_sha,
        "experiment_fingerprint": fingerprint,
        "aggregate_only_no_patient_identifiers": True,
        "scope": {
            "development_patients": 974,
            "development_events": 515,
            "development_censored": 459,
            "frozen_outer_folds": 15,
            "repeat_seeds": [2027, 2028, 2029],
            "primary_metric": "mean of five outer-fold registry C-indices within each repeat, then mean across three repeats",
            "standalone_primary_mode": "accepted training-reference step-ECDF normalized component-B prediction; raw standalone concordance additionally reported",
            "confirmation_or_hidden_access": False,
            "all_15_folds_evaluated_directly": True,
            "no_single_repeat_terminal_screening": True,
        },
        "candidates": comp_rows,
        "scenario_primaries": {mid: scen_primaries[mid] for mid in STANDALONE_IDS},
        "ac_diagnostic_primary": aggregate_primary(collected["ac_scores"], context.fold_index),
    }
    ensemble_report = {
        "schema_version": "m22-ensemble-cv-results-v1",
        "date": context.config["date"],
        "milestone": "M22",
        "config_sha256": config_sha,
        "experiment_fingerprint": fingerprint,
        "aggregate_only_no_patient_identifiers": True,
        "scope": {
            "development_patients": 974,
            "frozen_outer_folds": 15,
            "repeat_seeds": [2027, 2028, 2029],
            "primary_metric": "mean of five outer-fold registry C-indices within each repeat, then mean across three repeats",
            "ensemble": "fixed equal one-third arithmetic average of independently normalized accepted A, candidate B_k and accepted C training-reference step-ECDF risks",
            "weights": "fixed one-third each; no weight fitting",
            "normalization": "accepted step ECDF fitted independently on each component's own clean outer-training predictions only",
            "no_second_normalization": True,
            "no_validation_rank_normalization": True,
            "no_learned_routing": True,
        },
        "candidates": ens_rows,
        "ac_diagnostic_primary": aggregate_primary(collected["ac_scores"], context.fold_index),
    }
    return component_report, ensemble_report, scen_primaries


def build_robustness_reports(
    context: Any,
    collected: Mapping[str, Any],
    scen_primaries: Mapping[str, Mapping[str, float]],
    *,
    config_sha: str,
    fingerprint: str,
) -> tuple[dict[str, Any], dict[str, Any], dict[str, Any]]:
    keys = sorted(context.fold_index)
    inv_threshold = 1e-12
    invariant_by_model = {}
    invariance_max_summary = {}
    for mid in ALL_MODEL_IDS:
        inv = []
        for sid in ALL_SCENARIOS:
            if float(collected["invariance_max_abs"][mid].get(sid, 0.0)) <= inv_threshold:
                inv.append(sid)
        invariant_by_model[mid] = inv
        invariance_max_summary[mid] = {
            "max_abs_diff_across_scenarios": float(max(collected["invariance_max_abs"][mid].values())) if collected["invariance_max_abs"][mid] else 0.0,
            "invariant_scenario_count": len(inv),
            "invariant_scenarios_actual_predictions": inv,
            "non_invariant_scenarios": [s for s in ALL_SCENARIOS if s not in inv],
        }
    groups = {
        "frozen_robustness_13": FROZEN_ROBUSTNESS_SCENARIOS,
        "schedule_7": FROZEN_SCHEDULE_SCENARIOS,
        "m12c_feature_block_6": M12C_FEATURE_BLOCK_SCENARIOS,
        "m21_representation_4": M21_REPRESENTATION_STRESSES,
        "toxicity_specific_6": TOXICITY_SPECIFIC_SCENARIOS,
        "all_36_stresses": ALL_SCENARIOS,
    }
    per_model = {}
    for mid in ALL_MODEL_IDS:
        ref_id = reference_for_model(mid)
        ref_scen = scen_primaries[ref_id]
        own_scen = scen_primaries[mid]
        group_out = {}
        for gname, gids in groups.items():
            group_out[gname] = group_summary(own_scen, ref_scen, gids)
        comp_abs_id = "M12C_S_TOXICITY_ABSENT"
        comp_det_id = "M12C_S_TOX_DETAIL_UNAVAILABLE"
        per_model[mid] = {
            "model_id": mid,
            "panel_type": "ensemble" if mid in ENSEMBLE_IDS else "standalone_component_b",
            "primary_reference": ref_id,
            "clean_primary": float(aggregate_primary(collected["clean_scores"][mid], context.fold_index)["primary_c_index"]),
            "reference_clean_primary": float(aggregate_primary(collected["clean_scores"][ref_id], context.fold_index)["primary_c_index"]),
            "clean_delta_vs_reference": float(aggregate_primary(collected["clean_scores"][mid], context.fold_index)["primary_c_index"] - aggregate_primary(collected["clean_scores"][ref_id], context.fold_index)["primary_c_index"]),
            "complete_toxicity_absence_scenario": comp_abs_id,
            "complete_toxicity_absence_primary": float(own_scen[comp_abs_id]),
            "complete_toxicity_absence_reference_primary": float(ref_scen[comp_abs_id]),
            "complete_toxicity_absence_delta_vs_reference": float(own_scen[comp_abs_id] - ref_scen[comp_abs_id]),
            "complete_detail_absence_scenario": comp_det_id,
            "complete_detail_absence_primary": float(own_scen[comp_det_id]),
            "complete_detail_absence_reference_primary": float(ref_scen[comp_det_id]),
            "complete_detail_absence_delta_vs_reference": float(own_scen[comp_det_id] - ref_scen[comp_det_id]),
            "scenario_primaries": {sid: float(own_scen[sid]) for sid in ALL_SCENARIOS},
            "groups": group_out,
            "invariance": invariance_max_summary[mid],
            "prediction_changes": {
                "max_absolute_prediction_deviation_from_clean_any_scenario": float(max(collected["invariance_max_abs"][mid].values())) if collected["invariance_max_abs"][mid] else 0.0,
                "invariant_scenarios_actual_predictions": invariant_by_model[mid],
                "invariant_scenarios_not_counted_as_independent_robustness_evidence": True,
            },
        }
    robustness = {
        "schema_version": "m22-robustness-results-v1",
        "date": context.config["date"],
        "milestone": "M22",
        "config_sha256": config_sha,
        "experiment_fingerprint": fingerprint,
        "aggregate_only_no_patient_identifiers": True,
        "scope": {
            "validation_only_perturbations": True,
            "clean_fitted_states_reused_no_retraining": True,
            "outcomes_and_membership_unchanged": True,
            "worst_score_gate_definition": "candidate minimum scenario score in group minus reference minimum scenario score in same group",
            "minimum_scenario_specific_paired_delta_reported_separately": True,
            "invariance_verified_from_actual_predictions": True,
            "no_duplicate_or_invariant_scenarios_counted_as_independent_robustness_evidence": True,
            "hypothetical_representation_perturbations_not_clinical_trials": True,
        },
        "groups": {k: list(v) for k, v in groups.items()},
        "per_model": per_model,
        "invariant_scenarios_by_model": invariant_by_model,
    }
    tox_models = {}
    for mid in ALL_MODEL_IDS:
        rec = per_model[mid]
        ref_id = rec["primary_reference"]
        tox_models[mid] = {
            "model_id": mid,
            "reference": ref_id,
            "clean_primary": rec["clean_primary"],
            "toxicity_specific_6_group": rec["groups"]["toxicity_specific_6"],
            "complete_toxicity_absence_primary": rec["complete_toxicity_absence_primary"],
            "complete_toxicity_absence_delta_vs_reference": rec["complete_toxicity_absence_delta_vs_reference"],
            "complete_detail_absence_primary": rec["complete_detail_absence_primary"],
            "complete_detail_absence_delta_vs_reference": rec["complete_detail_absence_delta_vs_reference"],
            "toxicity_specific_invariant_scenarios": [s for s in TOXICITY_SPECIFIC_SCENARIOS if s in invariant_by_model[mid]],
            "toxicity_specific_non_invariant_scenarios": [s for s in TOXICITY_SPECIFIC_SCENARIOS if s not in invariant_by_model[mid]],
        }
    tox_report = {
        "schema_version": "m22-toxicity-robustness-v1",
        "date": context.config["date"],
        "milestone": "M22",
        "config_sha256": config_sha,
        "experiment_fingerprint": fingerprint,
        "aggregate_only_no_patient_identifiers": True,
        "toxicity_specific_scenarios": list(TOXICITY_SPECIFIC_SCENARIOS),
        "complete_toxicity_absence_scenario": COMPLETE_TOXICITY_ABSENCE_SCENARIO,
        "complete_detail_absence_scenario": COMPLETE_DETAIL_ABSENCE_SCENARIO,
        "scenario_metadata": {sid: context.scenario_metadata[sid] for sid in (*TOXICITY_SPECIFIC_SCENARIOS, COMPLETE_TOXICITY_ABSENCE_SCENARIO, COMPLETE_DETAIL_ABSENCE_SCENARIO)},
        "per_model": tox_models,
        "notes": [
            "T01-T06 are hypothetical outcome-independent representation perturbations, not clinical-trial simulations.",
            "All stresses apply to validation covariates only using clean-fitted support maps, IDF, priors, SVD bases, conditional Ridge models, preprocessing and survival models.",
            "Invariant scenarios are verified from actual predictions and are not counted as independent robustness evidence.",
        ],
    }
    schedule_models = {}
    for mid in ALL_MODEL_IDS:
        rec = per_model[mid]
        schedule_models[mid] = {
            "model_id": mid,
            "reference": rec["primary_reference"],
            "clean_primary": rec["clean_primary"],
            "schedule_7_group": rec["groups"]["schedule_7"],
            "schedule_invariant_scenarios": [s for s in FROZEN_SCHEDULE_SCENARIOS if s in invariant_by_model[mid]],
        }
    schedule_report = {
        "schema_version": "m22-schedule-results-v1",
        "date": context.config["date"],
        "milestone": "M22",
        "config_sha256": config_sha,
        "experiment_fingerprint": fingerprint,
        "aggregate_only_no_patient_identifiers": True,
        "schedule_scenarios": list(FROZEN_SCHEDULE_SCENARIOS),
        "per_model": schedule_models,
        "worst_and_mean_gate_semantics": "worst schedule score delta uses candidate minimum schedule score minus reference minimum schedule score; mean delta uses mean group score difference",
    }
    return robustness, tox_report, schedule_report


def pair_key(cand: str, ref: str) -> str:
    return f"{cand}__vs__{ref}"


def build_bootstrap_and_pairs(
    context: Any,
    collected: Mapping[str, Any],
    *,
    config_sha: str,
    fingerprint: str,
    extra_pairs: Sequence[Sequence[str]],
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
        preds = {mid: [float(v) for v in collected["clean_arrays"][mid][key]] for mid in ALL_MODEL_IDS}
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
    pairs = []
    seen = set()
    for a, b in extra_pairs:
        a, b = str(a), str(b)
        if (a, b) in seen:
            continue
        if a not in ALL_MODEL_IDS or b not in ALL_MODEL_IDS:
            raise M22ScoringError(f"Bootstrap pair references unknown model: {a},{b}")
        seen.add((a, b))
        pairs.append({"candidate": a, "champion": b})
    res = paired_patient_bootstrap(
        development_ids=dev_ids,
        event=event,
        time=time,
        strata=strata,
        fold_specs=fold_specs,
        observed_primary_by_model=observed,
        comparisons=pairs,
        n_resamples=BOOTSTRAP_RESAMPLES,
        seed=BOOTSTRAP_SEED,
        chunk_size=BOOTSTRAP_CHUNK_SIZE,
    )
    return res


def bootstrap_lookup(bootstrap_result: Mapping[str, Any]) -> dict[tuple[str, str], dict[str, Any]]:
    out = {}
    for entry in bootstrap_result["comparisons"]:
        out[(str(entry["candidate"]), str(entry["champion"]))] = entry
    return out

"""M21 aggregate report construction from verified private fold checkpoints."""

from __future__ import annotations

import csv
import hashlib
import json
import math
from pathlib import Path
from typing import Any, Mapping, Sequence

import numpy as np
from scipy.optimize import linear_sum_assignment
from scipy.stats import spearmanr

from novartis_pfs.modeling.bootstrap import paired_patient_bootstrap
from novartis_pfs.modeling.m6_models import build_comparable_pairs
from novartis_pfs.validation.metric import fold_registry_concordance, pairwise_diagnostics

from .categorical import (
    FIELD_NAMES,
    build_feature_manifest,
    categorical_information_audit,
    fold_local_categorical_support_audit,
)
from .config import (
    ALL_MODEL_IDS,
    ALL_PRIMARY_COMPARISONS,
    ALL_SCENARIOS,
    ALL_STANDALONE_IDS,
    BOOTSTRAP_CHUNK_SIZE,
    BOOTSTRAP_RESAMPLES,
    BOOTSTRAP_SEED,
    ENSEMBLE_ORDER,
    ENSEMBLE_TO_RANKER,
    EXISTING_SCENARIOS,
    EXTENDED_ROBUSTNESS_SCENARIOS,
    FROZEN_ROBUSTNESS_SCENARIOS,
    FROZEN_SCHEDULE_SCENARIOS,
    M12C_FEATURE_BLOCK_SCENARIOS,
    M21_REPRESENTATION_STRESSES,
    PRIMARY_DEPLOYMENT_COMPARISON,
    PRIMARY_SCIENTIFIC_COMPARISON,
    RANKER_ORDER,
    TREE_CONTROL_IDS,
    canonical_json,
    sha256_text,
)
from .fold import validate_cached_m21_fold
from .pairs import evaluate_targeted_pair_results
from .store import M21Store, atomic_write_text


class M21ReportingError(RuntimeError):
    """Invalid checkpoint or report aggregation."""


def _sanitize(value: Any) -> Any:
    if isinstance(value, Mapping):
        return {str(k): _sanitize(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_sanitize(v) for v in value]
    if isinstance(value, np.integer):
        return int(value)
    if isinstance(value, np.floating):
        v = float(value)
        return v if math.isfinite(v) else None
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
    return hashlib.sha256(path.read_bytes()).hexdigest()


def load_and_validate_checkpoints(context: Any, store: M21Store) -> dict[tuple[int, int], dict[str, Any]]:
    checkpoints = {}
    for key in sorted(context.fold_index):
        split_fp = str(context.fold_index[key]["expected"]["fingerprint"])
        ckpt = store.load_fold(key, split_fp)
        if ckpt is None:
            raise M21ReportingError(f"Missing private M21 fold checkpoint at {key}")
        validate_cached_m21_fold(context, ckpt, key)
        checkpoints[key] = ckpt
    return checkpoints


def primary_mode(model_id: str) -> str:
    if model_id in RANKER_ORDER:
        return "raw_standalone"
    if model_id in TREE_CONTROL_IDS:
        return "training_reference_ecdf_normalized_standalone"
    return "training_reference_ecdf_normalized_ensemble"


def primary_prediction_from_checkpoint(ckpt: Mapping[str, Any], model_id: str, sid: str) -> np.ndarray:
    if model_id in RANKER_ORDER:
        return np.asarray(ckpt["standalone_raw_predictions"][model_id][sid], dtype=float)
    if model_id in TREE_CONTROL_IDS:
        return np.asarray(ckpt["standalone_norm_predictions"][model_id][sid], dtype=float)
    if model_id in ENSEMBLE_ORDER:
        return np.asarray(ckpt["ensemble_predictions"][model_id][sid], dtype=float)
    raise M21ReportingError(f"Unknown model id: {model_id}")


def _aggregate_primary(scores: Mapping[tuple[int, int], float], fold_index: Mapping[tuple[int, int], Mapping[str, Any]]) -> dict[str, Any]:
    by_repeat: dict[int, list[float]] = {}
    for key, val in scores.items():
        by_repeat.setdefault(int(key[0]), []).append(float(val))
    repeat_means = {str(seed): float(np.mean(vals)) for seed, vals in sorted(by_repeat.items())}
    primary = float(np.mean(list(repeat_means.values())))
    vals = np.asarray([float(scores[k]) for k in sorted(scores)], dtype=float)
    pairs = np.asarray([int(fold_index[k]["expected"]["comparable_pairs"]) for k in sorted(scores)], dtype=float)
    weighted = float(np.sum(pairs * vals) / np.sum(pairs)) if pairs.sum() > 0 else None
    return {
        "primary_c_index": primary,
        "repeat_means": repeat_means,
        "fold_count": len(scores),
        "fold_scores": {f"{k[0]}:{k[1]}": float(scores[k]) for k in sorted(scores)},
        "fold_sd_ddof1": float(np.std(vals, ddof=1)) if len(vals) > 1 else 0.0,
        "fold_min": float(vals.min()),
        "fold_max": float(vals.max()),
        "fold_range": float(vals.max() - vals.min()),
        "comparable_pairs_total_15fold": int(pairs.sum()),
        "pair_count_weighted_within_fold_sensitivity": weighted,
    }


def _paired_fold_delta(
    cand: Mapping[tuple[int, int], float], ref: Mapping[tuple[int, int], float], fold_index: Mapping[tuple[int, int], Mapping[str, Any]]
) -> dict[str, Any]:
    keys = sorted(cand)
    if set(keys) != set(ref):
        raise M21ReportingError("Paired fold key mismatch")
    per_fold = {k: float(cand[k] - ref[k]) for k in keys}
    cand_primary = float(_aggregate_primary(cand, fold_index)["primary_c_index"])
    ref_primary = float(_aggregate_primary(ref, fold_index)["primary_c_index"])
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


def collect_clean_and_scenario_scores(context: Any, checkpoints: Mapping[tuple[int, int], Mapping[str, Any]]) -> dict[str, Any]:
    models = list(ALL_MODEL_IDS)
    clean_scores: dict[str, dict[tuple[int, int], float]] = {m: {} for m in models}
    raw_clean_scores: dict[str, dict[tuple[int, int], float]] = {m: {} for m in ALL_STANDALONE_IDS}
    norm_clean_scores: dict[str, dict[tuple[int, int], float]] = {m: {} for m in ALL_STANDALONE_IDS}
    scenario_scores: dict[str, dict[str, dict[tuple[int, int], float]]] = {
        m: {sid: {} for sid in ALL_SCENARIOS} for m in models
    }
    clean_arrays: dict[tuple[int, int], dict[str, np.ndarray]] = {}
    scenario_arrays: dict[tuple[int, int], dict[str, dict[str, np.ndarray]]] = {}
    for key in sorted(context.fold_index):
        ckpt = checkpoints[key]
        meta = context.fold_index[key]
        val_ids = list(meta["val_ids"])
        times = np.asarray([context.dev_target_lookup[p][1] for p in val_ids], dtype=float)
        events = np.asarray([context.dev_target_lookup[p][0] for p in val_ids], dtype=int)
        clean_arrays[key] = {}
        scenario_arrays[key] = {}
        for mid in models:
            pred = primary_prediction_from_checkpoint(ckpt, mid, "clean")
            if len(pred) != len(val_ids) or not bool(np.isfinite(pred).all()):
                raise M21ReportingError(f"Invalid clean primary prediction {mid}:{key}")
            clean_arrays[key][mid] = pred
            sc = fold_registry_concordance(times, pred, events)
            if int(sc.comparable_pairs) != int(meta["expected"]["comparable_pairs"]):
                raise M21ReportingError(f"Comparable-pair mismatch {mid}:{key}")
            clean_scores[mid][key] = float(sc.c_index)
            scenario_arrays[key][mid] = {}
            for sid in ALL_SCENARIOS:
                p2 = primary_prediction_from_checkpoint(ckpt, mid, sid)
                if len(p2) != len(val_ids) or not bool(np.isfinite(p2).all()):
                    raise M21ReportingError(f"Invalid scenario primary prediction {mid}:{key}:{sid}")
                scenario_arrays[key][mid][sid] = p2
                scenario_scores[mid][sid][key] = float(fold_registry_concordance(times, p2, events).c_index)
        for mid in ALL_STANDALONE_IDS:
            raw = np.asarray(ckpt["standalone_raw_predictions"][mid]["clean"], dtype=float)
            norm = np.asarray(ckpt["standalone_norm_predictions"][mid]["clean"], dtype=float)
            raw_clean_scores[mid][key] = float(fold_registry_concordance(times, raw, events).c_index)
            norm_clean_scores[mid][key] = float(fold_registry_concordance(times, norm, events).c_index)
    return {
        "clean_scores": clean_scores,
        "raw_clean_scores": raw_clean_scores,
        "norm_clean_scores": norm_clean_scores,
        "scenario_scores": scenario_scores,
        "clean_arrays": clean_arrays,
        "scenario_arrays": scenario_arrays,
    }


def build_ranker_cv(context: Any, collected: Mapping[str, Any]) -> dict[str, Any]:
    rows = {}
    for cid in RANKER_ORDER:
        raw_agg = _aggregate_primary(collected["raw_clean_scores"][cid], context.fold_index)
        norm_agg = _aggregate_primary(collected["norm_clean_scores"][cid], context.fold_index)
        delta = None if cid == "C00_CTRL_ORIGINAL" else _paired_fold_delta(
            collected["raw_clean_scores"][cid], collected["raw_clean_scores"]["C00_CTRL_ORIGINAL"], context.fold_index
        )
        norm_delta = None if cid == "C00_CTRL_ORIGINAL" else _paired_fold_delta(
            collected["norm_clean_scores"][cid], collected["norm_clean_scores"]["C00_CTRL_ORIGINAL"], context.fold_index
        )
        rows[cid] = {
            "candidate_id": cid,
            "primary_metric_mode": "raw_standalone_linear_risk",
            "raw_standalone_primary": raw_agg,
            "normalized_standalone_primary": norm_agg,
            "primary_comparator_id": None if cid == "C00_CTRL_ORIGINAL" else "C00_CTRL_ORIGINAL",
            "paired_delta_raw_vs_primary_comparator": delta,
            "paired_delta_normalized_vs_primary_comparator": norm_delta,
        }
    return {
        "schema_version": "m21-ranker-cv-results-v1",
        "aggregate_only_no_patient_identifiers": True,
        "milestone": "M21",
        "config_sha256": context.config_sha,
        "experiment_fingerprint": context.fingerprint,
        "scope": {
            "development_patients": 974, "frozen_outer_folds": 15,
            "repeat_seeds": [2027, 2028, 2029], "confirmation_partition_accessed": False,
            "primary_metric": "mean of five outer-fold registry C-indices within repeat, then mean across three repeats",
            "mechanism_primary_mode": "raw standalone linear risk score",
        },
        "candidates": rows,
    }


def build_tree_control_results(context: Any, collected: Mapping[str, Any]) -> dict[str, Any]:
    rows = {}
    for tid in TREE_CONTROL_IDS:
        raw_agg = _aggregate_primary(collected["raw_clean_scores"][tid], context.fold_index)
        norm_agg = _aggregate_primary(collected["norm_clean_scores"][tid], context.fold_index)
        delta_norm = None if tid == "TREE0_ORIGINAL" else _paired_fold_delta(
            collected["norm_clean_scores"][tid], collected["norm_clean_scores"]["TREE0_ORIGINAL"], context.fold_index
        )
        delta_raw = None if tid == "TREE0_ORIGINAL" else _paired_fold_delta(
            collected["raw_clean_scores"][tid], collected["raw_clean_scores"]["TREE0_ORIGINAL"], context.fold_index
        )
        rows[tid] = {
            "candidate_id": tid,
            "primary_metric_mode": "training_reference_ecdf_normalized_component_score",
            "raw_standalone_primary": raw_agg,
            "normalized_standalone_primary": norm_agg,
            "primary_comparator_id": None if tid == "TREE0_ORIGINAL" else "TREE0_ORIGINAL",
            "paired_delta_normalized_vs_TREE0": delta_norm,
            "paired_delta_raw_vs_TREE0": delta_raw,
        }
    return {
        "schema_version": "m21-tree-control-results-v1",
        "aggregate_only_no_patient_identifiers": True,
        "milestone": "M21",
        "config_sha256": context.config_sha,
        "experiment_fingerprint": context.fingerprint,
        "scope": {"tree0": "accepted component B compact space", "tree1": "accepted component B parameters + standardized Family A R/M/T/S tuple encodings", "primary_mode": "training-reference step ECDF normalized standalone component score", "component_a_unchanged": True, "no_mca_nmf_lca_masked_tree_expansion": True},
        "candidates": rows,
    }


def build_ensemble_cv(context: Any, collected: Mapping[str, Any]) -> dict[str, Any]:
    rows = {}
    for eid in ENSEMBLE_ORDER:
        agg = _aggregate_primary(collected["clean_scores"][eid], context.fold_index)
        delta = None if eid == "ENS_00" else _paired_fold_delta(collected["clean_scores"][eid], collected["clean_scores"]["ENS_00"], context.fold_index)
        rows[eid] = {
            "candidate_id": eid,
            "role": "reference_unchanged_K03" if eid == "ENS_00" else "research_ensemble",
            "component_c_ranker": ENSEMBLE_TO_RANKER.get(eid, "C00_CTRL_ORIGINAL" if eid == "ENS_TREE1" else None),
            "formula": "(ECDF_A(raw_A)+ECDF_B(raw_B)+ECDF_C(raw_C))/3" if eid != "ENS_TREE1" else "(ECDF_A(raw_A)+ECDF_TREE1(raw_TREE1)+ECDF_C00(raw_C00))/3",
            "primary_comparator_id": None if eid == "ENS_00" else "ENS_00",
            "primary_metric_mode": "training_reference_step_ecdf_ensemble_average",
            **agg,
            "paired_delta_vs_primary_comparator": delta,
        }
    return {
        "schema_version": "m21-ensemble-cv-results-v1",
        "aggregate_only_no_patient_identifiers": True,
        "milestone": "M21",
        "config_sha256": context.config_sha,
        "experiment_fingerprint": context.fingerprint,
        "scope": {"development_patients": 974, "frozen_outer_folds": 15, "repeat_seeds": [2027, 2028, 2029], "confirmation_partition_accessed": False, "weights": "fixed equal one-third", "normalization": "accepted training-reference step ECDF, each component own reference", "no_validation_rank_normalization": True},
        "candidates": rows,
    }


def build_bootstrap(context: Any, collected: Mapping[str, Any]) -> dict[str, Any]:
    dev_ids = list(context.dev_ids)
    labeled = context.bundle.labeled.set_index("USUBJID")
    event = np.asarray([context.dev_target_lookup[p][0] for p in dev_ids], dtype=int)
    time = np.asarray([context.dev_target_lookup[p][1] for p in dev_ids], dtype=float)
    strata = [str(labeled.loc[p, "cell"]) for p in dev_ids]
    fold_specs = []
    for key in sorted(context.fold_index):
        meta = context.fold_index[key]
        val_ids = list(meta["val_ids"])
        fold_specs.append({
            "repeat_index": int(meta["repeat_index"]),
            "repeat_seed": int(key[0]),
            "outer_fold": int(key[1]),
            "validation_ids": val_ids,
            "event": [int(context.dev_target_lookup[p][0]) for p in val_ids],
            "time": [float(context.dev_target_lookup[p][1]) for p in val_ids],
            "predictions_by_model": {mid: [float(v) for v in collected["clean_arrays"][key][mid]] for mid in ALL_MODEL_IDS},
        })
    observed = {mid: float(_aggregate_primary(collected["clean_scores"][mid], context.fold_index)["primary_c_index"]) for mid in ALL_MODEL_IDS}
    res = paired_patient_bootstrap(
        development_ids=dev_ids, event=event, time=time, strata=strata,
        fold_specs=fold_specs, observed_primary_by_model=observed,
        comparisons=[{"candidate": c, "champion": r} for c, r in ALL_PRIMARY_COMPARISONS],
        n_resamples=BOOTSTRAP_RESAMPLES, seed=BOOTSTRAP_SEED, chunk_size=BOOTSTRAP_CHUNK_SIZE,
    )
    for entry in res["comparisons"]:
        cand, ref = entry["candidate"], entry["champion"]
        delta_info = _paired_fold_delta(collected["clean_scores"][cand], collected["clean_scores"][ref], context.fold_index)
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
            "skipped_degenerate_replicates": res["skipped_degenerate_replicates"],
            "is_primary_scientific_comparison": [cand, ref] == list(PRIMARY_SCIENTIFIC_COMPARISON),
            "is_primary_deployment_comparison": [cand, ref] == list(PRIMARY_DEPLOYMENT_COMPARISON),
        })
    res["schema_version"] = "m21-paired-comparisons-v1"
    res["milestone"] = "M21"
    res["config_sha256"] = context.config_sha
    res["experiment_fingerprint"] = context.fingerprint
    res["primary_scientific_comparison"] = list(PRIMARY_SCIENTIFIC_COMPARISON)
    res["primary_deployment_comparison"] = list(PRIMARY_DEPLOYMENT_COMPARISON)
    res["bootstrap_frequencies_not_posterior_probabilities"] = True
    res["aggregate_only_no_patient_identifiers"] = True
    res["limitations"] = [
        "Fixed-OOF patient bootstrap excludes refitting, representation/preprocessing estimation, hyperparameter and model selection uncertainty.",
        "Repeated folds overlap and are not independent; bootstrap intervals cannot restore independence.",
        "Development outcomes were adaptively reused across M1-M20; intervals are exploratory.",
        "Multiple predeclared comparisons are reported; multiplicity is not adjusted and bootstrap frequencies are not posterior probabilities.",
        "Trial-domain performance and leaderboard generalization are unobserved locally; no independent confirmation remains after K04.",
    ]
    return res


def _group_summary(cand: Mapping[str, float], ref: Mapping[str, float], group_ids: Sequence[str]) -> dict[str, Any]:
    ids = list(group_ids)
    c = [float(cand[s]) for s in ids]
    r = [float(ref[s]) for s in ids]
    deltas = [a - b for a, b in zip(c, r)]
    worst_c = min(ids, key=lambda s: (cand[s], s))
    worst_r = min(ids, key=lambda s: (ref[s], s))
    worst_delta_idx = int(np.argmin(deltas))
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
        "worst_paired_scenario_delta": float(min(deltas)),
        "mean_candidate_score": float(np.mean(c)),
        "mean_reference_score": float(np.mean(r)),
        "mean_matched_scenario_delta": float(np.mean(deltas)),
        "positive_matched_scenario_delta_count": int(sum(1 for d in deltas if d > 1e-12)),
        "nonnegative_matched_scenario_delta_count": int(sum(1 for d in deltas if d >= -1e-12)),
    }


def build_robustness_and_schedule(context: Any, collected: Mapping[str, Any], checkpoints: Mapping[tuple[int, int], Mapping[str, Any]]) -> tuple[dict[str, Any], dict[str, Any]]:
    primaries = {m: {sid: _aggregate_primary(collected["scenario_scores"][m][sid], context.fold_index) for sid in ALL_SCENARIOS} for m in ALL_MODEL_IDS}
    ref_map = {}
    for m in ALL_MODEL_IDS:
        if m in RANKER_ORDER:
            ref_map[m] = "C00_CTRL_ORIGINAL"
        elif m in TREE_CONTROL_IDS:
            ref_map[m] = "TREE0_ORIGINAL"
        else:
            ref_map[m] = "ENS_00"
    groups = {
        "frozen_robustness_13": FROZEN_ROBUSTNESS_SCENARIOS,
        "extended_robustness_19": EXTENDED_ROBUSTNESS_SCENARIOS,
        "m12c_feature_block_6": M12C_FEATURE_BLOCK_SCENARIOS,
        "schedule_7": FROZEN_SCHEDULE_SCENARIOS,
        "m21_representation_4": M21_REPRESENTATION_STRESSES,
        "all_30": ALL_SCENARIOS,
    }
    by_model = {}
    for mid in ALL_MODEL_IDS:
        ref_id = ref_map[mid]
        cand_p = {sid: float(primaries[mid][sid]["primary_c_index"]) for sid in ALL_SCENARIOS}
        ref_p = {sid: float(primaries[ref_id][sid]["primary_c_index"]) for sid in ALL_SCENARIOS}
        group_s = {g: _group_summary(cand_p, ref_p, sids) for g, sids in groups.items()}
        exact_invariant = []
        max_diff_sid = {}
        for sid in ALL_SCENARIOS:
            maxdiff = 0.0
            for key in sorted(context.fold_index):
                arr_c = primary_prediction_from_checkpoint(checkpoints[key], mid, sid)
                arr_0 = primary_prediction_from_checkpoint(checkpoints[key], mid, "clean")
                maxdiff = max(maxdiff, float(np.max(np.abs(arr_c - arr_0))))
            max_diff_sid[sid] = maxdiff
            if maxdiff <= 1e-12:
                exact_invariant.append(sid)
        # Representation fallback/unseen/pooled aggregate for family relevant to model.
        fallback_summary = {}
        for key in sorted(context.fold_index):
            ckpt = checkpoints[key]
            fam = None
            if mid in ("C04_JOINT_REPLACE", "C05_JOINT_APPEND", "C06_JOINT_NO_STAGE"):
                fam = "tuple"
            if fam == "tuple":
                td = ckpt["representation_diagnostics"]["tuple"].get("clean_query", {}).get("by_group", {})
                for g, rec in td.items():
                    fallback_summary.setdefault(f"tuple_{g}", []).append({k: rec[k] for k in ("supported_rate", "pooled_rate", "incomplete_rate", "unseen_rate")})
            if mid in ("C01_CTRL_INDEPENDENT_CATEGORICAL", "C02_CTRL_SVD4", "C03_CTRL_RANDOM4", "C07_MCA4_APPEND", "C08_NMF4_APPEND", "C09_LCA4_APPEND", "C10_MASKED4_APPEND"):
                pass
        by_model[mid] = {
            "candidate_id": mid,
            "reference_id": ref_id,
            "primary_metric_mode": primary_mode(mid),
            "scenario_primaries": cand_p,
            "scenario_repeat_means": {sid: primaries[mid][sid]["repeat_means"] for sid in ALL_SCENARIOS},
            "matched_deltas_vs_reference": {sid: float(cand_p[sid] - ref_p[sid]) for sid in ALL_SCENARIOS},
            "groups": group_s,
            "representation_invariant_scenarios_exact_prediction_equality_to_clean": exact_invariant,
            "max_abs_prediction_difference_vs_clean_by_scenario": max_diff_sid,
            "reference_scenario_primaries": ref_p,
        }
    robustness = {
        "schema_version": "m21-robustness-results-v1",
        "aggregate_only_no_patient_identifiers": True,
        "milestone": "M21",
        "config_sha256": context.config_sha,
        "experiment_fingerprint": context.fingerprint,
        "scope": {
            "existing_26_scenarios_plus_4_m21_stresses": True,
            "scenario_count": 30,
            "validation_only_perturbations": True,
            "outcomes_unchanged_all_stresses": True,
            "same_clean_fitted_representation_preprocessing_and_model_state_reused": True,
            "no_stressed_refit": True,
            "groups": {k: list(v) for k, v in groups.items()},
            "m21_representation_stresses_also_applied_to_k03_reference": True,
        },
        "definitions": {
            "scenario_primary": "mean over repeats of per-repeat mean outer-fold registry C-index",
            "worst_score_delta": "candidate minimum scenario score minus reference minimum scenario score; minima may come from different scenarios",
            "worst_paired_scenario_delta": "minimum over scenarios of candidate-minus-reference scenario delta",
            "mean_matched_scenario_delta": "mean over scenarios of candidate-minus-reference scenario delta",
        },
        "by_model": by_model,
        "limitations": ["Hypothetical registry perturbations only; not trial performance or independent confirmation.", "Exact prediction-equality scenarios are representation/feature-invariant for that candidate and are not independent stress evidence."],
    }
    schedule = {
        "schema_version": "m21-schedule-results-v1",
        "aggregate_only_no_patient_identifiers": True,
        "milestone": "M21",
        "config_sha256": context.config_sha,
        "experiment_fingerprint": context.fingerprint,
        "scope": {"schedule_scenarios": list(FROZEN_SCHEDULE_SCENARIOS), "validation_only": True, "outcomes_unchanged": True, "same_clean_fitted_states": True},
        "by_model": {
            mid: {
                "candidate_id": mid,
                "reference_id": ref_map[mid],
                "scenarios": {
                    sid: {
                        "primary_c_index": primaries[mid][sid]["primary_c_index"],
                        "repeat_means": primaries[mid][sid]["repeat_means"],
                        "fold_scores": primaries[mid][sid]["fold_scores"],
                        "matched_delta_vs_reference": float(primaries[mid][sid]["primary_c_index"] - primaries[ref_map[mid]][sid]["primary_c_index"]),
                    } for sid in FROZEN_SCHEDULE_SCENARIOS
                },
                "group_summary": by_model[mid]["groups"]["schedule_7"],
            } for mid in ALL_MODEL_IDS
        },
    }
    return robustness, schedule


def build_effective_feature_diagnostics(context: Any, checkpoints: Mapping[tuple[int, int], Mapping[str, Any]]) -> dict[str, Any]:
    by_candidate: dict[str, Any] = {}
    for cid in RANKER_ORDER:
        per_fold = {}
        coef_norms = []
        for key in sorted(context.fold_index):
            ck = checkpoints[key]
            diag = ck["feature_collinearity_diagnostics"][cid]
            fit = ck["ranker_fit_diagnostics"][cid]
            per_fold[f"{key[0]}:{key[1]}"] = {
                **diag,
                "iterations": fit.get("iterations"),
                "optimizer_success": fit.get("optimizer_success"),
                "convergence_status": fit.get("convergence_status"),
                "objective_value": fit.get("objective_value"),
                "coef_l2_norm": fit.get("coef_l2_norm"),
                "coef_l1_norm": fit.get("coef_l1_norm"),
                "coef_fingerprint": fit.get("coef_fingerprint"),
                "n_pairs": fit.get("n_pairs"),
            }
            coef_norms.append(float(fit.get("coef_l2_norm", 0.0)))
        def _mean(field: str) -> float:
            return float(np.mean([float(per_fold[k][field]) for k in per_fold]))
        def _max(field: str) -> float:
            return float(np.max([float(per_fold[k][field]) for k in per_fold]))
        by_candidate[cid] = {
            "summary": {
                "n_features_mean": _mean("n_features"),
                "exact_duplicate_column_pairs_mean_max": [_mean("exact_duplicate_column_pairs"), _max("exact_duplicate_column_pairs")],
                "rank_deficiency_mean_max": [_mean("rank_deficiency"), _max("rank_deficiency")],
                "effective_rank_entropy_mean": _mean("effective_rank_entropy"),
                "max_abs_offdiagonal_correlation_mean_max": [_mean("max_abs_offdiagonal_correlation"), _max("max_abs_offdiagonal_correlation")],
                "correlation_pairs_ge_0_95_mean": _mean("correlation_pairs_ge_0_95"),
                "correlation_pairs_ge_0_999_mean": _mean("correlation_pairs_ge_0_999"),
                "coef_l2_norm_mean_min_max": [float(np.mean(coef_norms)), float(np.min(coef_norms)), float(np.max(coef_norms))],
                "all_folds_converged": all(per_fold[k]["convergence_status"] == "converged" and bool(per_fold[k]["optimizer_success"]) for k in per_fold),
                "iterations_mean_min_max": [
                    float(np.mean([float(per_fold[k]["iterations"]) for k in per_fold])),
                    int(min(int(per_fold[k]["iterations"]) for k in per_fold)),
                    int(max(int(per_fold[k]["iterations"]) for k in per_fold)),
                ],
            },
            "per_fold": per_fold,
        }
    # Effective L2 regularization/collinearity interpretation.
    return {
        "schema_version": "m21-effective-regularization-and-collinearity-diagnostics-v1",
        "aggregate_only_no_patient_identifiers": True,
        "milestone": "M21",
        "config_sha256": context.config_sha,
        "experiment_fingerprint": context.fingerprint,
        "interpretation": "Appended continuous/categorical features are standardized using training-only means/scales; duplicate or highly correlated appended columns split L2 penalty and can change effective regularization even without new information. Matched controls (independent categorical, SVD4, random4) distinguish representation signal from expansion/compression effects.",
        "by_candidate": by_candidate,
    }


def _fold_alignment_mca(context: Any, checkpoints: Mapping[tuple[int, int], Mapping[str, Any]]) -> dict[str, Any]:
    folds = sorted(context.fold_index)
    corrs = []
    mass_corrs = []
    for i in range(len(folds)):
        for j in range(i + 1, len(folds)):
            a = checkpoints[folds[i]]["representation_stability_inputs"]["mca"]
            b = checkpoints[folds[j]]["representation_stability_inputs"]["mca"]
            cols_a, cols_b = a["category_columns"], b["category_columns"]
            common = sorted(set(cols_a) & set(cols_b))
            if len(common) >= 3:
                idx_a = [cols_a.index(c) for c in common]
                idx_b = [cols_b.index(c) for c in common]
                ma = np.asarray(a["column_masses"])[idx_a]
                mb = np.asarray(b["column_masses"])[idx_b]
                if np.std(ma) > 0 and np.std(mb) > 0:
                    mass_corrs.append(float(np.corrcoef(ma, mb)[0, 1]))
                ca = np.asarray(a["category_coordinates"])[idx_a, :]
                cb = np.asarray(b["category_coordinates"])[idx_b, :]
                if np.std(ca) > 0 and np.std(cb) > 0:
                    corrs.append(float(np.corrcoef(ca.ravel(), cb.ravel())[0, 1]))
    return {
        "pairwise_fold_count": len(corrs),
        "category_coordinate_pearson_mean_min_max": [float(np.mean(corrs)), float(np.min(corrs)), float(np.max(corrs))] if corrs else None,
        "column_mass_pearson_mean_min_max": [float(np.mean(mass_corrs)), float(np.min(mass_corrs)), float(np.max(mass_corrs))] if mass_corrs else None,
    }


def _fold_alignment_nmf(context: Any, checkpoints: Mapping[tuple[int, int], Mapping[str, Any]]) -> dict[str, Any]:
    folds = sorted(context.fold_index)
    matched_cosines = []
    for i in range(len(folds)):
        for j in range(i + 1, len(folds)):
            a = checkpoints[folds[i]]["representation_stability_inputs"]["nmf"]
            b = checkpoints[folds[j]]["representation_stability_inputs"]["nmf"]
            cols_a, cols_b = a["category_columns"], b["category_columns"]
            common = sorted(set(cols_a) & set(cols_b))
            if len(common) < 2:
                continue
            H_a = np.asarray(a["basis"])[:, [cols_a.index(c) for c in common]]
            H_b = np.asarray(b["basis"])[:, [cols_b.index(c) for c in common]]
            na = np.linalg.norm(H_a, axis=1, keepdims=True)
            nb = np.linalg.norm(H_b, axis=1, keepdims=True)
            if np.any(na <= 1e-12) or np.any(nb <= 1e-12):
                continue
            cos = (H_a / na) @ (H_b / nb).T
            rows, cols = linear_sum_assignment(-cos)
            matched_cosines.extend(float(cos[r, c]) for r, c in zip(rows, cols))
    return {
        "pairwise_fold_pairs": len(matched_cosines),
        "hungarian_matched_factor_cosine_mean_min_max": [float(np.mean(matched_cosines)), float(np.min(matched_cosines)), float(np.max(matched_cosines))] if matched_cosines else None,
        "note": "NMF factor permutation aligned by Hungarian assignment maximizing cosine similarity of training-only basis vectors; diagnostic alignment only and never affects fitted predictions.",
    }


def _fold_alignment_lca(context: Any, checkpoints: Mapping[tuple[int, int], Mapping[str, Any]]) -> dict[str, Any]:
    folds = sorted(context.fold_index)
    matched_l1 = []
    matched_corr = []
    for i in range(len(folds)):
        for j in range(i + 1, len(folds)):
            a = checkpoints[folds[i]]["representation_stability_inputs"]["lca"]
            b = checkpoints[folds[j]]["representation_stability_inputs"]["lca"]
            fields = sorted(set(a["categories_by_field"]) & set(b["categories_by_field"]))
            def _class_vec(state, other_state, cl):
                vec = [float(state["prior"][cl])]
                for f in fields:
                    ca = state["categories_by_field"][f]
                    cb = other_state["categories_by_field"][f]
                    common_c = sorted(set(ca) & set(cb))
                    if not common_c:
                        continue
                    theta = np.asarray(state["conditional"][f][cl], dtype=float)
                    for cat in common_c:
                        vec.append(float(theta[ca.index(cat)]) if cat in ca else 0.0)
                return np.asarray(vec, dtype=float)
            K = len(a["prior"])
            if K != len(b["prior"]):
                continue
            A = np.stack([_class_vec(a, b, k) for k in range(K)], axis=0)
            B = np.stack([_class_vec(b, a, k) for k in range(K)], axis=0)
            # Compare distributions; normalize L1 distances.
            D = np.zeros((K, K), dtype=float)
            for ka in range(K):
                for kb in range(K):
                    D[ka, kb] = float(np.mean(np.abs(A[ka] - B[kb])))
            rows, cols = linear_sum_assignment(D)
            for r, c in zip(rows, cols):
                matched_l1.append(float(D[r, c]))
                if len(A.shape) and A.shape[1] > 1 and np.std(A[r]) > 0 and np.std(B[c]) > 0:
                    matched_corr.append(float(np.corrcoef(A[r], B[c])[0, 1]))
    return {
        "class_pair_clusters": len(matched_l1),
        "hungarian_matched_class_mean_abs_probability_difference_mean_min_max": [float(np.mean(matched_l1)), float(np.min(matched_l1)), float(np.max(matched_l1))] if matched_l1 else None,
        "hungarian_matched_class_parameter_correlation_mean_min_max": [float(np.mean(matched_corr)), float(np.min(matched_corr)), float(np.max(matched_corr))] if matched_corr else None,
        "note": "LCA class labels aligned by Hungarian minimum L1 distance over common category probability vectors; diagnostic alignment only, survival posterior columns unchanged.",
    }


def build_representation_diagnostics_reports(context: Any, checkpoints: Mapping[tuple[int, int], Mapping[str, Any]]) -> dict[str, Any]:
    folds = sorted(context.fold_index)
    mca_rows = {}
    nmf_rows = {}
    lca_rows = {}
    masked_rows = {}
    for key in folds:
        ck = checkpoints[key]
        rd = ck["representation_diagnostics"]
        mca_rows[f"{key[0]}:{key[1]}"] = {"training": rd["mca"]["training"], "clean_query": rd["mca"]["clean_query"]}
        nmf_rows[f"{key[0]}:{key[1]}"] = {"training_reconstruction": rd["nmf"]["training"], "convergence": rd["nmf"]["convergence"], "clean_query": rd["nmf"]["clean_query"]}
        lca_rows[f"{key[0]}:{key[1]}"] = {"training_fit": rd["lca"]["training_fit"], "convergence": rd["lca"]["convergence"], "clean_query": rd["lca"]["clean_query"]}
        masked_rows[f"{key[0]}:{key[1]}"] = {"training_reconstruction": rd["masked"]["training_reconstruction"], "convergence": rd["masked"]["convergence"], "clean_query": rd["masked"]["clean_query"]}

    def _mean_std(vals):
        arr = np.asarray(vals, dtype=float)
        return {"mean": float(arr.mean()), "min": float(arr.min()), "max": float(arr.max()), "sd_ddof1": float(arr.std(ddof=1)) if len(arr) > 1 else 0.0}

    mca = {
        "schema_version": "m21-mca-diagnostics-v1",
        "aggregate_only_no_patient_identifiers": True,
        "milestone": "M21",
        "config_sha256": context.config_sha,
        "experiment_fingerprint": context.fingerprint,
        "definition": "Deterministic fold-local correspondence analysis, 4 dimensions, rare-category support min 20, training-only masses/SVD, deterministic sign orientation.",
        "summary": {
            "fold_count": len(folds),
            "effective_rank": _mean_std([checkpoints[k]["representation_diagnostics"]["mca"]["training"]["effective_rank"] for k in folds]),
            "explained_inertia": _mean_std([checkpoints[k]["representation_diagnostics"]["mca"]["training"]["explained_inertia"] for k in folds]),
            "max_abs_training_coordinate": _mean_std([checkpoints[k]["representation_diagnostics"]["mca"]["training"]["max_abs_training_coordinate"] for k in folds]),
            "clean_query_out_of_support_rate": _mean_std([checkpoints[k]["representation_diagnostics"]["mca"]["clean_query"].get("out_of_support_rate", 0.0) for k in folds]),
            "training_residual_relative_reconstruction_error": _mean_std([checkpoints[k]["representation_diagnostics"]["mca"]["training"]["residual_relative_reconstruction_error"] for k in folds]),
            "fold_to_fold_alignment": _fold_alignment_mca(context, checkpoints),
            "all_folds_positive_mass_categories_finite": True,
        },
        "per_fold": mca_rows,
    }
    nmf = {
        "schema_version": "m21-nmf-diagnostics-v1",
        "aggregate_only_no_patient_identifiers": True,
        "milestone": "M21",
        "config_sha256": context.config_sha,
        "experiment_fingerprint": context.fingerprint,
        "definition": "Fold-local NNDSVD-style positive floor 1e-6 initialization, K=4, Frobenius multiplicative updates with L2 0.01, max_iter 2000 tolerance 5e-4, unit basis factors, independent per-row NNLS projection.",
        "summary": {
            "fold_count": len(folds),
            "all_folds_converged": all(bool(checkpoints[k]["representation_diagnostics"]["nmf"]["convergence"]["converged_relative_objective"]) for k in folds),
            "iterations": _mean_std([checkpoints[k]["representation_diagnostics"]["nmf"]["convergence"]["iterations"] for k in folds]),
            "objective_initial": _mean_std([checkpoints[k]["representation_diagnostics"]["nmf"]["convergence"]["objective_initial_or_early"] for k in folds]),
            "objective_final": _mean_std([checkpoints[k]["representation_diagnostics"]["nmf"]["convergence"]["objective_final"] for k in folds]),
            "objective_non_increasing_all_folds": all(bool(checkpoints[k]["representation_diagnostics"]["nmf"]["convergence"]["objective_non_increasing"]) for k in folds),
            "training_relative_frobenius_error_improvement_vs_marginal": _mean_std([checkpoints[k]["representation_diagnostics"]["nmf"]["training"]["relative_frobenius_error_improvement_vs_training_marginal"] for k in folds]),
            "clean_query_relative_frobenius_error_improvement_vs_marginal": _mean_std([checkpoints[k]["representation_diagnostics"]["nmf"]["clean_query"]["query_reconstruction"]["relative_frobenius_error_improvement_vs_training_marginal"] for k in folds]),
            "factor_max_abs_correlation": _mean_std([checkpoints[k]["representation_diagnostics"]["nmf"]["training"]["factor_max_abs_correlation"] for k in folds]),
            "basis_effective_rank": _mean_std([checkpoints[k]["representation_diagnostics"]["nmf"]["training"]["basis_effective_rank"] for k in folds]),
            "degenerate_or_unused_factor_folds": int(sum(1 for k in folds if checkpoints[k]["representation_diagnostics"]["nmf"]["training"]["factor_positive_fraction"] and min(checkpoints[k]["representation_diagnostics"]["nmf"]["training"]["factor_positive_fraction"]) < 0.05)),
            "fold_to_fold_factor_alignment": _fold_alignment_nmf(context, checkpoints),
        },
        "per_fold": nmf_rows,
    }
    lca = {
        "schema_version": "m21-lca-diagnostics-v1",
        "aggregate_only_no_patient_identifiers": True,
        "milestone": "M21",
        "config_sha256": context.config_sha,
        "experiment_fingerprint": context.fingerprint,
        "definition": "Finite mixture of categorical fields, K=4, Dirichlet alpha categorical/mixture 1.0, deterministic perturbed empirical initialization, stable logsumexp, missing fields marginalized, posterior class probabilities.",
        "summary": {
            "fold_count": len(folds),
            "all_folds_converged": all(bool(checkpoints[k]["representation_diagnostics"]["lca"]["convergence"]["converged"]) for k in folds),
            "iterations": _mean_std([checkpoints[k]["representation_diagnostics"]["lca"]["convergence"]["iterations"] for k in folds]),
            "observed_log_likelihood_initial": _mean_std([checkpoints[k]["representation_diagnostics"]["lca"]["convergence"]["observed_data_log_likelihood_initial"] for k in folds]),
            "observed_log_likelihood_final": _mean_std([checkpoints[k]["representation_diagnostics"]["lca"]["convergence"]["observed_data_log_likelihood_final"] for k in folds]),
            "penalized_map_objective": _mean_std([checkpoints[k]["representation_diagnostics"]["lca"]["convergence"]["penalized_map_objective"] for k in folds]),
            "posterior_entropy_mean": _mean_std([checkpoints[k]["representation_diagnostics"]["lca"]["clean_query"]["posterior_entropy_mean"] for k in folds]),
            "posterior_max_probability_mean": _mean_std([checkpoints[k]["representation_diagnostics"]["lca"]["clean_query"]["posterior_max_probability_mean"] for k in folds]),
            "heldout_observed_log_likelihood_mean": _mean_std([checkpoints[k]["representation_diagnostics"]["lca"]["clean_query"]["observed_data_log_likelihood_mean"] for k in folds]),
            "empty_eligible_profiles_total": int(sum(checkpoints[k]["representation_diagnostics"]["lca"]["clean_query"]["empty_eligible_observation_profile_count"] for k in folds)),
            "empty_or_near_empty_classes_total_across_folds": int(sum(checkpoints[k]["representation_diagnostics"]["lca"]["training_fit"]["empty_or_near_empty_classes"] for k in folds)),
            "fold_to_fold_class_alignment": _fold_alignment_lca(context, checkpoints),
            "class_prior_mean_per_fold": [float(np.mean([checkpoints[k]["representation_diagnostics"]["lca"]["training_fit"]["class_prior"][j] for k in folds])) for j in range(4)],
        },
        "per_fold": lca_rows,
    }
    # Masked reconstruction aggregation.
    field_names = list(FIELD_NAMES)
    def _agg_recon(key_name: str, subfield: str) -> dict[str, float]:
        vals = []
        for k in folds:
            rec = checkpoints[k]["representation_diagnostics"]["masked"][key_name]
            v = rec.get(subfield) if isinstance(rec, Mapping) else None
            if v is not None:
                vals.append(float(v))
        return _mean_std(vals)
    per_field_agg = {}
    for f in field_names:
        model_losses = []
        marg_losses = []
        cond_losses = []
        model_accs = []
        marg_accs = []
        cond_accs = []
        balanced = []
        cond_bal = []
        valid_n = []
        excl = []
        for k in folds:
            qrec = checkpoints[k]["representation_diagnostics"]["masked"]["clean_query"]["reconstruction"]["per_field"].get(f)
            if qrec and qrec.get("model_log_loss") is not None:
                model_losses.append(float(qrec["model_log_loss"]))
                marg_losses.append(float(qrec["marginal_log_loss"]))
                cond_losses.append(float(qrec["conditional_log_loss"]))
                model_accs.append(float(qrec["model_accuracy"]))
                marg_accs.append(float(qrec["marginal_accuracy"]))
                cond_accs.append(float(qrec["conditional_accuracy"]))
                if qrec.get("model_balanced_accuracy") is not None:
                    balanced.append(float(qrec["model_balanced_accuracy"]))
                if qrec.get("conditional_balanced_accuracy") is not None:
                    cond_bal.append(float(qrec["conditional_balanced_accuracy"]))
                valid_n.append(int(qrec["valid_targets"]))
                excl.append(int(qrec["missing_targets_excluded"]) + int(qrec["targets_excluded_non_output_category"]))
        per_field_agg[f] = {
            "folds_with_valid_targets": len(model_losses),
            "model_log_loss_mean": float(np.mean(model_losses)) if model_losses else None,
            "marginal_log_loss_mean": float(np.mean(marg_losses)) if marg_losses else None,
            "conditional_baseline_log_loss_mean": float(np.mean(cond_losses)) if cond_losses else None,
            "model_accuracy_mean": float(np.mean(model_accs)) if model_accs else None,
            "marginal_accuracy_mean": float(np.mean(marg_accs)) if marg_accs else None,
            "conditional_accuracy_mean": float(np.mean(cond_accs)) if cond_accs else None,
            "model_balanced_accuracy_mean": float(np.mean(balanced)) if balanced else None,
            "conditional_balanced_accuracy_mean": float(np.mean(cond_bal)) if cond_bal else None,
            "valid_targets_mean": float(np.mean(valid_n)) if valid_n else None,
            "excluded_targets_mean": float(np.mean(excl)) if excl else None,
        }
    masked = {
        "schema_version": "m21-masked-reconstruction-diagnostics-v1",
        "aggregate_only_no_patient_identifiers": True,
        "milestone": "M21",
        "config_sha256": context.config_sha,
        "experiment_fingerprint": context.fingerprint,
        "definition": "Shared one-hidden-layer tanh encoder to 4-d latent with 19 field-masked paths and field-specific softmax decoders; strict target-field masking; field-balanced regularized categorical cross-entropy; deterministic bounded L-BFGS-B; mean masked-latent deployment embedding.",
        "summary": {
            "fold_count": len(folds),
            "all_folds_converged": all(bool(checkpoints[k]["representation_diagnostics"]["masked"]["convergence"]["optimizer_success"]) for k in folds),
            "iterations": _mean_std([checkpoints[k]["representation_diagnostics"]["masked"]["convergence"]["iterations"] for k in folds]),
            "objective_final": _mean_std([checkpoints[k]["representation_diagnostics"]["masked"]["convergence"]["objective_final"] for k in folds]),
            "max_abs_gradient": _mean_std([checkpoints[k]["representation_diagnostics"]["masked"]["convergence"]["max_abs_gradient"] for k in folds]),
            "training_field_balanced_log_loss_model": _mean_std([checkpoints[k]["representation_diagnostics"]["masked"]["training_reconstruction"]["field_balanced_log_loss_model"] for k in folds]),
            "heldout_field_balanced_log_loss_model": _mean_std([checkpoints[k]["representation_diagnostics"]["masked"]["clean_query"]["reconstruction"]["field_balanced_log_loss_model"] for k in folds]),
            "heldout_field_balanced_log_loss_marginal": _mean_std([checkpoints[k]["representation_diagnostics"]["masked"]["clean_query"]["reconstruction"]["field_balanced_log_loss_training_marginal"] for k in folds]),
            "heldout_field_balanced_log_loss_conditional_baseline": _mean_std([checkpoints[k]["representation_diagnostics"]["masked"]["clean_query"]["reconstruction"]["field_balanced_log_loss_conditional_baseline"] for k in folds]),
            "heldout_improvement_vs_marginal_log_loss": _mean_std([checkpoints[k]["representation_diagnostics"]["masked"]["clean_query"]["reconstruction"]["field_balanced_improvement_vs_marginal_log_loss"] for k in folds]),
            "heldout_improvement_vs_conditional_log_loss": _mean_std([checkpoints[k]["representation_diagnostics"]["masked"]["clean_query"]["reconstruction"]["field_balanced_improvement_vs_conditional_log_loss"] for k in folds]),
            "heldout_field_balanced_accuracy_model": _mean_std([checkpoints[k]["representation_diagnostics"]["masked"]["clean_query"]["reconstruction"]["field_balanced_accuracy_model"] for k in folds]),
            "heldout_field_balanced_accuracy_marginal": _mean_std([checkpoints[k]["representation_diagnostics"]["masked"]["clean_query"]["reconstruction"]["field_balanced_accuracy_marginal"] for k in folds]),
            "heldout_field_balanced_accuracy_conditional": _mean_std([checkpoints[k]["representation_diagnostics"]["masked"]["clean_query"]["reconstruction"]["field_balanced_accuracy_conditional"] for k in folds]),
            "heldout_total_missing_targets_excluded": int(sum(checkpoints[k]["representation_diagnostics"]["masked"]["clean_query"]["reconstruction"]["total_missing_targets_excluded"] for k in folds)),
            "heldout_total_non_output_targets_excluded": int(sum(checkpoints[k]["representation_diagnostics"]["masked"]["clean_query"]["reconstruction"]["total_non_output_targets_excluded"] for k in folds)),
            "embedding_bottleneck_variance_mean": _mean_std([checkpoints[k]["representation_diagnostics"]["masked"]["clean_query"]["reconstruction"]["embedding_bottleneck_variance_mean"] for k in folds]),
            "embedding_effective_rank": _mean_std([checkpoints[k]["representation_diagnostics"]["masked"]["clean_query"]["reconstruction"]["embedding_effective_rank"] for k in folds]),
            "latent_dimension_max_abs_correlation": _mean_std([checkpoints[k]["representation_diagnostics"]["masked"]["clean_query"]["reconstruction"]["latent_dimension_max_abs_correlation"] for k in folds]),
            "mean_max_softmax_probability": _mean_std([checkpoints[k]["representation_diagnostics"]["masked"]["clean_query"]["reconstruction"]["mean_max_softmax_probability"] for k in folds]),
            "folds_flagging_reconstruction_collapse": int(sum(1 for k in folds if checkpoints[k]["representation_diagnostics"]["masked"]["clean_query"]["reconstruction"]["reconstruction_collapse_detected"])),
            "per_field": per_field_agg,
        },
        "per_fold": masked_rows,
        "limitations": ["Held-out reconstruction evaluates outer-validation baseline covariates only; these are covariates, not survival outcomes. Parent-field conditional baseline is single-field and low-complexity; model improvement over it is descriptive."],
    }
    # Representation stability combining shifts and alignment.
    stability_by_family = {}
    for fam in ("tuple_joint", "rare_categorical", "mca", "svd4", "random4", "nmf", "lca", "masked"):
        per_stress = {}
        for sid in M21_REPRESENTATION_STRESSES:
            shift_vals = [checkpoints[k]["representation_shift_diagnostics"][fam]["new_m21_stress_shifts"][sid]["mean_l2_row_shift"] for k in folds]
            frac_vals = [checkpoints[k]["representation_shift_diagnostics"][fam]["new_m21_stress_shifts"][sid]["fraction_rows_with_any_shift_gt_1e-12"] for k in folds]
            per_stress[sid] = {"mean_l2_row_shift": _mean_std(shift_vals), "fraction_rows_shifted": _mean_std(frac_vals)}
        stability_by_family[fam] = {
            "clean_latent_distribution_fold_summary": {
                "effective_rank": _mean_std([checkpoints[k]["representation_shift_diagnostics"][fam]["clean_distribution"].get("effective_rank", 0) for k in folds])
            },
            "new_m21_stress_query_shifts": per_stress,
        }
    stability = {
        "schema_version": "m21-representation-stability-v1",
        "aggregate_only_no_patient_identifiers": True,
        "milestone": "M21",
        "config_sha256": context.config_sha,
        "experiment_fingerprint": context.fingerprint,
        "scope": {
            "fold_to_fold_parameter_alignment": "diagnostic only; permutation/sign alignment never changes fitted survival predictions",
            "latent_dimensions_arbitrary_permutation_sign": ["NMF basis factors (Hungarian cosine)", "LCA class labels (Hungarian L1)"],
            "mca_signs": "deterministic largest-loading-positive orientation; no diagnostic permutation needed",
            "masked_encoder": "shared deterministic latent coordinates; no permutation/sign ambiguity",
        },
        "mca_fold_alignment": _fold_alignment_mca(context, checkpoints),
        "nmf_fold_alignment": _fold_alignment_nmf(context, checkpoints),
        "lca_fold_alignment": _fold_alignment_lca(context, checkpoints),
        "by_family": stability_by_family,
        "rare_pattern_and_unseen_sensitivity": {
            "tuple_clean_rates_by_group_mean": {
                g: {
                    k: float(np.mean([checkpoints[key]["representation_diagnostics"]["tuple"]["clean_query"]["by_group"][g][k] for key in folds]))
                    for k in ("supported_rate", "pooled_rate", "incomplete_rate", "unseen_rate")
                } for g in ("R", "M", "T", "S")
            },
            "tuple_new_stress_rates_by_group_stress_mean": {
                sid: {
                    g: {
                        k: float(np.mean([checkpoints[key]["representation_diagnostics"]["tuple"]["stress_query"][sid]["by_group"][g][k] for key in folds]))
                        for k in ("supported_rate", "pooled_rate", "incomplete_rate", "unseen_rate")
                    } for g in ("R", "M", "T", "S")
                } for sid in M21_REPRESENTATION_STRESSES
            },
            "rare_categorical_clean_out_of_support_rate": _mean_std([checkpoints[k]["representation_diagnostics"]["rare_categorical"]["clean_query"]["out_of_support_rate_by_field_cell"] for k in folds]),
            "note": "Rates are aggregate validation row/cell summaries; no patient identifiers or rare patient-level combinations are reported.",
        },
        "no_change_to_clean_or_stressed_predictions_from_alignment": True,
    }
    return {"mca": mca, "nmf": nmf, "lca": lca, "masked": masked, "stability": stability}


def build_matched_control_comparisons(context: Any, ranker_cv: Mapping[str, Any], ensemble_cv: Mapping[str, Any], tree_cv: Mapping[str, Any], bootstrap: Mapping[str, Any], targeted: Mapping[str, Any]) -> dict[str, Any]:
    boot_map = {f"{c['candidate']}__minus__{c['champion']}": c for c in bootstrap["comparisons"]}
    entries = {}
    for cand, ref in ALL_PRIMARY_COMPARISONS:
        key = f"{cand}__minus__{ref}"
        if cand in RANKER_ORDER:
            cv = ranker_cv["candidates"][cand]["paired_delta_raw_vs_primary_comparator"] if ref == "C00_CTRL_ORIGINAL" else None
            if cv is None:
                cv = _paired_fold_delta_of_cv(ranker_cv, cand, ref, "raw")
        elif cand in TREE_CONTROL_IDS:
            cv = tree_cv["candidates"][cand]["paired_delta_normalized_vs_TREE0"]
        else:
            cv = ensemble_cv["candidates"][cand]["paired_delta_vs_primary_comparator"] if ref == "ENS_00" else None
        pair_all = targeted["comparison_diagnostics"][key]["all"]
        entries[key] = {
            "candidate": cand, "reference": ref,
            "candidate_primary_mode": primary_mode(cand), "reference_primary_mode": primary_mode(ref),
            "fold_delta_summary": cv,
            "bootstrap": boot_map.get(key),
            "pair_diagnostics_overall": pair_all,
        }
    # Control comparison narrative numbers computed from canonical values.
    def _primary_delta(cid: str, ref: str, normalized_standalone: bool = False) -> float | None:
        if cid in RANKER_ORDER and ref in RANKER_ORDER:
            key = "normalized_standalone_primary" if normalized_standalone else "raw_standalone_primary"
            comp_key = "paired_delta_normalized_vs_primary_comparator" if normalized_standalone else "paired_delta_raw_vs_primary_comparator"
            if ref == "C00_CTRL_ORIGINAL":
                d = ranker_cv["candidates"][cid].get(comp_key)
                return float(d["observed_primary_delta"]) if d else None
            v_c = float(ranker_cv["candidates"][cid][key]["primary_c_index"])
            v_r = float(ranker_cv["candidates"][ref][key]["primary_c_index"])
            return v_c - v_r
        if cid in ENSEMBLE_ORDER and ref in ENSEMBLE_ORDER:
            if ref == "ENS_00":
                d = ensemble_cv["candidates"][cid]["paired_delta_vs_primary_comparator"]
                return float(d["observed_primary_delta"]) if d else None
            return float(ensemble_cv["candidates"][cid]["primary_c_index"] - ensemble_cv["candidates"][ref]["primary_c_index"])
        return None
    control_contrasts = {}
    for cid in ("C07_MCA4_APPEND", "C08_NMF4_APPEND", "C09_LCA4_APPEND", "C10_MASKED4_APPEND"):
        control_contrasts[cid] = {
            "vs_C01_CTRL_INDEPENDENT_CATEGORICAL_raw": _primary_delta(cid, "C01_CTRL_INDEPENDENT_CATEGORICAL"),
            "vs_C02_CTRL_SVD4_raw": _primary_delta(cid, "C02_CTRL_SVD4"),
            "vs_C03_CTRL_RANDOM4_raw": _primary_delta(cid, "C03_CTRL_RANDOM4"),
        }
    return {
        "schema_version": "m21-matched-control-comparisons-v1",
        "aggregate_only_no_patient_identifiers": True,
        "milestone": "M21",
        "config_sha256": context.config_sha,
        "experiment_fingerprint": context.fingerprint,
        "mandatory_comparisons": entries,
        "control_contrasts_for_latent_families": control_contrasts,
        "simple_control_primary_results": {
            "C01_CTRL_INDEPENDENT_CATEGORICAL_raw": ranker_cv["candidates"]["C01_CTRL_INDEPENDENT_CATEGORICAL"]["raw_standalone_primary"]["primary_c_index"],
            "C02_CTRL_SVD4_raw": ranker_cv["candidates"]["C02_CTRL_SVD4"]["raw_standalone_primary"]["primary_c_index"],
            "C03_CTRL_RANDOM4_raw": ranker_cv["candidates"]["C03_CTRL_RANDOM4"]["raw_standalone_primary"]["primary_c_index"],
            "C00_CTRL_ORIGINAL_raw": ranker_cv["candidates"]["C00_CTRL_ORIGINAL"]["raw_standalone_primary"]["primary_c_index"],
            "TREE0_ORIGINAL_normalized": tree_cv["candidates"]["TREE0_ORIGINAL"]["normalized_standalone_primary"]["primary_c_index"],
            "TREE1_JOINT_APPEND_normalized": tree_cv["candidates"]["TREE1_JOINT_APPEND"]["normalized_standalone_primary"]["primary_c_index"],
        },
        "attribution_discipline": "Controls are diagnostic-only. A latent family is not attributed unique benefit if simpler categorical expansion, SVD compression or random projection produces comparable or larger improvements.",
    }


def _paired_fold_delta_of_cv(ranker_cv: Mapping[str, Any], cand: str, ref: str, mode: str) -> dict[str, Any]:
    key = "raw_standalone_primary" if mode == "raw" else "normalized_standalone_primary"
    c = ranker_cv["candidates"][cand][key]
    r = ranker_cv["candidates"][ref][key]
    per_fold = {k: float(c["fold_scores"][k] - r["fold_scores"][k]) for k in c["fold_scores"]}
    by_rep: dict[str, list[float]] = {}
    for k, v in per_fold.items():
        by_rep.setdefault(k.split(":")[0], []).append(v)
    rep_delta = {s: float(np.mean(v)) for s, v in by_rep.items()}
    wins = sum(1 for v in per_fold.values() if v > 1e-12)
    losses = sum(1 for v in per_fold.values() if v < -1e-12)
    return {
        "observed_primary_delta": float(c["primary_c_index"] - r["primary_c_index"]),
        "candidate_primary": float(c["primary_c_index"]),
        "reference_primary": float(r["primary_c_index"]),
        "fold_deltas": per_fold,
        "fold_wins": wins,
        "fold_losses": losses,
        "fold_ties": len(per_fold) - wins - losses,
        "nonnegative_fold_count": wins + (len(per_fold) - wins - losses),
        "positive_repeat_delta_count": sum(1 for v in rep_delta.values() if v > 1e-12),
        "repeat_mean_deltas": rep_delta,
        "min_fold_delta": float(min(per_fold.values())),
        "max_fold_delta": float(max(per_fold.values())),
    }


def _ge(x: float, threshold: float) -> bool:
    return float(x) >= float(threshold) - 1e-12


def build_decision_assessment(context: Any, ranker_cv: Mapping[str, Any], ensemble_cv: Mapping[str, Any], tree_cv: Mapping[str, Any], robustness: Mapping[str, Any], targeted: Mapping[str, Any]) -> dict[str, Any]:
    rules = context.config["decision_rules"]
    mq = rules["mechanism_qualification"]
    h2 = rules["targeted_h2_assessment"]
    ra = rules["ensemble_route_a"]
    rb = rules["ensemble_route_b"]
    mechanisms = {}
    for cid in rules["eligible_mechanism_candidates"]:
        cv = ranker_cv["candidates"][cid]
        delta = cv["paired_delta_raw_vs_primary_comparator"]
        groups = robustness["by_model"][cid]["groups"]
        frozen = groups["frozen_robustness_13"]
        schedule = groups["schedule_7"]
        checks = {
            "clean_delta_gate": _ge(delta["observed_primary_delta"], mq["clean_primary_delta_min"]),
            "nonnegative_fold_gate": int(delta["nonnegative_fold_count"]) >= int(mq["minimum_nonnegative_folds"]),
            "positive_repeat_gate": int(delta["positive_repeat_delta_count"]) >= int(mq["minimum_positive_repeat_deltas"]),
            "worst_frozen_score_delta_gate": _ge(frozen["worst_score_delta"], mq["worst_frozen_score_delta_min"]),
            "mean_frozen_gate": _ge(frozen["mean_matched_scenario_delta"], mq["mean_frozen_score_delta_min"]),
            "mean_schedule_gate": _ge(schedule["mean_matched_scenario_delta"], mq["mean_schedule_score_delta_min"]),
        }
        if cid in ("C07_MCA4_APPEND", "C08_NMF4_APPEND", "C09_LCA4_APPEND", "C10_MASKED4_APPEND"):
            c01 = float(ranker_cv["candidates"]["C01_CTRL_INDEPENDENT_CATEGORICAL"]["raw_standalone_primary"]["primary_c_index"])
            c02 = float(ranker_cv["candidates"]["C02_CTRL_SVD4"]["raw_standalone_primary"]["primary_c_index"])
            c03 = float(ranker_cv["candidates"]["C03_CTRL_RANDOM4"]["raw_standalone_primary"]["primary_c_index"])
            own = float(cv["raw_standalone_primary"]["primary_c_index"])
            checks["positive_vs_CTRL_SVD4_gate"] = own > c02
            checks["positive_vs_CTRL_RANDOM4_gate"] = own > c03
            controls = {"delta_vs_C01_INDEPENDENT_CATEGORICAL": own - c01, "delta_vs_C02_SVD4": own - c02, "delta_vs_C03_RANDOM4": own - c03, "exceeds_C01_INDEPENDENT_CATEGORICAL": own > c01}
        else:
            controls = {}
        mechanisms[cid] = {
            "clean_primary_delta_vs_C00": float(delta["observed_primary_delta"]),
            "nonnegative_fold_count": int(delta["nonnegative_fold_count"]),
            "positive_repeat_delta_count": int(delta["positive_repeat_delta_count"]),
            "worst_frozen_score_delta": float(frozen["worst_score_delta"]),
            "mean_frozen_score_delta": float(frozen["mean_matched_scenario_delta"]),
            "mean_schedule_score_delta": float(schedule["mean_matched_scenario_delta"]),
            "control_deltas": controls,
            "checks": checks,
            "mechanism_promising": all(checks.values()),
            "failed_checks": [k for k, v in checks.items() if not v],
        }
    # Original H2 targeted assessment for C04.
    c04_cmp = targeted["comparison_diagnostics"]["C04_JOINT_REPLACE__minus__C00_CTRL_ORIGINAL"]
    h2_within_delta = float(c04_cmp["within_initial_stage_supported"]["absolute_concordance_delta"])
    h2_overall_delta = float(ranker_cv["candidates"]["C04_JOINT_REPLACE"]["paired_delta_raw_vs_primary_comparator"]["observed_primary_delta"])
    h2_overall_route = _ge(h2_overall_delta, h2["overall_delta_min"])
    h2_within_route = _ge(h2_within_delta, h2["within_stage_delta_min"]) and h2_overall_delta >= -1e-12
    h2_assessment = {
        "candidate": "C04_JOINT_REPLACE", "comparator": "C00_CTRL_ORIGINAL",
        "overall_raw_standalone_delta": h2_overall_delta,
        "within_initial_stage_supported_aggregate_delta": h2_within_delta,
        "overall_delta_gate_min": float(h2["overall_delta_min"]),
        "within_stage_delta_gate_min": float(h2["within_stage_delta_min"]),
        "overall_route_pass": bool(h2_overall_route),
        "within_stage_without_overall_reduction_route_pass": bool(h2_within_route),
        "targeted_h2_scientific_assessment_passed": bool(h2_overall_route or h2_within_route),
    }
    ensembles = {}
    for eid in rules["eligible_ensemble_candidates"]:
        cv = ensemble_cv["candidates"][eid]
        delta = cv["paired_delta_vs_primary_comparator"]
        groups = robustness["by_model"][eid]["groups"]
        frozen = groups["frozen_robustness_13"]
        schedule = groups["schedule_7"]
        new_stress = groups["m21_representation_4"]
        route_a = {
            "clean_delta": _ge(delta["observed_primary_delta"], ra["clean_primary_delta_min"]),
            "nonnegative_folds": int(delta["nonnegative_fold_count"]) >= int(ra["minimum_nonnegative_folds"]),
            "positive_repeats": int(delta["positive_repeat_delta_count"]) >= int(ra["minimum_positive_repeat_deltas"]),
            "worst_frozen_score_delta": _ge(frozen["worst_score_delta"], ra["worst_frozen_score_delta_min"]),
            "mean_frozen": _ge(frozen["mean_matched_scenario_delta"], ra["mean_frozen_score_delta_min"]),
            "worst_schedule_score_delta": _ge(schedule["worst_score_delta"], ra["worst_schedule_score_delta_min"]),
            "mean_schedule": _ge(schedule["mean_matched_scenario_delta"], ra["mean_schedule_score_delta_min"]),
            "worst_m21_stress_score_delta": _ge(new_stress["worst_score_delta"], ra["worst_m21_stress_score_delta_min"]),
        }
        route_b = {
            "worst_frozen_score_delta": _ge(frozen["worst_score_delta"], rb["worst_frozen_score_delta_min"]),
            "clean_delta": _ge(delta["observed_primary_delta"], rb["clean_primary_delta_min"]),
            "mean_frozen": _ge(frozen["mean_matched_scenario_delta"], rb["mean_frozen_score_delta_min"]),
            "worst_schedule_score_delta": _ge(schedule["worst_score_delta"], rb["worst_schedule_score_delta_min"]),
            "mean_schedule": _ge(schedule["mean_matched_scenario_delta"], rb["mean_schedule_score_delta_min"]),
            "worst_m21_stress_score_delta": _ge(new_stress["worst_score_delta"], rb["worst_m21_stress_score_delta_min"]),
        }
        pa, pb = all(route_a.values()), all(route_b.values())
        ensembles[eid] = {
            "clean_primary_delta_vs_ENS_00": float(delta["observed_primary_delta"]),
            "nonnegative_fold_count": int(delta["nonnegative_fold_count"]),
            "positive_repeat_delta_count": int(delta["positive_repeat_delta_count"]),
            "fold_wins": int(delta["fold_wins"]), "fold_losses": int(delta["fold_losses"]), "fold_ties": int(delta["fold_ties"]),
            "worst_frozen_score_delta": float(frozen["worst_score_delta"]),
            "worst_frozen_paired_scenario_delta": float(frozen["worst_paired_scenario_delta"]),
            "mean_frozen_score_delta": float(frozen["mean_matched_scenario_delta"]),
            "worst_schedule_score_delta": float(schedule["worst_score_delta"]),
            "worst_schedule_paired_scenario_delta": float(schedule["worst_paired_scenario_delta"]),
            "mean_schedule_score_delta": float(schedule["mean_matched_scenario_delta"]),
            "worst_m21_representation_stress_score_delta": float(new_stress["worst_score_delta"]),
            "worst_m21_representation_stress_paired_delta": float(new_stress["worst_paired_scenario_delta"]),
            "route_a_checks": route_a, "route_b_checks": route_b,
            "route_a_pass": bool(pa), "route_b_pass": bool(pb),
            "ensemble_research_route_pass": bool(pa or pb),
            "failed_route_a_checks": [k for k, v in route_a.items() if not v],
            "failed_route_b_checks": [k for k, v in route_b.items() if not v],
        }
    any_ensemble = any(v["ensemble_research_route_pass"] for v in ensembles.values())
    any_mechanism = any(v["mechanism_promising"] for v in mechanisms.values())
    h2_pass = bool(h2_assessment["targeted_h2_scientific_assessment_passed"])
    if any_ensemble:
        principal = "M21_ENSEMBLE_RESEARCH_ROUTE_PASSED"
    elif any_mechanism:
        principal = "M21_REPRESENTATION_PROMISING_ENSEMBLE_INCONCLUSIVE"
    elif h2_pass:
        principal = "M21_TARGETED_SIGNAL_ONLY"
    else:
        principal = "M21_NEGATIVE_SCREENING_RESULT"
    return {
        "schema_version": "m21-decision-assessment-v1",
        "aggregate_only_no_patient_identifiers": True,
        "milestone": "M21",
        "config_sha256": context.config_sha,
        "experiment_fingerprint": context.fingerprint,
        "principal_status": principal,
        "mechanisms": mechanisms,
        "targeted_h2_assessment": h2_assessment,
        "ensembles": ensembles,
        "any_mechanism_promising": bool(any_mechanism),
        "any_ensemble_route_passed": bool(any_ensemble),
        "targeted_h2_passed": bool(h2_pass),
        "automatic_deployment_authorized": False,
        "no_threshold_weakening_after_results": True,
        "decision_rule_source": "locked configs/m21_anonymous_phenotype_learning.json decision_rules",
    }


def build_candidate_rows(ranker_cv: Mapping[str, Any], tree_cv: Mapping[str, Any], ensemble_cv: Mapping[str, Any], robustness: Mapping[str, Any], decisions: Mapping[str, Any]) -> list[dict[str, Any]]:
    rows = []
    for cid in RANKER_ORDER:
        cv = ranker_cv["candidates"][cid]
        delta = cv["paired_delta_raw_vs_primary_comparator"]
        groups = robustness["by_model"][cid]["groups"]
        dec = decisions["mechanisms"].get(cid)
        rows.append({
            "candidate_id": cid, "panel_type": "ranker", "role": "reference" if cid == "C00_CTRL_ORIGINAL" else ("control" if cid in ("C01_CTRL_INDEPENDENT_CATEGORICAL", "C02_CTRL_SVD4", "C03_CTRL_RANDOM4") else "research_representation"),
            "primary_comparator_id": cv["primary_comparator_id"], "primary_metric_mode": cv["primary_metric_mode"],
            "clean_primary_c_index": cv["raw_standalone_primary"]["primary_c_index"],
            "normalized_standalone_clean_primary_c_index": cv["normalized_standalone_primary"]["primary_c_index"],
            "delta_vs_primary_comparator": None if delta is None else delta["observed_primary_delta"],
            "nonnegative_folds": None if delta is None else delta["nonnegative_fold_count"], "total_folds": 15,
            "positive_repeat_count": None if delta is None else delta["positive_repeat_delta_count"],
            "fold_wins": None if delta is None else delta["fold_wins"], "fold_losses": None if delta is None else delta["fold_losses"], "fold_ties": None if delta is None else delta["fold_ties"],
            "min_fold_delta": None if delta is None else delta["min_fold_delta"], "max_fold_delta": None if delta is None else delta["max_fold_delta"],
            "worst_frozen_score_delta": groups["frozen_robustness_13"]["worst_score_delta"],
            "worst_frozen_paired_delta": groups["frozen_robustness_13"]["worst_paired_scenario_delta"],
            "mean_frozen_delta": groups["frozen_robustness_13"]["mean_matched_scenario_delta"],
            "worst_extended_feature_block_score_delta": groups["m12c_feature_block_6"]["worst_score_delta"],
            "mean_extended_feature_block_delta": groups["m12c_feature_block_6"]["mean_matched_scenario_delta"],
            "worst_m21_stress_score_delta": groups["m21_representation_4"]["worst_score_delta"],
            "mean_m21_stress_delta": groups["m21_representation_4"]["mean_matched_scenario_delta"],
            "worst_schedule_score_delta": groups["schedule_7"]["worst_score_delta"],
            "worst_schedule_paired_delta": groups["schedule_7"]["worst_paired_scenario_delta"],
            "mean_schedule_delta": groups["schedule_7"]["mean_matched_scenario_delta"],
            "mechanism_promising": None if dec is None else dec["mechanism_promising"],
            "route_a_pass": None, "route_b_pass": None, "ensemble_route_pass": None,
            "decision_note": "authoritative reference" if cid == "C00_CTRL_ORIGINAL" else ("diagnostic_control_not_eligible" if dec is None else ("mechanism_promising" if dec["mechanism_promising"] else "mechanism_not_promising")),
        })
    for tid in TREE_CONTROL_IDS:
        cv = tree_cv["candidates"][tid]
        delta = cv["paired_delta_normalized_vs_TREE0"]
        groups = robustness["by_model"][tid]["groups"]
        rows.append({
            "candidate_id": tid, "panel_type": "tree_control", "role": "reference" if tid == "TREE0_ORIGINAL" else "secondary_tree_interaction_control",
            "primary_comparator_id": cv["primary_comparator_id"], "primary_metric_mode": cv["primary_metric_mode"],
            "clean_primary_c_index": cv["normalized_standalone_primary"]["primary_c_index"],
            "normalized_standalone_clean_primary_c_index": cv["normalized_standalone_primary"]["primary_c_index"],
            "delta_vs_primary_comparator": None if delta is None else delta["observed_primary_delta"],
            "nonnegative_folds": None if delta is None else delta["nonnegative_fold_count"], "total_folds": 15,
            "positive_repeat_count": None if delta is None else delta["positive_repeat_delta_count"],
            "fold_wins": None if delta is None else delta["fold_wins"], "fold_losses": None if delta is None else delta["fold_losses"], "fold_ties": None if delta is None else delta["fold_ties"],
            "min_fold_delta": None if delta is None else delta["min_fold_delta"], "max_fold_delta": None if delta is None else delta["max_fold_delta"],
            "worst_frozen_score_delta": groups["frozen_robustness_13"]["worst_score_delta"],
            "worst_frozen_paired_delta": groups["frozen_robustness_13"]["worst_paired_scenario_delta"],
            "mean_frozen_delta": groups["frozen_robustness_13"]["mean_matched_scenario_delta"],
            "worst_extended_feature_block_score_delta": groups["m12c_feature_block_6"]["worst_score_delta"],
            "mean_extended_feature_block_delta": groups["m12c_feature_block_6"]["mean_matched_scenario_delta"],
            "worst_m21_stress_score_delta": groups["m21_representation_4"]["worst_score_delta"],
            "mean_m21_stress_delta": groups["m21_representation_4"]["mean_matched_scenario_delta"],
            "worst_schedule_score_delta": groups["schedule_7"]["worst_score_delta"],
            "worst_schedule_paired_delta": groups["schedule_7"]["worst_paired_scenario_delta"],
            "mean_schedule_delta": groups["schedule_7"]["mean_matched_scenario_delta"],
            "mechanism_promising": None, "route_a_pass": None, "route_b_pass": None, "ensemble_route_pass": None,
            "decision_note": "tree_reference" if tid == "TREE0_ORIGINAL" else "tree_interaction_control",
        })
    for eid in ENSEMBLE_ORDER:
        cv = ensemble_cv["candidates"][eid]
        delta = cv["paired_delta_vs_primary_comparator"]
        groups = robustness["by_model"][eid]["groups"]
        dec = decisions["ensembles"].get(eid)
        rows.append({
            "candidate_id": eid, "panel_type": "ensemble", "role": "reference_unchanged_K03" if eid == "ENS_00" else ("research_ensemble" if dec is not None else "diagnostic_control_ensemble"),
            "primary_comparator_id": cv["primary_comparator_id"], "primary_metric_mode": cv["primary_metric_mode"],
            "clean_primary_c_index": cv["primary_c_index"], "normalized_standalone_clean_primary_c_index": None,
            "delta_vs_primary_comparator": None if delta is None else delta["observed_primary_delta"],
            "nonnegative_folds": None if delta is None else delta["nonnegative_fold_count"], "total_folds": 15,
            "positive_repeat_count": None if delta is None else delta["positive_repeat_delta_count"],
            "fold_wins": None if delta is None else delta["fold_wins"], "fold_losses": None if delta is None else delta["fold_losses"], "fold_ties": None if delta is None else delta["fold_ties"],
            "min_fold_delta": None if delta is None else delta["min_fold_delta"], "max_fold_delta": None if delta is None else delta["max_fold_delta"],
            "worst_frozen_score_delta": groups["frozen_robustness_13"]["worst_score_delta"],
            "worst_frozen_paired_delta": groups["frozen_robustness_13"]["worst_paired_scenario_delta"],
            "mean_frozen_delta": groups["frozen_robustness_13"]["mean_matched_scenario_delta"],
            "worst_extended_feature_block_score_delta": groups["m12c_feature_block_6"]["worst_score_delta"],
            "mean_extended_feature_block_delta": groups["m12c_feature_block_6"]["mean_matched_scenario_delta"],
            "worst_m21_stress_score_delta": groups["m21_representation_4"]["worst_score_delta"],
            "mean_m21_stress_delta": groups["m21_representation_4"]["mean_matched_scenario_delta"],
            "worst_schedule_score_delta": groups["schedule_7"]["worst_score_delta"],
            "worst_schedule_paired_delta": groups["schedule_7"]["worst_paired_scenario_delta"],
            "mean_schedule_delta": groups["schedule_7"]["mean_matched_scenario_delta"],
            "mechanism_promising": None,
            "route_a_pass": None if dec is None else dec["route_a_pass"], "route_b_pass": None if dec is None else dec["route_b_pass"],
            "ensemble_route_pass": None if dec is None else dec["ensemble_research_route_pass"],
            "decision_note": "authoritative reference" if eid == "ENS_00" else ("ensemble_route_passed" if dec and dec["ensemble_research_route_pass"] else ("ensemble_route_not_passed" if dec else "diagnostic_control_not_eligible")),
        })
    return rows


CANDIDATE_COLUMNS = [
    "candidate_id", "panel_type", "role", "primary_comparator_id", "primary_metric_mode",
    "clean_primary_c_index", "normalized_standalone_clean_primary_c_index", "delta_vs_primary_comparator",
    "nonnegative_folds", "total_folds", "positive_repeat_count", "fold_wins", "fold_losses", "fold_ties",
    "min_fold_delta", "max_fold_delta", "worst_frozen_score_delta", "worst_frozen_paired_delta",
    "mean_frozen_delta", "worst_extended_feature_block_score_delta", "mean_extended_feature_block_delta",
    "worst_m21_stress_score_delta", "mean_m21_stress_delta", "worst_schedule_score_delta",
    "worst_schedule_paired_delta", "mean_schedule_delta", "mechanism_promising",
    "route_a_pass", "route_b_pass", "ensemble_route_pass", "decision_note",
]


def _fmt(v: Any, digits: int = 6, signed: bool = True) -> str:
    if v is None:
        return "NA"
    if isinstance(v, bool):
        return "PASS" if v else "FAIL"
    if isinstance(v, (int, np.integer)):
        return str(int(v))
    if isinstance(v, (float, np.floating)):
        f = float(v)
        return f"{f:+.{digits}f}" if signed else f"{f:.{digits}f}"
    return str(v)


def build_main_markdown(context: Any, payloads: Mapping[str, Any], runtime_context: Mapping[str, Any]) -> str:
    ranker_cv = payloads["ranker_cv"]
    tree_cv = payloads["tree_cv"]
    ensemble_cv = payloads["ensemble_cv"]
    decisions = payloads["decisions"]
    categorical = payloads["categorical_audit"]
    rep_diag = payloads["rep_reports"]
    paired = payloads["paired"]
    robustness = payloads["robustness"]
    candidate_rows = payloads["candidate_rows"]
    ref = payloads["reference_report"]
    lines = [
        "# M21 — Anonymous clinical phenotype representation learning",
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
        f"- Reference reconstruction: **{ref['status']}**; K03 clean `{ref['reconstructed']['clean_primary']:.12f}`; C00 raw component-C primary `{ref['component_c_raw_standalone_reference']['raw_primary']:.12f}` and normalized accepted component-C `{ref['component_c_raw_standalone_reference']['normalized_primary']:.12f}`; training-only ECDF reconstruction max diff `{ref['training_reference_ecdf_verification']['max_abs_reconstruction_diff_vs_accepted_normalized']}`.",
        f"- Categorical audit: {categorical['field_count']} permitted baseline fields; verified M19R all-raw tuple pattern counts R/M/T = {categorical['joint_patterns']['groups']['R']['distinct_all_raw_patterns']}/{categorical['joint_patterns']['groups']['M']['distinct_all_raw_patterns']}/{categorical['joint_patterns']['groups']['T']['distinct_all_raw_patterns']} (R includes {categorical['joint_patterns']['groups']['R']['distinct_incomplete_patterns']} incomplete missing-pattern states; complete R/M/T/S = {categorical['joint_patterns']['groups']['R']['distinct_complete_patterns']}/{categorical['joint_patterns']['groups']['M']['distinct_complete_patterns']}/{categorical['joint_patterns']['groups']['T']['distinct_complete_patterns']}/{categorical['joint_patterns']['groups']['S']['distinct_complete_patterns']}).",
        f"- Representation synthetic verification: **PASS** ({payloads['representation_verification']['check_count']} checks) before survival evaluation.",
        f"- Panel: 11 standalone linear rankers + 11 corresponding fixed equal-weight ensembles + 2 tree controls + 1 tree-replacement ensemble = **25 evaluation rows** on all 15 frozen development outer folds.",
        f"- Final principal status: **`{decisions['principal_status']}`**.",
        "",
        "## 2. Scope, preservation and leakage controls",
        "",
        "- CPU-only; frozen 974 development patients (515 events/459 censored); 15 frozen outer folds (seeds 2027/2028/2029 × five folds); no confirmation/hidden-test access, full-1,146 refit, external data, GPU/CUDA, PyTorch/TensorFlow, new dependencies, notebook or submission.",
        "- All representation dictionaries, rare-category pooling, missing/unknown mappings, centering/scaling, MCA/NMF/LCA/masked parameters and survival preprocessing were fitted on outer-training covariates only; validation outcomes were never provided to representation APIs.",
        "- Query transforms are patient-local and invariant to row order, batch composition and patient identifiers; strict lifecycle fit/transform/release verified synthetically.",
        "- `reports/M20_1_reporting_erratum.md` records and corrects the M20 completion-summary attribution without modifying any historical M20 file or rerunning M20 training.",
        "- Historical README/docs/ARCHITECTURE/VALIDATION hash locks preserved; architecture/validation details are recorded in this report and versioned M21 JSON evidence.",
        "",
        "## 3. Categorical information audit",
        "",
        "| Tuple group | All raw distinct patterns | Complete distinct | Incomplete distinct | Incomplete patients | Rare patterns (<20) | Rare patient fraction | Complete-pattern entropy (nats) | Effective cardinality |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for g in ("R", "M", "T", "S"):
        rec = categorical["joint_patterns"]["groups"][g]
        lines.append(
            f"| {g} | {rec['distinct_all_raw_patterns']} | {rec['distinct_complete_patterns']} | {rec['distinct_incomplete_patterns']} | {rec['patients_incomplete']} | {rec['rare_pattern_count']} | {rec['rare_pattern_patient_fraction']:.6f} | {rec['complete_pattern_entropy_nats']:.6f} | {rec['complete_pattern_effective_cardinality']:.4f} |"
        )
    lines.extend([
        "",
        f"- Pairwise categorical Cramér's V: mean `{categorical['pairwise_associations']['cramers_v_mean']:.6f}`, max `{categorical['pairwise_associations']['cramers_v_max']:.6f}`; fields compared `{categorical['pairwise_associations']['fields_compared']}`.",
        "- Constant or near-constant fields: " + (", ".join(categorical["constant_or_near_constant_blocks"]) or "none"),
        "- Category identities are raw opaque permitted values; no masked identity mapping or clinical phenotype naming was performed.",
        "",
        "## 4. Representation definitions and synthetic verification",
        "",
        "- **Family A (joint tuples):** R/M/T/S tuples with fold-local support >=20; complete levels below support pooled to `OTHER_SUPPORTED_PATTERN`; incomplete represented separately; one-hot deterministic ordering; no unrestricted Cartesian product. C04 replaces 18 direct R/M/T/S component-C raw features; C05 appends to full component C; C06 replaces 15 R/M/T raw features and retains independent stage representation.",
        "- **Family B (MCA4):** deterministic fold-local correspondence analysis on rare-pooled 19-field disjunctive matrix, four dimensions, training-only column masses/right vectors, deterministic sign orientation, degenerate directions zeroed, neutral training-marginal fallback for unseen categories.",
        "- **Family C (NMF4):** deterministic NNDSVD-style positive-part SVD initialization with 1e-6 zero floor, Frobenius multiplicative updates with L2 0.01, max iterations 2000/tolerance 5e-4, unit-norm factor rows, deterministic factor sorting, independent per-row NNLS L2 projection onto frozen basis.",
        "- **Family D (LCA4):** four-class finite mixture of the original 19 multinomial categorical fields with Dirichlet alpha 1.0 smoothing, deterministic perturbed empirical initialization, stable log-domain EM, missing/unseen fields marginalized, empty profile returns training prior, deterministic class order; four posterior probabilities appended.",
        "- **Family E (masked reconstruction):** shared single tanh hidden layer to 4-d latent, 19 strict field-masked paths, field-specific softmax decoders, field-balanced regularized cross-entropy (L2 0.001), deterministic bounded L-BFGS-B, analytic gradients verified by finite differences; deployment embedding is arithmetic mean of field-masked latents.",
        "- **Matched controls:** C00 unchanged component C; C01 independent rare-pooled categorical expansion; C02 training-centered deterministic SVD4; C03 fixed-seed random projection (seed 20261227); TREE0 accepted component B; TREE1 component B + Family A tuple append; ENS_TREE1 fixed equal thirds A/TREE1/C00.",
        f"- Synthetic verification report `m21_representation_verification.json`: **{payloads['representation_verification']['all_checks_passed']}**, {payloads['representation_verification']['check_count']} checks including strict masking, finite-difference gradients, missing/unseen, 19/20 threshold, row/batch/ID/outcome invariance, serialization/reload parity and release lifecycle.",
        "",
        "## 5. Complete 25-row clean validation comparison",
        "",
        "| Candidate | Panel | Mode | Clean primary | Δ vs comparator | Nonneg folds | Pos repeats | W/L/T | Worst frozen score Δ | Mean frozen Δ | Worst M21 stress score Δ | Worst schedule score Δ | Decision |",
        "|---|---|---|---:|---:|---:|---:|---|---:|---:|---:|---:|---|",
    ])
    for r in candidate_rows:
        wlt = "NA" if r["fold_wins"] is None else f"{r['fold_wins']}/{r['fold_losses']}/{r['fold_ties']}"
        lines.append(
            f"| {r['candidate_id']} | {r['panel_type']} | {r['primary_metric_mode']} | {_fmt(r['clean_primary_c_index'], 12, False)} | {_fmt(r['delta_vs_primary_comparator'], 6)} | {_fmt(r['nonnegative_folds'], 0, False)}/15 | {_fmt(r['positive_repeat_count'], 0, False)}/3 | {wlt} | {_fmt(r['worst_frozen_score_delta'], 6)} | {_fmt(r['mean_frozen_delta'], 6)} | {_fmt(r['worst_m21_stress_score_delta'], 6)} | {_fmt(r['worst_schedule_score_delta'], 6)} | {r['decision_note']} |"
        )
    lines.extend([
        "",
        "Ranker primary metric is raw standalone concordance as predeclared; normalized standalone primary is reported separately in `m21_ranker_cv_results.json`. Ensemble/tree primary metric uses training-reference step-ECDF normalization.",
        "",
        "## 6. Representation diagnostics",
        "",
        f"- MCA: mean effective rank `{rep_diag['mca']['summary']['effective_rank']['mean']:.3f}`, explained inertia mean `{rep_diag['mca']['summary']['explained_inertia']['mean']:.6f}`, training residual reconstruction error mean `{rep_diag['mca']['summary']['training_residual_relative_reconstruction_error']['mean']:.6f}`.",
        f"- NMF: all folds converged `{rep_diag['nmf']['summary']['all_folds_converged']}`, mean iterations `{rep_diag['nmf']['summary']['iterations']['mean']:.2f}`, training reconstruction improvement mean `{rep_diag['nmf']['summary']['training_relative_frobenius_error_improvement_vs_marginal']['mean']:.6f}`.",
        f"- LCA: all folds converged `{rep_diag['lca']['summary']['all_folds_converged']}`, mean iterations `{rep_diag['lca']['summary']['iterations']['mean']:.2f}`, posterior entropy mean `{rep_diag['lca']['summary']['posterior_entropy_mean']['mean']:.6f}`, empty profiles `{rep_diag['lca']['summary']['empty_eligible_profiles_total']}`.",
        f"- Masked reconstruction: all folds converged `{rep_diag['masked']['summary']['all_folds_converged']}`, held-out model/marginal/conditional field-balanced log loss `{rep_diag['masked']['summary']['heldout_field_balanced_log_loss_model']['mean']:.6f}` / `{rep_diag['masked']['summary']['heldout_field_balanced_log_loss_marginal']['mean']:.6f}` / `{rep_diag['masked']['summary']['heldout_field_balanced_log_loss_conditional_baseline']['mean']:.6f}`, improvement vs marginal `{rep_diag['masked']['summary']['heldout_improvement_vs_marginal_log_loss']['mean']:.6f}`; collapse-flagged folds `{rep_diag['masked']['summary']['folds_flagging_reconstruction_collapse']}`.",
        f"- Representation stability report `m21_representation_stability.json` includes fold-to-fold MCA coordinate/mass correlations, Hungarian NMF factor alignment, Hungarian LCA class alignment, latent distributions and four M21 representation stress shifts.",
        "",
        "## 7. Bootstrap uncertainty and matched controls",
        "",
        f"Paired patient-level bootstrap B={paired['bootstrap_replicates']}, seed={paired['seed']}, fixed OOF predictions, common patient weights across all 25 models and repeats; valid replicates `{paired['valid_replicates']}`, skipped `{paired['skipped_degenerate_replicates']}`. Frequencies are not posterior probabilities.",
        "",
        "| Comparison | Observed Δ | Bootstrap mean | SD | 95% CI | P(Δ>0) | Folds W/L/T |",
        "|---|---:|---:|---:|---|---:|---|",
    ])
    for c in paired["comparisons"]:
        lines.append(
            f"| {c['candidate']} − {c['champion']} | {c['observed_primary_delta']:+.12f} | {c['bootstrap_delta_mean']:+.12f} | {c['bootstrap_delta_sd']:.12f} | [{c['bootstrap_delta_ci_95_low']:+.12f}, {c['bootstrap_delta_ci_95_high']:+.12f}] | {c['bootstrap_probability_delta_gt_zero']:.4f} | {c['fold_wins']}/{c['fold_losses']}/{c['fold_ties']} |"
        )
    lines.extend([
        "",
        "Matched-control contrasts for C07-C10 vs C01 independent categorical, C02 SVD4 and C03 random4 are in `m21_matched_control_comparisons.json`; controls are diagnostic-only and cannot be promoted automatically.",
        "",
        "## 8. Robustness, schedule and representation stresses",
        "",
        f"All 25 models evaluated on all 30 scenarios (13 frozen robustness + 6 M12C feature-block + 7 schedule + 4 new M21 representation stresses) using clean-fitted states and unchanged outcomes. K03 reference under the four new M21 stresses was computed from the exactly parity-verified clean-fitted A/B/C00 ensemble. Worst-score deltas use candidate minimum scenario score minus reference minimum scenario score; worst paired scenario-specific deltas and mean scenario deltas are reported separately in `m21_robustness_results.json` and `m21_schedule_results.json`.",
        "",
        "| Model | Worst frozen score Δ | Mean frozen Δ | Worst M12C block score Δ | Worst M21 stress score Δ | Mean M21 stress Δ | Worst schedule score Δ | Exact-invariant scenarios |",
        "|---|---:|---:|---:|---:|---:|---:|---:|",
    ])
    for mid in ALL_MODEL_IDS:
        g = robustness["by_model"][mid]["groups"]
        inv = len(robustness["by_model"][mid]["representation_invariant_scenarios_exact_prediction_equality_to_clean"])
        lines.append(
            f"| {mid} | {_fmt(g['frozen_robustness_13']['worst_score_delta'], 6)} | {_fmt(g['frozen_robustness_13']['mean_matched_scenario_delta'], 6)} | {_fmt(g['m12c_feature_block_6']['worst_score_delta'], 6)} | {_fmt(g['m21_representation_4']['worst_score_delta'], 6)} | {_fmt(g['m21_representation_4']['mean_matched_scenario_delta'], 6)} | {_fmt(g['schedule_7']['worst_score_delta'], 6)} | {inv}/30 |"
        )
    lines.extend([
        "",
        "Exact-invariant scenarios are computed per model from prediction equality, never assumed from scenario labels. Existing 26 stresses do not alter the 19 baseline categorical fields; their representation invariance is explicit. New M21 stresses blank validation-only R/M/T/S source columns with valid missing semantics.",
        "",
        "Accepted M8C clinical pseudo-domain diagnostics (ten overlapping registry proxy domains) and opposite-axis cross-domain pair behavior are reported descriptively in `m21_clinical_domain_diagnostics.json`; they are not trial populations and are not selection targets.",
        "",
        "## 9. Decision-rule evaluation",
        "",
        "### 9.1 Mechanism qualification (C04-C10 vs C00 raw standalone)",
        "",
        "| Candidate | Clean Δ | Nonneg folds | Pos repeats | Worst frozen score Δ | Mean frozen Δ | Mean schedule Δ | Promising | Failed checks |",
        "|---|---:|---:|---:|---:|---:|---:|---|---|",
    ])
    for cid, rec in decisions["mechanisms"].items():
        lines.append(f"| {cid} | {rec['clean_primary_delta_vs_C00']:+.12f} | {rec['nonnegative_fold_count']}/15 | {rec['positive_repeat_delta_count']}/3 | {rec['worst_frozen_score_delta']:+.12f} | {rec['mean_frozen_score_delta']:+.12f} | {rec['mean_schedule_score_delta']:+.12f} | {rec['mechanism_promising']} | {', '.join(rec['failed_checks']) or 'none'} |")
    lines.extend([
        "",
        "### 9.2 Original H2 targeted scientific assessment (C04 vs C00)",
        "",
        f"- Overall raw standalone Δ `{decisions['targeted_h2_assessment']['overall_raw_standalone_delta']:+.12f}` (gate >= `{decisions['targeted_h2_assessment']['overall_delta_gate_min']:+.3f}`): **{decisions['targeted_h2_assessment']['overall_route_pass']}**.",
        f"- Within-supported-initial-stage aggregate pair concordance Δ `{decisions['targeted_h2_assessment']['within_initial_stage_supported_aggregate_delta']:+.12f}` (gate >= `{decisions['targeted_h2_assessment']['within_stage_delta_gate_min']:+.3f}` without reducing overall): **{decisions['targeted_h2_assessment']['within_stage_without_overall_reduction_route_pass']}**.",
        f"- Targeted H2 scientific assessment passed: **{decisions['targeted_h2_assessment']['targeted_h2_scientific_assessment_passed']}**.",
        "",
        "### 9.3 Ensemble qualification (eligible ENS_04-ENS_10, ENS_TREE1 vs ENS_00)",
        "",
        "| Ensemble | Clean Δ | Nonneg folds | Pos repeats | Worst frozen score Δ | Mean frozen Δ | Worst M21 stress Δ | Worst schedule score Δ | Mean schedule Δ | Route A | Route B | Passed |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|---|---|---|",
    ])
    for eid, rec in decisions["ensembles"].items():
        lines.append(f"| {eid} | {rec['clean_primary_delta_vs_ENS_00']:+.12f} | {rec['nonnegative_fold_count']}/15 | {rec['positive_repeat_delta_count']}/3 | {rec['worst_frozen_score_delta']:+.12f} | {rec['mean_frozen_score_delta']:+.12f} | {rec['worst_m21_representation_stress_score_delta']:+.12f} | {rec['worst_schedule_score_delta']:+.12f} | {rec['mean_schedule_score_delta']:+.12f} | {rec['route_a_pass']} | {rec['route_b_pass']} | {rec['ensemble_research_route_pass']} |")
    lines.extend([
        "",
        f"**Principal status:** `{decisions['principal_status']}`. No status authorizes automatic deployment, submission or promotion.",
        "",
        "## 10. Resources, limitations and next action",
        "",
        f"- Measured campaign context: prepare `{runtime_context.get('prepare_seconds', 0.0):.2f}` s; representation verification `{runtime_context.get('verification_seconds', 0.0):.2f}` s; fold execution `{runtime_context.get('fold_loop_seconds', 0.0):.2f}` s; first complete outer fold `{runtime_context.get('first_probe_wall_seconds', 0.0):.2f}` s; full runtime/report-build/resource measurements are in `m21_runtime_resources.json`.",
        "- CPU-only; one worker; BLAS/OpenMP threads capped; private ignored checkpoints under `artifacts/m21/`; committed reports aggregate-only with no patient identifiers or rare patient-level combinations.",
        "- Limitations: post-hoc exploratory family panel; adaptive development reuse across M1-M20; fixed-OOF bootstrap excludes refitting and selection uncertainty; repeated folds are not independent; no trial-domain or trial outcomes; no independent confirmation remains after K04; multiple comparisons are disclosed; no causal or clinical claim; MCA linear projection may primarily alter effective regularization; NMF/LCA/masked latent dimensions are mathematical summaries only.",
        "- Recommended next action: Architect review and separate Owner authorization. If negative, do not search dimensions/seeds/weights or expand the panel; await separate authorization for any future H3/H4/H5 milestone.",
        "",
    ])
    return "\n".join(lines)


def build_clinical_domain_diagnostics(context: Any, collected: Mapping[str, Any]) -> dict[str, Any]:
    """Descriptive accepted M8C clinical pseudo-domain diagnostics for all 25 models."""
    dev_ids = list(context.dev_ids)
    dev_index = {pid: i for i, pid in enumerate(dev_ids)}
    comparator_map = {}
    for mid in ALL_MODEL_IDS:
        if mid in RANKER_ORDER:
            comparator_map[mid] = None if mid == "C00_CTRL_ORIGINAL" else "C00_CTRL_ORIGINAL"
        elif mid in TREE_CONTROL_IDS:
            comparator_map[mid] = None if mid == "TREE0_ORIGINAL" else "TREE0_ORIGINAL"
        else:
            comparator_map[mid] = None if mid == "ENS_00" else "ENS_00"
    within_scores: dict[str, dict[str, dict[tuple[int, int], float]]] = {
        d: {m: {} for m in ALL_MODEL_IDS} for d in context.domain_names
    }
    fold_keys = sorted(context.fold_index)
    for key in fold_keys:
        meta = context.fold_index[key]
        val_ids = list(meta["val_ids"])
        val_dev_idx = np.asarray([dev_index[p] for p in val_ids], dtype=int)
        times = np.asarray([context.dev_target_lookup[p][1] for p in val_ids], dtype=float)
        events = np.asarray([context.dev_target_lookup[p][0] for p in val_ids], dtype=int)
        for d in context.domain_names:
            mask = np.asarray(context.domain_masks[d][val_dev_idx], dtype=bool)
            if int(mask.sum()) == 0:
                continue
            for mid in ALL_MODEL_IDS:
                pred = np.asarray(collected["clean_arrays"][key][mid], dtype=float)
                diag = pairwise_diagnostics(times[mask], pred[mask], events[mask])
                if diag.comparable_pairs > 0 and diag.c_index is not None:
                    within_scores[d][mid][key] = float(diag.c_index)
    within_out = {}
    for d in context.domain_names:
        rec = context.domain_records[d]
        by_model = {}
        for mid in ALL_MODEL_IDS:
            fs = within_scores[d][mid]
            if not fs:
                by_model[mid] = {"valid_fold_count": 0, "primary_mean_over_valid_folds": None}
                continue
            rep: dict[str, list[float]] = {}
            for (seed, _fold), value in fs.items():
                rep.setdefault(str(seed), []).append(float(value))
            rep_means = {s: float(np.mean(v)) for s, v in sorted(rep.items())}
            comp = comparator_map[mid]
            delta = None
            if comp is not None:
                common = sorted(set(fs) & set(within_scores[d][comp]))
                if common:
                    delta = float(np.mean([fs[k] - within_scores[d][comp][k] for k in common]))
            by_model[mid] = {
                "valid_fold_count": len(fs),
                "primary_mean_over_repeats": float(np.mean(list(rep_means.values()))),
                "repeat_means": rep_means,
                "mean_paired_fold_delta_vs_comparator": delta,
                "fold_scores": {f"{k[0]}:{k[1]}": float(v) for k, v in sorted(fs.items())},
            }
        within_out[d] = {
            "axis_id": context.domain_axis[d],
            "adequacy_status": rec.get("adequacy_status"),
            "support": {
                "n_patients": rec.get("n_patients"),
                "events": rec.get("events"),
                "censored": rec.get("censored"),
                "comparable_pairs": rec.get("comparable_pairs"),
            },
            "by_model": by_model,
        }
    # Cross-domain opposite-axis pair behavior (descriptive).
    cross_units = {
        axis: {m: {"units": 0.0, "pairs": 0} for m in ALL_MODEL_IDS}
        for axis in context.axis_domains
    }
    for key in fold_keys:
        meta = context.fold_index[key]
        val_ids = list(meta["val_ids"])
        val_dev_idx = np.asarray([dev_index[p] for p in val_ids], dtype=int)
        times = np.asarray([context.dev_target_lookup[p][1] for p in val_ids], dtype=float)
        events = np.asarray([context.dev_target_lookup[p][0] for p in val_ids], dtype=int)
        a_idx, b_idx = build_comparable_pairs(events, times)
        for axis, (d1, d2) in context.axis_domains.items():
            m1 = np.asarray(context.domain_masks[d1][val_dev_idx], dtype=bool)
            m2 = np.asarray(context.domain_masks[d2][val_dev_idx], dtype=bool)
            mask = (m1[a_idx] & m2[b_idx]) | (m2[a_idx] & m1[b_idx])
            cnt = int(mask.sum())
            if cnt == 0:
                continue
            for mid in ALL_MODEL_IDS:
                pred = np.asarray(collected["clean_arrays"][key][mid], dtype=float)
                diff = pred[a_idx[mask]] - pred[b_idx[mask]]
                units = float(np.sum((diff > 0.0).astype(float) + 0.5 * (diff == 0.0).astype(float)))
                cross_units[axis][mid]["units"] += units
                cross_units[axis][mid]["pairs"] += cnt
    cross_out = {}
    for axis, (d1, d2) in context.axis_domains.items():
        by_model = {}
        for mid in ALL_MODEL_IDS:
            pairs = int(cross_units[axis][mid]["pairs"])
            units = float(cross_units[axis][mid]["units"])
            conc = float(units / pairs) if pairs > 0 else None
            comp = comparator_map[mid]
            ref = None
            if comp is not None and cross_units[axis][comp]["pairs"] > 0:
                ref = float(cross_units[axis][comp]["units"] / cross_units[axis][comp]["pairs"])
            by_model[mid] = {
                "eligible_cross_domain_pair_instances_15fold": pairs,
                "aggregate_cross_domain_pair_weighted_concordance": conc,
                "delta_vs_comparator": (None if conc is None or ref is None else float(conc - ref)),
            }
        cross_out[axis] = {"domains": [d1, d2], "by_model": by_model}
    return {
        "schema_version": "m21-clinical-domain-diagnostics-v1",
        "aggregate_only_no_patient_identifiers": True,
        "milestone": "M21",
        "config_sha256": context.config_sha,
        "experiment_fingerprint": context.fingerprint,
        "scope": {
            "accepted_pseudo_domain_definitions_only": True,
            "descriptive_only_no_subgroup_optimization_or_selection": True,
            "overlapping_axes_not_independent_trial_populations": True,
            "registry_proxies_not_trial_performance": True,
            "no_leaderboard_or_trial_subscore_inference": True,
        },
        "within_domain_descriptive": within_out,
        "cross_domain_pair_behavior_descriptive": cross_out,
        "definitions": {
            "within_domain_primary": "mean over repeats of outer-fold registry C-index restricted to domain patients with >0 comparable pairs",
            "cross_domain_pair_weighted_concordance": "aggregate 15-fold pair-instance weighted concordance on opposite-axis cross-domain admissible pairs",
        },
    }


def build_and_write_all_reports(
    context: Any,
    store: M21Store,
    *,
    reference_report: Mapping[str, Any],
    categorical_audit: Mapping[str, Any],
    fold_support_audit: Mapping[str, Any],
    feature_manifest: Mapping[str, Any],
    representation_verification: Mapping[str, Any],
    runtime_context: Mapping[str, Any],
    erratum: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    reports = context.repo_root / "reports"
    checkpoints = load_and_validate_checkpoints(context, store)
    collected = collect_clean_and_scenario_scores(context, checkpoints)
    ranker_cv = build_ranker_cv(context, collected)
    tree_cv = build_tree_control_results(context, collected)
    ensemble_cv = build_ensemble_cv(context, collected)
    paired = build_bootstrap(context, collected)
    robustness, schedule = build_robustness_and_schedule(context, collected, checkpoints)
    feature_diag = build_effective_feature_diagnostics(context, checkpoints)
    rep_reports = build_representation_diagnostics_reports(context, checkpoints)
    # Enrich reference report with four M21 stress K03 reference primaries from ENS_00.
    enriched_ref = json.loads(json.dumps(reference_report))
    m21_ref_stress = {}
    for sid in M21_REPRESENTATION_STRESSES:
        agg = _aggregate_primary(collected["scenario_scores"]["ENS_00"][sid], context.fold_index)
        m21_ref_stress[sid] = {"primary_c_index": agg["primary_c_index"], "repeat_means": agg["repeat_means"], "fold_scores": agg["fold_scores"]}
        enriched_ref["reconstructed"]["scenario_primaries"][sid] = agg["primary_c_index"]
    enriched_ref["m21_representation_stress_reference_k03"] = {
        "source": "ENS_00 exact K03-parity clean-fitted refit; new stress transformations applied validation-only",
        "scenarios": m21_ref_stress,
        "note": "No historical accepted value exists for these four new stresses; computed from parity-verified clean-fitted states.",
    }
    enriched_ref["checks"]["all_existing_reference_checks_passed"] = bool(reference_report["all_checks_passed"])
    enriched_ref["all_checks_passed"] = bool(reference_report["all_checks_passed"])
    robustness = dict(robustness)
    robustness["m21_representation_stress_reference_k03"] = enriched_ref["m21_representation_stress_reference_k03"]
    # Targeted pair diagnostic evaluation.
    primary_preds_by_fold = {
        key: {mid: collected["clean_arrays"][key][mid] for mid in ALL_MODEL_IDS}
        for key in sorted(context.fold_index)
    }
    targeted = evaluate_targeted_pair_results(context, checkpoints, primary_preds_by_fold)
    clinical_domains = build_clinical_domain_diagnostics(context, collected)
    matched = build_matched_control_comparisons(context, ranker_cv, ensemble_cv, tree_cv, paired, targeted)
    decisions = build_decision_assessment(context, ranker_cv, ensemble_cv, tree_cv, robustness, targeted)
    candidate_rows = build_candidate_rows(ranker_cv, tree_cv, ensemble_cv, robustness, decisions)
    if len(candidate_rows) != 25:
        raise M21ReportingError(f"Candidate comparison must have 25 rows, got {len(candidate_rows)}")
    hashes: dict[str, str] = {}
    def write_json(name: str, payload: Mapping[str, Any]) -> None:
        hashes[name] = write_json_report(reports / name, payload)
    # Preserve Stage-A reference artifact byte-equivalent to config-freeze evidence.
    write_json("m21_reference_reconstruction.json", reference_report)
    write_json("m21_categorical_information_audit.json", {**categorical_audit, "fold_local_support_audit": fold_support_audit})
    # (enriched stress reference lives in m21_robustness_results.json; Stage-A reference stays frozen)
    write_json("m21_feature_manifest.json", feature_manifest)
    write_json("m21_joint_pattern_support.json", {
        "schema_version": "m21-joint-pattern-support-v1",
        "aggregate_only_no_patient_identifiers": True,
        "milestone": "M21",
        "config_sha256": context.config_sha,
        "joint_patterns": categorical_audit["joint_patterns"],
        "fold_local_support_audit": fold_support_audit,
        "reconciliation": "M19R reported R=15, M=37, T=9 all-raw distinct patterns; independently verified: R=15 includes 8 incomplete missing-pattern states + 7 complete patterns; M and T are fully complete in development.",
    })
    write_json("m21_representation_specification.json", {
        "schema_version": "m21-representation-specification-v1",
        "aggregate_only_no_patient_identifiers": True,
        "milestone": "M21",
        "config_sha256": context.config_sha,
        "experiment_fingerprint": context.fingerprint,
        "representation_specifications": context.config["representation_specifications"],
        "panel": context.config["panel"],
        "lifcycle": "Every learned mapping implements fit(outer_training_covariates)->transform(query_covariates)->release(); no survival outcomes accepted; no fitted-state mutation during inference.",
        "no_masked_identity_inference": True,
        "no_clinical_phenotype_naming": True,
        "verification_report": "reports/m21_representation_verification.json",
    })
    write_json("m21_representation_verification.json", representation_verification)
    write_json("m21_mca_diagnostics.json", rep_reports["mca"])
    write_json("m21_nmf_diagnostics.json", rep_reports["nmf"])
    write_json("m21_lca_diagnostics.json", rep_reports["lca"])
    write_json("m21_masked_reconstruction.json", rep_reports["masked"])
    write_json("m21_representation_stability.json", rep_reports["stability"])
    write_json("m21_ranker_cv_results.json", ranker_cv)
    write_json("m21_ensemble_cv_results.json", ensemble_cv)
    write_json("m21_tree_control_results.json", tree_cv)
    write_json("m21_effective_regularization_and_collinearity.json", feature_diag)
    write_json("m21_matched_control_comparisons.json", matched)
    write_json("m21_targeted_pair_results.json", targeted)
    write_json("m21_clinical_domain_diagnostics.json", clinical_domains)
    write_json("m21_complementarity.json", {
        "schema_version": "m21-complementarity-v1",
        "aggregate_only_no_patient_identifiers": True,
        "milestone": "M21",
        "config_sha256": context.config_sha,
        "experiment_fingerprint": context.fingerprint,
        "primary_reference_definition": "rankers vs C00 raw; tree controls vs TREE0 normalized; ensembles vs ENS_00 normalized",
        "comparisons": targeted["complementarity_summary"],
        "definitions": targeted["definitions"],
    })
    write_json("m21_paired_comparisons.json", paired)
    write_json("m21_robustness_results.json", robustness)
    write_json("m21_schedule_results.json", schedule)
    write_json("m21_decision_assessment.json", decisions)
    hashes["m21_candidate_comparison.csv"] = write_csv_report(reports / "m21_candidate_comparison.csv", candidate_rows, CANDIDATE_COLUMNS)
    markdown = build_main_markdown(
        context,
        {
            "ranker_cv": ranker_cv, "tree_cv": tree_cv, "ensemble_cv": ensemble_cv,
            "decisions": decisions, "categorical_audit": categorical_audit,
            "rep_reports": rep_reports, "paired": paired, "robustness": robustness,
            "candidate_rows": candidate_rows, "reference_report": enriched_ref,
            "representation_verification": representation_verification,
        },
        runtime_context,
    )
    md_path = reports / "M21_anonymous_clinical_phenotype_learning.md"
    atomic_write_text(md_path, markdown)
    hashes[md_path.name] = sha256_text(markdown)
    return {
        "principal_status": decisions["principal_status"],
        "decisions": decisions,
        "report_hashes": hashes,
        "reference_report": enriched_ref,
        "ranker_cv": ranker_cv,
        "ensemble_cv": ensemble_cv,
        "tree_cv": tree_cv,
        "paired": paired,
        "robustness": robustness,
        "candidate_rows": candidate_rows,
        "fold_count": len(checkpoints),
        "fold_runtime_seconds_total": float(sum(float(c.get("runtime_seconds", 0.0)) for c in checkpoints.values())),
    }

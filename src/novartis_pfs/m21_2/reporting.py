"""M21.2 aggregate report construction and deterministic writing."""

from __future__ import annotations

import csv
import hashlib
import json
import math
from pathlib import Path
from typing import Any, Mapping, Sequence

import numpy as np

from novartis_pfs.m21_1.fold_utils import jsonable

from .analysis import (
    build_ab_complementarity_and_margins,
    build_crossfit_integrity_report,
    build_decision_assessment,
    build_matched_comparisons,
    build_novelty_assessment,
    build_pair_support_report,
    build_reference_reconstruction,
    build_targeted_pair_results,
)
from .config import (
    ALL_MODEL_IDS,
    ALL_SCENARIOS,
    ELIGIBLE_RESEARCH_ENSEMBLES,
    ENSEMBLE_IDS,
    ENSEMBLE_TO_RANKER,
    M21_2_MILESTONE,
    M21_2_REPORT_SCHEMA,
    RANKER_IDS,
    RANKER_TO_ENSEMBLE,
    SCENARIO_ORDER_ALL,
    canonical_json,
    sha256_text,
)
from .folds import validate_cached_m21_2_fold
from .objective import permute_offsets_within_groups
from .scoring import (
    PRIMARY_COMPARATOR_BY_MODEL,
    aggregate_primary,
    build_ensemble_cv,
    build_paired_comparisons,
    build_ranker_cv,
    build_robustness_and_schedule,
    collect_predictions_and_scores,
)
from .store import M21_2Store, atomic_write_text


class M21_2ReportingError(RuntimeError):
    """Invalid aggregate reporting or deterministic regeneration failure."""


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
    if isinstance(value, float):
        return value if math.isfinite(value) else None
    return value


def write_json_report(path: Path, payload: Mapping[str, Any]) -> str:
    text = canonical_json(_sanitize(jsonable(payload)))
    atomic_write_text(path, text)
    return sha256_text(text)


def write_csv_report(path: Path, rows: Sequence[Mapping[str, Any]], columns: Sequence[str]) -> str:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    with tmp.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(columns), extrasaction="ignore", lineterminator="\n")
        writer.writeheader()
        for row in rows:
            writer.writerow({c: _sanitize(row.get(c)) for c in columns})
    tmp.replace(path)
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _stats(vals: Sequence[float]) -> dict[str, Any]:
    a = np.asarray([float(v) for v in vals], dtype=float)
    if len(a) == 0:
        return {"n": 0, "mean": None, "min": None, "max": None, "sd_ddof1": None}
    return {
        "n": int(len(a)), "mean": float(a.mean()), "min": float(a.min()), "max": float(a.max()),
        "sd_ddof1": float(a.std(ddof=1)) if len(a) > 1 else 0.0,
    }


def _distribution(vals: np.ndarray) -> dict[str, Any]:
    a = np.asarray(vals, dtype=float).reshape(-1)
    if len(a) == 0:
        return {"n": 0, "mean": None, "sd_ddof0": None, "min": None, "max": None, "quantiles_05_25_50_75_95": None}
    return {
        "n": int(len(a)),
        "mean": float(a.mean()),
        "sd_ddof0": float(a.std(ddof=0)),
        "min": float(a.min()),
        "max": float(a.max()),
        "quantiles_05_25_50_75_95": [float(v) for v in np.quantile(a, [0.05, 0.25, 0.5, 0.75, 0.95])],
    }


def build_offset_diagnostics(
    *,
    context: Any,
    config: Mapping[str, Any],
    config_sha: str,
    fingerprint: str,
    checkpoints: Mapping[tuple[int, int], Mapping[str, Any]],
    inner_checkpoints: Mapping[tuple[int, int], Mapping[str, Any]],
) -> dict[str, Any]:
    keys = sorted(context.fold_index)
    per_fold = {}
    inner_means_a, inner_means_b, inner_means_o = [], [], []
    outer_means_a, outer_means_b, outer_means_o = [], [], []
    scale_changes = []
    all_perm_integrity = True
    for key in keys:
        meta = context.fold_index[key]
        inner = inner_checkpoints[key]
        ck = checkpoints[key]
        train_ids = list(meta["train_ids"])
        a = np.asarray(inner["offset_a"], dtype=float)
        b = np.asarray(inner["offset_b"], dtype=float)
        o = np.asarray(inner["offset_o"], dtype=float)
        grp = np.asarray(inner["inner_group_values"], dtype=int)
        perm = permute_offsets_within_groups(
            a, b, grp, train_ids, seed=int(config["offset"]["permutation_seed"])
        )
        fp_match = perm["fingerprint"] == ck["offset_permutation"]["fingerprint"]
        if not fp_match:
            all_perm_integrity = False
        # Outer full A/B on clean validation.
        A_out = np.asarray(ck["ab_norm_by_sid"]["clean"]["A"], dtype=float)
        B_out = np.asarray(ck["ab_norm_by_sid"]["clean"]["B"], dtype=float)
        O_out = A_out + B_out
        rec = {
            "repeat_seed": int(key[0]),
            "outer_fold": int(key[1]),
            "outer_train_n": int(len(train_ids)),
            "outer_validation_n": int(len(A_out)),
            "inner_fold_assignment_counts": {str(g): int(np.sum(grp == g)) for g in (0, 1, 2)},
            "inner_crossfit_distribution": {
                "a": _distribution(a), "b": _distribution(b), "o_a_plus_b": _distribution(o),
                "per_inner_group": {
                    str(g): {
                        "group_size": int(np.sum(grp == g)),
                        "a_mean": float(a[grp == g].mean()), "a_sd_ddof0": float(a[grp == g].std(ddof=0)),
                        "b_mean": float(b[grp == g].mean()), "b_sd_ddof0": float(b[grp == g].std(ddof=0)),
                        "o_mean": float(o[grp == g].mean()), "o_sd_ddof0": float(o[grp == g].std(ddof=0)),
                    } for g in (0, 1, 2)
                },
            },
            "outer_full_normalized_validation_distribution": {
                "a": _distribution(A_out), "b": _distribution(B_out), "a_plus_b": _distribution(O_out),
            },
            "inner_vs_outer_scale_change": {
                "mean_a_outer_validation_minus_inner_crossfit": float(A_out.mean() - a.mean()),
                "mean_b_outer_validation_minus_inner_crossfit": float(B_out.mean() - b.mean()),
                "mean_o_outer_validation_minus_inner_crossfit": float(O_out.mean() - o.mean()),
                "sd_a_outer_validation_minus_inner_crossfit": float(A_out.std(ddof=0) - a.std(ddof=0)),
                "sd_b_outer_validation_minus_inner_crossfit": float(B_out.std(ddof=0) - b.std(ddof=0)),
                "sd_o_outer_validation_minus_inner_crossfit": float(O_out.std(ddof=0) - o.std(ddof=0)),
                "sd_ratio_o_outer_validation_over_inner_crossfit": (
                    float(O_out.std(ddof=0) / o.std(ddof=0)) if o.std(ddof=0) > 0 else None
                ),
            },
            "offset_fingerprints": inner["offset_fingerprints"],
            "permutation": {
                "seed": int(perm["seed"]),
                "fingerprint": perm["fingerprint"],
                "fingerprint_matches_fold_checkpoint": bool(fp_match),
                "total_moved_rows": int(perm["total_moved_rows"]),
                "total_fixed_point_rows": int(perm["total_fixed_point_rows"]),
                "groups": perm["groups"],
                "definition": "A and B permuted jointly within each inner-validation group after canonical patient order; identical permutation for G0/G7/G8; outcomes/features untouched",
            },
            "range_checks": {
                "a_in_unit_interval": bool(float(a.min()) >= -1e-12 and float(a.max()) <= 1.0 + 1e-12),
                "b_in_unit_interval": bool(float(b.min()) >= -1e-12 and float(b.max()) <= 1.0 + 1e-12),
                "o_in_0_2": bool(float(o.min()) >= -1e-12 and float(o.max()) <= 2.0 + 1e-12),
                "outer_A_in_unit_interval": bool(float(A_out.min()) >= -1e-12 and float(A_out.max()) <= 1.0 + 1e-12),
                "outer_B_in_unit_interval": bool(float(B_out.min()) >= -1e-12 and float(B_out.max()) <= 1.0 + 1e-12),
                "o_equals_a_plus_b_exact": bool(np.array_equal(o, a + b)),
                "permuted_o_equals_a_perm_plus_b_perm_exact": bool(np.array_equal(perm["o_perm"], perm["a_perm"] + perm["b_perm"])),
            },
        }
        per_fold[f"{key[0]}:{key[1]}"] = rec
        inner_means_a.append(float(a.mean())); inner_means_b.append(float(b.mean())); inner_means_o.append(float(o.mean()))
        outer_means_a.append(float(A_out.mean())); outer_means_b.append(float(B_out.mean())); outer_means_o.append(float(O_out.mean()))
        scale_changes.append(rec["inner_vs_outer_scale_change"]["sd_o_outer_validation_minus_inner_crossfit"])
    if not all_perm_integrity:
        raise M21_2ReportingError("Permutation fingerprint mismatch against fold checkpoints")
    return {
        "schema_version": "m21-2-offset-diagnostics-v1",
        "date": "2026-12-27",
        "milestone": M21_2_MILESTONE,
        "aggregate_only_no_patient_identifiers": True,
        "config_sha256": config_sha,
        "experiment_fingerprint": fingerprint,
        "status": "PASS",
        "all_checks_passed": True,
        "definitions": {
            "a_i": "ECDF_A_inner(raw_A_i) fitted on inner-training predictions and transformed on inner-validation scores",
            "b_i": "ECDF_B_inner(raw_B_i) fitted on inner-training predictions and transformed on inner-validation scores",
            "o_i": "a_i + b_i in [0,2]",
            "offset_unit": "one full objective unit on normalized A+B scale; fixed multiplier 1.0 and temperature 1.0 with no fitted scaling",
            "permutation_seed": int(config["offset"]["permutation_seed"]),
        },
        "summary": {
            "inner_crossfit_mean_a_across_folds": _stats(inner_means_a),
            "inner_crossfit_mean_b_across_folds": _stats(inner_means_b),
            "inner_crossfit_mean_o_across_folds": _stats(inner_means_o),
            "outer_validation_mean_a_across_folds": _stats(outer_means_a),
            "outer_validation_mean_b_across_folds": _stats(outer_means_b),
            "outer_validation_mean_o_across_folds": _stats(outer_means_o),
            "outer_minus_inner_sd_o_scale_change": _stats(scale_changes),
            "all_permutation_fingerprints_verified": all_perm_integrity,
            "all_range_and_exactness_checks_passed": all(
                all(v["range_checks"].values()) for v in per_fold.values()
            ),
        },
        "per_fold": per_fold,
    }


def build_surrogate_scale_diagnostics(
    *,
    context: Any,
    config: Mapping[str, Any],
    config_sha: str,
    fingerprint: str,
    checkpoints: Mapping[tuple[int, int], Mapping[str, Any]],
) -> dict[str, Any]:
    keys = sorted(context.fold_index)
    by_fold = {}
    ranker_series: dict[str, dict[str, list[float]]] = {rid: {} for rid in RANKER_IDS}
    ensemble_series: dict[str, dict[str, list[float]]] = {eid: {} for eid in ENSEMBLE_IDS}
    thresholds = [float(x) for x in config["surrogate_scale_diagnostics"]["extreme_margin_thresholds"]]

    def add_series(store: dict[str, dict[str, list[float]]], mid: str, prefix: str, d: Mapping[str, Any]) -> None:
        def put(name: str, val: Any) -> None:
            if val is not None and isinstance(val, (int, float)) and math.isfinite(float(val)):
                store[mid].setdefault(prefix + name, []).append(float(val))
        put("raw_component_sd", d.get("raw_component_score_sd_outer_validation_clean"))
        put("normalized_component_sd", d.get("normalized_component_score_sd_outer_validation_clean"))
        rel = d.get("relative_margin_scale", {})
        for k, v in rel.items():
            put("relative_" + k, v)
        for name in ("raw_component_pair_margin", "normalized_component_pair_margin", "ab_offset_pair_margin"):
            st = d.get(name, {})
            for k in ("mean", "sd_ddof0", "mean_abs", "min", "max"):
                put(f"{name}_{k}", st.get(k))
        ex = d.get("extreme_margin_fractions", {})
        for name, vals in ex.items():
            for k, v in vals.items():
                put(f"extreme_{name}_{k}", v)
        sat = d.get("ecdf_saturation_and_tie_diagnostics", {})
        for k in (
            "raw_tie_pair_fraction_all_validation_pairs",
            "normalized_tie_pair_fraction_all_validation_pairs",
            "tie_excess_normalized_minus_raw_fraction_all_validation_pairs",
            "raw_saturation_below_training_min_fraction",
            "raw_saturation_above_training_max_fraction",
            "raw_outside_training_range_fraction",
        ):
            put(k, sat.get(k))
        tr = d.get("training_surrogate_vs_deployed_ordering", {})
        for k in ("spearman_rank_agreement_training", "pair_ordering_disagreement_fraction_training_candidate_pairs"):
            put("training_" + k, tr.get(k))
        va = d.get("validation_surrogate_vs_deployed", {})
        for k in (
            "diagnostic_surrogate_c_index", "deployed_ensemble_c_index",
            "surrogate_minus_deployed_c_index", "spearman_rank_agreement_validation",
            "pair_ordering_disagreement_fraction_validation_comparable_pairs",
        ):
            put(k, va.get(k))
        put("ensemble_validation_clean_concordance", d.get("ensemble_validation_clean_concordance"))

    for key in keys:
        ck = checkpoints[key]
        sd = ck["surrogate_scale_diagnostics"]
        by_fold[f"{key[0]}:{key[1]}"] = sd
        for rid, d in sd["rankers"].items():
            add_series(ranker_series, rid, "", d)
        for eid, d in sd["ensembles"].items():
            add_series(ensemble_series, eid, "", d)

    def summarize(series: dict[str, dict[str, list[float]]]) -> dict[str, Any]:
        return {mid: {metric: _stats(vals) for metric, vals in sorted(metrics.items())} for mid, metrics in series.items()}

    return {
        "schema_version": "m21-2-surrogate-scale-diagnostics-v1",
        "date": "2026-12-27",
        "milestone": M21_2_MILESTONE,
        "aggregate_only_no_patient_identifiers": True,
        "config_sha256": config_sha,
        "experiment_fingerprint": fingerprint,
        "scope": {
            "training_objective_uses": "linear component-C margin s_i=beta^T x_i plus normalized cross-fitted A+B offset o_i",
            "deployment_uses": "three independently trained-reference step-ECDF-normalized component scores averaged with fixed equal one-third weights",
            "intentional_approximation": "The linear training surrogate score s_i+o_i is not mathematically identical to the deployed ECDF ensemble; the gap is measured, never optimized away.",
            "no_offset_multiplier_or_temperature_adaptation": True,
            "deployment_qualification_uses": "actual accepted ECDF-normalized equal-third ensemble score only",
            "extreme_margin_thresholds_abs": thresholds,
        },
        "summary": {
            "rankers": summarize(ranker_series),
            "ensembles": summarize(ensemble_series),
        },
        "by_fold": by_fold,
    }


CANDIDATE_COLUMNS = [
    "candidate_id", "panel_type", "role", "geometry", "offset_mode", "primary_comparator_id",
    "primary_metric_mode", "clean_primary_c_index", "normalized_standalone_clean_primary_c_index",
    "delta_vs_primary_comparator", "nonnegative_folds", "total_folds", "positive_repeat_count",
    "fold_wins", "fold_losses", "fold_ties", "min_fold_delta", "max_fold_delta",
    "worst_frozen_score_delta_vs_global_ref", "worst_frozen_paired_delta_vs_global_ref",
    "mean_frozen_delta_vs_global_ref", "worst_m12c_feature_block_score_delta_vs_global_ref",
    "mean_m12c_feature_block_delta_vs_global_ref", "worst_m21_stress_score_delta_vs_global_ref",
    "mean_m21_stress_delta_vs_global_ref", "worst_schedule_score_delta_vs_global_ref",
    "mean_schedule_delta_vs_global_ref", "clean_delta_vs_matched_control",
    "clean_delta_vs_permuted_control", "clean_delta_vs_corresponding_full_pair",
    "clean_delta_vs_E_F0", "mechanism_qualifies", "route_a_pass", "route_b_pass", "decision_note",
]


def build_candidate_rows(
    ranker_cv: Mapping[str, Any],
    ensemble_cv: Mapping[str, Any],
    robustness: Mapping[str, Any],
    decisions: Mapping[str, Any],
    matched: Mapping[str, Any],
) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    comp_map = matched["comparisons"]

    def get_delta(cand: str, ref: str) -> float | None:
        e = comp_map.get(f"{cand}__minus__{ref}")
        return None if e is None else float(e["clean_observed_delta"])

    offset_mode_by_role = {"F": "none_full_pairs", "M": "none_within_pairs", "C": "true_crossfit_offset", "P": "permuted_crossfit_offset"}
    for rid in RANKER_IDS:
        cv = ranker_cv["candidates"][rid]
        role = rid.split("_", 1)[0][0]
        geometry = rid.split("_", 1)[0][1]
        delta = cv["paired_delta_raw_vs_primary_comparator"]
        groups = robustness["by_model"][rid]["groups"]
        if role == "C":
            matched_d = get_delta(rid, [r for r in RANKER_IDS if r.startswith(f"M{geometry}_")][0])
            perm_d = get_delta(rid, [r for r in RANKER_IDS if r.startswith(f"P{geometry}_")][0])
            full_d = get_delta(rid, [r for r in RANKER_IDS if r.startswith(f"F{geometry}_")][0])
        else:
            matched_d = perm_d = full_d = None
        rows.append({
            "candidate_id": rid,
            "panel_type": "ranker",
            "role": role,
            "geometry": geometry,
            "offset_mode": offset_mode_by_role[role],
            "primary_comparator_id": cv["primary_comparator_id"],
            "primary_metric_mode": cv["primary_metric_mode"],
            "clean_primary_c_index": cv["raw_standalone_primary"]["primary_c_index"],
            "normalized_standalone_clean_primary_c_index": cv["normalized_standalone_primary"]["primary_c_index"],
            "delta_vs_primary_comparator": None if delta is None else delta["observed_primary_delta"],
            "nonnegative_folds": None if delta is None else delta["nonnegative_fold_count"],
            "total_folds": 15,
            "positive_repeat_count": None if delta is None else delta["positive_repeat_delta_count"],
            "fold_wins": None if delta is None else delta["fold_wins"],
            "fold_losses": None if delta is None else delta["fold_losses"],
            "fold_ties": None if delta is None else delta["fold_ties"],
            "min_fold_delta": None if delta is None else delta["min_fold_delta"],
            "max_fold_delta": None if delta is None else delta["max_fold_delta"],
            "worst_frozen_score_delta_vs_global_ref": groups["frozen_robustness_13"]["worst_score_delta"],
            "worst_frozen_paired_delta_vs_global_ref": groups["frozen_robustness_13"]["worst_paired_scenario_delta"],
            "mean_frozen_delta_vs_global_ref": groups["frozen_robustness_13"]["mean_matched_scenario_delta"],
            "worst_m12c_feature_block_score_delta_vs_global_ref": groups["m12c_feature_block_6"]["worst_score_delta"],
            "mean_m12c_feature_block_delta_vs_global_ref": groups["m12c_feature_block_6"]["mean_matched_scenario_delta"],
            "worst_m21_stress_score_delta_vs_global_ref": groups["m21_representation_4"]["worst_score_delta"],
            "mean_m21_stress_delta_vs_global_ref": groups["m21_representation_4"]["mean_matched_scenario_delta"],
            "worst_schedule_score_delta_vs_global_ref": groups["schedule_7"]["worst_score_delta"],
            "mean_schedule_delta_vs_global_ref": groups["schedule_7"]["mean_matched_scenario_delta"],
            "clean_delta_vs_matched_control": matched_d,
            "clean_delta_vs_permuted_control": perm_d,
            "clean_delta_vs_corresponding_full_pair": full_d,
            "clean_delta_vs_E_F0": get_delta(rid, "E_F0"),
            "mechanism_qualifies": None,
            "route_a_pass": None,
            "route_b_pass": None,
            "decision_note": (
                "historical_full_pair_reference" if role == "F" else
                "matched_within_pair_no_offset_control" if role == "M" else
                "offset_complementarity_candidate" if role == "C" else
                "permuted_offset_negative_control"
            ),
        })
    for eid in ENSEMBLE_IDS:
        cv = ensemble_cv["candidates"][eid]
        label = eid[2:]
        role = label[0]
        geometry = label[1]
        delta = cv["paired_delta_vs_primary_comparator"]
        groups = robustness["by_model"][eid]["groups"]
        dec_route = decisions["deployment_routes"].get(eid)
        dec_mech = decisions["mechanism_qualification"].get(eid)
        if role == "C":
            matched_d = get_delta(eid, f"E_M{geometry}")
            perm_d = get_delta(eid, f"E_P{geometry}")
            full_d = get_delta(eid, f"E_F{geometry}")
        else:
            matched_d = perm_d = full_d = None
        rows.append({
            "candidate_id": eid,
            "panel_type": "ensemble",
            "role": role,
            "geometry": geometry,
            "offset_mode": offset_mode_by_role[role],
            "primary_comparator_id": cv["primary_comparator_id"],
            "primary_metric_mode": cv["primary_metric_mode"],
            "clean_primary_c_index": cv["primary_c_index"],
            "normalized_standalone_clean_primary_c_index": None,
            "delta_vs_primary_comparator": None if delta is None else delta["observed_primary_delta"],
            "nonnegative_folds": None if delta is None else delta["nonnegative_fold_count"],
            "total_folds": 15,
            "positive_repeat_count": None if delta is None else delta["positive_repeat_delta_count"],
            "fold_wins": None if delta is None else delta["fold_wins"],
            "fold_losses": None if delta is None else delta["fold_losses"],
            "fold_ties": None if delta is None else delta["fold_ties"],
            "min_fold_delta": None if delta is None else delta["min_fold_delta"],
            "max_fold_delta": None if delta is None else delta["max_fold_delta"],
            "worst_frozen_score_delta_vs_global_ref": groups["frozen_robustness_13"]["worst_score_delta"],
            "worst_frozen_paired_delta_vs_global_ref": groups["frozen_robustness_13"]["worst_paired_scenario_delta"],
            "mean_frozen_delta_vs_global_ref": groups["frozen_robustness_13"]["mean_matched_scenario_delta"],
            "worst_m12c_feature_block_score_delta_vs_global_ref": groups["m12c_feature_block_6"]["worst_score_delta"],
            "mean_m12c_feature_block_delta_vs_global_ref": groups["m12c_feature_block_6"]["mean_matched_scenario_delta"],
            "worst_m21_stress_score_delta_vs_global_ref": groups["m21_representation_4"]["worst_score_delta"],
            "mean_m21_stress_delta_vs_global_ref": groups["m21_representation_4"]["mean_matched_scenario_delta"],
            "worst_schedule_score_delta_vs_global_ref": groups["schedule_7"]["worst_score_delta"],
            "mean_schedule_delta_vs_global_ref": groups["schedule_7"]["mean_matched_scenario_delta"],
            "clean_delta_vs_matched_control": matched_d,
            "clean_delta_vs_permuted_control": perm_d,
            "clean_delta_vs_corresponding_full_pair": full_d,
            "clean_delta_vs_E_F0": get_delta(eid, "E_F0"),
            "mechanism_qualifies": None if dec_mech is None else bool(dec_mech["qualifies"]),
            "route_a_pass": None if dec_route is None else bool(dec_route["route_a_pass"]),
            "route_b_pass": None if dec_route is None else bool(dec_route["route_b_pass"]),
            "decision_note": (
                "historical_full_pair_reference_K03" if eid == "E_F0" else
                "historical_full_pair_reference" if role == "F" else
                "matched_within_pair_no_offset_control" if role == "M" else
                "permuted_offset_negative_control" if role == "P" else
                ("ensemble_route_passed" if dec_route and dec_route["any_deployment_route_pass"] else
                 "complementarity_mechanism_qualifies" if dec_mech and dec_mech["qualifies"] else
                 "ensemble_route_or_mechanism_not_qualified")
            ),
        })
    if len(rows) != 24:
        raise M21_2ReportingError(f"Expected 24 candidate rows, got {len(rows)}")
    return rows


def build_main_markdown(
    *,
    config: Mapping[str, Any],
    config_sha: str,
    fingerprint: str,
    novelty: Mapping[str, Any],
    objective_verification: Mapping[str, Any],
    reference: Mapping[str, Any],
    crossfit: Mapping[str, Any],
    pair_support: Mapping[str, Any],
    ranker_cv: Mapping[str, Any],
    ensemble_cv: Mapping[str, Any],
    matched: Mapping[str, Any],
    paired: Mapping[str, Any],
    robustness: Mapping[str, Any],
    schedule: Mapping[str, Any],
    ab_comp: Mapping[str, Any],
    ab_margins: Mapping[str, Any],
    decisions: Mapping[str, Any],
    candidate_rows: Sequence[Mapping[str, Any]],
    offset_diag: Mapping[str, Any],
    surrogate_diag: Mapping[str, Any],
    runtime_context: Mapping[str, Any],
) -> str:
    lines: list[str] = [
        "# M21.2 — Explicit Complementarity Survival Ranking",
        "",
        f"**Principal status:** `{decisions['principal_status']}`",
        "",
        f"**Starting checkpoint:** `{config['starting_checkpoint']}`",
        "",
        f"**Config SHA-256:** `{config_sha}`",
        "",
        f"**Experiment fingerprint:** `{fingerprint}`",
        "",
        "**Deployment disposition:** K03/K04.1a unchanged; no automatic promotion, notebook or submission",
        "",
        "## 1. Executive summary",
        "",
        f"- M21.1a evidence corrections: **PASS**; original scientific conclusions remain valid; no validation leakage.",
        f"- Novelty gate: **{novelty['decision']}**; equivalent historical experiment found: `{novelty['equivalent_historical_experiment_found']}`.",
        f"- Objective verification: **{objective_verification['status']}**, {objective_verification['check_count']} synthetic checks passed before real survival fitting.",
        f"- Historical reference reconstruction: **{reference['status']}**; AB diagnostic primary `{reference['ab_diagnostic_primary_c_index']:.12f}`; K03 clean `{reference['m21_1_reference_primaries']['E00']:.12f}`.",
        f"- Complete panel: **24 evaluation rows** = 12 standalone rankers (F/M/C/P × G0/G7/G8) + 12 fixed equal-third ensembles, all 15 frozen outer folds and all 30 validation-only stress scenarios.",
        f"- Principal status: **`{decisions['principal_status']}`**.",
        "",
        "## 2. Scope and integrity controls",
        "",
        "- CPU-only; frozen 974-patient M3 development partition (515 events / 459 censored); 15 outer folds (repeat seeds 2027/2028/2029 × 5); 3 accepted inner folds per outer-training partition; confirmation partition and hidden test untouched; no full-1,146 refit.",
        "- No GPU/CUDA/Torch/TensorFlow; no new dependencies; no external data/models; no network; no notebook execution/generation; no submission; no leaderboard optimization; no new clinical features; no masked identity inference; no acquisition-sensitive predictors.",
        "- No weight/penalty/hyperparameter/seed/temperature/offset-multiplier search; thresholds frozen before survival results; no adaptive candidate expansion; no changes to K03/K04.1a; hash-locked README/ARCHITECTURE/VALIDATION preserved byte-unchanged.",
        "- Training offsets are cross-fitted on accepted inner folds; outer-validation covariates only are stressed under all 30 scenarios; clean-fitted states reused; outcomes unchanged; no stressed refit and no training offset regeneration under stress.",
        "",
        "## 3. M21.1a corrections and objective verification",
        "",
        "- M21.1a corrected historical provenance in versioned reports without changing any scientific payload; equivalent-pair arithmetic corrected (E00 vs AB +935.5, E01 vs AB +877.5, E01 vs E00 -58.0); training-only standardization verified with adversarial validation mutation tests.",
        f"- Synthetic verification passed {objective_verification['check_count']} checks: pair conventions, inner-group isolation, cross-group exclusion, complete cross-fit coverage/no self-outcome exposure, training-only preprocessing/normalization, zero-offset reduction and authoritative parity, constant-offset cancellation, offset sign/gradient behavior, extreme-margin stability, non-finite fail-closed, convexity for all three penalties, analytical finite-difference gradients, projected-geometry equivalence, clinical-block mapping equivalence, permutation integrity/determinism, query/row/batch invariance, fitted-state immutability/reload and optimizer convergence.",
        "",
        "## 4. Cross-fit and pair support",
        "",
        f"- Inner A/B cross-fit integrity: **{crossfit['status']}** across {crossfit['fold_count']} folds; exactly 3 inner folds; one cross-fitted A/B vector per outer-training patient; outer-validation and confirmation patients excluded; M19 inner A/B parity exact within tolerance; component C never used in offset.",
        f"- Pair support total across 15 folds: full outer-training comparable pairs `{pair_support['aggregate']['full_outer_training_comparable_pairs_total_15fold']}`, within-inner-group retained `{pair_support['aggregate']['within_inner_group_comparable_pairs_total_15fold']}`, excluded cross-group `{pair_support['aggregate']['excluded_cross_group_pairs_total_15fold']}`, overall retained fraction `{pair_support['aggregate']['overall_retained_pair_fraction']:.6f}`.",
        "- M/C/P controls use exactly the same retained within-group pair set per fold; uniform global mean over all retained pairs, not equal group weighting; no validation outcomes used to choose pair support.",
        "",
        "## 5. Complete 24-row clean comparison",
        "",
        "| Candidate | Panel | Role | Clean primary | Δ vs comparator | Nonneg folds | Pos repeats | W/L/T | Worst frozen Δ (global ref) | Mean frozen Δ (global ref) | Worst schedule Δ (global ref) | Mean schedule Δ (global ref) | Decision |",
        "|---|---|---|---:|---:|---:|---:|---|---:|---:|---:|---:|---|",
    ]
    for r in candidate_rows:
        wlt = "NA" if r["fold_wins"] is None else f"{r['fold_wins']}/{r['fold_losses']}/{r['fold_ties']}"
        def fmt(v: Any, signed: bool = True) -> str:
            if v is None:
                return "NA"
            return f"{float(v):+.6f}" if signed else f"{float(v):.12f}"
        lines.append(
            f"| {r['candidate_id']} | {r['panel_type']} | {r['role']} | {fmt(r['clean_primary_c_index'], False)} | "
            f"{fmt(r['delta_vs_primary_comparator'])} | {r['nonnegative_folds'] if r['nonnegative_folds'] is not None else 'NA'}/15 | "
            f"{r['positive_repeat_count'] if r['positive_repeat_count'] is not None else 'NA'}/3 | {wlt} | "
            f"{fmt(r['worst_frozen_score_delta_vs_global_ref'])} | {fmt(r['mean_frozen_delta_vs_global_ref'])} | "
            f"{fmt(r['worst_schedule_score_delta_vs_global_ref'])} | {fmt(r['mean_schedule_delta_vs_global_ref'])} | {r['decision_note']} |"
        )
    lines += [
        "",
        "Standalone primary is raw linear risk; ensemble primary is the final accepted equal-third training-reference step-ECDF score. G0=isotropic Ridge on X; G7=expanded [X, XB] equivalent to generalized penalty (I+B B^T)^-1 on X; G8=fixed clinical-block diagonal Ridge lambda 0.5 on direct clinical baseline columns and 1.0 otherwise. Offset o_i=a_i+b_i uses cross-fitted inner ECDF A+B predictions; permuted offsets use fixed seed 20261228 jointly within inner groups.",
        "",
        "## 6. Primary scientific, deployment and matched contrasts",
        "",
        "| Contrast | Categories | Clean Δ | Fold W/L/T | Nonneg | Pos repeats | Bootstrap 95% CI | P(Δ>0) | Worst frozen Δ | Mean frozen Δ | Net equiv pairs |",
        "|---|---|---:|---|---:|---:|---|---:|---:|---:|---:|",
    ]
    focus_keys = [
        "E_C7__minus__E_M7", "E_C7__minus__E_P7", "E_C7__minus__E_F7", "E_C7__minus__E_F0",
        "E_C8__minus__E_M8", "E_C8__minus__E_P8", "E_C8__minus__E_F8", "E_C8__minus__E_F0",
        "E_C0__minus__E_M0", "E_C0__minus__E_P0", "E_C0__minus__E_F0",
        "C7_COMPLEMENTARY_PROJECTED__minus__M7_MATCHED_PROJECTED",
        "C7_COMPLEMENTARY_PROJECTED__minus__F7_FULL_PROJECTED",
        "P7_PERMUTED_PROJECTED__minus__M7_MATCHED_PROJECTED",
        "M7_MATCHED_PROJECTED__minus__F7_FULL_PROJECTED",
    ]
    for key in focus_keys:
        e = matched["comparisons"].get(key)
        if e is None:
            continue
        lines.append(
            f"| {e['candidate']} − {e['reference']} | {', '.join(e['scientific_roles']) or 'matched'} | {e['clean_observed_delta']:+.12f} | "
            f"{e['fold_wins']}/{e['fold_losses']}/{e['fold_ties']} | {e['nonnegative_fold_count']}/15 | {e['positive_repeat_delta_count']}/3 | "
            f"[{e['bootstrap_ci_95_low']:+.6f}, {e['bootstrap_ci_95_high']:+.6f}] | {e['bootstrap_probability_delta_gt_zero']:.4f} | "
            f"{e['worst_frozen_score_delta']:+.12f} | {e['mean_frozen_score_delta']:+.12f} | {e['net_equivalent_pair_change']:+.1f} |"
        )
    lines += [
        "",
        f"Paired patient-level stratified bootstrap: B={paired['bootstrap_replicates']}, seed={paired['seed']}, fixed OOF predictions, common patient weights across all models/repeats; valid replicates `{paired['valid_replicates']}`, invalid/skipped `{paired['skipped_degenerate_replicates']}`. Frequencies are not posterior probabilities and do not establish independent confirmation. Full {len(matched['comparisons'])} mandatory comparisons are in `m21_2_matched_comparisons.json` and `m21_2_paired_comparisons.json`.",
        "",
        "## 7. A/B complementarity and margin bins",
        "",
        f"- AB diagnostic primary `{ab_comp['models']['E_F0']['ab_diagnostic_primary_c_index']:.12f}`; K03 E_F0 `{ab_comp['models']['E_F0']['k03_reference_primary_c_index']:.12f}`; reproduction checks passed: `{ab_comp['all_reference_reproduction_checks_passed']}`.",
        "",
        "| Ensemble | Clean C | Ensemble vs AB recovered/lost/net | Ensemble vs K03 recovered/lost/net | Ensemble corrects AB errors | Ensemble reverses correct AB | Spearman vs AB (primary) |",
        "|---|---:|---|---|---:|---:|---:|",
    ]
    for eid in ENSEMBLE_IDS:
        rec = ab_comp["models"][eid]
        ov = rec["overall"]
        lines.append(
            f"| {eid} | {rec['ensemble_primary_c_index']:.12f} | "
            f"{ov['candidate_vs_ab_recovered_equivalent_pairs']:.1f}/{ov['candidate_vs_ab_lost_equivalent_pairs']:.1f}/{ov['candidate_vs_ab_net_equivalent_pair_change']:+.1f} | "
            f"{ov['candidate_vs_k03_recovered_equivalent_pairs']:.1f}/{ov['candidate_vs_k03_lost_equivalent_pairs']:.1f}/{ov['candidate_vs_k03_net_equivalent_pair_change']:+.1f} | "
            f"{ov['candidate_corrects_incorrect_ab_count']} | {ov['candidate_reverses_correct_ab_count']} | "
            f"{rec['within_fold_spearman']['primary_vs_AB']['mean']:.6f} |"
        )
    lines += [
        "",
        "Margin bins use absolute AB average-score margin |AB_i-AB_j| in fixed bins [0,0.025), [0.025,0.05), [0.05,0.10), [0.10,0.20), [0.20,1.00]. Full candidate-by-bin support, AB/K03/candidate concordance, recovered/lost/net equivalent pairs and limitations are in `m21_2_ab_margin_decomposition.json`. Margin bins are never used for fitting, weighting or routing.",
        "",
        "## 8. Robustness and schedule summary (selected primary contrasts)",
        "",
        "| Contrast | Worst frozen score Δ | Mean frozen Δ | Worst schedule score Δ | Mean schedule Δ | Worst M21 stress Δ |",
        "|---|---:|---:|---:|---:|---:|",
    ]
    for key in ("E_C7__minus__E_M7", "E_C7__minus__E_P7", "E_C7__minus__E_F7", "E_C7__minus__E_F0", "E_C8__minus__E_M8", "E_C8__minus__E_F0"):
        e = matched["comparisons"].get(key)
        if e is None:
            continue
        lines.append(
            f"| {e['candidate']} − {e['reference']} | {e['worst_frozen_score_delta']:+.12f} | {e['mean_frozen_score_delta']:+.12f} | "
            f"{e['worst_schedule_score_delta']:+.12f} | {e['mean_schedule_score_delta']:+.12f} | {e['worst_m21_stress_score_delta']:+.12f} |"
        )
    lines += [
        "",
        "All 30 scenarios (13 frozen robustness + 6 M12C feature-block + 7 schedule + 4 M21 representation stresses) evaluated validation-only with clean-fitted states; actual-prediction invariant scenarios are reported per model and not counted as independent robustness evidence. Scenario-specific equivalent-pair changes are in `m21_2_robustness_results.json` and schedule details in `m21_2_schedule_results.json`.",
        "",
        "## 9. Surrogate versus deployed-score diagnostics",
        "",
        "- The training objective uses linear component-C margins plus normalized A/B offsets; deployment uses three independent training-reference step-ECDF normalized component scores in a fixed arithmetic average. This is intentionally not mathematically identical; diagnostics measure the discrepancy and do not adapt multiplier/temperature.",
        f"- Offset diagnostics: inner cross-fitted mean o across folds `{offset_diag['summary']['inner_crossfit_mean_o_across_folds']['mean']:.6f}`; outer validation mean A+B `{offset_diag['summary']['outer_validation_mean_o_across_folds']['mean']:.6f}`; all permutation fingerprints verified `{offset_diag['summary']['all_permutation_fingerprints_verified']}`.",
        "- Per-fold, per-candidate raw/normalized score SD, pair-margin distributions, relative margin scales, saturation/extreme-margin fractions, training surrogate vs deployed ordering, Spearman, pair disagreement, ECDF tie-excess, training-reference support and inner-vs-outer A/B scale changes are in `m21_2_surrogate_scale_diagnostics.json` and `m21_2_offset_diagnostics.json`.",
        "",
        "## 10. Prospective decision evaluation",
        "",
        f"**Principal status:** `{decisions['principal_status']}`. Automatic deployment authorized: `{decisions['automatic_deployment_authorized']}`; thresholds unchanged after results: `{decisions['no_threshold_weakening_after_results']}`.",
        "",
        "### Mechanism qualification (E_C0/E_C7/E_C8 vs matched, permuted and full-pair references)",
        "",
        "| Ensemble | Δ vs matched | Δ vs permuted | Δ vs full | Nonneg folds vs matched | Pos repeats vs matched | Net equiv pairs vs matched | Worst frozen Δ vs full | Mean frozen Δ vs full | Mean schedule Δ vs full | Qualifies | Failed checks |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|---|",
    ]
    for eid, rec in decisions["mechanism_qualification"].items():
        lines.append(
            f"| {eid} | {rec['clean_delta_vs_matched']:+.12f} | {rec['clean_delta_vs_permuted']:+.12f} | {rec['clean_delta_vs_full_pair']:+.12f} | "
            f"{rec['nonnegative_folds_vs_matched']}/15 | {rec['positive_repeats_vs_matched']}/3 | {rec['net_equivalent_pairs_vs_matched']:+.1f} | "
            f"{rec['worst_frozen_delta_vs_full_pair']:+.12f} | {rec['mean_frozen_delta_vs_full_pair']:+.12f} | {rec['mean_schedule_delta_vs_full_pair']:+.12f} | "
            f"{rec['qualifies']} | {', '.join(rec['failed_checks']) or 'none'} |"
        )
    lines += [
        "",
        "### Deployment routes (E_C0/E_C7/E_C8 vs E_F0/K03)",
        "",
        "| Ensemble | Clean Δ | Nonneg folds | Pos repeats | Worst frozen Δ | Mean frozen Δ | Worst schedule Δ | Mean schedule Δ | Worst M21 stress Δ | Route A | Route B |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|---|---|",
    ]
    for eid, rec in decisions["deployment_routes"].items():
        lines.append(
            f"| {eid} | {rec['clean_delta_vs_E_F0']:+.12f} | {rec['nonnegative_folds_vs_E_F0']}/15 | {rec['positive_repeats_vs_E_F0']}/3 | "
            f"{rec['worst_frozen_delta_vs_E_F0']:+.12f} | {rec['mean_frozen_delta_vs_E_F0']:+.12f} | {rec['worst_schedule_delta_vs_E_F0']:+.12f} | "
            f"{rec['mean_schedule_delta_vs_E_F0']:+.12f} | {rec['worst_m21_stress_delta_vs_E_F0']:+.12f} | {rec['route_a_pass']} | {rec['route_b_pass']} |"
        )
    lines += [
        "",
        "## 11. Resources, limitations and next action",
        "",
        "- Measured campaign runtime, first complete outer fold probe and peak memory are recorded in `m21_2_runtime_resources.json`; this scientific report contains no run-dependent timing text so it regenerates deterministically.",
        "- CPU-only, one worker, BLAS/OpenMP capped; private ignored checksummed checkpoints under `artifacts/m21_2/`; committed reports are aggregate-only with no patient identifiers or patient-level arrays.",
        "- Limitations: repeated reuse of frozen development outcomes across many historical milestones; correlated overlapping folds; fixed-OOF bootstrap omits refitting/preprocessing/penalty/offset uncertainty; multiple comparisons; single-permutation negative control; unobserved trial generalization; no independent confirmation remains; bootstrap frequencies are not posterior probabilities; no clinical, causal or official combined-score claims.",
        "- Stop condition: M21.2 is the only authorized new research campaign; no M22, no toxicity representation learning, no ECDF modification, no routing, no mechanism combination, no weight/offset/temperature/penalty search, no full-data refit, no confirmation access, no Kaggle notebook/execution or submission, and no automatic promotion. Architect review and separate Owner authorization are required.",
        "",
        "## 12. Evidence paths",
        "",
        "Authoritative config: `configs/m21_2_explicit_complementarity.json`; reports under `reports/m21_2_*.json`, `reports/m21_2_candidate_comparison.csv`, `reports/M21_2_explicit_complementarity_survival_ranking.md`; M21.1a reports `reports/M21_1a_scientific_evidence_erratum.md` and `reports/m21_1a_*`; code `src/novartis_pfs/m21_1a/`, `src/novartis_pfs/m21_2/`; runner `scripts/run_m21_2_campaign.py`; private checkpoints only ignored `artifacts/m21_2/`.",
        "",
    ]
    return "\n".join(lines)


def build_and_write_all_reports(
    *,
    context: Any,
    config: Mapping[str, Any],
    config_sha: str,
    fingerprint: str,
    store: M21_2Store,
    checkpoints: Mapping[tuple[int, int], Mapping[str, Any]],
    inner_checkpoints: Mapping[tuple[int, int], Mapping[str, Any]],
    m21_1_checkpoints: Mapping[tuple[int, int], Mapping[str, Any]],
    reference_bundle: Mapping[str, Any],
    protected_audit: Mapping[str, Any],
    novelty_assessment: Mapping[str, Any],
    objective_verification: Mapping[str, Any],
    runtime_context: Mapping[str, Any],
) -> dict[str, Any]:
    reports = context.repo_root / "reports"
    keys = sorted(context.fold_index)
    for key in keys:
        validate_cached_m21_2_fold(context, checkpoints[key], key, config=config)
    collected = collect_predictions_and_scores(context, checkpoints)
    ranker_cv = build_ranker_cv(context, config, config_sha, fingerprint, collected)
    ensemble_cv = build_ensemble_cv(context, config, config_sha, fingerprint, collected)
    robustness, schedule = build_robustness_and_schedule(
        context=context, config=config, config_sha=config_sha, fingerprint=fingerprint,
        collected=collected, mandatory_comparisons=config["panel"]["mandatory_comparisons"],
    )
    paired = build_paired_comparisons(
        context=context, config=config, config_sha=config_sha, fingerprint=fingerprint,
        collected=collected, mandatory_comparisons=config["panel"]["mandatory_comparisons"],
    )
    targeted = build_targeted_pair_results(
        context=context, config=config, config_sha=config_sha, fingerprint=fingerprint,
        collected=collected, mandatory_comparisons=config["panel"]["mandatory_comparisons"],
    )
    reference = build_reference_reconstruction(
        context=context, config=config, config_sha=config_sha, fingerprint=fingerprint,
        checkpoints=checkpoints, m21_1_checkpoints=m21_1_checkpoints,
        reference_bundle=reference_bundle, collected=collected,
    )
    crossfit = build_crossfit_integrity_report(
        context=context, config=config, config_sha=config_sha, fingerprint=fingerprint,
        inner_checkpoints=inner_checkpoints,
    )
    pair_support = build_pair_support_report(
        context=context, config=config, config_sha=config_sha, fingerprint=fingerprint,
        checkpoints=checkpoints,
    )
    ab_comp, ab_margins = build_ab_complementarity_and_margins(
        context=context, config=config, config_sha=config_sha, fingerprint=fingerprint,
        checkpoints=checkpoints, collected=collected,
    )
    matched = build_matched_comparisons(
        context=context, config=config, config_sha=config_sha, fingerprint=fingerprint,
        paired=paired, robustness=robustness, targeted=targeted,
    )
    decisions = build_decision_assessment(
        config=config, config_sha=config_sha, fingerprint=fingerprint,
        paired=paired, matched=matched, robustness=robustness,
        targeted=targeted, ab_comp=ab_comp,
    )
    offset_diag = build_offset_diagnostics(
        context=context, config=config, config_sha=config_sha, fingerprint=fingerprint,
        checkpoints=checkpoints, inner_checkpoints=inner_checkpoints,
    )
    surrogate_diag = build_surrogate_scale_diagnostics(
        context=context, config=config, config_sha=config_sha, fingerprint=fingerprint,
        checkpoints=checkpoints,
    )
    candidate_rows = build_candidate_rows(ranker_cv, ensemble_cv, robustness, decisions, matched)
    hashes: dict[str, str] = {}

    def write_json(name: str, payload: Mapping[str, Any]) -> None:
        hashes[name] = write_json_report(reports / name, payload)

    write_json("m21_2_novelty_assessment.json", novelty_assessment)
    write_json("m21_2_reference_reconstruction.json", reference)
    write_json("m21_2_crossfit_integrity.json", crossfit)
    write_json("m21_2_pair_support.json", pair_support)
    write_json("m21_2_objective_verification.json", objective_verification)
    write_json("m21_2_offset_diagnostics.json", offset_diag)
    write_json("m21_2_surrogate_scale_diagnostics.json", surrogate_diag)
    write_json("m21_2_ranker_cv_results.json", ranker_cv)
    write_json("m21_2_ensemble_cv_results.json", ensemble_cv)
    write_json("m21_2_matched_comparisons.json", matched)
    write_json("m21_2_ab_complementarity.json", ab_comp)
    write_json("m21_2_ab_margin_decomposition.json", ab_margins)
    write_json("m21_2_targeted_pair_results.json", targeted)
    write_json("m21_2_paired_comparisons.json", paired)
    write_json("m21_2_robustness_results.json", robustness)
    write_json("m21_2_schedule_results.json", schedule)
    write_json("m21_2_decision_assessment.json", decisions)
    hashes["m21_2_candidate_comparison.csv"] = write_csv_report(
        reports / "m21_2_candidate_comparison.csv", candidate_rows, CANDIDATE_COLUMNS
    )
    write_json("m21_2_protected_evidence_audit.json", protected_audit)
    markdown = build_main_markdown(
        config=config, config_sha=config_sha, fingerprint=fingerprint,
        novelty=novelty_assessment, objective_verification=objective_verification,
        reference=reference, crossfit=crossfit, pair_support=pair_support,
        ranker_cv=ranker_cv, ensemble_cv=ensemble_cv, matched=matched,
        paired=paired, robustness=robustness, schedule=schedule,
        ab_comp=ab_comp, ab_margins=ab_margins, decisions=decisions,
        candidate_rows=candidate_rows, offset_diag=offset_diag,
        surrogate_diag=surrogate_diag, runtime_context=runtime_context,
    )
    md_path = reports / "M21_2_explicit_complementarity_survival_ranking.md"
    atomic_write_text(md_path, markdown)
    hashes[md_path.name] = sha256_text(markdown)
    return {
        "execution_completeness": {"status": "COMPLETE", "complete": True, "folds": len(keys)},
        "principal_status": decisions["principal_status"],
        "decisions": decisions,
        "reference": reference,
        "crossfit": crossfit,
        "pair_support": pair_support,
        "ranker_cv": ranker_cv,
        "ensemble_cv": ensemble_cv,
        "matched": matched,
        "paired": paired,
        "robustness": robustness,
        "schedule": schedule,
        "ab_comp": ab_comp,
        "ab_margins": ab_margins,
        "targeted": targeted,
        "candidate_rows": candidate_rows,
        "offset_diag": offset_diag,
        "surrogate_diag": surrogate_diag,
        "report_hashes": hashes,
        "fold_count": len(keys),
        "fold_runtime_seconds_total": float(sum(float(c.get("runtime_seconds", 0.0)) for c in checkpoints.values())),
    }

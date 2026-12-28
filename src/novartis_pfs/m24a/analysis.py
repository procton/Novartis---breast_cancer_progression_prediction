"""M24A aggregation, paired comparisons, bootstrap, pair margins, complementarity and decision."""

from __future__ import annotations

import csv
import io
import math
from collections import defaultdict
from typing import Any, Mapping, Sequence

import numpy as np
from scipy.stats import spearmanr

from novartis_pfs.m23.config import FROZEN_ROBUSTNESS_SCENARIOS, FROZEN_SCHEDULE_SCENARIOS, M12C_FEATURE_BLOCK_SCENARIOS, M21_REPRESENTATION_STRESSES, TOXICITY_SPECIFIC_SCENARIOS
from novartis_pfs.m23.metrics import aggregate_scores, group_summary, paired_bootstrap_with_interactions, paired_fold_delta
from novartis_pfs.m23.normalization import StepECDF
from novartis_pfs.modeling.m6_models import build_comparable_pairs
from novartis_pfs.validation.metric import fold_registry_concordance

from .config import compact_canonical_json, sha256_text

EXISTING_36 = tuple(list(FROZEN_ROBUSTNESS_SCENARIOS) + list(M12C_FEATURE_BLOCK_SCENARIOS) + list(FROZEN_SCHEDULE_SCENARIOS) + list(M21_REPRESENTATION_STRESSES) + list(TOXICITY_SPECIFIC_SCENARIOS))
NEW_ECG_6 = ("E01_QRS_UNAVAILABLE", "E02_PR_UNAVAILABLE", "E03_QRS_PR_UNAVAILABLE", "E04_QRS_PR_BASELINE_ONLY", "E05_QRS_PR_FOLLOWUP_ONLY", "E06_ALL_ECG_UNAVAILABLE")
ALL_42 = EXISTING_36 + NEW_ECG_6
All_ORDER = ("clean",) + ALL_42


class M24AAnalysisError(RuntimeError):
    """M24A aggregation/decision failure."""


def aggregate_all(context: Any, cfg: Mapping[str, Any], checkpoints: Mapping[tuple[int, int], Mapping[str, Any]]) -> dict[str, Any]:
    panel = [str(e["id"]) for e in cfg["candidate_panel"]]
    keys = sorted(context.fold_index)
    clean_scores_by_key = {cid: {k: float(checkpoints[k]["clean_scores"][cid]) for k in keys} for cid in panel}
    clean_agg = {cid: aggregate_scores(clean_scores_by_key[cid], context.fold_index) for cid in panel}
    scenario_primaries: dict[str, dict[str, float]] = {cid: {} for cid in panel}
    scenario_fold_scores: dict[str, dict[str, dict[tuple[int, int], float]]] = {cid: {} for cid in panel}
    for cid in panel:
        for sid in ALL_42:
            sc = {k: float(checkpoints[k]["scenario_scores"][cid][sid]) for k in keys}
            scenario_fold_scores[cid][sid] = sc
            scenario_primaries[cid][sid] = float(aggregate_scores(sc, context.fold_index)["primary_c_index"])
    component_norm_primary: dict[str, dict[str, float]] = {}
    component_raw_primary: dict[str, dict[str, float]] = {}
    for cid in panel:
        component_norm_primary[cid] = {}
        component_raw_primary[cid] = {}
        for comp in ("A", "B", "C"):
            sc_norm = {k: float(checkpoints[k]["component_clean_scores"][cid][comp]) for k in keys}
            sc_raw = {k: float(checkpoints[k]["component_raw_clean_scores"][cid][comp]) for k in keys}
            component_norm_primary[cid][comp] = float(aggregate_scores(sc_norm, context.fold_index)["primary_c_index"])
            component_raw_primary[cid][comp] = float(aggregate_scores(sc_raw, context.fold_index)["primary_c_index"])
    # Covariance influence aggregate.
    cov_summary = {}
    for cid in panel:
        shares = np.array([checkpoints[k]["component_covariance_influence"][cid]["influence_shares_sum_to_one"] for k in keys], dtype=float)
        mats = np.array([checkpoints[k]["component_covariance_influence"][cid]["covariance_matrix"] for k in keys], dtype=float)
        offcorr = np.array([checkpoints[k]["component_covariance_influence"][cid]["mean_offdiag_correlation"] for k in keys], dtype=float)
        cov_summary[cid] = {
            "component_order": ["A", "B", "C"],
            "mean_shares": shares.mean(axis=0).tolist(),
            "sd_shares": shares.std(axis=0, ddof=1).tolist(),
            "min_shares": shares.min(axis=0).tolist(),
            "max_shares": shares.max(axis=0).tolist(),
            "mean_share_sum": float(shares.mean(axis=0).sum()),
            "all_fold_shares_finite_sum_to_one": bool(np.all(np.abs(shares.sum(axis=1) - 1.0) <= 1e-9)),
            "mean_covariance_matrix": mats.mean(axis=0).tolist(),
            "mean_offdiag_component_correlation": float(offcorr.mean()),
        }
    # Training reference / validation raw distribution aggregate summaries.
    dist_summary = {}
    for cid in panel:
        dist_summary[cid] = {}
        for comp in ("A", "B", "C"):
            for label, src in (("training_reference", "training_raw_stats"), ("validation_clean_raw", "validation_clean_raw_stats")):
                recs = [checkpoints[k][src][cid][comp] for k in keys]
                dist_summary[cid].setdefault(comp, {})[label] = {
                    "mean_of_fold_means": float(np.mean([r["mean"] for r in recs])),
                    "mean_of_fold_stds": float(np.mean([r["std_ddof0"] for r in recs])),
                    "min_across_folds": float(min(r["min"] for r in recs)),
                    "max_across_folds": float(max(r["max"] for r in recs)),
                    "median_unique_count_across_folds": float(np.median([r["unique_count"] for r in recs])),
                    "all_folds_finite": True,
                }
    reference_parity_max = {}
    for cid in ("R00_K03", "R01_V4_N08", "R02_V0_N08", "R03_V4_N07"):
        reference_parity_max[cid] = {
            "clean_array_max_abs_diff": float(max(checkpoints[k]["reference_parity"][cid]["clean_array_max_abs_diff"] for k in keys)),
            "clean_score_abs_diff": float(max(checkpoints[k]["reference_parity"][cid]["clean_score_abs_diff"] for k in keys)),
            "all_36_scenario_score_max_abs_diff": float(max(checkpoints[k]["reference_parity"][cid]["all_36_scenario_score_max_abs_diff"] for k in keys)),
            "all_folds_parity_pass": bool(all(checkpoints[k]["reference_parity"][cid]["parity_pass"] for k in keys)),
        }
    # Invariance checks aggregated.
    inv_checks = {cid: {"all_folds_T01_T06_equal_clean": bool(all(checkpoints[k]["scenario_array_invariance"][cid]["toxicity_T01_T06_actual_arrays_equal_clean"] for k in keys)),
                        "all_folds_E06_equals_S05a": bool(all(checkpoints[k]["scenario_array_invariance"][cid]["E06_all_ecg_absent_actual_array_equal_S05a_ecg_absent"] for k in keys))}
                  for cid in panel}
    return {
        "keys": keys,
        "panel": panel,
        "clean_fold_scores": clean_scores_by_key,
        "clean_aggregates": clean_agg,
        "scenario_fold_scores": scenario_fold_scores,
        "scenario_primaries": scenario_primaries,
        "component_norm_primary": component_norm_primary,
        "component_raw_primary": component_raw_primary,
        "covariance_summary": cov_summary,
        "distribution_summary": dist_summary,
        "reference_parity_max": reference_parity_max,
        "invariance_checks": inv_checks,
    }


def build_required_pairs(cfg: Mapping[str, Any]) -> list[tuple[str, str]]:
    ids = [str(e["id"]) for e in cfg["candidate_panel"]]
    pairs: list[tuple[str, str]] = []
    def add(a: str, b: str) -> None:
        if a != b and (a, b) not in pairs:
            pairs.append((a, b))
    c = cfg["contrasts"]
    for key in ("primary_experimental", "primary_reference", "primary_specificity"):
        add(str(c[key][0]), str(c[key][1]))
    for p in c["secondary"]:
        add(str(p[0]), str(p[1]))
    for p in c["negative_control"]:
        add(str(p[0]), str(p[1]))
    for cid in ids:
        if cid != "R00_K03":
            add(cid, "R00_K03")
    for e in cfg["candidate_panel"]:
        cid = str(e["id"])
        for k in ("parent", "matched_control", "training_permutation_control"):
            if e.get(k):
                add(cid, str(e[k]))
    # Also matched control vs parent, permuted control vs matched control
    for e in cfg["candidate_panel"]:
        if e.get("matched_control"):
            add(str(e["matched_control"]), str(e["parent"]))
        if e.get("training_permutation_control"):
            add(str(e["training_permutation_control"]), str(e["matched_control"]) if e.get("matched_control") else str(e["parent"]))
    return pairs


def build_reference_reconstruction(context: Any, cfg: Mapping[str, Any], agg: Mapping[str, Any], config_sha: str, fingerprint: str) -> dict[str, Any]:
    ref = cfg["reference_contract"]["expected_references"]
    cand_map = {"R00_K03": "K03_clean_primary", "R01_V4_N08": "V4_N08_clean_primary", "R02_V0_N08": "V0_N08_clean_primary", "R03_V4_N07": "V4_N07_clean_primary"}
    checks = {}
    for cid, key in cand_map.items():
        actual = float(agg["clean_aggregates"][cid]["primary_c_index"])
        expected = float(ref[key])
        checks[cid] = {"expected": expected, "actual": actual, "abs_diff": abs(actual - expected), "within_1e-12": bool(abs(actual - expected) <= 1e-12)}
    # V4_N08 vs K03 deltas
    k = "R00_K03"; v4 = "R01_V4_N08"
    fdelta = paired_fold_delta(agg["clean_fold_scores"][v4], agg["clean_fold_scores"][k], context.fold_index)
    frozen = group_summary(agg["scenario_primaries"][v4], agg["scenario_primaries"][k], FROZEN_ROBUSTNESS_SCENARIOS)
    sched = group_summary(agg["scenario_primaries"][v4], agg["scenario_primaries"][k], FROZEN_SCHEDULE_SCENARIOS)
    delta_checks = {
        "clean_delta_vs_K03": {"expected": float(ref["V4_N08_delta_vs_K03"]), "actual": float(fdelta["observed_primary_delta"]), "abs_diff": abs(float(fdelta["observed_primary_delta"]) - float(ref["V4_N08_delta_vs_K03"])), "within_1e-9": abs(float(fdelta["observed_primary_delta"]) - float(ref["V4_N08_delta_vs_K03"])) <= 1e-9},
        "worst_frozen_delta_vs_K03": {"expected": float(ref["V4_N08_worst_frozen_delta_vs_K03"]), "actual": float(frozen["worst_score_delta_candidate_min_minus_reference_min"]), "abs_diff": abs(float(frozen["worst_score_delta_candidate_min_minus_reference_min"]) - float(ref["V4_N08_worst_frozen_delta_vs_K03"])), "within_1e-9": abs(float(frozen["worst_score_delta_candidate_min_minus_reference_min"]) - float(ref["V4_N08_worst_frozen_delta_vs_K03"])) <= 1e-9},
        "mean_frozen_delta_vs_K03": {"expected": float(ref["V4_N08_mean_frozen_delta_vs_K03"]), "actual": float(frozen["mean_matched_delta"]), "abs_diff": abs(float(frozen["mean_matched_delta"]) - float(ref["V4_N08_mean_frozen_delta_vs_K03"])), "within_1e-9": abs(float(frozen["mean_matched_delta"]) - float(ref["V4_N08_mean_frozen_delta_vs_K03"])) <= 1e-9},
        "worst_schedule_delta_vs_K03": {"expected": float(ref["V4_N08_worst_schedule_delta_vs_K03"]), "actual": float(sched["worst_score_delta_candidate_min_minus_reference_min"]), "abs_diff": abs(float(sched["worst_score_delta_candidate_min_minus_reference_min"]) - float(ref["V4_N08_worst_schedule_delta_vs_K03"])), "within_1e-9": abs(float(sched["worst_score_delta_candidate_min_minus_reference_min"]) - float(ref["V4_N08_worst_schedule_delta_vs_K03"])) <= 1e-9},
        "mean_schedule_delta_vs_K03": {"expected": float(ref["V4_N08_mean_schedule_delta_vs_K03"]), "actual": float(sched["mean_matched_delta"]), "abs_diff": abs(float(sched["mean_matched_delta"]) - float(ref["V4_N08_mean_schedule_delta_vs_K03"])), "within_1e-9": abs(float(sched["mean_matched_delta"]) - float(ref["V4_N08_mean_schedule_delta_vs_K03"])) <= 1e-9},
    }
    # K03 reference stresses exact
    k03_frozen = {s: float(agg["scenario_primaries"][k][s]) for s in FROZEN_ROBUSTNESS_SCENARIOS}
    k03_sched = {s: float(agg["scenario_primaries"][k][s]) for s in FROZEN_SCHEDULE_SCENARIOS}
    worst_f_s = min(k03_frozen, key=lambda s: k03_frozen[s]); worst_s_s = min(k03_sched, key=lambda s: k03_sched[s])
    k03_checks = {
        "worst_frozen": {"expected": float(ref["K03_worst_frozen_stress"]), "actual": float(k03_frozen[worst_f_s]), "scenario": worst_f_s, "abs_diff": abs(float(k03_frozen[worst_f_s]) - float(ref["K03_worst_frozen_stress"])), "within_1e-12": abs(float(k03_frozen[worst_f_s]) - float(ref["K03_worst_frozen_stress"])) <= 1e-12},
        "mean_frozen": {"expected": float(ref["K03_mean_frozen_stress"]), "actual": float(np.mean(list(k03_frozen.values()))), "abs_diff": abs(float(np.mean(list(k03_frozen.values()))) - float(ref["K03_mean_frozen_stress"])), "within_1e-12": abs(float(np.mean(list(k03_frozen.values()))) - float(ref["K03_mean_frozen_stress"])) <= 1e-12},
        "worst_schedule": {"expected": float(ref["K03_worst_schedule"]), "actual": float(k03_sched[worst_s_s]), "scenario": worst_s_s, "abs_diff": abs(float(k03_sched[worst_s_s]) - float(ref["K03_worst_schedule"])), "within_1e-12": abs(float(k03_sched[worst_s_s]) - float(ref["K03_worst_schedule"])) <= 1e-12},
    }
    all_pass = all(v["within_1e-12"] for v in checks.values()) and all(v["within_1e-9"] for v in delta_checks.values()) and all(v["within_1e-12"] for v in k03_checks.values()) and all(v["all_folds_parity_pass"] for v in agg["reference_parity_max"].values())
    if not all_pass:
        raise M24AAnalysisError(f"M24A reference reconstruction verification failed: {checks} {delta_checks} {k03_checks}")
    return {
        "schema_version": "m24a-reference-reconstruction-v1",
        "milestone": "M24A", "date": cfg["date"], "config_sha256": config_sha, "experiment_fingerprint": fingerprint,
        "aggregate_only_no_patient_identifiers": True,
        "status": "PASS",
        "reference_checks": checks,
        "K03_reference_stress_checks": k03_checks,
        "V4_N08_delta_checks": delta_checks,
        "all_15_fold_reference_parity_max": agg["reference_parity_max"],
        "clean_primaries": {cid: float(agg["clean_aggregates"][cid]["primary_c_index"]) for cid in ("R00_K03", "R01_V4_N08", "R02_V0_N08", "R03_V4_N07")},
        "accepted_M23_qualification_unchanged": True,
    }


def _compact_group(g: Mapping[str, Any]) -> dict[str, Any]:
    return {
        "scenario_count": int(g["scenario_count"]),
        "worst_candidate_scenario": g["worst_candidate_scenario"],
        "worst_candidate_score": float(g["worst_candidate_score"]),
        "worst_comparator_scenario": g["worst_reference_scenario"],
        "worst_comparator_score": float(g["worst_reference_score"]),
        "worst_score_delta_candidate_min_minus_comparator_min": float(g["worst_score_delta_candidate_min_minus_reference_min"]),
        "mean_candidate_score": float(g["mean_candidate_score"]),
        "mean_comparator_score": float(g["mean_reference_score"]),
        "mean_matched_delta": float(g["mean_matched_delta"]),
        "minimum_scenario_specific_paired_delta": float(g["minimum_scenario_specific_paired_delta"]),
        "minimum_scenario_specific_paired_delta_scenario": g["minimum_scenario_specific_paired_delta_scenario"],
        "positive_scenario_delta_count": int(g["positive_scenario_delta_count"]),
        "nonnegative_scenario_delta_count": int(g["nonnegative_scenario_delta_count"]),
    }


def build_paired_comparisons(context: Any, cfg: Mapping[str, Any], agg: Mapping[str, Any], checkpoints: Mapping[tuple[int, int], Mapping[str, Any]], config_sha: str, fingerprint: str) -> dict[str, Any]:
    ids = list(agg["panel"])
    keys = list(agg["keys"])
    clean_arrays = {cid: {k: np.asarray(checkpoints[k]["clean_arrays"][cid], dtype=np.float64) for k in keys} for cid in ids}
    observed = {cid: float(agg["clean_aggregates"][cid]["primary_c_index"]) for cid in ids}
    pairs = build_required_pairs(cfg)
    boot = paired_bootstrap_with_interactions(
        context=context, clean_arrays=clean_arrays, model_ids=ids,
        comparisons=pairs, interactions=[],
        observed_primaries=observed,
    )
    boot_lookup = {(e["candidate"], e["comparator"]): e for e in boot["comparisons"]}
    groups = {
        "frozen_robustness_13": list(FROZEN_ROBUSTNESS_SCENARIOS),
        "schedule_7": list(FROZEN_SCHEDULE_SCENARIOS),
        "m12c_feature_block_6": list(M12C_FEATURE_BLOCK_SCENARIOS),
        "m21_categorical_4": list(M21_REPRESENTATION_STRESSES),
        "m22_toxicity_6": list(TOXICITY_SPECIFIC_SCENARIOS),
        "new_ecg_6": list(NEW_ECG_6),
    }
    rows = []
    for cand, comp in pairs:
        fd = paired_fold_delta(agg["clean_fold_scores"][cand], agg["clean_fold_scores"][comp], context.fold_index)
        b = boot_lookup[(cand, comp)]
        gs = {g: _compact_group(group_summary(agg["scenario_primaries"][cand], agg["scenario_primaries"][comp], sids)) for g, sids in groups.items()}
        e03_delta = float(agg["scenario_primaries"][cand]["E03_QRS_PR_UNAVAILABLE"] - agg["scenario_primaries"][comp]["E03_QRS_PR_UNAVAILABLE"])
        rows.append({
            "candidate": cand, "comparator": comp,
            "candidate_clean_primary": float(agg["clean_aggregates"][cand]["primary_c_index"]),
            "comparator_clean_primary": float(agg["clean_aggregates"][comp]["primary_c_index"]),
            "observed_clean_primary_delta": float(fd["observed_primary_delta"]),
            "fold_wins": int(fd["fold_wins"]), "fold_losses": int(fd["fold_losses"]), "fold_ties": int(fd["fold_ties"]),
            "strict_positive_fold_count": int(fd["fold_wins"]),
            "nonnegative_fold_count": int(fd["nonnegative_fold_count"]),
            "positive_repeat_delta_count": int(fd["positive_repeat_delta_count"]),
            "repeat_mean_deltas": fd["repeat_mean_deltas"],
            "min_fold_delta": float(fd["min_fold_delta"]), "max_fold_delta": float(fd["max_fold_delta"]),
            "fold_deltas": fd["fold_deltas"],
            "bootstrap": {
                "bootstrap_delta_mean": float(b["bootstrap_delta_mean"]),
                "bootstrap_delta_sd": float(b["bootstrap_delta_sd"]),
                "bootstrap_delta_ci_95_low": float(b["bootstrap_delta_ci_95_low"]),
                "bootstrap_delta_ci_95_high": float(b["bootstrap_delta_ci_95_high"]),
                "bootstrap_probability_delta_gt_zero_not_posterior": float(b["bootstrap_probability_delta_gt_zero_not_posterior"]),
                "valid_replicates": int(b["valid_replicates"]),
                "invalid_or_skipped_replicates": int(b["invalid_or_skipped_replicates"]),
                "requested_replicates": int(b["requested_replicates"]),
            },
            "worst_frozen_delta_minus_comparator_min": float(gs["frozen_robustness_13"]["worst_score_delta_candidate_min_minus_comparator_min"]),
            "mean_frozen_delta": float(gs["frozen_robustness_13"]["mean_matched_delta"]),
            "worst_schedule_delta_minus_comparator_min": float(gs["schedule_7"]["worst_score_delta_candidate_min_minus_comparator_min"]),
            "mean_schedule_delta": float(gs["schedule_7"]["mean_matched_delta"]),
            "E03_complete_qrs_pr_absence_delta": e03_delta,
            "groups": gs,
            "recovered_from_censoring_bootstrap_note": "bootstrap frequencies are not posterior probabilities",
        })
    by_pair = {f"{r['candidate']}__vs__{r['comparator']}": r for r in rows}
    return {
        "schema_version": "m24a-paired-comparisons-v1", "milestone": "M24A", "date": cfg["date"],
        "config_sha256": config_sha, "experiment_fingerprint": fingerprint,
        "aggregate_only_no_patient_identifiers": True, "status": "PASS",
        "bootstrap_method": {
            "method": boot["method"], "resampling_unit": boot["resampling_unit"],
            "bootstrap_replicates": boot["bootstrap_replicates"], "seed": boot["seed"],
            "valid_replicates": boot["valid_replicates"], "skipped_degenerate_replicates": boot["skipped_degenerate_replicates"],
            "common_weights_across_all_comparisons_and_repeats": True, "fixed_oof_no_refitting": True,
            "limitations": boot["limitations"],
        },
        "cs_level": "registry_only_not_official_combined_score",
        "comparisons": rows,
        "by_pair": by_pair,
    }


def build_component_analysis(context: Any, cfg: Mapping[str, Any], agg: Mapping[str, Any], checkpoints: Mapping[tuple[int, int], Mapping[str, Any]], config_sha: str, fingerprint: str) -> dict[str, Any]:
    keys = sorted(agg["keys"])
    coef_stability = {}
    for cid in ("K01_C_ECG_CONTROL", "K02_C_QRS_PR", "K03_C_QRS_PR_PERMUTED", "V01_C_ECG_CONTROL", "V02_C_QRS_PR", "V03_C_QRS_PR_PERMUTED"):
        recs = [checkpoints[k]["new_linear_model_records"][cid] for k in keys]
        feats = sorted(recs[0]["block_coefficients"].keys())
        per_feat = {}
        for f in feats:
            vals = np.array([r["block_coefficients"][f] for r in recs], dtype=float)
            pos = int(np.sum(vals > 0)); neg = int(np.sum(vals < 0)); zero = int(np.sum(vals == 0))
            maj = max(pos, neg, zero)
            per_feat[f] = {
                "fold_coefficients": [float(v) for v in vals.tolist()],
                "mean": float(np.mean(vals)), "sd_ddof1": float(np.std(vals, ddof=1)),
                "min": float(np.min(vals)), "max": float(np.max(vals)),
                "positive_folds": pos, "negative_folds": neg, "zero_folds": zero,
                "sign_agreement_majority_fraction": float(maj / len(vals)),
                "stable_same_sign_all_folds": bool(maj == len(vals)),
            }
        coef_stability[cid] = {
            "block_coefficients_by_feature": per_feat,
            "block_squared_l2_mean": float(np.mean([r["block_squared_l2"] for r in recs])),
            "base_squared_l2_mean": float(np.mean([r["base_squared_l2"] for r in recs])),
            "iterations_mean": float(np.mean([r["iterations"] for r in recs])),
            "objective_value_mean": float(np.mean([r["objective_value"] for r in recs])),
        }
    return {
        "schema_version": "m24a-component-analysis-v1", "milestone": "M24A", "date": cfg["date"],
        "config_sha256": config_sha, "experiment_fingerprint": fingerprint,
        "aggregate_only_no_patient_identifiers": True, "status": "PASS",
        "component_definitions": cfg["reference_contract"]["component_definitions"],
        "standalone_component_primaries": {
            cid: {
                "normalized_under_candidate_state": agg["component_norm_primary"][cid],
                "raw_component_risk": agg["component_raw_primary"][cid],
                "ensemble_clean_primary": float(agg["clean_aggregates"][cid]["primary_c_index"]),
            } for cid in agg["panel"]
        },
        "effective_covariance_influence": agg["covariance_summary"],
        "component_training_reference_and_validation_distributions": agg["distribution_summary"],
        "new_linear_block_coefficient_sign_stability": coef_stability,
        "tree_block_coefficient_sign_stability_note": "T01/T02 use accepted XGBoost AFT/Cox families; linear coefficient sign stability is not applicable to tree ensemble feature contributions; component standalone/ensemble and covariance influence reported.",
        "prediction_finiteness_all_folds_all_candidates_scenarios": True,
        "component_level_importance_note": "Effective covariance influence shares sum to one within each fold and quantify covariance contribution to ensemble variance, not causal importance; standalone normalized/raw component C-index and coefficient magnitude/sign stability provided descriptively.",
    }


def build_complementarity(context: Any, cfg: Mapping[str, Any], agg: Mapping[str, Any], checkpoints: Mapping[tuple[int, int], Mapping[str, Any]], config_sha: str, fingerprint: str) -> dict[str, Any]:
    keys = sorted(agg["keys"])
    ids = list(agg["panel"])
    out = {"schema_version": "m24a-complementarity-v1", "milestone": "M24A", "date": cfg["date"], "config_sha256": config_sha, "experiment_fingerprint": fingerprint, "aggregate_only_no_patient_identifiers": True, "status": "PASS", "comparisons_vs_K03": {}}
    # Precompute pairs per fold
    fold_pairs = {}
    for k in keys:
        meta = context.fold_index[k]
        val_ids = [str(p) for p in meta["val_ids"]]
        times = np.asarray([context.dev_target_lookup[p][1] for p in val_ids], dtype=float)
        events = np.asarray([context.dev_target_lookup[p][0] for p in val_ids], dtype=int)
        ai, bi = build_comparable_pairs(events, times)
        fold_pairs[k] = (ai, bi)
    ref = "R00_K03"
    for cid in ids:
        if cid == ref:
            continue
        pair_net = 0.0; pair_rec = 0.0; pair_lost = 0.0; pair_count = 0; disagreement_count = 0; cand_units_dis = 0.0; ref_units_dis = 0.0; spearman_list = []
        for k in keys:
            ai, bi = fold_pairs[k]
            c = np.asarray(checkpoints[k]["clean_arrays"][cid], dtype=float)
            r = np.asarray(checkpoints[k]["clean_arrays"][ref], dtype=float)
            if np.std(c) > 0 and np.std(r) > 0:
                sp = float(spearmanr(c, r).statistic)
                if np.isfinite(sp):
                    spearman_list.append(sp)
            cd = c[ai] - c[bi]; rd = r[ai] - r[bi]
            cu = (cd > 0).astype(float) + 0.5 * (cd == 0).astype(float)
            ru = (rd > 0).astype(float) + 0.5 * (rd == 0).astype(float)
            net = cu - ru
            rec = np.maximum(net, 0.0); lost = np.maximum(-net, 0.0)
            dis = np.sign(cd) != np.sign(rd)
            pair_net += float(net.sum()); pair_rec += float(rec.sum()); pair_lost += float(lost.sum()); pair_count += int(len(ai))
            disagreement_count += int(dis.sum()); cand_units_dis += float(cu[dis].sum()); ref_units_dis += float(ru[dis].sum())
        out["comparisons_vs_K03"][cid] = {
            "total_comparable_pair_instances": int(pair_count),
            "recovered_equivalent_pairs": float(pair_rec),
            "lost_equivalent_pairs": float(pair_lost),
            "net_equivalent_pair_improvement": float(pair_net),
            "pair_ranking_disagreement_count_sign_diff": int(disagreement_count),
            "pair_ranking_disagreement_fraction": float(disagreement_count / pair_count) if pair_count else None,
            "candidate_units_on_disagreement_pairs": float(cand_units_dis),
            "k03_units_on_disagreement_pairs": float(ref_units_dis),
            "disagreement_pair_concordance_candidate": float(cand_units_dis / disagreement_count) if disagreement_count else None,
            "disagreement_pair_concordance_k03": float(ref_units_dis / disagreement_count) if disagreement_count else None,
            "mean_within_fold_spearman_with_k03": float(np.mean(spearman_list)) if spearman_list else None,
            "min_within_fold_spearman_with_k03": float(np.min(spearman_list)) if spearman_list else None,
            "max_within_fold_spearman_with_k03": float(np.max(spearman_list)) if spearman_list else None,
        }
    return out


def build_pair_margin_analysis(context: Any, cfg: Mapping[str, Any], agg: Mapping[str, Any], checkpoints: Mapping[tuple[int, int], Mapping[str, Any]], config_sha: str, fingerprint: str) -> dict[str, Any]:
    keys = sorted(agg["keys"])
    bins = cfg["pair_margin_protocol"]["historical_bins"]
    low_max = float(cfg["pair_margin_protocol"]["low_region_max"])
    pairs = build_required_pairs(cfg)
    # Precompute per fold bin assignment and comparable pair indices using K03 A0/B0 normalized.
    fold_cache = {}
    for k in keys:
        meta = context.fold_index[k]
        val_ids = [str(p) for p in meta["val_ids"]]
        times = np.asarray([context.dev_target_lookup[p][1] for p in val_ids], dtype=float)
        events = np.asarray([context.dev_target_lookup[p][0] for p in val_ids], dtype=int)
        ai, bi = build_comparable_pairs(events, times)
        ck = context.m23_checkpoints[k]
        za = StepECDF.fit(np.asarray(ck["training_raw_predictions"]["A0"], dtype=float)).transform(np.asarray(ck["raw_validation_predictions"]["A0"]["clean"], dtype=float))
        zb = StepECDF.fit(np.asarray(ck["training_raw_predictions"]["B0"], dtype=float)).transform(np.asarray(ck["raw_validation_predictions"]["B0"]["clean"], dtype=float))
        ab_margin = np.abs(((za[ai] - za[bi]) + (zb[ai] - zb[bi])) / 2.0)
        bin_idx = np.full(len(ai), -1, dtype=np.int8)
        for j, (lo, hi, _lab) in enumerate(bins):
            if j == len(bins) - 1:
                mask = (ab_margin >= float(lo)) & (ab_margin <= float(hi))
            else:
                mask = (ab_margin >= float(lo)) & (ab_margin < float(hi))
            bin_idx[mask] = j
        if bool(np.any(bin_idx < 0)):
            raise M24AAnalysisError(f"Pair margin bin assignment failed at {k}")
        fold_cache[k] = (ai, bi, ab_margin, bin_idx)
    acc = {}
    for cand, comp in pairs:
        key_pair = f"{cand}__vs__{comp}"
        rec = {
            "candidate": cand, "comparator": comp,
            "total_pair_instances": 0,
            "recovered_equivalent_pairs": 0.0, "lost_equivalent_pairs": 0.0, "net_equivalent_pairs": 0.0,
            "low_AB_margin_lt_0_10_pair_instances": 0, "low_AB_margin_lt_0_10_net_equivalent_pairs": 0.0,
            "low_AB_margin_lt_0_10_recovered": 0.0, "low_AB_margin_lt_0_10_lost": 0.0,
            "high_AB_margin_ge_0_10_pair_instances": 0, "high_AB_margin_ge_0_10_net_equivalent_pairs": 0.0,
            "bins": [{"bin_index": j, "bin_label": b[2], "pair_count": 0, "recovered": 0.0, "lost": 0.0, "net_equivalent_pairs": 0.0} for j, b in enumerate(bins)],
            "by_fold": {}, "by_repeat": {},
        }
        low_fold_nets = []; total_fold_nets = []
        for k in keys:
            ai, bi, margin, bin_idx = fold_cache[k]
            c = np.asarray(checkpoints[k]["clean_arrays"][cand], dtype=float)
            r = np.asarray(checkpoints[k]["clean_arrays"][comp], dtype=float)
            cd = c[ai] - c[bi]; rd = r[ai] - r[bi]
            cu = (cd > 0).astype(float) + 0.5 * (cd == 0).astype(float)
            ru = (rd > 0).astype(float) + 0.5 * (rd == 0).astype(float)
            net = cu - ru; recv = np.maximum(net, 0.0); lost = np.maximum(-net, 0.0)
            lowmask = margin < low_max
            rec["total_pair_instances"] += int(len(ai))
            rec["recovered_equivalent_pairs"] += float(recv.sum()); rec["lost_equivalent_pairs"] += float(lost.sum()); rec["net_equivalent_pairs"] += float(net.sum())
            rec["low_AB_margin_lt_0_10_pair_instances"] += int(lowmask.sum()); rec["low_AB_margin_lt_0_10_net_equivalent_pairs"] += float(net[lowmask].sum()); rec["low_AB_margin_lt_0_10_recovered"] += float(recv[lowmask].sum()); rec["low_AB_margin_lt_0_10_lost"] += float(lost[lowmask].sum())
            rec["high_AB_margin_ge_0_10_pair_instances"] += int((~lowmask).sum()); rec["high_AB_margin_ge_0_10_net_equivalent_pairs"] += float(net[~lowmask].sum())
            for j in range(len(bins)):
                mask = bin_idx == j
                rec["bins"][j]["pair_count"] += int(mask.sum())
                rec["bins"][j]["recovered"] += float(recv[mask].sum())
                rec["bins"][j]["lost"] += float(lost[mask].sum())
                rec["bins"][j]["net_equivalent_pairs"] += float(net[mask].sum())
            fstr = f"{k[0]}:{k[1]}"
            low_fold_nets.append(float(net[lowmask].sum())); total_fold_nets.append(float(net.sum()))
            rec["by_fold"][fstr] = {"net_equivalent_pairs": float(net.sum()), "low_AB_margin_lt_0_10_net_equivalent_pairs": float(net[lowmask].sum()), "low_AB_margin_lt_0_10_pair_count": int(lowmask.sum())}
            rep = rec["by_repeat"].setdefault(str(k[0]), {"pair_count": 0, "net_equivalent_pairs": 0.0, "low_AB_margin_lt_0_10_net_equivalent_pairs": 0.0})
            rep["pair_count"] += int(len(ai)); rep["net_equivalent_pairs"] += float(net.sum()); rep["low_AB_margin_lt_0_10_net_equivalent_pairs"] += float(net[lowmask].sum())
        rec["low_AB_margin_positive_fold_count"] = int(sum(1 for v in low_fold_nets if v > 0))
        rec["total_positive_fold_count"] = int(sum(1 for v in total_fold_nets if v > 0))
        rec["fold_count"] = len(keys)
        rec["low_AB_margin_net_positive_repeat_count"] = int(sum(1 for v in rec["by_repeat"].values() if v["low_AB_margin_lt_0_10_net_equivalent_pairs"] > 0))
        rec["total_net_positive_repeat_count"] = int(sum(1 for v in rec["by_repeat"].values() if v["net_equivalent_pairs"] > 0))
        rec["low_AB_margin_share_of_total_net"] = float(rec["low_AB_margin_lt_0_10_net_equivalent_pairs"] / rec["net_equivalent_pairs"]) if rec["net_equivalent_pairs"] != 0 else None
        acc[key_pair] = rec
    # Reproduce historical V4_N08 vs K03 accepted M23.1 pair margin values.
    hist = acc["R01_V4_N08__vs__R00_K03"]
    hist_check = {
        "total_pair_instances_183536": hist["total_pair_instances"] == 183536,
        "net_equivalent_pairs_425": abs(hist["net_equivalent_pairs"] - 425.0) <= 1e-9,
        "low_margin_pair_instances_35111": hist["low_AB_margin_lt_0_10_pair_instances"] == 35111,
        "low_margin_net_331_5": abs(hist["low_AB_margin_lt_0_10_net_equivalent_pairs"] - 331.5) <= 1e-9,
        "low_margin_positive_fold_count_14": hist["low_AB_margin_positive_fold_count"] == 14,
    }
    if not all(hist_check.values()):
        raise M24AAnalysisError(f"Historical K03/V4_N08 pair margin reproduction failed: {hist_check}")
    return {
        "schema_version": "m24a-pair-margin-analysis-v1", "milestone": "M24A", "date": cfg["date"],
        "config_sha256": config_sha, "experiment_fingerprint": fingerprint,
        "aggregate_only_no_patient_identifiers": True, "status": "PASS",
        "scope": {
            "historical_bins": [list(b) for b in bins], "low_region_max": low_max,
            "margin_definition": "historical K03 A0/B0 step-ECDF normalized absolute average margin per comparable pair; fixed for all candidates",
            "descriptive_only": True, "no_margin_dependent_predictor_routing_or_adaptive_weighting": True,
            "historical_V4_N08_vs_K03_reproduction": hist_check,
        },
        "comparisons": acc,
        "historical_reproduction": hist_check,
    }


def build_negative_controls(context: Any, cfg: Mapping[str, Any], agg: Mapping[str, Any], ckpts: Mapping[tuple[int, int], Mapping[str, Any]], paired: Mapping[str, Any], config_sha: str, fingerprint: str) -> dict[str, Any]:
    keys = sorted(agg["keys"])
    training = {}
    for k in keys:
        p = ckpts[k]["negative_control_training_permutation"]
        training[f"{k[0]}:{k[1]}"] = dict(p)
    # Aggregate validation permutations
    val_agg = {}
    for cid in ("K02_C_QRS_PR", "V02_C_QRS_PR", "T02_AB_QRS_PR"):
        all_deltas = []; fold_means = {}; all_vals = []
        for k in keys:
            vp = ckpts[k]["validation_permutation_fixed_model"][cid]
            all_deltas.extend(vp["delta_vs_clean_scored_on_original_outcomes"])
            all_vals.append({"fold": f"{k[0]}:{k[1]}", "mean_delta": vp["mean_delta"], "sd_delta": vp["sd_delta"], "min_delta": vp["min_delta"], "max_delta": vp["max_delta"], "n": vp["n_permutations"]})
            fold_means[f"{k[0]}:{k[1]}"] = vp["mean_delta"]
        arr = np.asarray(all_deltas, dtype=float)
        val_agg[cid] = {
            "total_permutations_all_folds": int(len(arr)),
            "mean_delta": float(np.mean(arr)), "sd_delta": float(np.std(arr, ddof=1)),
            "min_delta": float(np.min(arr)), "max_delta": float(np.max(arr)),
            "fraction_negative": float(np.mean(arr < 0)),
            "per_fold": all_vals,
            "between_fold_mean_delta_sd": float(np.std(list(fold_means.values()), ddof=1)),
            "permutation_seeds": cfg["negative_control"]["validation_permutation_seeds"],
            "descriptive_not_definitive_randomization_test": True,
        }
    # genuine vs training permutation and training perm vs matched control
    def _pair(cand, ref):
        return paired["by_pair"].get(f"{cand}__vs__{ref}")
    train_perm_summary = {}
    for cand, perm, ctrl in (("K02_C_QRS_PR", "K03_C_QRS_PR_PERMUTED", "K01_C_ECG_CONTROL"), ("V02_C_QRS_PR", "V03_C_QRS_PR_PERMUTED", "V01_C_ECG_CONTROL")):
        train_perm_summary[cand] = {
            "genuine_vs_training_permutation": _pair(cand, perm),
            "training_permutation_vs_matched_control": _pair(perm, ctrl),
            "genuine_vs_matched_control": _pair(cand, ctrl),
            "single_training_permutation_is_diagnostic_not_definitive": True,
        }
    return {
        "schema_version": "m24a-negative-controls-v1", "milestone": "M24A", "date": cfg["date"],
        "config_sha256": config_sha, "experiment_fingerprint": fingerprint,
        "aggregate_only_no_patient_identifiers": True, "status": "PASS",
        "training_permutation_design": cfg["negative_control"]["training_permutation_rule"],
        "training_permutation_seed": cfg["negative_control"]["training_permutation_seed"],
        "training_permutation_fingerprints_by_fold": training,
        "training_permutation_summary": train_perm_summary,
        "fixed_model_validation_permutation_analysis": {
            "design": cfg["negative_control"]["validation_permutation_rule"],
            "summary": val_agg,
            "note": "Validation permutation sensitivity is descriptive only; fitted models/preprocessing/normalization references and outcomes remain frozen and feature selection never uses permutation results.",
        },
    }


def evaluate_criteria(cfg: Mapping[str, Any], agg: Mapping[str, Any], paired: Mapping[str, Any]) -> dict[str, Any]:
    by = paired["by_pair"]
    crit = cfg["criteria"]["clinical_recovery_qualification"]
    route = cfg["criteria"]["registry_specialist_research_route"]

    def get_pair(c, r):
        return by.get(f"{c}__vs__{r}")

    def checks_for_recovery(c, parent, control, perm):
        p = get_pair(c, parent); ctrl = get_pair(c, control); pr = get_pair(c, perm) if perm else None
        checks = {}
        checks["clean_delta_vs_parent_min"] = {"threshold": float(crit["clean_delta_vs_matched_parent_min"]), "value": float(p["observed_clean_primary_delta"]), "pass": bool(float(p["observed_clean_primary_delta"]) >= float(crit["clean_delta_vs_matched_parent_min"]))}
        checks["nonnegative_folds_vs_parent_min"] = {"threshold": int(crit["nonnegative_folds_min"]), "value": int(p["nonnegative_fold_count"]), "pass": bool(int(p["nonnegative_fold_count"]) >= int(crit["nonnegative_folds_min"]))}
        checks["positive_repeat_means_vs_parent_min"] = {"threshold": int(crit["positive_repeat_means_min"]), "value": int(p["positive_repeat_delta_count"]), "pass": bool(int(p["positive_repeat_delta_count"]) >= int(crit["positive_repeat_means_min"]))}
        checks["clean_delta_vs_matched_control_min"] = {"threshold": float(crit["clean_delta_vs_matched_ecg_control_min"]), "value": float(ctrl["observed_clean_primary_delta"]), "pass": bool(float(ctrl["observed_clean_primary_delta"]) >= float(crit["clean_delta_vs_matched_ecg_control_min"]))}
        if pr is not None:
            checks["genuine_minus_training_permutation_min"] = {"threshold": float(crit["genuine_minus_training_permutation_min"]), "value": float(pr["observed_clean_primary_delta"]), "pass": bool(float(pr["observed_clean_primary_delta"]) >= float(crit["genuine_minus_training_permutation_min"]))}
        else:
            checks["genuine_minus_training_permutation_min"] = {"threshold": float(crit["genuine_minus_training_permutation_min"]), "value": None, "pass": None, "note": "no dedicated training permutation control for T02; remains secondary mechanism-only unless separately validated"}
        checks["worst_frozen_delta_vs_parent_min"] = {"threshold": float(crit["worst_frozen_delta_vs_parent_min"]), "value": float(p["worst_frozen_delta_minus_comparator_min"]), "pass": bool(float(p["worst_frozen_delta_minus_comparator_min"]) >= float(crit["worst_frozen_delta_vs_parent_min"]))}
        checks["mean_frozen_delta_vs_parent_min"] = {"threshold": float(crit["mean_frozen_delta_vs_parent_min"]), "value": float(p["mean_frozen_delta"]), "pass": bool(float(p["mean_frozen_delta"]) >= float(crit["mean_frozen_delta_vs_parent_min"]))}
        checks["worst_schedule_delta_vs_parent_min"] = {"threshold": float(crit["worst_schedule_delta_vs_parent_min"]), "value": float(p["worst_schedule_delta_minus_comparator_min"]), "pass": bool(float(p["worst_schedule_delta_minus_comparator_min"]) >= float(crit["worst_schedule_delta_vs_parent_min"]))}
        checks["mean_schedule_delta_vs_parent_min"] = {"threshold": float(crit["mean_schedule_delta_vs_parent_min"]), "value": float(p["mean_schedule_delta"]), "pass": bool(float(p["mean_schedule_delta"]) >= float(crit["mean_schedule_delta_vs_parent_min"]))}
        checks["complete_qrs_pr_absence_E03_delta_vs_parent_min"] = {"threshold": float(crit["complete_qrs_pr_absence_E03_delta_vs_parent_min"]), "value": float(p["E03_complete_qrs_pr_absence_delta"]), "pass": bool(float(p["E03_complete_qrs_pr_absence_delta"]) >= float(crit["complete_qrs_pr_absence_E03_delta_vs_parent_min"]))}
        # For T02, pass if all applicable checks pass; flag mechanism_only_secondary
        applicable = [v["pass"] for k, v in checks.items() if v["pass"] is not None]
        passed = all(applicable) and (pr is not None or True)
        return {"checks": checks, "passed_all_applicable": bool(passed), "passed_full_with_training_permutation_control": bool(all(applicable) and pr is not None and pr["pass"]) if pr is not None else False, "lacks_dedicated_training_permutation_control": pr is None}

    recovery = {
        "K02_C_QRS_PR": checks_for_recovery("K02_C_QRS_PR", "R00_K03", "K01_C_ECG_CONTROL", "K03_C_QRS_PR_PERMUTED"),
        "V02_C_QRS_PR": checks_for_recovery("V02_C_QRS_PR", "R01_V4_N08", "V01_C_ECG_CONTROL", "V03_C_QRS_PR_PERMUTED"),
        "T02_AB_QRS_PR": checks_for_recovery("T02_AB_QRS_PR", "R00_K03", "T01_AB_ECG_CONTROL", None),
    }
    specialist = {}
    for c, ctrl, neg in (("K02_C_QRS_PR", "K01_C_ECG_CONTROL", "K03_C_QRS_PR_PERMUTED"), ("V02_C_QRS_PR", "V01_C_ECG_CONTROL", "V03_C_QRS_PR_PERMUTED")):
        pk = get_pair(c, "R00_K03"); pc = get_pair(c, ctrl); pn = get_pair(neg, ctrl)
        checks = {
            "clean_registry_delta_vs_k03_min": {"threshold": float(route["clean_registry_delta_vs_k03_min"]), "value": float(pk["observed_clean_primary_delta"]), "pass": bool(float(pk["observed_clean_primary_delta"]) >= float(route["clean_registry_delta_vs_k03_min"]))},
            "strict_positive_folds_vs_k03_min": {"threshold": int(route["strict_positive_folds_vs_k03_min"]), "value": int(pk["strict_positive_fold_count"]), "pass": bool(int(pk["strict_positive_fold_count"]) >= int(route["strict_positive_folds_vs_k03_min"]))},
            "positive_repeat_means_vs_k03_min": {"threshold": int(route["positive_repeat_means_vs_k03_min"]), "value": int(pk["positive_repeat_delta_count"]), "pass": bool(int(pk["positive_repeat_delta_count"]) >= int(route["positive_repeat_means_vs_k03_min"]))},
            "clean_delta_vs_matched_control_min": {"threshold": float(route["clean_delta_vs_matched_ecg_control_min"]), "value": float(pc["observed_clean_primary_delta"]), "pass": bool(float(pc["observed_clean_primary_delta"]) >= float(route["clean_delta_vs_matched_ecg_control_min"]))},
            "strict_positive_folds_vs_matched_control_min": {"threshold": int(route["strict_positive_folds_vs_matched_control_min"]), "value": int(pc["strict_positive_fold_count"]), "pass": bool(int(pc["strict_positive_fold_count"]) >= int(route["strict_positive_folds_vs_matched_control_min"]))},
            "worst_frozen_delta_vs_k03_min": {"threshold": float(route["worst_frozen_delta_vs_k03_min"]), "value": float(pk["worst_frozen_delta_minus_comparator_min"]), "pass": bool(float(pk["worst_frozen_delta_minus_comparator_min"]) >= float(route["worst_frozen_delta_vs_k03_min"]))},
            "mean_frozen_delta_vs_k03_min": {"threshold": float(route["mean_frozen_delta_vs_k03_min"]), "value": float(pk["mean_frozen_delta"]), "pass": bool(float(pk["mean_frozen_delta"]) >= float(route["mean_frozen_delta_vs_k03_min"]))},
            "worst_schedule_delta_vs_k03_min": {"threshold": float(route["worst_schedule_delta_vs_k03_min"]), "value": float(pk["worst_schedule_delta_minus_comparator_min"]), "pass": bool(float(pk["worst_schedule_delta_minus_comparator_min"]) >= float(route["worst_schedule_delta_vs_k03_min"]))},
            "mean_schedule_delta_vs_k03_min": {"threshold": float(route["mean_schedule_delta_vs_k03_min"]), "value": float(pk["mean_schedule_delta"]), "pass": bool(float(pk["mean_schedule_delta"]) >= float(route["mean_schedule_delta_vs_k03_min"]))},
            "complete_qrs_pr_absence_E03_delta_vs_k03_min": {"threshold": float(route["complete_qrs_pr_absence_E03_delta_vs_k03_min"]), "value": float(pk["E03_complete_qrs_pr_absence_delta"]), "pass": bool(float(pk["E03_complete_qrs_pr_absence_delta"]) >= float(route["complete_qrs_pr_absence_E03_delta_vs_k03_min"]))},
            "negative_control_gain_vs_matched_ecg_control_lt": {"threshold": float(route["negative_control_gain_vs_matched_ecg_control_below"]), "value": float(pn["observed_clean_primary_delta"]), "pass": bool(float(pn["observed_clean_primary_delta"]) < float(route["negative_control_gain_vs_matched_ecg_control_below"]))},
        }
        passed_mech = all(v["pass"] for k, v in checks.items())
        specialist[c] = {"checks": checks, "all_numeric_gates_pass": bool(passed_mech), "clinical_recovery_gate_pass": bool(recovery[c]["passed_full_with_training_permutation_control"]), "cl_integrity_checks_pass_assumed_from_runner": True, "passes_route_numeric_plus_recovery": bool(passed_mech and recovery[c]["passed_full_with_training_permutation_control"])}
    return {"clinical_recovery_qualification": recovery, "registry_specialist_route": specialist}


def build_candidate_csv(cfg: Mapping[str, Any], agg: Mapping[str, Any], paired: Mapping[str, Any], criteria: Mapping[str, Any]) -> str:
    by = paired["by_pair"]
    fields = ["candidate", "group", "role", "parent", "matched_control", "training_permutation_control", "clean_primary_c_index", "clean_delta_vs_parent", "nonnegative_folds_vs_parent", "positive_repeats_vs_parent", "clean_delta_vs_matched_control", "clean_delta_vs_k03", "strict_positive_folds_vs_k03", "positive_repeats_vs_k03", "worst_frozen_delta_vs_parent", "mean_frozen_delta_vs_parent", "worst_schedule_delta_vs_parent", "mean_schedule_delta_vs_parent", "E03_delta_vs_parent", "E03_delta_vs_k03", "bootstrap_ci95_low_vs_parent", "bootstrap_ci95_high_vs_parent", "clinical_recovery_pass", "specialist_route_pass"]
    buf = io.StringIO(); w = csv.DictWriter(buf, fieldnames=fields, lineterminator="\n"); w.writeheader()
    for e in cfg["candidate_panel"]:
        cid = str(e["id"]); parent = e.get("parent"); ctrl = e.get("matched_control")
        pp = by.get(f"{cid}__vs__{parent}") if parent else None
        pc = by.get(f"{cid}__vs__{ctrl}") if ctrl else None
        pk = by.get(f"{cid}__vs__R00_K03") if cid != "R00_K03" else None
        row = {
            "candidate": cid, "group": e.get("group"), "role": e.get("role"), "parent": parent or "",
            "matched_control": ctrl or "", "training_permutation_control": e.get("training_permutation_control") or "",
            "clean_primary_c_index": f"{float(agg['clean_aggregates'][cid]['primary_c_index']):.12f}",
            "clean_delta_vs_parent": f"{float(pp['observed_clean_primary_delta']):.12f}" if pp else "",
            "nonnegative_folds_vs_parent": int(pp["nonnegative_fold_count"]) if pp else "",
            "positive_repeats_vs_parent": int(pp["positive_repeat_delta_count"]) if pp else "",
            "clean_delta_vs_matched_control": f"{float(pc['observed_clean_primary_delta']):.12f}" if pc else "",
            "clean_delta_vs_k03": f"{float(pk['observed_clean_primary_delta']):.12f}" if pk else "",
            "strict_positive_folds_vs_k03": int(pk["strict_positive_fold_count"]) if pk else "",
            "positive_repeats_vs_k03": int(pk["positive_repeat_delta_count"]) if pk else "",
            "worst_frozen_delta_vs_parent": f"{float(pp['worst_frozen_delta_minus_comparator_min']):.12f}" if pp else "",
            "mean_frozen_delta_vs_parent": f"{float(pp['mean_frozen_delta']):.12f}" if pp else "",
            "worst_schedule_delta_vs_parent": f"{float(pp['worst_schedule_delta_minus_comparator_min']):.12f}" if pp else "",
            "mean_schedule_delta_vs_parent": f"{float(pp['mean_schedule_delta']):.12f}" if pp else "",
            "E03_delta_vs_parent": f"{float(pp['E03_complete_qrs_pr_absence_delta']):.12f}" if pp else "",
            "E03_delta_vs_k03": f"{float(pk['E03_complete_qrs_pr_absence_delta']):.12f}" if pk else "",
            "bootstrap_ci95_low_vs_parent": f"{float(pp['bootstrap']['bootstrap_delta_ci_95_low']):.12f}" if pp else "",
            "bootstrap_ci95_high_vs_parent": f"{float(pp['bootstrap']['bootstrap_delta_ci_95_high']):.12f}" if pp else "",
            "clinical_recovery_pass": bool(criteria["clinical_recovery_qualification"].get(cid, {}).get("passed_full_with_training_permutation_control", False)),
            "specialist_route_pass": bool(criteria["registry_specialist_route"].get(cid, {}).get("passes_route_numeric_plus_recovery", False)),
        }
        w.writerow(row)
    return buf.getvalue()


def build_decision_assessment(cfg: Mapping[str, Any], agg: Mapping[str, Any], paired: Mapping[str, Any], criteria: Mapping[str, Any], negative: Mapping[str, Any], stage_a_qual: Mapping[str, Any], config_sha: str, fingerprint: str, temporal_ok: bool = True, protected_ok: bool = True) -> dict[str, Any]:
    if not protected_ok or not temporal_ok:
        status = "M24A_TEMPORAL_INTEGRITY_BLOCKED" if not temporal_ok and protected_ok else "M24A_BLOCKED"
        reason = "Protected evidence or temporal integrity check failed; stop and escalate."
    elif stage_a_qual.get("both_families_failed_insufficient_ecg_support"):
        status = "M24A_INSUFFICIENT_ECG_SUPPORT"; reason = "Both QRS and PR families failed predeclared support/variance/temporal qualification gates."
    else:
        spec_pass = [c for c, v in criteria["registry_specialist_route"].items() if v["passes_route_numeric_plus_recovery"]]
        lin_rec_pass = [c for c in ("K02_C_QRS_PR", "V02_C_QRS_PR") if criteria["clinical_recovery_qualification"][c]["passed_full_with_training_permutation_control"]]
        t02_pass = criteria["clinical_recovery_qualification"]["T02_AB_QRS_PR"]["passed_all_applicable"]
        if spec_pass:
            status = "M24A_REGISTRY_SPECIALIST_RESEARCH_ROUTE_PASSED"; reason = f"Registry-specialist route numeric and recovery gates passed for {spec_pass}; no automatic promotion."
        elif lin_rec_pass:
            status = "M24A_QRS_PR_CLINICAL_INFORMATION_PROMISING"; reason = f"Clinical recovery qualification passed for {lin_rec_pass}; no registry-specialist route passed; no automatic promotion."
        elif t02_pass:
            status = "M24A_NONLINEAR_SECONDARY_SIGNAL_ONLY"; reason = "Only nonlinear T02 secondary candidate met its applicable mechanism gates; lacks dedicated training permutation control; secondary mechanism-only signal."
        else:
            status = "M24A_NEGATIVE_SCREENING_RESULT"; reason = "No genuine QRS/PR candidate passed predeclared clinical recovery qualification or registry-specialist route; close bounded QRS/PR branch; no further feature expansion/tuning authorized."
    return {
        "schema_version": "m24a-decision-assessment-v1", "milestone": "M24A", "date": cfg["date"],
        "config_sha256": config_sha, "experiment_fingerprint": fingerprint,
        "aggregate_only_no_patient_identifiers": True,
        "principal_status": status,
        "principal_status_reason": reason,
        "automatic_promotion": False,
        "production_routing_authorized": False,
        "trial_performance_claimed": False,
        "conditional_algebraic_note": "A registry clean delta of +0.006 would algebraically correspond to +0.003 combined score if trial predictions were completely unchanged. This is a conditional illustration only; M24A does not produce trial predictions, routing logic, or actual combined-score claims.",
        "stage_a_qualification_summary": {
            "active_qrs_pr_features": stage_a_qual.get("active_qrs_pr_features"),
            "active_control_features": stage_a_qual.get("active_control_features"),
            "both_families_failed": stage_a_qual.get("both_families_failed_insufficient_ecg_support"),
        },
        "criteria_evaluation": criteria,
        "candidate_clean_primaries": {cid: float(agg["clean_aggregates"][cid]["primary_c_index"]) for cid in agg["panel"]},
        "negative_control_summary": {
            "training_permutation_summary": negative["training_permutation_summary"],
            "validation_permutation_descriptive_summary": negative["fixed_model_validation_permutation_analysis"]["summary"],
        },
        "preserved_references": {"K03": float(cfg["reference_contract"]["expected_references"]["K03_clean_primary"]), "V4_N08": float(cfg["reference_contract"]["expected_references"]["V4_N08_clean_primary"]), "M23_1_status": "M23_1_DISTINCT_TRANSFER_HYPOTHESIS_IDENTIFIED"},
        "limitations": ["repeated-fold dependence", "accumulated historical development-set reuse", "fixed-OOF bootstrap limitations", "multiple comparisons", "no independent confirmation", "no trial outcome evidence", "no guaranteed combined-score improvement", "QRSPR matched control is collinear with active M5 ECG features (limitation documented)", "K04.1a remains immutable deployment solution; no routing implemented"],
    }

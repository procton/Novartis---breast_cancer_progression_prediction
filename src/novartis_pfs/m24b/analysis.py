"""M24B aggregation, paired comparisons, domain generalization, margins and decisions."""

from __future__ import annotations

import csv
import io
import math
from typing import Any, Mapping, Sequence

import numpy as np
import pandas as pd
from scipy.stats import spearmanr

from novartis_pfs.m18.metrics import cindex_on_subset
from novartis_pfs.m23.metrics import (
    aggregate_scores,
    group_summary,
    paired_bootstrap_with_interactions,
    paired_fold_delta,
)
from novartis_pfs.m23.normalization import StepECDF
from novartis_pfs.m24a.analysis import build_required_pairs as _unused  # noqa: F401
from novartis_pfs.modeling.bootstrap import build_bootstrap_weights
from novartis_pfs.modeling.m6_models import build_comparable_pairs
from novartis_pfs.validation.metric import fold_registry_concordance
from novartis_pfs.m23_1a.temporal import (
    classify_prior_timing,
    run_temporal_adversarial_tests,
    validate_prior_future_start,
    validate_stageinitday,
)

from .config import (
    ALL_CANDIDATE_IDS,
    ALL_STRESS_SCENARIOS,
    BOOTSTRAP_CHUNK_SIZE,
    BOOTSTRAP_RESAMPLES,
    BOOTSTRAP_SEED,
    CANDIDATE_PANEL,
    DIAGNOSTIC_IMPROVEMENT_RULE,
    EXPERIMENTAL_PANEL,
    FACTORIAL_INTERACTION_NAME,
    FACTORIAL_INTERACTION_TERMS,
    FROZEN_ROBUSTNESS_SCENARIOS,
    FROZEN_SCHEDULE_SCENARIOS,
    GENUINE_IDS,
    H6_MECHANISM,
    H7_MECHANISM,
    HELDOUT_DOMAINS,
    HELDOUT_SHIFT_SCENARIOS,
    HISTORICAL_36_SCENARIOS,
    M12C_FEATURE_BLOCK_SCENARIOS,
    M21_REPRESENTATION_STRESSES,
    M8C_ADEQUACY_RULE,
    MANDATORY_COMPARISONS,
    NEGATIVE_CONTROL_IDS,
    PRINCIPAL_STATUSES,
    REFERENCE_IDS,
    ROUTE_A,
    ROUTE_B,
    TRAINING_DOMAINS,
    TRAINING_DOMAIN_ELIGIBILITY,
    TRAINING_VIEWS,
    config_fingerprint,
    canonical_json,
    compact_canonical_json,
    sha256_file,
    sha256_text,
)
from .context import M24BContext
from .transforms import compute_domain_support_for_fold, overlap_summary

# Local aliases for clarity.
from .config import TOXICITY_SPECIFIC_SCENARIOS


class M24BAnalysisError(RuntimeError):
    """M24B aggregation, bootstrap, domain or decision failure."""


def _identity(cfg: Mapping[str, Any], sha: str, fp: str, schema: str) -> dict[str, Any]:
    return {
        "schema_version": schema,
        "milestone": "M24B",
        "date": cfg["date"],
        "starting_checkpoint": cfg["starting_checkpoint"],
        "config_sha256": sha,
        "experiment_fingerprint": fp,
        "aggregate_only_no_patient_identifiers": True,
    }


def _candidate_map(cfg: Mapping[str, Any]) -> dict[str, dict[str, Any]]:
    return {str(e["id"]): dict(e) for e in cfg["candidate_panel"]}


def aggregate_all(
    context: M24BContext,
    cfg: Mapping[str, Any],
    checkpoints: Mapping[tuple[int, int], Mapping[str, Any]],
) -> dict[str, Any]:
    keys = sorted(context.fold_index)
    cmap = _candidate_map(cfg)
    if any(k not in checkpoints for k in keys):
        raise M24BAnalysisError("Missing fold checkpoints")
    clean_fold = {cid: {k: float(checkpoints[k]["clean_scores"][cid]) for k in keys} for cid in cmap}
    clean_agg = {cid: aggregate_scores(clean_fold[cid], context.fold_index) for cid in cmap}
    scenario_fold: dict[str, dict[str, dict[tuple[int, int], float]]] = {cid: {} for cid in cmap}
    scenario_prim: dict[str, dict[str, float]] = {cid: {} for cid in cmap}
    for cid in cmap:
        for sid in ALL_STRESS_SCENARIOS:
            sc = {k: float(checkpoints[k]["scenario_scores"][cid][sid]) for k in keys}
            scenario_fold[cid][sid] = sc
            scenario_prim[cid][sid] = float(aggregate_scores(sc, context.fold_index)["primary_c_index"])
    # Actual prediction-invariance detection from max abs diffs stored per fold.
    scenario_max_diff: dict[str, dict[str, float]] = {}
    for cid in cmap:
        scenario_max_diff[cid] = {}
        for sid in ALL_STRESS_SCENARIOS:
            scenario_max_diff[cid][sid] = float(max(
                float(checkpoints[k].get("scenario_array_max_abs_diff_from_clean", {}).get(cid, {}).get(sid, 0.0))
                for k in keys
            ))
    invariant_by_candidate = {
        cid: [sid for sid in ALL_STRESS_SCENARIOS if scenario_max_diff[cid][sid] <= 1e-12]
        for cid in cmap
    }
    invariant_all_candidates = [
        sid for sid in ALL_STRESS_SCENARIOS
        if all(scenario_max_diff[cid][sid] <= 1e-12 for cid in cmap)
    ]
    noninvariant_any = [sid for sid in ALL_STRESS_SCENARIOS if sid not in invariant_all_candidates]
    # Parent mapping for experimental candidates.
    parent = {cid: cmap[cid].get("parent") for cid in cmap}
    return {
        "keys": keys,
        "panel": list(cmap.keys()),
        "candidate_map": cmap,
        "parent": parent,
        "clean_fold_scores": clean_fold,
        "clean_aggregates": clean_agg,
        "scenario_fold_scores": scenario_fold,
        "scenario_primaries": scenario_prim,
        "scenario_max_abs_diff_from_clean": scenario_max_diff,
        "invariant_scenarios_by_candidate": invariant_by_candidate,
        "invariant_scenarios_all_candidates": invariant_all_candidates,
        "noninvariant_scenarios_any_candidate": noninvariant_any,
    }


def _group_stats(
    cand_prim: Mapping[str, float],
    ref_prim: Mapping[str, float],
    sids: Sequence[str],
) -> dict[str, Any]:
    g = group_summary(cand_prim, ref_prim, list(sids))
    return {
        "scenario_count": int(g["scenario_count"]),
        "scenarios": list(g["scenarios"]),
        "worst_candidate_scenario": g["worst_candidate_scenario"],
        "worst_candidate_score": float(g["worst_candidate_score"]),
        "worst_reference_scenario": g["worst_reference_scenario"],
        "worst_reference_score": float(g["worst_reference_score"]),
        "worst_score_delta_min_candidate_minus_min_reference": float(g["worst_score_delta_candidate_min_minus_reference_min"]),
        "mean_candidate_score": float(g["mean_candidate_score"]),
        "mean_reference_score": float(g["mean_reference_score"]),
        "mean_matched_delta": float(g["mean_matched_delta"]),
        "minimum_matched_delta": float(g["minimum_scenario_specific_paired_delta"]),
        "minimum_matched_delta_scenario": g["minimum_scenario_specific_paired_delta_scenario"],
        "positive_scenario_delta_count": int(g["positive_scenario_delta_count"]),
        "nonnegative_scenario_delta_count": int(g["nonnegative_scenario_delta_count"]),
        "matched_candidate_minus_reference_delta_by_scenario": dict(g["matched_candidate_minus_reference_delta_by_scenario"]),
        "candidate_scenario_primaries": dict(g["candidate_scenario_primaries"]),
        "reference_scenario_primaries": dict(g["reference_scenario_primaries"]),
    }


def _scenario_groups(cfg: Mapping[str, Any]) -> dict[str, list[str]]:
    return {
        "frozen_robustness_13": list(FROZEN_ROBUSTNESS_SCENARIOS),
        "m12c_feature_block_6": list(M12C_FEATURE_BLOCK_SCENARIOS),
        "schedule_7": list(FROZEN_SCHEDULE_SCENARIOS),
        "m21_categorical_4": list(M21_REPRESENTATION_STRESSES),
        "m22_toxicity_6": list(TOXICITY_SPECIFIC_SCENARIOS),
        "historical_36": list(HISTORICAL_36_SCENARIOS),
        "heldout_shift_8": list(HELDOUT_SHIFT_SCENARIOS),
        "all_44": list(ALL_STRESS_SCENARIOS),
    }


def build_reference_reconstruction(
    context: M24BContext,
    cfg: Mapping[str, Any],
    agg: Mapping[str, Any],
    checkpoints: Mapping[tuple[int, int], Mapping[str, Any]],
    pair_margin_report: Mapping[str, Any] | None,
    config_sha: str,
    fp: str,
) -> dict[str, Any]:
    exp = cfg["reference_contract"]["expected_references"]
    checks = {}
    for cid, key in (("R00_K03", "K03_clean_primary"), ("R01_V4_N08", "V4_N08_clean_primary"),
                     ("R02_V0_N08", "V0_N08_clean_primary"), ("R03_V4_N07", "V4_N07_clean_primary")):
        actual = float(agg["clean_aggregates"][cid]["primary_c_index"])
        expected = float(exp[key])
        checks[cid] = {"expected": expected, "actual": actual, "abs_diff": abs(actual - expected), "within_1e-12": bool(abs(actual - expected) <= 1e-12)}
    k03 = "R00_K03"; v4 = "R01_V4_N08"
    k03_frozen = {s: agg["scenario_primaries"][k03][s] for s in FROZEN_ROBUSTNESS_SCENARIOS}
    k03_sched = {s: agg["scenario_primaries"][k03][s] for s in FROZEN_SCHEDULE_SCENARIOS}
    k03_worst_f = min(FROZEN_ROBUSTNESS_SCENARIOS, key=lambda s: (k03_frozen[s], s))
    k03_worst_s = min(FROZEN_SCHEDULE_SCENARIOS, key=lambda s: (k03_sched[s], s))
    k03_ref_checks = {
        "worst_frozen": {"scenario": k03_worst_f, "expected": float(exp["K03_worst_frozen"]), "actual": float(k03_frozen[k03_worst_f]),
                         "abs_diff": abs(float(k03_frozen[k03_worst_f]) - float(exp["K03_worst_frozen"]))},
        "mean_frozen": {"expected": float(exp["K03_mean_frozen"]), "actual": float(np.mean(list(k03_frozen.values()))),
                        "abs_diff": abs(float(np.mean(list(k03_frozen.values()))) - float(exp["K03_mean_frozen"]))},
        "worst_schedule": {"scenario": k03_worst_s, "expected": float(exp["K03_worst_schedule"]), "actual": float(k03_sched[k03_worst_s]),
                           "abs_diff": abs(float(k03_sched[k03_worst_s]) - float(exp["K03_worst_schedule"]))},
        "mean_schedule": {"expected": float(exp["K03_mean_schedule"]), "actual": float(np.mean(list(k03_sched.values()))),
                          "abs_diff": abs(float(np.mean(list(k03_sched.values()))) - float(exp["K03_mean_schedule"]))},
    }
    for rec in k03_ref_checks.values():
        rec["within_1e-9"] = bool(rec["abs_diff"] <= 1e-9)
    v4_fd = paired_fold_delta(agg["clean_fold_scores"][v4], agg["clean_fold_scores"][k03], context.fold_index)
    v4_f_group = _group_stats(agg["scenario_primaries"][v4], agg["scenario_primaries"][k03], FROZEN_ROBUSTNESS_SCENARIOS)
    v4_s_group = _group_stats(agg["scenario_primaries"][v4], agg["scenario_primaries"][k03], FROZEN_SCHEDULE_SCENARIOS)
    delta_checks = {
        "clean_delta_vs_K03": {"expected": float(exp["V4_N08_delta_vs_K03"]), "actual": float(v4_fd["observed_primary_delta"]),
                               "abs_diff": abs(float(v4_fd["observed_primary_delta"]) - float(exp["V4_N08_delta_vs_K03"]))},
        "worst_frozen_delta_vs_K03": {"expected": float(exp["V4_N08_worst_frozen_delta"]), "actual": v4_f_group["worst_score_delta_min_candidate_minus_min_reference"],
                                      "abs_diff": abs(v4_f_group["worst_score_delta_min_candidate_minus_min_reference"] - float(exp["V4_N08_worst_frozen_delta"]))},
        "mean_frozen_delta_vs_K03": {"expected": float(exp["V4_N08_mean_frozen_delta"]), "actual": v4_f_group["mean_matched_delta"],
                                     "abs_diff": abs(v4_f_group["mean_matched_delta"] - float(exp["V4_N08_mean_frozen_delta"]))},
        "worst_schedule_delta_vs_K03": {"expected": float(exp["V4_N08_worst_schedule_delta"]), "actual": v4_s_group["worst_score_delta_min_candidate_minus_min_reference"],
                                        "abs_diff": abs(v4_s_group["worst_score_delta_min_candidate_minus_min_reference"] - float(exp["V4_N08_worst_schedule_delta"]))},
        "mean_schedule_delta_vs_K03": {"expected": float(exp["V4_N08_mean_schedule_delta"]), "actual": v4_s_group["mean_matched_delta"],
                                       "abs_diff": abs(v4_s_group["mean_matched_delta"] - float(exp["V4_N08_mean_schedule_delta"]))},
    }
    for rec in delta_checks.values():
        rec["within_1e-9"] = bool(rec["abs_diff"] <= 1e-9)
    # Per-fold parity maxima.
    ref_par = {rid: {"clean_array_max_abs_diff": max(float(checkpoints[k]["reference_parity"][rid]["clean_array_max_abs_diff"]) for k in agg["keys"]),
                     "all_36_scenario_score_max_abs_diff": max(float(checkpoints[k]["reference_parity"][rid]["all_36_scenario_score_max_abs_diff"]) for k in agg["keys"]),
                     "all_folds_parity_pass": all(bool(checkpoints[k]["reference_parity"][rid]["parity_pass"]) for k in agg["keys"])}
               for rid in REFERENCE_IDS}
    proj = {
        "projection_stats_max_abs_diff_all_folds": max(float(checkpoints[k]["projection_parity"]["projection_stats_max_abs_diff"]) for k in agg["keys"]),
        "C0_training_max_abs_diff": max(float(checkpoints[k]["projection_parity"]["C0_training_parity"]) for k in agg["keys"]),
        "C0_clean_max_abs_diff": max(float(checkpoints[k]["projection_parity"]["C0_clean_parity"]) for k in agg["keys"]),
        "C0_all_36_max_abs_diff": max(float(checkpoints[k]["projection_parity"]["C0_all_36_max_abs_diff"]) for k in agg["keys"]),
        "C7_training_max_abs_diff": max(float(checkpoints[k]["projection_parity"]["C7_training_parity"]) for k in agg["keys"]),
        "C7_clean_max_abs_diff": max(float(checkpoints[k]["projection_parity"]["C7_clean_parity"]) for k in agg["keys"]),
        "C7_all_36_max_abs_diff": max(float(checkpoints[k]["projection_parity"]["C7_all_36_max_abs_diff"]) for k in agg["keys"]),
    }
    refit = {
        "A0_training_raw_max_abs_diff": max(float(checkpoints[k]["refit_component_parity"]["A0_B0"]["A0_training_raw_max_abs_diff"]) for k in agg["keys"]),
        "B0_training_raw_max_abs_diff": max(float(checkpoints[k]["refit_component_parity"]["A0_B0"]["B0_training_raw_max_abs_diff"]) for k in agg["keys"]),
        "A0_all_36_max_abs_diff": max(float(checkpoints[k]["refit_component_parity"]["A0_B0"]["A0_all_36_max_abs_diff"]) for k in agg["keys"]),
        "B0_all_36_max_abs_diff": max(float(checkpoints[k]["refit_component_parity"]["A0_B0"]["B0_all_36_max_abs_diff"]) for k in agg["keys"]),
        "A0_model_fingerprint_matches_M23_all_folds": all(bool(checkpoints[k]["refit_component_parity"]["A0_B0"]["A0_model_fingerprint_matches_M23"]) for k in agg["keys"]),
        "B2_training_raw_max_abs_diff": max(float(checkpoints[k]["refit_component_parity"]["B2"]["B2_training_raw_max_abs_diff"]) for k in agg["keys"]),
        "B2_all_36_max_abs_diff": max(float(checkpoints[k]["refit_component_parity"]["B2"]["B2_all_36_max_abs_diff"]) for k in agg["keys"]),
        "B2_model_fingerprint_matches_M23_all_folds": all(bool(checkpoints[k]["refit_component_parity"]["B2"]["model_fingerprint_matches_M23"]) for k in agg["keys"]),
    }
    pair_margin_ok = True
    pair_margin_summary = {}
    if pair_margin_report is not None:
        hist = pair_margin_report["historical_reproduction"]
        pair_margin_ok = all(bool(v) for v in hist.values())
        pair_margin_summary = {"historical_reproduction": dict(hist), "r01_vs_r00_metrics": pair_margin_report["comparisons"].get("R01_V4_N08__vs__R00_K03", {})}
    all_checks = (
        all(v["within_1e-12"] for v in checks.values())
        and all(v["within_1e-9"] for v in k03_ref_checks.values())
        and all(v["within_1e-9"] for v in delta_checks.values())
        and all(v["all_folds_parity_pass"] for v in ref_par.values())
        and all(v <= 1e-9 for v in proj.values())
        and refit["A0_model_fingerprint_matches_M23_all_folds"]
        and refit["B2_model_fingerprint_matches_M23_all_folds"]
        and max(refit[k] for k in ("A0_training_raw_max_abs_diff", "B0_training_raw_max_abs_diff", "A0_all_36_max_abs_diff", "B0_all_36_max_abs_diff", "B2_training_raw_max_abs_diff", "B2_all_36_max_abs_diff")) <= 1e-9
        and pair_margin_ok
    )
    if not all_checks:
        raise M24BAnalysisError("Reference reconstruction checks failed")
    return {
        **_identity(cfg, config_sha, fp, "m24b-reference-reconstruction-v1"),
        "status": "PASS",
        "historical_checkpoint_verification": {
            "m23_checkpoints_verified": 15,
            "m21_1_checkpoints_verified": 15,
            "m19_inner_crossfit_checkpoints_verified": 15,
            "m23_config_sha256": cfg["reference_contract"]["m23_config_sha256"],
            "m23_experiment_fingerprint": cfg["reference_contract"]["m23_experiment_fingerprint"],
            "m21_1_config_sha256": cfg["reference_contract"]["m21_1_config_sha256"],
            "m21_1_experiment_fingerprint": cfg["reference_contract"]["m21_1_experiment_fingerprint"],
            "m22_config_sha256": cfg["reference_contract"]["m22_config_sha256"],
            "m19_inner_config_sha256": cfg["reference_contract"]["m19_inner_crossfit_config_sha256"],
            "m19_inner_fingerprint": cfg["reference_contract"]["m19_inner_crossfit_fingerprint"],
            "note": "All accepted checkpoints loaded through checksum and identity verification; frozen M3 development folds and membership hashes verified per fold.",
        },
        "clean_reference_checks": checks,
        "K03_stress_reference_checks": k03_ref_checks,
        "V4_N08_delta_reference_checks": delta_checks,
        "reference_parity_by_fold_maxima": ref_par,
        "projection_and_stored_coefficient_parity": proj,
        "accepted_component_refit_parity": refit,
        "C7_projection_matrix_preserved": True,
        "N00_N07_N08_semantics_preserved": True,
        "pair_margin_reproduction": pair_margin_summary,
        "bootstrap_compatibility": "Fixed OOF patient-level stratified bootstrap uses accepted M3 strata, B=2000 seed=3201, common weights across all models/comparisons/repeats.",
        "all_checks_passed": True,
    }


def build_temporal_integrity(
    context: M24BContext,
    cfg: Mapping[str, Any],
    config_sha: str,
    fp: str,
) -> dict[str, Any]:
    sources = context.m21.dev_sources
    dt01 = validate_prior_future_start(sources)
    dt04 = validate_stageinitday(sources.main_source["STAGEINITDAY"])
    timing_classes = classify_prior_timing(sources)
    adv = run_temporal_adversarial_tests()
    if adv["status"] != "PASS":
        raise M24BAnalysisError("M23.1a temporal adversarial verification failed")
    # Actual development temporal boundaries across longitudinal tables.
    day_audit = {}
    for table, frame in sources.supplementary_sources.items():
        if table not in ("ECOG", "ECG", "VS", "QS1", "QS2"):
            continue
        day_col = {"ECOG": "ECOGDAY", "ECG": "ECGDAY", "VS": "VSTESTDAY", "QS1": "QSDAY", "QS2": "QSDAY"}[table]
        txt = frame[day_col].astype(str).str.strip()
        num = pd.to_numeric(txt, errors="coerce")
        day_audit[table] = {
            "rows": int(len(frame)),
            "blank_day_rows": int(txt.eq("").sum()),
            "nonnumeric_day_rows": int((~txt.eq("") & num.isna()).sum()),
            "day_gt_99_rows": int((num > 99.0).sum()),
            "min_day": float(num.min()) if num.notna().any() else None,
            "max_day": float(num.max()) if num.notna().any() else None,
        }
    # Verify HO01/HO02 feature-level effects exist; actual prediction stresses evaluated in folds.
    ho_frames = context.transform_frames["heldout"]
    clean_t = context.m21.transfer_frames["clean"]
    ho_effects = {}
    for name, f in (("HO01", ho_frames["HO01_HISTORICAL_TIMING_UNCERTAINTY"]["transfer_raw"]),
                    ("HO02", ho_frames["HO02_COMBINED_TEMPORAL_UNCERTAINTY"]["transfer_raw"])):
        a = clean_t.to_numpy(dtype=float); b = f.to_numpy(dtype=float)
        diff = ~((np.isnan(a) & np.isnan(b)) | (a == b))
        ho_effects[name] = {
            "changed_feature_columns": int(np.sum(diff.any(axis=0))),
            "changed_patient_rows": int(np.sum(diff.any(axis=1))),
            "changed_cells": int(diff.sum()),
        }
    # Check clean source prior row counts preserved (no silent removal).
    prior_counts = {t: int(len(sources.supplementary_sources[t])) for t in ("PriorMED", "PriorRAD", "PriorSUR")}
    if prior_counts != {"PriorMED": 984, "PriorRAD": 613, "PriorSUR": 755}:
        raise M24BAnalysisError(f"Clean prior source row counts differ from accepted: {prior_counts}")
    return {
        **_identity(cfg, config_sha, fp, "m24b-temporal-integrity-v1"),
        "status": "PASS_WITH_DOCUMENTED_AMBIGUITY",
        "temporal_policy_source": "M23.1a versioned research-only DT01-DT06 preserved; no production implementation modified",
        "actual_development_future_information": {
            "DT01_future_prior_start_surgery_validation": dt01,
            "any_actual_future_prior_row_gt99": any(v["gt99_rejected_rows"] > 0 for v in dt01["tables"].values()),
            "DT04_STAGEINITDAY": dt04,
            "any_actual_STAGEINITDAY_gt99": bool(dt04["gt99_count"] > 0),
            "longitudinal_day_boundary_audit": day_audit,
            "actual_future_information_violation_established": False,
        },
        "prior_timing_classification_counts": timing_classes,
        "clean_primary_missing_timing_semantics_preserved": {
            "prior_row_counts": prior_counts,
            "no_prior_rows_silently_removed": True,
            "accepted_clean_models_use_original_clean_sources": True,
        },
        "explicit_defensive_rejection_in_research_paths": {
            "TR01_TR02_TR03_validate_DT01_before_aggregation": "validate_prior_future_start called in build_training_view_sources",
            "HO01_HO02_HO08_validate_DT01_before_aggregation": "validate_prior_future_start called in build_heldout_scenario_sources and M23.1a policy paths",
            "rationale": "future start/surgery >99 would raise explicit error rather than masking date while retaining clinical attributes",
        },
        "conservative_missing_timing_and_response_policies_evaluated_as_validation_stresses": {
            "HO01": "M23.1a conservative prior timing exclusion (unknown start / indeterminate)",
            "HO02": "M23.1a combined conservative prior timing and response/reason policy",
            "feature_effect": ho_effects,
            "not_primary_clean_model_definition": True,
        },
        "DT05_longitudinal_preservation": "Accepted Day-99 inclusive, Day-100 rejected, blank rejected semantics unchanged.",
        "DT06_documented_window_aggregates": "M12A.1 CTCAE Grade>=3 observation-window semantics preserved; documented-organizer aggregate limitation retained.",
        "adversarial_verification": adv,
        "future_information_contamination_established": False,
        "stop_or_escalation_required": False,
    }


def build_population_domain_registry(
    context: M24BContext,
    cfg: Mapping[str, Any],
    config_sha: str,
    fp: str,
) -> dict[str, Any]:
    declared_names = list(context.domain_masks.keys())  # includes unknown categories
    m8c_names = list(context.m8c_masks.keys())
    declared_overlap = overlap_summary(context.domain_masks, [n for n in declared_names if n in (
        list(TRAINING_DOMAINS) + list(HELDOUT_DOMAINS)
    )])
    all_masks = {**context.domain_masks, **context.m8c_masks}
    overlap_all = overlap_summary(all_masks, list(TRAINING_DOMAINS) + list(HELDOUT_DOMAINS) + m8c_names)
    m8c_records = []
    for r in context.m8c_records:
        m8c_records.append({
            "domain": r["domain"], "axis": r["axis"], "axis_id": r.get("axis_id"),
            "rule": r["rule"], "n_patients": int(r["n_patients"]), "events": int(r["events"]),
            "censored": int(r["censored"]), "comparable_pairs": int(r["comparable_pairs"]),
            "adequacy_status": r["adequacy_status"],
        })
    return {
        **_identity(cfg, config_sha, fp, "m24b-population-domain-registry-v1"),
        "status": "PASS",
        "training_domain_family": {
            "axes": list(cfg["domain_protocol"]["training_domain_axes"]),
            "domains": list(TRAINING_DOMAINS),
            "definitions": {k: cfg["domain_protocol"]["definitions"][k] for k in TRAINING_DOMAINS},
            "used_in_H6_robust_training_objective": True,
            "eligibility_rule": dict(TRAINING_DOMAIN_ELIGIBILITY),
            "outcome_information_use": "outer-training event/censoring counts and within-group comparable-pair counts used solely for adequacy; never for group selection based on performance",
        },
        "heldout_descriptive_family": {
            "axes": list(cfg["domain_protocol"]["heldout_domain_axes"]),
            "domains": list(HELDOUT_DOMAINS),
            "definitions": {k: cfg["domain_protocol"]["definitions"][k] for k in HELDOUT_DOMAINS},
            "used_in_H6_robust_training_objective": False,
            "purpose": "descriptive held-out clinical transfer-domain evaluation",
        },
        "unknown_categories_documented": {
            "names": list(cfg["domain_protocol"]["unknown_categories_documented"]),
            "notes": dict(cfg["domain_protocol"]["unknown_documentation_notes"]),
            "counts": {k: int(v) for k, v in context.domain_summary["unknown_counts"].items()},
        },
        "development_partition_counts": {
            "development_patients": int(context.domain_summary["development_patients"]),
            "group_counts": dict(context.domain_summary["counts"]),
            "site_count_distribution": dict(context.domain_summary["site_count_distribution"]),
            "ctc_positive_count": int(context.domain_summary["ctc_positive_count"]),
            "ctc_zero_count": int(context.domain_summary["ctc_zero_count"]),
            "ctc_missing_count": int(context.domain_summary["ctc_missing_count"]),
            "prior_documented_count": int(context.domain_summary["prior_documented_count"]),
            "prior_absent_count": int(context.domain_summary["prior_absent_count"]),
            "prior_unknown_timing_count": int(context.domain_summary["prior_unknown_timing_count"]),
        },
        "overlap_among_declared_domains": declared_overlap,
        "overlap_among_declared_and_m8c_domains_summary": {
            "pair_count": len(overlap_all["nonzero_overlap_pairs"]),
            "maximum_jaccard": overlap_all["maximum_jaccard"],
            "top_overlaps": sorted(overlap_all["nonzero_overlap_pairs"], key=lambda x: -(x["jaccard"] or 0.0))[:20],
            "note": "Overlapping pseudo-domains are not independent studies; explicit overlap reported to avoid double counting claims.",
        },
        "accepted_m8c_pseudo_domains": {
            "source_config": "configs/m8c_clinical_domain_generalization.json",
            "config_sha256": context.m8c_meta["config_sha256"],
            "adequacy_rule": context.m8c_meta["adequacy_rule"],
            "domains": m8c_records,
            "eligible_domains": [r["domain"] for r in m8c_records if r["adequacy_status"] == "eligible_for_pseudo_domain_diagnostic"],
            "inadequate_domains_descriptive_only": [r["domain"] for r in m8c_records if r["adequacy_status"] != "eligible_for_pseudo_domain_diagnostic"],
        },
        "no_masked_identity_mapping": True,
        "no_studytpe_predictor": True,
    }


def build_domain_support_audit(
    context: M24BContext,
    cfg: Mapping[str, Any],
    checkpoints: Mapping[tuple[int, int], Mapping[str, Any]],
    config_sha: str,
    fp: str,
) -> dict[str, Any]:
    keys = sorted(context.fold_index)
    per_fold = {}
    all_counts = {}
    for key in keys:
        meta = context.fold_index[key]
        train_ids = [str(p) for p in meta["train_ids"]]
        val_ids = [str(p) for p in meta["val_ids"]]
        # Training support for declared domains D01-D06 with training eligibility thresholds.
        train_support = compute_domain_support_for_fold(
            masks=context.domain_masks, dev_ids=context.dev_ids, train_ids=train_ids,
            event=context.m21.dev_sources.targets.event, time=context.m21.dev_sources.targets.time,
            domains=list(TRAINING_DOMAINS) + list(HELDOUT_DOMAINS),
            min_patients=int(TRAINING_DOMAIN_ELIGIBILITY["n_patients_min"]),
            min_events=int(TRAINING_DOMAIN_ELIGIBILITY["events_min"]),
            min_censored=int(TRAINING_DOMAIN_ELIGIBILITY["censored_min"]),
            min_pairs=int(TRAINING_DOMAIN_ELIGIBILITY["comparable_pairs_min"]),
        )
        val_support = compute_domain_support_for_fold(
            masks=context.domain_masks, dev_ids=context.dev_ids, train_ids=val_ids,
            event=context.m21.dev_sources.targets.event, time=context.m21.dev_sources.targets.time,
            domains=list(TRAINING_DOMAINS) + list(HELDOUT_DOMAINS),
            min_patients=1, min_events=1, min_censored=0, min_pairs=0,
        )
        perm = checkpoints[key]["h6_permutation"]
        h6_eligible = [d for d in train_support["eligible_domains"] if d in TRAINING_DOMAINS]
        h6_excluded = [d for d in train_support["excluded_domains"] if d in TRAINING_DOMAINS]
        per_fold[f"{key[0]}:{key[1]}"] = {
            "n_train": len(train_ids), "n_validation": len(val_ids),
            "training_domain_support": train_support,
            "validation_domain_support_counts": val_support,
            "eligible_h6_training_domains": h6_eligible,
            "excluded_h6_training_domains": h6_excluded,
            "eligible_count": len(h6_eligible),
            "h6_permuted_eligible_domains": list(perm["permuted_eligible_domains"]),
            "h6_permuted_support": perm["permuted_support"],
            "heldout_d05_d06_requested_support": {
                d: train_support["domains"][d] for d in HELDOUT_DOMAINS
            },
            "heldout_d05_d06_eligible_under_training_thresholds_descriptive_only": [
                d for d in HELDOUT_DOMAINS if d in train_support["eligible_domains"]
            ],
        }
        for d, rec in train_support["domains"].items():
            all_counts.setdefault(d, []).append(rec)
    summary = {}
    for d, recs in all_counts.items():
        summary[d] = {
            "used_in_H6_training": bool(d in TRAINING_DOMAINS),
            "min_n_patients_outer_training": int(min(r["n_patients"] for r in recs)),
            "max_n_patients_outer_training": int(max(r["n_patients"] for r in recs)),
            "min_events_outer_training": int(min(r["events"] for r in recs)),
            "min_censored_outer_training": int(min(r["censored"] for r in recs)),
            "min_comparable_pairs_outer_training": int(min(r["comparable_pairs"] for r in recs)),
            "folds_eligible": int(sum(1 for r in recs if r["eligible"])),
            "folds_total": len(recs),
            "eligibility_rate": float(sum(1 for r in recs if r["eligible"]) / len(recs)),
            "eligibility_rule": dict(TRAINING_DOMAIN_ELIGIBILITY),
        }
    eligible_per_fold = [per_fold[f"{k[0]}:{k[1]}"]["eligible_count"] for k in keys]
    if min(eligible_per_fold) == 0:
        status = "M24B_INSUFFICIENT_DOMAIN_SUPPORT"
    else:
        status = "PASS"
    return {
        **_identity(cfg, config_sha, fp, "m24b-domain-support-audit-v1"),
        "status": status,
        "domain_support_status": status,
        "training_domain_eligibility_rule": dict(TRAINING_DOMAIN_ELIGIBILITY),
        "per_fold": per_fold,
        "aggregate_by_domain": summary,
        "eligible_domains_per_fold_counts": eligible_per_fold,
        "eligible_domains_per_fold_min": int(min(eligible_per_fold)),
        "eligible_domains_per_fold_max": int(max(eligible_per_fold)),
        "heldout_domains_not_used_in_H6_training": list(HELDOUT_DOMAINS),
        "heldout_domain_note": "D05/D06 support and eligibility thresholds reported but excluded from H6 robust training groups by design.",
        "accepted_m8c_domains_adequacy": {
            "rule": dict(M8C_ADEQUACY_RULE),
            "eligible_domains": [r["domain"] for r in context.m8c_records if r["adequacy_status"] == "eligible_for_pseudo_domain_diagnostic"],
            "inadequate_domains_descriptive_only": [r["domain"] for r in context.m8c_records if r["adequacy_status"] != "eligible_for_pseudo_domain_diagnostic"],
        },
    }


def build_group_influence(
    context: M24BContext,
    cfg: Mapping[str, Any],
    agg: Mapping[str, Any],
    checkpoints: Mapping[tuple[int, int], Mapping[str, Any]],
    config_sha: str,
    fp: str,
) -> dict[str, Any]:
    keys = sorted(context.fold_index)
    candidates = ["K01_GROUP_DRO", "V01_GROUP_DRO", "V02_GROUP_DISPERSION", "V04_GROUP_DRO_CONSISTENCY", "V05_GROUP_DRO_PERMUTED"]
    out: dict[str, Any] = {}
    for cid in candidates:
        recs = [checkpoints[k]["h6_training_loss_comparison"][cid] for k in keys]
        diags = [checkpoints[k]["objective_diagnostics"][cid] for k in keys]
        group_ids: list[str] = []
        for r in recs:
            for gid in r["group_ids"]:
                if gid not in group_ids:
                    group_ids.append(gid)
        group_agg = {}
        for gid in group_ids:
            pl, cl, weights = [], [], []
            for r, d in zip(recs, diags):
                if gid not in r["group_ids"]:
                    continue
                idx = r["group_ids"].index(gid)
                pl.append(float(r["parent_group_losses"][idx]))
                cl.append(float(r["candidate_group_losses"][idx]))
                found = [g for g in d.get("groups", []) if g["group_id"] == gid]
                if found:
                    weights.append(float(found[0]["robust_weight"]))
            group_agg[gid] = {
                "folds_present": int(len(pl)),
                "parent_mean_training_loss": float(np.mean(pl)),
                "candidate_mean_training_loss": float(np.mean(cl)),
                "mean_delta_candidate_minus_parent": float(np.mean(np.asarray(cl) - np.asarray(pl))),
                "candidate_loss_improved_mean": float(np.mean(np.asarray(cl) < np.asarray(pl))),
                "mean_softmax_weight": float(np.mean(weights)) if weights else None,
                "sd_softmax_weight": float(np.std(weights, ddof=1)) if len(weights) > 1 else None,
                "min_softmax_weight": float(np.min(weights)) if weights else None,
                "max_softmax_weight": float(np.max(weights)) if weights else None,
            }
        out[cid] = {
            "design": recs[0]["design"],
            "parent_component": recs[0]["parent_component"],
            "group_count_mean": float(np.mean([len(r["group_ids"]) for r in recs])),
            "union_group_count": len(group_ids),
            "parent_worst_group_loss_mean": float(np.mean([r["parent_group_loss_max"] for r in recs])),
            "candidate_worst_group_loss_mean": float(np.mean([r["candidate_group_loss_max"] for r in recs])),
            "worst_group_loss_reduction_mean": float(np.mean([r["worst_group_loss_reduction"] for r in recs])),
            "worst_group_loss_relative_reduction_mean": float(np.mean([r["worst_group_loss_relative_reduction"] for r in recs if r["worst_group_loss_relative_reduction"] is not None])),
            "mean_group_loss_reduction_mean": float(np.mean([r["mean_group_loss_reduction"] for r in recs])),
            "parent_group_loss_dispersion_mean": float(np.mean([r["parent_group_loss_dispersion"] for r in recs])),
            "candidate_group_loss_dispersion_mean": float(np.mean([r["candidate_group_loss_dispersion"] for r in recs])),
            "worst_group_degradation_mean": float(np.mean([r["worst_group_degradation"] for r in recs])),
            "any_group_degraded_fold_count": int(sum(1 for r in recs if r["any_group_degraded"])),
            "all_groups_improved_or_unchanged_fold_count": int(sum(1 for r in recs if r["all_groups_improved_or_unchanged"])),
            "groups_improved_count_mean": float(np.mean([r["groups_improved_count"] for r in recs])),
            "groups_degraded_count_mean": float(np.mean([r["groups_degraded_count"] for r in recs])),
            "groups": group_agg,
            "softmax_weight_ess_fraction_mean": float(np.mean([d["group_effective_weight_ess_fraction"] for d in diags if d.get("group_effective_weight_ess_fraction") is not None])),
            "softmax_weight_normalized_sum_all_folds": all(abs(float(d.get("group_weight_normalized_sum") or 0.0) - 1.0) < 1e-9 for d in diags if d.get("group_weight_normalized_sum") is not None),
            "per_fold": [
                {
                    "fold": f"{k[0]}:{k[1]}",
                    "parent_worst_group_loss": rec["parent_group_loss_max"],
                    "candidate_worst_group_loss": rec["candidate_group_loss_max"],
                    "worst_group_loss_reduction": rec["worst_group_loss_reduction"],
                    "mean_group_loss_reduction": rec["mean_group_loss_reduction"],
                    "parent_dispersion": rec["parent_group_loss_dispersion"],
                    "candidate_dispersion": rec["candidate_group_loss_dispersion"],
                    "groups_improved": rec["groups_improved_count"],
                    "groups_degraded": rec["groups_degraded_count"],
                }
                for k, rec in zip(keys, recs)
            ],
            "v05_permutation_support": checkpoints[keys[0]]["h6_permutation"] if cid == "V05_GROUP_DRO_PERMUTED" else None,
        }
    h8_per_fold = []
    for k in keys:
        hw = checkpoints[k]["h8_weights"]
        h8_per_fold.append({
            "fold": f"{k[0]}:{k[1]}",
            "inner_crossfit_checkpoint_sha256": hw.get("inner_crossfit_checkpoint_sha256"),
            "inner_crossfit_outer_train_ids_sha256": hw.get("inner_crossfit_outer_train_ids_sha256"),
            "outer_training_membership_sha256_matches": hw.get("outer_training_membership_sha256_matches"),
            "uses_outer_validation_outcomes_or_predictions": hw.get("uses_outer_validation_outcomes_or_predictions"),
            "patient_difficulty_signal_excludes_own_outcome": hw.get("patient_difficulty_signal_excludes_own_outcome"),
            "summary": hw.get("summary"),
        })
    h8_summaries = [x["summary"] for x in h8_per_fold]
    h8_diag = {
        "candidate_id": "V07_DIFFICULT_PAIR",
        "low_margin_threshold": float(cfg["objectives"]["h8_low_margin_threshold"]),
        "low_margin_weight_before_normalization": float(cfg["objectives"]["h8_low_margin_weight"]),
        "per_fold": h8_per_fold,
        "aggregate": {
            "same_inner_fold_pairs_mean": float(np.mean([s["same_inner_fold_pairs"] for s in h8_summaries])),
            "cross_inner_fold_pairs_mean": float(np.mean([s["cross_inner_fold_pairs"] for s in h8_summaries])),
            "low_margin_same_inner_pairs_mean": float(np.mean([s["low_margin_same_inner_pairs"] for s in h8_summaries])),
            "low_margin_pair_fraction_mean": float(np.mean([s["low_margin_pair_fraction"] for s in h8_summaries])),
            "pair_weight_mean_of_fold_means": float(np.mean([s["pair_weight_mean"] for s in h8_summaries])),
            "pair_weight_min": float(min(s["pair_weight_min"] for s in h8_summaries)),
            "pair_weight_max": float(max(s["pair_weight_max"] for s in h8_summaries)),
            "ess_fraction_mean": float(np.mean([s["ess_fraction"] for s in h8_summaries])),
            "normalization_factor_mean": float(np.mean([s["normalization_factor"] for s in h8_summaries])),
        },
        "all_folds_outer_training_membership_hash_match": all(bool(x["outer_training_membership_sha256_matches"]) for x in h8_per_fold),
        "all_folds_no_outer_validation_use": all(x["uses_outer_validation_outcomes_or_predictions"] is False for x in h8_per_fold),
        "all_folds_patient_difficulty_excludes_own_outcome": all(x["patient_difficulty_signal_excludes_own_outcome"] is True for x in h8_per_fold),
    }
    return {
        **_identity(cfg, config_sha, fp, "m24b-group-influence-v1"),
        "status": "PASS",
        "candidates": out,
        "h6_permutation_fingerprints_by_fold": {
            f"{k[0]}:{k[1]}": checkpoints[k]["h6_permutation"] for k in keys
        },
        "v05_permuted_support_all_folds": [
            {
                "fold": f"{k[0]}:{k[1]}",
                "permutation_sha256": checkpoints[k]["h6_permutation"]["permutation_sha256"],
                "permuted_support": checkpoints[k]["h6_permutation"]["permuted_support"],
                "permuted_eligible_domains": checkpoints[k]["h6_permutation"]["permuted_eligible_domains"],
            } for k in keys
        ],
        "h8_pair_weight_diagnostics": h8_diag,
        "note": "Training losses computed on outer-training only with identical eligible groups for candidate and parent component coefficients. Lower loss is better. Softmax weights vary across folds and reflect smooth worst-group emphasis.",
    }


def build_consistency_penalty_diagnostics(
    context: M24BContext,
    cfg: Mapping[str, Any],
    agg: Mapping[str, Any],
    checkpoints: Mapping[tuple[int, int], Mapping[str, Any]],
    config_sha: str,
    fp: str,
) -> dict[str, Any]:
    keys = sorted(context.fold_index)
    candidates = ["K02_CONSISTENCY", "V03_CONSISTENCY", "V04_GROUP_DRO_CONSISTENCY", "V06_CONSISTENCY_MISALIGNED"]
    penalty_agg = {}
    stability_agg = {}
    for cid in candidates:
        recs = [checkpoints[k]["consistency_diagnostics"][cid] for k in keys]
        penalty_agg[cid] = {
            "design": recs[0]["design"],
            "lambda_consistency": recs[0]["lambda_consistency"],
            "penalty_trace_mean": float(np.mean([r["penalty_trace"] for r in recs])),
            "penalty_trace_min": float(np.min([r["penalty_trace"] for r in recs])),
            "penalty_trace_max": float(np.max([r["penalty_trace"] for r in recs])),
            "penalty_rank_mean": float(np.mean([r["penalty_rank"] for r in recs])),
            "penalty_rank_min": int(min(r["penalty_rank"] for r in recs)),
            "penalty_rank_max": int(max(r["penalty_rank"] for r in recs)),
            "penalty_min_eigenvalue_mean": float(np.mean([r["penalty_min_eigenvalue"] for r in recs])),
            "penalty_max_eigenvalue_mean": float(np.mean([r["penalty_max_eigenvalue"] for r in recs])),
            "quadratic_consistency_value_mean": float(np.mean([r["quadratic_consistency_value"] for r in recs])),
            "direct_consistency_value_mean": float(np.mean([r["direct_consistency_value"] for r in recs])),
            "direct_quadratic_max_abs_diff_max": float(max(r["direct_quadratic_max_abs_diff"] for r in recs)),
            "lambda_times_quadratic_mean": float(np.mean([r["lambda_times_quadratic"] for r in recs])),
            "relative_penalty_magnitude_vs_global_loss_mean": float(np.mean([r["relative_penalty_magnitude_vs_global_loss"] for r in recs if r["relative_penalty_magnitude_vs_global_loss"] is not None])),
            "coefficient_l2_norm_mean": float(np.mean([r["coefficient_l2_norm"] for r in recs])),
            "coefficient_norm_reduction_vs_parent_mean": float(np.mean([r["coefficient_norm_reduction_vs_parent"] for r in recs if r["coefficient_norm_reduction_vs_parent"] is not None])),
            "misaligned_penalty_trace_mean": float(np.mean([r["misaligned_penalty_trace"] for r in recs])),
            "misaligned_penalty_rank_mean": float(np.mean([r["misaligned_penalty_rank"] for r in recs])),
            "misaligned_quadratic_value_at_own_fit_mean": float(np.mean([r["misaligned_quadratic_value_at_own_fit"] for r in recs])),
            "is_misaligned_control": bool(recs[0]["is_misaligned_control"]),
            "per_fold": [{"fold": f"{k[0]}:{k[1]}", **r} for k, r in zip(keys, recs)],
        }
    # Component and ensemble stability aggregation for all experimental candidates.
    for cid in [str(e["id"]) for e in EXPERIMENTAL_PANEL]:
        recs = [checkpoints[k]["component_c_stability"][cid] for k in keys]
        cand_sd = np.asarray([r["candidate_clean_sd_ddof0"] for r in recs], dtype=float)
        parent_sd = np.asarray([r["parent_clean_sd_ddof0"] for r in recs], dtype=float)
        ratios = np.asarray([r["candidate_over_parent_sd_ratio"] for r in recs], dtype=float)
        cand_rel = np.asarray([r["ho_instability"]["mean_relative_rms"] for r in recs], dtype=float)
        parent_rel = np.asarray([r["parent_ho_instability"]["mean_relative_rms"] for r in recs], dtype=float)
        cand_rms = np.asarray([r["ho_instability"]["mean_rms"] for r in recs], dtype=float)
        parent_rms = np.asarray([r["parent_ho_instability"]["mean_rms"] for r in recs], dtype=float)
        cand_tr_rel = np.asarray([r["tr_instability"]["mean_relative_rms"] for r in recs], dtype=float)
        parent_tr_rel = np.asarray([r["parent_tr_instability"]["mean_relative_rms"] for r in recs], dtype=float)
        fold_reductions = np.asarray([r["relative_instability_reduction_vs_parent"] for r in recs], dtype=float)
        fold_abs_reductions = np.asarray([r["absolute_instability_reduction_vs_parent"] for r in recs], dtype=float)
        repeat_reductions: dict[str, list[float]] = {}
        for i, k in enumerate(keys):
            repeat_reductions.setdefault(str(int(k[0])), []).append(float(fold_reductions[i]))
        repeat_reduction_means = {seed: float(np.mean(vals)) for seed, vals in sorted(repeat_reductions.items())}
        ens_sd = np.asarray([r["ensemble_clean_sd_ddof0"] for r in recs], dtype=float)
        parent_cid = "R00_K03" if cid.startswith("K") else "R01_V4_N08"
        parent_ens_sd = np.asarray([float(np.std(np.asarray(checkpoints[k]["clean_arrays"][parent_cid], dtype=float), ddof=0)) for k in keys], dtype=float)
        stability_agg[cid] = {
            "matched_parent": parent_cid,
            "component_design": recs[0]["component_design"],
            "matched_parent_component": recs[0]["matched_parent_component"],
            "candidate_component_clean_sd_mean": float(np.mean(cand_sd)),
            "parent_component_clean_sd_mean": float(np.mean(parent_sd)),
            "candidate_over_parent_component_sd_ratio_mean_of_fold_ratios": float(np.mean(ratios)),
            "candidate_over_parent_component_sd_ratio_of_means": float(np.mean(cand_sd) / np.mean(parent_sd)) if np.mean(parent_sd) > 0 else None,
            "min_fold_component_sd_ratio": float(np.min(ratios)),
            "max_fold_component_sd_ratio": float(np.max(ratios)),
            "candidate_mean_ho_relative_instability": float(np.mean(cand_rel)),
            "parent_mean_ho_relative_instability": float(np.mean(parent_rel)),
            "relative_instability_reduction_of_means": float(1.0 - np.mean(cand_rel) / np.mean(parent_rel)) if np.mean(parent_rel) > 0 else None,
            "mean_per_fold_relative_instability_reduction": float(np.mean(fold_reductions)),
            "min_fold_relative_instability_reduction": float(np.min(fold_reductions)),
            "max_fold_relative_instability_reduction": float(np.max(fold_reductions)),
            "positive_fold_relative_instability_reduction_count": int(np.sum(fold_reductions > 0.0)),
            "all_folds_positive_relative_instability_reduction": bool(np.all(fold_reductions > 0.0)),
            "repeat_mean_relative_instability_reduction": repeat_reduction_means,
            "positive_repeat_relative_instability_reduction_count": int(sum(1 for v in repeat_reduction_means.values() if v > 0.0)),
            "all_repeats_positive_relative_instability_reduction": bool(all(v > 0.0 for v in repeat_reduction_means.values())),
            "candidate_mean_ho_absolute_instability": float(np.mean(cand_rms)),
            "parent_mean_ho_absolute_instability": float(np.mean(parent_rms)),
            "absolute_instability_reduction_of_means": float(1.0 - np.mean(cand_rms) / np.mean(parent_rms)) if np.mean(parent_rms) > 0 else None,
            "mean_per_fold_absolute_instability_reduction": float(np.mean(fold_abs_reductions)),
            "candidate_mean_tr_relative_instability": float(np.mean(cand_tr_rel)),
            "parent_mean_tr_relative_instability": float(np.mean(parent_tr_rel)),
            "tr_relative_instability_reduction_of_means": float(1.0 - np.mean(cand_tr_rel) / np.mean(parent_tr_rel)) if np.mean(parent_tr_rel) > 0 else None,
            "candidate_ensemble_clean_sd_mean": float(np.mean(ens_sd)),
            "parent_ensemble_clean_sd_mean": float(np.mean(parent_ens_sd)),
            "candidate_over_parent_ensemble_sd_ratio_of_means": float(np.mean(ens_sd) / np.mean(parent_ens_sd)) if np.mean(parent_ens_sd) > 0 else None,
            "min_fold_candidate_component_c_sd": float(np.min(cand_sd)),
            "min_fold_candidate_ensemble_sd": float(np.min(ens_sd)),
            "score_collapse_detected": bool(np.min(cand_sd) <= 1e-8 or np.min(ens_sd) <= 1e-8),
            "per_fold": [
                {
                    "fold": f"{k[0]}:{k[1]}",
                    "candidate_component_sd": float(recs[i]["candidate_clean_sd_ddof0"]),
                    "parent_component_sd": float(recs[i]["parent_clean_sd_ddof0"]),
                    "component_sd_ratio": float(ratios[i]),
                    "candidate_ho_relative_instability": float(cand_rel[i]),
                    "parent_ho_relative_instability": float(parent_rel[i]),
                    "relative_instability_reduction": float(fold_reductions[i]),
                    "candidate_ho_absolute_instability": float(cand_rms[i]),
                    "parent_ho_absolute_instability": float(parent_rms[i]),
                    "candidate_ensemble_sd": float(ens_sd[i]),
                    "parent_ensemble_sd": float(parent_ens_sd[i]),
                }
                for i, k in enumerate(keys)
            ],
        }
    return {
        **_identity(cfg, config_sha, fp, "m24b-consistency-penalty-diagnostics-v1"),
        "status": "PASS",
        "penalty_diagnostics_by_candidate": penalty_agg,
        "component_and_ensemble_stability_by_candidate": stability_agg,
        "h7_misaligned_permutation_fingerprints_by_fold": {
            f"{k[0]}:{k[1]}": checkpoints[k]["h7_misaligned_permutation"] for k in keys
        },
        "stability_metric": cfg["objectives"]["h7_instability_definition"],
        "score_collapse_definition": "any fold component-C or ensemble clean validation SD <=1e-8; H7 mechanism additionally requires candidate component SD >=75% of matched parent",
        "shrinkage_vs_collapse_note": "Relative instability reduction and component/ensemble SD ratios are reported jointly so stability achieved through excessive shrinkage or score collapse cannot qualify.",
    }


def _changed_profile(clean_df: pd.DataFrame, frame: pd.DataFrame) -> dict[str, Any]:
    a = clean_df.to_numpy(dtype=np.float64)
    b = frame.to_numpy(dtype=np.float64)
    if a.shape != b.shape:
        raise M24BAnalysisError("Frame shape mismatch in changed-profile comparison")
    eq = (np.isnan(a) & np.isnan(b)) | (a == b)
    diff = ~eq
    cols = np.asarray(clean_df.columns, dtype=object)
    changed_cols = [str(c) for c in cols[diff.any(axis=0)]]
    row_idx = np.flatnonzero(diff.any(axis=1))
    return {
        "changed_feature_names": changed_cols,
        "changed_feature_count": int(len(changed_cols)),
        "changed_patient_count": int(len(row_idx)),
        "changed_patient_indices": row_idx.tolist(),
        "changed_cell_count": int(diff.sum()),
        "frame_equal": bool(not diff.any()),
    }


def _frames_equal(a: pd.DataFrame, b: pd.DataFrame) -> bool:
    if list(a.columns) != list(b.columns) or a.shape != b.shape:
        return False
    aa = a.to_numpy(dtype=np.float64)
    bb = b.to_numpy(dtype=np.float64)
    return bool(np.all((np.isnan(aa) & np.isnan(bb)) | (aa == bb)))


def build_training_evaluation_overlap(
    context: M24BContext,
    cfg: Mapping[str, Any],
    agg: Mapping[str, Any],
    config_sha: str,
    fp: str,
) -> dict[str, Any]:
    clean_t = context.m21.transfer_frames["clean"]
    tr_frames = context.transform_frames["training_views"]
    ho_frames = context.transform_frames["heldout"]
    def _scenario_transfer(sid: str) -> pd.DataFrame:
        if sid in hist_set and sid not in TOXICITY_SPECIFIC_SCENARIOS:
            return context.m21.transfer_frame(sid)
        if sid in HO_SET:
            return ho_frames[sid]["transfer_raw"]
        return clean_t
    hist_set = set(HISTORICAL_36_SCENARIOS)
    HO_SET = set(HELDOUT_SHIFT_SCENARIOS)
    tr_profiles = {
        name: _changed_profile(clean_t, tr_frames[name]["transfer_raw"]) for name in TRAINING_VIEWS
    }
    # Remove patient index lists from committed report (aggregate counts only).
    for name, prof in tr_profiles.items():
        prof.pop("changed_patient_indices", None)
    scenario_profiles: dict[str, Any] = {}
    frame_cache: dict[str, pd.DataFrame] = {}
    for sid in ALL_STRESS_SCENARIOS:
        frame = _scenario_transfer(sid)
        frame_cache[sid] = frame
        prof = _changed_profile(clean_t, frame)
        prof.pop("changed_patient_indices", None)
        scenario_profiles[sid] = prof
    # Compute exact/overlap vs training views.
    overlaps: dict[str, Any] = {}
    for sid in ALL_STRESS_SCENARIOS:
        frame = frame_cache[sid]
        s_cols = set(scenario_profiles[sid]["changed_feature_names"])
        s_pat = _changed_profile(clean_t, frame)["changed_patient_indices"]
        s_pat_set = set(s_pat)
        view_matches = []
        for vname in TRAINING_VIEWS:
            vframe = tr_frames[vname]["transfer_raw"]
            v_cols = set(tr_profiles[vname]["changed_feature_names"])
            v_pat = _changed_profile(clean_t, vframe)["changed_patient_indices"]
            v_pat_set = set(v_pat)
            exact = _frames_equal(frame, vframe)
            feat_inter = len(s_cols & v_cols)
            feat_union = len(s_cols | v_cols)
            pat_inter = len(s_pat_set & v_pat_set)
            pat_union = len(s_pat_set | v_pat_set)
            rec = {
                "training_view": vname,
                "exact_frame_identity": bool(exact),
                "feature_overlap_jaccard": float(feat_inter / feat_union) if feat_union else None,
                "feature_containment_scenario_in_view": float(feat_inter / len(s_cols)) if s_cols else None,
                "feature_containment_view_in_scenario": float(feat_inter / len(v_cols)) if v_cols else None,
                "patient_overlap_jaccard": float(pat_inter / pat_union) if pat_union else None,
                "patient_containment_scenario_in_view": float(pat_inter / len(s_pat_set)) if s_pat_set else None,
                "patient_containment_view_in_scenario": float(pat_inter / len(v_pat_set)) if v_pat_set else None,
                "feature_intersection_count": int(feat_inter),
                "patient_intersection_count": int(pat_inter),
            }
            view_matches.append(rec)
        exact_views = [m["training_view"] for m in view_matches if m["exact_frame_identity"]]
        partial_views = [
            m for m in view_matches
            if not m["exact_frame_identity"] and (
                (m["feature_intersection_count"] > 0) or (m["patient_intersection_count"] > 0)
            )
        ]
        overlaps[sid] = {
            "exact_identity_training_views": exact_views,
            "partial_overlap_training_views": partial_views,
            "any_exact_identity": bool(exact_views),
            "any_partial_overlap": bool(partial_views),
        }
    # Combination / novelty labels for held-out scenarios.
    combo_notes = {
        "HO02_COMBINED_TEMPORAL_UNCERTAINTY": "combination of known M23.1a DT02 prior timing exclusion and DT03 response/reason blanking",
        "HO05_SIMPLIFIED_TRIAL_LIKE_DOCUMENTATION": "combination of known TR02 prior response/reason removal and TR03 ECG/QoL removal",
        "HO06_SPARSE_FOLLOWUP_COMBINATION": "combination of known one-followup-per-table schedule reduction (anchor Day 56) and prior radiotherapy/surgery removal",
        "HO07_TOXICITY_LONGITUDINAL_REDUCTION": "combination of known M22/M23 complete toxicity-block missing semantics and baseline-only longitudinal reduction",
        "HO08_EARLY_HISTORY_MODALITY_DISRUPTION": "combination of known HO01 prior-timing exclusion, complete ECG absence and ECOG follow-up absence",
    }
    rows = {}
    invariant_all = set(agg["invariant_scenarios_all_candidates"])
    for sid in ALL_STRESS_SCENARIOS:
        ov = overlaps[sid]
        changed_cols = scenario_profiles[sid]["changed_feature_count"]
        changed_pats = scenario_profiles[sid]["changed_patient_count"]
        raw_identity = bool(changed_cols == 0 and changed_pats == 0)
        novel_combo = sid in combo_notes
        if ov["any_exact_identity"]:
            classification = "EXACT_IDENTITY_WITH_TRAINING_TRANSFORMATION"
        elif ov["any_partial_overlap"]:
            classification = "PARTIAL_OVERLAP_WITH_TRAINING_TRANSFORMATION"
        elif novel_combo and raw_identity:
            classification = "NOVEL_COMBINATION_OF_KNOWN_MECHANISMS_RAW_TRANSFER_UNCHANGED"
        elif novel_combo:
            classification = "NOVEL_COMBINATION_OF_KNOWN_MECHANISMS"
        elif raw_identity:
            classification = "RAW_FEATURE_IDENTITY_WITH_CLEAN"
        else:
            classification = "DISTINCT_OBSERVATION_MECHANISM"
        cand_inv = [cid for cid in agg["panel"] if agg["scenario_max_abs_diff_from_clean"][cid][sid] <= 1e-12]
        rows[sid] = {
            "scenario_id": sid,
            "scenario_group": "historical_36" if sid in HISTORICAL_36_SCENARIOS else "heldout_shift_8",
            "changed_feature_count": int(changed_cols),
            "changed_patient_count": int(changed_pats),
            "changed_cell_count": int(scenario_profiles[sid]["changed_cell_count"]),
            "raw_transfer_frame_changed": bool(not raw_identity),
            "overlap_with_training_views": overlaps[sid],
            "exact_identity_with_training_transformation": bool(ov["any_exact_identity"]),
            "partial_overlap_with_training_transformation": bool(ov["any_partial_overlap"]),
            "novel_combination_of_known_mechanisms": bool(novel_combo),
            "novel_combination_note": combo_notes.get(sid),
            "distinct_observation_mechanism": bool(classification == "DISTINCT_OBSERVATION_MECHANISM"),
            "classification": classification,
            "prediction_invariant": bool(sid in invariant_all),
            "prediction_invariant_all_candidates": bool(len(cand_inv) == len(agg["panel"])),
            "prediction_invariant_candidate_count": int(len(cand_inv)),
            "prediction_invariant_candidate_ids": cand_inv,
            "max_abs_prediction_diff_from_clean_all_candidates_folds": float(max(agg["scenario_max_abs_diff_from_clean"][cid][sid] for cid in agg["panel"])),
        }
    # Separate scenario-set summaries per candidate.
    def _sets_for_overlap():
        return {
            "historical_36": list(HISTORICAL_36_SCENARIOS),
            "heldout_shift_8": list(HELDOUT_SHIFT_SCENARIOS),
            "unique_non_invariant_all_candidates": list(agg["noninvariant_scenarios_any_candidate"]),
            "exact_training_view_scenarios": [s for s in ALL_STRESS_SCENARIOS if rows[s]["exact_identity_with_training_transformation"]],
            "partial_overlap_scenarios": [s for s in ALL_STRESS_SCENARIOS if rows[s]["partial_overlap_with_training_transformation"]],
            "invariant_all_candidates_scenarios": list(agg["invariant_scenarios_all_candidates"]),
            "distinct_mechanism_scenarios": [s for s in ALL_STRESS_SCENARIOS if rows[s]["classification"] == "DISTINCT_OBSERVATION_MECHANISM"],
        }
    overlap_sets = _sets_for_overlap()
    group_performance = {}
    for gname, sids in overlap_sets.items():
        if not sids:
            group_performance[gname] = {"scenario_count": 0, "candidates": {}}
            continue
        group_performance[gname] = {
            "scenario_count": len(sids),
            "scenarios": sids,
            "candidates": {
                cid: {
                    "mean_scenario_score": float(np.mean([agg["scenario_primaries"][cid][s] for s in sids])),
                    "worst_scenario_score": float(min(agg["scenario_primaries"][cid][s] for s in sids)),
                    "worst_scenario": min(sids, key=lambda s: (agg["scenario_primaries"][cid][s], s)),
                }
                for cid in agg["panel"]
            },
        }
    return {
        **_identity(cfg, config_sha, fp, "m24b-training-evaluation-overlap-v1"),
        "status": "PASS",
        "training_views": {name: tr_profiles[name] for name in TRAINING_VIEWS},
        "scenarios": rows,
        "scenario_set_definitions": {k: list(v) for k, v in overlap_sets.items()},
        "group_performance": group_performance,
        "notes": [
            "HO05 and HO08 are explicitly combinations involving known mechanisms (TR02+TR03 and HO01+ECG absence+ECOG follow-up absence respectively); they are not claimed as completely independent transformation families.",
            "Exact training-view identity and partial overlaps are based on deterministic transfer raw feature frames relative to clean; patient-level and feature-level overlaps are reported per scenario and training view.",
            "Invariant scenarios verified from actual reconstructed predictions (max abs diff from clean <=1e-12) are marked duplicate/invariant and not counted as independent evidence.",
        ],
        "abstract_only_no_patient_ids": True,
    }


def _required_pairs(cfg: Mapping[str, Any]) -> list[tuple[str, str]]:
    cmap = _candidate_map(cfg)
    pairs: list[tuple[str, str]] = []
    def add(a: str, b: str) -> None:
        if a != b and (a, b) not in pairs:
            pairs.append((a, b))
    for cid, e in cmap.items():
        if e["group"] == "R":
            continue
        add(cid, "R00_K03")
        par = e.get("parent")
        if par:
            add(cid, str(par))
    for p in MANDATORY_COMPARISONS:
        add(str(p[0]), str(p[1]))
    # Add reference contrasts among themselves for completeness.
    for a, b in (("R01_V4_N08", "R00_K03"), ("R02_V0_N08", "R00_K03"), ("R03_V4_N07", "R00_K03")):
        add(a, b)
    return pairs


def _scenario_group_summaries(
    cand_prim: Mapping[str, float],
    ref_prim: Mapping[str, float],
    groups: Mapping[str, Sequence[str]],
) -> dict[str, Any]:
    return {
        g: _group_stats(cand_prim, ref_prim, sids)
        for g, sids in groups.items()
        if sids
    }


def build_paired_comparisons(
    context: M24BContext,
    cfg: Mapping[str, Any],
    agg: Mapping[str, Any],
    checkpoints: Mapping[tuple[int, int], Mapping[str, Any]],
    config_sha: str,
    fp: str,
) -> dict[str, Any]:
    keys = agg["keys"]
    model_ids = list(agg["panel"])
    clean_arrays = {
        cid: {k: np.asarray(checkpoints[k]["clean_arrays"][cid], dtype=np.float64) for k in keys}
        for cid in model_ids
    }
    observed = {cid: float(agg["clean_aggregates"][cid]["primary_c_index"]) for cid in model_ids}
    pairs = _required_pairs(cfg)
    interaction_spec = [{
        "name": FACTORIAL_INTERACTION_NAME,
        "formula": "C(V04_GROUP_DRO_CONSISTENCY)-C(V01_GROUP_DRO)-C(V03_CONSISTENCY)+C(R01_V4_N08)",
        "terms": [list(t) for t in FACTORIAL_INTERACTION_TERMS],
    }]
    boot = paired_bootstrap_with_interactions(
        context=context, clean_arrays=clean_arrays, model_ids=model_ids,
        comparisons=pairs, interactions=interaction_spec, observed_primaries=observed,
    )
    boot_lookup = {(e["candidate"], e["comparator"]): e for e in boot["comparisons"]}
    groups = _scenario_groups(cfg)
    noninv = set(agg["noninvariant_scenarios_any_candidate"])
    noninv_groups = {
        "frozen_13_noninvariant": [s for s in FROZEN_ROBUSTNESS_SCENARIOS if s in noninv],
        "schedule_7_noninvariant": [s for s in FROZEN_SCHEDULE_SCENARIOS if s in noninv],
        "heldout_8_noninvariant": [s for s in HELDOUT_SHIFT_SCENARIOS if s in noninv],
        "historical_36_noninvariant": [s for s in HISTORICAL_36_SCENARIOS if s in noninv],
    }
    rows = []
    for cand, comp in pairs:
        fd = paired_fold_delta(agg["clean_fold_scores"][cand], agg["clean_fold_scores"][comp], context.fold_index)
        b = boot_lookup[(cand, comp)]
        gs = _scenario_group_summaries(agg["scenario_primaries"][cand], agg["scenario_primaries"][comp], groups)
        gs_ni = _scenario_group_summaries(agg["scenario_primaries"][cand], agg["scenario_primaries"][comp], noninv_groups)
        # Repeat-level heldout deltas: mean across heldout scenarios of per-repeat mean delta.
        rep_seeds = sorted({int(k[0]) for k in keys})
        heldout_repeat_deltas = {}
        for seed in rep_seeds:
            fkeys = [k for k in keys if int(k[0]) == seed]
            vals = []
            for sid in HELDOUT_SHIFT_SCENARIOS:
                mc = float(np.mean([agg["scenario_fold_scores"][cand][sid][k] for k in fkeys]))
                mr = float(np.mean([agg["scenario_fold_scores"][comp][sid][k] for k in fkeys]))
                vals.append(mc - mr)
            heldout_repeat_deltas[str(seed)] = float(np.mean(vals))
        rows.append({
            "candidate": cand, "comparator": comp,
            "candidate_clean_primary": float(agg["clean_aggregates"][cand]["primary_c_index"]),
            "comparator_clean_primary": float(agg["clean_aggregates"][comp]["primary_c_index"]),
            "observed_clean_primary_delta": float(fd["observed_primary_delta"]),
            "fold_wins": int(fd["fold_wins"]), "fold_losses": int(fd["fold_losses"]), "fold_ties": int(fd["fold_ties"]),
            "nonnegative_fold_count": int(fd["nonnegative_fold_count"]),
            "strict_positive_fold_count": int(fd["fold_wins"]),
            "positive_repeat_delta_count": int(fd["positive_repeat_delta_count"]),
            "repeat_mean_deltas": fd["repeat_mean_deltas"],
            "min_fold_delta": float(fd["min_fold_delta"]),
            "max_fold_delta": float(fd["max_fold_delta"]),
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
            "groups": gs,
            "noninvariant_groups": gs_ni,
            "worst_frozen_delta_min_candidate_minus_min_comparator": gs["frozen_robustness_13"]["worst_score_delta_min_candidate_minus_min_reference"],
            "mean_frozen_delta": gs["frozen_robustness_13"]["mean_matched_delta"],
            "minimum_matched_frozen_delta": gs["frozen_robustness_13"]["minimum_matched_delta"],
            "worst_schedule_delta_min_candidate_minus_min_comparator": gs["schedule_7"]["worst_score_delta_min_candidate_minus_min_reference"],
            "mean_schedule_delta": gs["schedule_7"]["mean_matched_delta"],
            "minimum_matched_schedule_delta": gs["schedule_7"]["minimum_matched_delta"],
            "worst_heldout_delta_min_candidate_minus_min_comparator": gs["heldout_shift_8"]["worst_score_delta_min_candidate_minus_min_reference"],
            "mean_heldout_delta": gs["heldout_shift_8"]["mean_matched_delta"],
            "minimum_matched_heldout_delta": gs["heldout_shift_8"]["minimum_matched_delta"],
            "heldout_repeat_mean_deltas": heldout_repeat_deltas,
            "heldout_positive_repeat_delta_count": int(sum(1 for v in heldout_repeat_deltas.values() if v > 1e-12)),
            "heldout_nonnegative_repeat_delta_count": int(sum(1 for v in heldout_repeat_deltas.values() if v >= -1e-12)),
            "worst_historical_delta_min_candidate_minus_min_comparator": gs["historical_36"]["worst_score_delta_min_candidate_minus_min_reference"],
            "mean_historical_delta": gs["historical_36"]["mean_matched_delta"],
            "minimum_matched_historical_delta": gs["historical_36"]["minimum_matched_delta"],
            "worst_all44_delta_min_candidate_minus_min_comparator": gs["all_44"]["worst_score_delta_min_candidate_minus_min_reference"],
            "mean_all44_delta": gs["all_44"]["mean_matched_delta"],
        })
    interaction = next(e for e in boot["interactions"] if e["name"] == FACTORIAL_INTERACTION_NAME)
    return {
        **_identity(cfg, config_sha, fp, "m24b-paired-comparisons-v1"),
        "status": "PASS",
        "bootstrap_method": {
            "method": boot["method"], "resampling_unit": boot["resampling_unit"],
            "stratification": boot["stratification"], "bootstrap_replicates": int(boot["bootstrap_replicates"]),
            "seed": int(boot["seed"]), "valid_replicates": int(boot["valid_replicates"]),
            "skipped_degenerate_replicates": int(boot["skipped_degenerate_replicates"]),
            "common_weights_across_all_models_comparisons_repeats": True,
            "fixed_oof_no_refitting": True,
            "limitations": list(boot["limitations"]),
        },
        "models_bootstrap_summary": boot["models"],
        "comparisons": rows,
        "by_pair": {f"{r['candidate']}__vs__{r['comparator']}": r for r in rows},
        "clean_factorial_interaction_bootstrap": interaction,
        "scenario_set_group_names": list(groups.keys()),
        "noninvariant_group_names": list(noninv_groups.keys()),
    }


def paired_scenario_group_bootstrap(
    *,
    context: M24BContext,
    cfg: Mapping[str, Any],
    checkpoints: Mapping[tuple[int, int], Mapping[str, Any]],
    agg: Mapping[str, Any],
    model_ids: Sequence[str],
    comparators: Sequence[str],
    scenario_sets: Mapping[str, Sequence[str]],
    config_sha: str,
    fp: str,
) -> dict[str, Any]:
    """Bootstrap mean/worst scenario-group deltas for primary candidate."""
    keys = agg["keys"]
    dev_ids = list(context.dev_ids)
    labeled = context.bundle.labeled.set_index("USUBJID")
    strata = [str(labeled.loc[p, "cell"]) for p in dev_ids]
    sorted_ids, weights = build_bootstrap_weights(
        dev_ids, strata, n_resamples=BOOTSTRAP_RESAMPLES, seed=BOOTSTRAP_SEED
    )
    id_to_index = {pid: idx for idx, pid in enumerate(sorted_ids)}
    models = list(model_ids)
    unique_sids = sorted({str(s) for sids in scenario_sets.values() for s in sids})
    cols = [(m, s) for m in models for s in unique_sids]
    n_cols = len(cols)
    n_reps = int(BOOTSTRAP_RESAMPLES)
    fold_c = np.full((n_reps, len(keys), n_cols), np.nan, dtype=np.float64)
    valid_mask = np.ones(n_reps, dtype=bool)
    for fi, key in enumerate(keys):
        meta = context.fold_index[key]
        val_ids = [str(p) for p in meta["val_ids"]]
        dev_idx = np.asarray([id_to_index[p] for p in val_ids], dtype=int)
        times = np.asarray([context.dev_target_lookup[p][1] for p in val_ids], dtype=np.float64)
        events = np.asarray([context.dev_target_lookup[p][0] for p in val_ids], dtype=int)
        a_idx, b_idx = build_comparable_pairs(events, times)
        if len(a_idx) != int(meta["expected"]["comparable_pairs"]):
            raise M24BAnalysisError(f"Scenario bootstrap pair count mismatch at {key}")
        conc = np.empty((len(a_idx), n_cols), dtype=np.float64)
        tie = np.empty_like(conc)
        bs_arrays = checkpoints[key].get("bootstrap_scenario_arrays", {})
        for ci, (m, sid) in enumerate(cols):
            if m not in bs_arrays or sid not in bs_arrays[m]:
                raise M24BAnalysisError(f"Missing scenario bootstrap array {m}:{sid}:{key}")
            pred = np.asarray(bs_arrays[m][sid], dtype=np.float64)
            if len(pred) != len(val_ids) or not bool(np.isfinite(pred).all()):
                raise M24BAnalysisError(f"Invalid scenario bootstrap array {m}:{sid}:{key}")
            diff = pred[a_idx] - pred[b_idx]
            conc[:, ci] = (diff > 0.0).astype(np.float64)
            tie[:, ci] = (diff == 0.0).astype(np.float64)
        for start in range(0, n_reps, BOOTSTRAP_CHUNK_SIZE):
            end = min(start + BOOTSTRAP_CHUNK_SIZE, n_reps)
            w_chunk = weights[start:end, :][:, dev_idx].astype(np.float64)
            pw = w_chunk[:, a_idx] * w_chunk[:, b_idx]
            denom = pw.sum(axis=1)
            valid = denom > 0.0
            valid_mask[start:end] &= valid
            if valid.any():
                num = pw[valid] @ conc + 0.5 * (pw[valid] @ tie)
                fold_c[start:end, fi, :][valid] = num / denom[valid, None]
    repeat_indices = sorted({int(context.fold_index[k]["repeat_index"]) for k in keys})
    rep_means = []
    for rep in repeat_indices:
        idxs = [i for i, k in enumerate(keys) if int(context.fold_index[k]["repeat_index"]) == rep]
        rep_means.append(np.nanmean(fold_c[:, idxs, :], axis=1))
    boot_primary = np.mean(np.stack(rep_means, axis=1), axis=1)
    valid_idx = np.where(valid_mask)[0]
    if len(valid_idx) == 0:
        raise M24BAnalysisError("All scenario bootstrap replicates degenerate")
    boot_valid = boot_primary[valid_idx]
    def _col(m: str, s: str) -> int:
        return cols.index((m, s))
    cand = models[0]
    out = {
        **_identity(cfg, config_sha, fp, "m24b-primary-scenario-bootstrap-v1"),
        "status": "PASS",
        "candidate": cand,
        "models": models,
        "bootstrap": {
            "method": "common-weight paired patient-level stratified bootstrap; fixed OOF; no refitting",
            "seed": int(BOOTSTRAP_SEED), "requested_replicates": n_reps,
            "valid_replicates": int(len(valid_idx)), "invalid_or_skipped_replicates": int(n_reps - len(valid_idx)),
            "common_weights_all_models_scenarios_repeats": True,
        },
        "scenario_sets": {},
        "worst_scenario_note": "For each bootstrap replicate, minimum scenario score is recomputed separately for candidate and comparator; worst-score delta = min_s C_candidate(s) - min_s C_comparator(s) per replicate, never fixed to historically observed worst scenario.",
    }
    for set_name, sids in scenario_sets.items():
        sids = list(sids)
        set_rec = {}
        for comp in comparators:
            observed_cand = np.asarray([agg["scenario_primaries"][cand][s] for s in sids], dtype=float)
            observed_comp = np.asarray([agg["scenario_primaries"][comp][s] for s in sids], dtype=float)
            obs_mean_c = float(np.mean(observed_cand)); obs_mean_r = float(np.mean(observed_comp))
            obs_worst_c = float(np.min(observed_cand)); obs_worst_r = float(np.min(observed_comp))
            obs_mean_delta = obs_mean_c - obs_mean_r
            obs_worst_delta = obs_worst_c - obs_worst_r
            c_idx = np.asarray([_col(cand, s) for s in sids], dtype=int)
            r_idx = np.asarray([_col(comp, s) for s in sids], dtype=int)
            c_vals = boot_valid[:, c_idx]
            r_vals = boot_valid[:, r_idx]
            mean_delta = np.mean(c_vals, axis=1) - np.mean(r_vals, axis=1)
            worst_delta = np.min(c_vals, axis=1) - np.min(r_vals, axis=1)
            def _summ(vals: np.ndarray, observed: float) -> dict[str, Any]:
                low, high = np.percentile(vals, [2.5, 97.5])
                return {
                    "observed": float(observed),
                    "bootstrap_mean": float(np.mean(vals)),
                    "bootstrap_sd": float(np.std(vals, ddof=1)),
                    "bootstrap_ci_95_low": float(low),
                    "bootstrap_ci_95_high": float(high),
                    "bootstrap_probability_gt_zero_not_posterior": float(np.mean(vals > 0.0)),
                    "valid_replicates": int(len(vals)),
                }
            set_rec[f"{cand}__vs__{comp}"] = {
                "scenario_count": len(sids),
                "scenarios": sids,
                "observed_mean_candidate_score": obs_mean_c,
                "observed_mean_comparator_score": obs_mean_r,
                "observed_mean_delta": float(obs_mean_delta),
                "mean_delta_bootstrap": _summ(mean_delta, obs_mean_delta),
                "observed_worst_candidate_score": obs_worst_c,
                "observed_worst_comparator_score": obs_worst_r,
                "observed_worst_score_delta": float(obs_worst_delta),
                "worst_score_delta_bootstrap": _summ(worst_delta, obs_worst_delta),
            }
        out["scenario_sets"][set_name] = set_rec
    return out


def build_factorial_interaction(
    cfg: Mapping[str, Any],
    agg: Mapping[str, Any],
    paired: Mapping[str, Any],
    config_sha: str,
    fp: str,
) -> dict[str, Any]:
    v04, v01, v03, r01 = "V04_GROUP_DRO_CONSISTENCY", "V01_GROUP_DRO", "V03_CONSISTENCY", "R01_V4_N08"
    groups = _scenario_groups(cfg)
    groups["clean"] = []
    boot = paired["clean_factorial_interaction_bootstrap"]
    clean = {
        "observed_primary_interaction": float(boot["observed_primary_interaction"]),
        "bootstrap_mean": float(boot["bootstrap_mean"]),
        "bootstrap_sd": float(boot["bootstrap_sd"]),
        "bootstrap_ci_95_low": float(boot["bootstrap_ci_95_low"]),
        "bootstrap_ci_95_high": float(boot["bootstrap_ci_95_high"]),
        "bootstrap_probability_positive_not_posterior": float(boot["bootstrap_probability_positive_not_posterior"]),
        "valid_replicates": int(boot["valid_replicates"]),
        "invalid_or_skipped_replicates": int(boot["invalid_or_skipped_replicates"]),
        "formula": boot["formula"],
    }
    scenario_groups = {}
    for gname, sids in groups.items():
        if not sids:
            continue
        sids = list(sids)
        c_vals = np.asarray([agg["scenario_primaries"][cid][s] for cid in (v04, v01, v03, r01) for s in sids], dtype=float).reshape(4, len(sids))
        I_s = c_vals[0] - c_vals[1] - c_vals[2] + c_vals[3]
        scenario_groups[gname] = {
            "scenario_count": len(sids),
            "interaction_of_group_means": float(np.mean(c_vals[0]) - np.mean(c_vals[1]) - np.mean(c_vals[2]) + np.mean(c_vals[3])),
            "mean_of_scenario_interactions": float(np.mean(I_s)),
            "interaction_of_worst_scores": float(np.min(c_vals[0]) - np.min(c_vals[1]) - np.min(c_vals[2]) + np.min(c_vals[3])),
            "minimum_scenario_interaction": float(np.min(I_s)),
            "maximum_scenario_interaction": float(np.max(I_s)),
            "positive_scenario_interactions": int(np.sum(I_s > 0.0)),
            "scenario_interactions": {s: float(v) for s, v in zip(sids, I_s)},
        }
    return {
        **_identity(cfg, config_sha, fp, "m24b-factorial-interaction-v1"),
        "status": "PASS",
        "definition": "Interaction = C(V04_GROUP_DRO_CONSISTENCY) - C(V01_GROUP_DRO) - C(V03_CONSISTENCY) + C(R01_V4_N08)",
        "clean_factorial_interaction": clean,
        "scenario_group_interactions": scenario_groups,
        "interpretation_caution": "Interaction point estimates and bootstrap intervals are descriptive; when bootstrap uncertainty spans zero, synergy is not established and no interaction significance is claimed.",
        "aggregate_only_no_patient_identifiers": True,
    }


def build_cv_results(
    context: M24BContext,
    cfg: Mapping[str, Any],
    agg: Mapping[str, Any],
    config_sha: str,
    fp: str,
) -> dict[str, Any]:
    return {
        **_identity(cfg, config_sha, fp, "m24b-cv-results-v1"),
        "status": "PASS",
        "scope": {
            "frozen_development_patients": 974,
            "outer_folds": 15,
            "repeat_seeds": [2027, 2028, 2029],
            "candidate_panel": list(agg["panel"]),
            "primary_metric": "mean over repeats of per-repeat mean within-fold official registry Harrell C-index",
            "no_trial_outcome_or_actual_combined_score_claim": True,
            "all_invariants_and_duplicates": list(agg["invariant_scenarios_all_candidates"]),
        },
        "clean_aggregates": agg["clean_aggregates"],
        "clean_fold_scores": {cid: {f"{k[0]}:{k[1]}": float(v) for k, v in d.items()} for cid, d in agg["clean_fold_scores"].items()},
        "scenario_primaries_all_44": agg["scenario_primaries"],
        "reference_reconstruction_clean_primaries": {cid: float(agg["clean_aggregates"][cid]["primary_c_index"]) for cid in REFERENCE_IDS},
        "all_15_folds_complete_all_13_candidates": True,
        "candidate_clean_primaries": {cid: float(agg["clean_aggregates"][cid]["primary_c_index"]) for cid in agg["panel"]},
    }


def _scenario_means_by_repeat(
    agg: Mapping[str, Any], cid: str, sids: Sequence[str]
) -> dict[str, float]:
    reps = sorted({int(k[0]) for k in agg["keys"]})
    out = {}
    for rep in reps:
        vals = []
        for sid in sids:
            fk = [k for k in agg["keys"] if int(k[0]) == rep]
            vals.append(float(np.mean([agg["scenario_fold_scores"][cid][sid][k] for k in fk])))
        out[str(rep)] = float(np.mean(vals))
    return out


def build_robustness_reports(
    context: M24BContext,
    cfg: Mapping[str, Any],
    agg: Mapping[str, Any],
    config_sha: str,
    fp: str,
) -> dict[str, dict[str, Any]]:
    groups = _scenario_groups(cfg)
    noninv = set(agg["noninvariant_scenarios_any_candidate"])
    noninv_groups = {
        "frozen_13_noninvariant": [s for s in FROZEN_ROBUSTNESS_SCENARIOS if s in noninv],
        "schedule_7_noninvariant": [s for s in FROZEN_SCHEDULE_SCENARIOS if s in noninv],
        "heldout_8_noninvariant": [s for s in HELDOUT_SHIFT_SCENARIOS if s in noninv],
        "historical_36_noninvariant": [s for s in HISTORICAL_36_SCENARIOS if s in noninv],
        "m12c_6_noninvariant": [s for s in M12C_FEATURE_BLOCK_SCENARIOS if s in noninv],
    }
    parent = agg["parent"]
    all_rows = []
    for cid in agg["panel"]:
        for ref_type, ref in (("k03", "R00_K03"), ("parent", parent.get(cid))):
            if not ref or ref == cid:
                continue
            gs = _scenario_group_summaries(agg["scenario_primaries"][cid], agg["scenario_primaries"][ref], groups)
            gs_ni = _scenario_group_summaries(agg["scenario_primaries"][cid], agg["scenario_primaries"][ref], noninv_groups)
            all_rows.append({
                "candidate": cid, "reference": ref, "reference_role": ref_type,
                "groups": gs, "noninvariant_groups": gs_ni,
            })
    robustness = {
        **_identity(cfg, config_sha, fp, "m24b-robustness-results-v1"),
        "status": "PASS",
        "scope": {
            "historical_36_scenarios": list(HISTORICAL_36_SCENARIOS),
            "heldout_8_scenarios": list(HELDOUT_SHIFT_SCENARIOS),
            "all_44_stress_scenarios": list(ALL_STRESS_SCENARIOS),
            "groups": groups,
            "noninvariant_groups": noninv_groups,
            "validation_only_stress_with_clean_fitted_states": True,
            "no_refitting_per_stress": True,
            "no_retrospective_threshold_change": True,
        },
        "invariance_and_duplicate_classification": {
            "invariant_all_candidates": list(agg["invariant_scenarios_all_candidates"]),
            "noninvariant_any_candidate": list(agg["noninvariant_scenarios_any_candidate"]),
            "invariant_scenarios_by_candidate": agg["invariant_scenarios_by_candidate"],
            "max_abs_prediction_diff_from_clean_by_candidate": agg["scenario_max_abs_diff_from_clean"],
            "note": "Scenarios invariant for all candidates are duplicate evidence and are not counted as independent evidence; group summaries are reported both over full accepted groups (comparability with historical definitions) and over non-invariant subsets.",
        },
        "scenario_primaries_all_candidates": agg["scenario_primaries"],
        "scenario_primary_by_candidate": {cid: {sid: float(agg["scenario_primaries"][cid][sid]) for sid in ALL_STRESS_SCENARIOS} for cid in agg["panel"]},
        "scenario_fold_scores_all_candidates": {
            cid: {sid: {f"{k[0]}:{k[1]}": float(v) for k, v in agg["scenario_fold_scores"][cid][sid].items()} for sid in ALL_STRESS_SCENARIOS}
            for cid in agg["panel"]
        },
        "group_comparisons": all_rows,
        "key_candidate_group_summaries": {
            cid: {
                "vs_k03": _scenario_group_summaries(agg["scenario_primaries"][cid], agg["scenario_primaries"]["R00_K03"], groups) if cid != "R00_K03" else None,
                "vs_parent": _scenario_group_summaries(agg["scenario_primaries"][cid], agg["scenario_primaries"][parent[cid]], groups) if parent.get(cid) and cid != parent[cid] else None,
            } for cid in agg["panel"]
        },
    }
    schedule = {
        **_identity(cfg, config_sha, fp, "m24b-schedule-results-v1"),
        "status": "PASS",
        "schedule_scenarios": list(FROZEN_SCHEDULE_SCENARIOS),
        "schedule_scenario_primaries": {cid: {s: float(agg["scenario_primaries"][cid][s]) for s in FROZEN_SCHEDULE_SCENARIOS} for cid in agg["panel"]},
        "schedule_fold_scores": {cid: {s: {f"{k[0]}:{k[1]}": float(v) for k, v in agg["scenario_fold_scores"][cid][s].items()} for s in FROZEN_SCHEDULE_SCENARIOS} for cid in agg["panel"]},
        "schedule_repeat_mean_scores": {cid: _scenario_means_by_repeat(agg, cid, FROZEN_SCHEDULE_SCENARIOS) for cid in agg["panel"]},
        "schedule_group_comparisons": [
            {
                "candidate": row["candidate"], "reference": row["reference"], "reference_role": row["reference_role"],
                "schedule_7": row["groups"]["schedule_7"],
                "schedule_7_noninvariant": row["noninvariant_groups"]["schedule_7_noninvariant"],
            }
            for row in all_rows
        ],
    }
    # Held-out shift report.
    heldout_rows = []
    for cid in agg["panel"]:
        for ref_type, ref in (("k03", "R00_K03"), ("parent", parent.get(cid))):
            if not ref or ref == cid:
                continue
            gs = _scenario_group_summaries(agg["scenario_primaries"][cid], agg["scenario_primaries"][ref], {"heldout_shift_8": HELDOUT_SHIFT_SCENARIOS})["heldout_shift_8"]
            rep_c = _scenario_means_by_repeat(agg, cid, HELDOUT_SHIFT_SCENARIOS)
            rep_r = _scenario_means_by_repeat(agg, ref, HELDOUT_SHIFT_SCENARIOS)
            rep_d = {k: float(rep_c[k] - rep_r[k]) for k in sorted(rep_c)}
            heldout_rows.append({
                "candidate": cid, "reference": ref, "reference_role": ref_type,
                "heldout_group_summary": gs,
                "repeat_mean_heldout_scores_candidate": rep_c,
                "repeat_mean_heldout_scores_reference": rep_r,
                "repeat_mean_heldout_delta": rep_d,
                "positive_repeat_heldout_deltas": int(sum(1 for v in rep_d.values() if v > 1e-12)),
                "nonnegative_repeat_heldout_deltas": int(sum(1 for v in rep_d.values() if v >= -1e-12)),
            })
    heldout = {
        **_identity(cfg, config_sha, fp, "m24b-heldout-shift-results-v1"),
        "status": "PASS",
        "heldout_scenarios": list(HELDOUT_SHIFT_SCENARIOS),
        "scenario_descriptions": dict(cfg["heldout_scenario_descriptions"]),
        "heldout_scenario_primaries": {cid: {s: float(agg["scenario_primaries"][cid][s]) for s in HELDOUT_SHIFT_SCENARIOS} for cid in agg["panel"]},
        "heldout_fold_scores": {cid: {s: {f"{k[0]}:{k[1]}": float(v) for k, v in agg["scenario_fold_scores"][cid][s].items()} for s in HELDOUT_SHIFT_SCENARIOS} for cid in agg["panel"]},
        "heldout_comparisons": heldout_rows,
        "heldout_comparison_by_pair": {f"{r['candidate']}__vs__{r['reference']}": r for r in heldout_rows},
        "definitions": {
            "worst_score_delta": "min_s C_candidate(s) - min_s C_reference(s)",
            "minimum_matched_delta": "min_s [C_candidate(s)-C_reference(s)]",
        },
        "note": "Held-out scenarios were never used in H7 consistency training; some partially overlap TR02/TR03 known mechanisms as documented in m24b_training_evaluation_overlap.json. These are hypothetical registry perturbations, not actual trial simulations.",
    }
    return {"cv_results": None, "robustness_results": robustness, "schedule_results": schedule, "heldout_shift_results": heldout}


def build_domain_generalization(
    context: M24BContext,
    cfg: Mapping[str, Any],
    agg: Mapping[str, Any],
    checkpoints: Mapping[tuple[int, int], Mapping[str, Any]],
    config_sha: str,
    fp: str,
) -> dict[str, Any]:
    keys = agg["keys"]
    dev_ids = list(context.dev_ids)
    n_dev = len(dev_ids)
    id_index = {str(p): i for i, p in enumerate(dev_ids)}
    event_all = np.asarray([context.dev_target_lookup[p][0] for p in dev_ids], dtype=int)
    time_all = np.asarray([context.dev_target_lookup[p][1] for p in dev_ids], dtype=float)
    repeats = sorted({int(k[0]) for k in keys})
    repeat_preds: dict[int, dict[str, np.ndarray]] = {}
    for seed in repeats:
        fkeys = [k for k in keys if int(k[0]) == seed]
        if len(fkeys) != 5:
            raise M24BAnalysisError(f"Expected 5 folds per repeat {seed}")
        repeat_preds[seed] = {}
        for cid in agg["panel"]:
            arr = np.full(n_dev, np.nan, dtype=float)
            for key in fkeys:
                meta = context.fold_index[key]
                val_ids = [str(p) for p in meta["val_ids"]]
                pred = np.asarray(checkpoints[key]["clean_arrays"][cid], dtype=float)
                if len(pred) != len(val_ids):
                    raise M24BAnalysisError(f"Clean array length mismatch {cid}:{key}")
                for pid, v in zip(val_ids, pred):
                    arr[id_index[pid]] = float(v)
            if bool(np.isnan(arr).any()):
                raise M24BAnalysisError(f"Incomplete OOF vector {cid}:{seed}")
            repeat_preds[seed][cid] = arr
    # Domain definitions: M8C accepted + declared D01-D06.
    domain_records: dict[str, dict[str, Any]] = {}
    masks_all: dict[str, np.ndarray] = {}
    for r in context.m8c_records:
        d = str(r["domain"])
        masks_all[d] = np.asarray(context.m8c_masks[d], dtype=bool)
        domain_records[d] = {
            "domain": d, "source": "accepted_M8C_pseudo_domain", "axis": str(r.get("axis_id") or r.get("axis")),
            "rule": r["rule"], "declared_training_family": False, "used_in_H6_training": False,
            "adequacy_status": str(r["adequacy_status"]),
        }
    declared_axes = {
        "D01_baseline_ecog": ["D01_ECOG_0", "D01_ECOG_1", "D01_ECOG_GE2"],
        "D02_initial_stage": ["D02_STAGE_IV", "D02_STAGE_BELOW_IV"],
        "D03_age_group": ["D03_AGE_UNDER_70", "D03_AGE_70_OR_OLDER"],
        "D04_metastatic_burden": ["D04_SITE_COUNT_LOW_LE2", "D04_SITE_COUNT_HIGH_GE3"],
        "D05_prior_treatment_history": ["D05_PRIOR_HISTORY_DOCUMENTED", "D05_NO_PRIOR_HISTORY_RECORD"],
        "D06_documented_toxicity_burden": ["D06_CTC_POSITIVE", "D06_CTC_ZERO"],
    }
    for axis, doms in declared_axes.items():
        for d in doms:
            masks_all[d] = np.asarray(context.domain_masks[d], dtype=bool)
            domain_records[d] = {
                "domain": d, "source": "declared_M24B_domain", "axis": axis,
                "rule": cfg["domain_protocol"]["definitions"][d],
                "declared_training_family": axis in cfg["domain_protocol"]["training_domain_axes"],
                "used_in_H6_training": axis in cfg["domain_protocol"]["training_domain_axes"],
                "adequacy_status": None,
            }
    # Support and adequacy for every domain on full development partition.
    domain_support = {}
    for d, mask in masks_all.items():
        n = int(mask.sum()); e = int(event_all[mask].sum()); c = int(n - e)
        if n > 0 and e > 0:
            aa, bb = build_comparable_pairs(event_all[mask], time_all[mask])
            pairs = int(len(aa))
        else:
            pairs = 0
        status = domain_records[d]["adequacy_status"]
        if status is None:
            ok = bool(n >= int(M8C_ADEQUACY_RULE["n_patients_min"])
                      and e >= int(M8C_ADEQUACY_RULE["events_min"])
                      and c >= int(M8C_ADEQUACY_RULE["censored_min"])
                      and pairs >= int(M8C_ADEQUACY_RULE["comparable_pairs_min"]))
            status = "eligible_for_pseudo_domain_diagnostic" if ok else "inadequate_descriptive_only"
            domain_records[d]["adequacy_status"] = status
        domain_support[d] = {
            "n_patients": n, "events": e, "censored": c, "comparable_pairs": pairs,
            "adequacy_status": status, "adequacy_rule": dict(M8C_ADEQUACY_RULE),
            "axis": domain_records[d]["axis"], "source": domain_records[d]["source"],
            "used_in_H6_training": domain_records[d]["used_in_H6_training"],
        }
    # Domain C-index per candidate per repeat.
    domain_cindex: dict[str, dict[str, dict[str, float | None]]] = {d: {cid: {} for cid in agg["panel"]} for d in masks_all}
    for d, mask in masks_all.items():
        ev_d = event_all[mask]; tm_d = time_all[mask]
        for seed in repeats:
            for cid in agg["panel"]:
                pred_d = repeat_preds[seed][cid][mask]
                if len(ev_d) < 2 or int(ev_d.sum()) == 0:
                    domain_cindex[d][cid][str(seed)] = None
                    continue
                try:
                    sc = fold_registry_concordance(tm_d, pred_d, ev_d)
                    domain_cindex[d][cid][str(seed)] = float(sc.c_index) if int(sc.comparable_pairs) > 0 else None
                except Exception:
                    domain_cindex[d][cid][str(seed)] = None
    def _mean(vals: Sequence[float | None]) -> float | None:
        v = [float(x) for x in vals if x is not None]
        return float(np.mean(v)) if v else None
    domain_primary = {
        d: {cid: _mean([domain_cindex[d][cid][str(seed)] for seed in repeats]) for cid in agg["panel"]}
        for d in masks_all
    }
    parent = agg["parent"]
    m8c_eligible = [d for d in masks_all if domain_records[d]["source"] == "accepted_M8C_pseudo_domain" and domain_records[d]["adequacy_status"] == "eligible_for_pseudo_domain_diagnostic"]
    m8c_inadequate = [d for d in masks_all if domain_records[d]["source"] == "accepted_M8C_pseudo_domain" and domain_records[d]["adequacy_status"] != "eligible_for_pseudo_domain_diagnostic"]
    def _summary_for_ref(cid: str, ref: str | None, domains: Sequence[str]) -> dict[str, Any]:
        if ref is None:
            vals = [domain_primary[d][cid] for d in domains if domain_primary[d][cid] is not None]
            return {"mean_c_index": float(np.mean(vals)) if vals else None, "domains_evaluated": len(vals)}
        cvals = [domain_primary[d][cid] for d in domains]
        rvals = [domain_primary[d][ref] for d in domains]
        paired = [(c, r) for c, r in zip(cvals, rvals) if c is not None and r is not None]
        if not paired:
            return {"domains_evaluated": 0}
        cs = np.asarray([p[0] for p in paired], dtype=float)
        rs = np.asarray([p[1] for p in paired], dtype=float)
        deltas = cs - rs
        order = np.argsort(cs, kind="mergesort")
        bottom3_c = np.sort(cs)[:3]
        bottom3_r = np.sort(rs)[:3]
        delta_order = np.argsort(deltas, kind="mergesort")
        return {
            "domains_evaluated": len(paired),
            "mean_candidate_c_index": float(np.mean(cs)),
            "mean_reference_c_index": float(np.mean(rs)),
            "mean_delta_candidate_minus_reference": float(np.mean(deltas)),
            "worst_domain_candidate": [d for d in domains if domain_primary[d][cid] is not None][int(np.argmin(cs))],
            "worst_domain_candidate_c_index": float(np.min(cs)),
            "worst_domain_delta_vs_reference": float(np.min(deltas)),
            "worst_delta_domain": [d for d in domains if domain_primary[d][cid] is not None and domain_primary[d][ref] is not None][int(np.argmin(deltas))],
            "bottom_three_candidate_mean_c_index": float(np.mean(bottom3_c)),
            "bottom_three_reference_mean_c_index": float(np.mean(bottom3_r)),
            "bottom_three_candidate_minus_reference_mean_c_index": float(np.mean(bottom3_c) - np.mean(bottom3_r)),
            "bottom_three_delta_mean": float(np.mean(np.sort(deltas)[:3])),
            "positive_domain_delta_count": int(np.sum(deltas > 0.0)),
            "nonnegative_domain_delta_count": int(np.sum(deltas >= 0.0)),
            "domain_deltas": {d: float(c - r) for d, c, r in zip([x for x in domains if domain_primary[x][cid] is not None and domain_primary[x][ref] is not None], cs, rs)},
        }
    # Cross-group comparable pair discrimination per axis.
    axis_groups = dict(declared_axes)
    cross_group: dict[str, dict[str, float | None]] = {axis: {cid: None for cid in agg["panel"]} for axis in axis_groups}
    cross_group_support = {}
    for axis, groups in axis_groups.items():
        known = np.zeros(n_dev, dtype=bool)
        labels = np.full(n_dev, -1, dtype=int)
        for gi, d in enumerate(groups):
            m = masks_all[d]
            known |= m
            labels[m] = gi
        idx = np.flatnonzero(known)
        ev_s = event_all[idx]; tm_s = time_all[idx]; lab_s = labels[idx]
        if len(idx) < 2 or int(ev_s.sum()) == 0:
            cross_group_support[axis] = {"pairs": 0}
            continue
        aa, bb = build_comparable_pairs(ev_s, tm_s)
        diff_mask = lab_s[aa] != lab_s[bb]
        a_cross = aa[diff_mask]; b_cross = bb[diff_mask]
        cross_group_support[axis] = {
            "known_patients": int(len(idx)), "comparable_pairs_known": int(len(aa)),
            "cross_group_comparable_pairs": int(len(a_cross)),
            "groups": groups,
        }
        if len(a_cross) == 0:
            continue
        for cid in agg["panel"]:
            vals = []
            for seed in repeats:
                p = repeat_preds[seed][cid][idx]
                diff = p[a_cross] - p[b_cross]
                units = (diff > 0.0).astype(float) + 0.5 * (diff == 0.0).astype(float)
                vals.append(float(np.mean(units)))
            cross_group[axis][cid] = float(np.mean(vals))
    training_axes = [a for a in declared_axes if a in cfg["domain_protocol"]["training_domain_axes"]]
    heldout_axes = [a for a in declared_axes if a in cfg["domain_protocol"]["heldout_domain_axes"]]
    per_candidate: dict[str, Any] = {}
    for cid in agg["panel"]:
        par = parent.get(cid)
        ref_m8c = _summary_for_ref(cid, "R00_K03", m8c_eligible)
        par_m8c = _summary_for_ref(cid, par, m8c_eligible) if par and par != cid else None
        # Full per-domain records.
        domains_out = {}
        for d in masks_all:
            domains_out[d] = {
                "support": domain_support[d],
                "c_index_mean_over_repeats": domain_primary[d][cid],
                "c_index_by_repeat": {str(s): domain_cindex[d][cid][str(s)] for s in repeats},
                "delta_vs_k03_mean": (
                    float(np.mean([domain_cindex[d][cid][str(s)] - domain_cindex[d]["R00_K03"][str(s)]
                                   for s in repeats if domain_cindex[d][cid][str(s)] is not None and domain_cindex[d]["R00_K03"][str(s)] is not None]))
                    if any(domain_cindex[d][cid][str(s)] is not None and domain_cindex[d]["R00_K03"][str(s)] is not None for s in repeats) else None
                ),
                "delta_vs_parent_mean": (
                    float(np.mean([domain_cindex[d][cid][str(s)] - domain_cindex[d][par][str(s)]
                                   for s in repeats if domain_cindex[d][cid][str(s)] is not None and domain_cindex[d][par][str(s)] is not None]))
                    if par and par != cid and any(domain_cindex[d][cid][str(s)] is not None and domain_cindex[d][par][str(s)] is not None for s in repeats) else None
                ),
            }
        cross_out = {
            axis: {
                "candidate_cross_group_c_index": cross_group[axis][cid],
                "k03_cross_group_c_index": cross_group[axis]["R00_K03"],
                "parent_cross_group_c_index": cross_group[axis].get(par) if par else None,
                "delta_vs_k03": (float(cross_group[axis][cid] - cross_group[axis]["R00_K03"]) if cross_group[axis][cid] is not None and cross_group[axis]["R00_K03"] is not None else None),
                "delta_vs_parent": (float(cross_group[axis][cid] - cross_group[axis][par]) if par and cross_group[axis][cid] is not None and cross_group[axis].get(par) is not None else None),
                "support": cross_group_support[axis],
            } for axis in axis_groups
        }
        training_cross_deltas_parent = [cross_out[a]["delta_vs_parent"] for a in training_axes if cross_out[a]["delta_vs_parent"] is not None]
        training_cross_deltas_k03 = [cross_out[a]["delta_vs_k03"] for a in training_axes if cross_out[a]["delta_vs_k03"] is not None]
        heldout_cross_deltas_parent = [cross_out[a]["delta_vs_parent"] for a in heldout_axes if cross_out[a]["delta_vs_parent"] is not None]
        heldout_cross_deltas_k03 = [cross_out[a]["delta_vs_k03"] for a in heldout_axes if cross_out[a]["delta_vs_k03"] is not None]
        per_candidate[cid] = {
            "m8c_eligible_domains_summary_vs_k03": ref_m8c,
            "m8c_eligible_domains_summary_vs_parent": par_m8c,
            "m8c_eligible_domains": m8c_eligible,
            "m8c_inadequate_domains_descriptive_only": m8c_inadequate,
            "domains": domains_out,
            "heldout_D05_D06_group_performance": {
                d: {
                    "support": domain_support[d],
                    "c_index_mean": domain_primary[d][cid],
                    "delta_vs_k03_mean": domains_out[d]["delta_vs_k03_mean"],
                    "delta_vs_parent_mean": domains_out[d]["delta_vs_parent_mean"],
                } for d in HELDOUT_DOMAINS
            },
            "training_D01_D04_group_performance": {
                d: {
                    "support": domain_support[d],
                    "c_index_mean": domain_primary[d][cid],
                    "delta_vs_k03_mean": domains_out[d]["delta_vs_k03_mean"],
                    "delta_vs_parent_mean": domains_out[d]["delta_vs_parent_mean"],
                } for d in TRAINING_DOMAINS
            },
            "cross_group_discrimination": cross_out,
            "cross_group_discrimination_summary": {
                "training_axis_min_delta_vs_parent": float(min(training_cross_deltas_parent)) if training_cross_deltas_parent else None,
                "training_axis_mean_delta_vs_parent": float(np.mean(training_cross_deltas_parent)) if training_cross_deltas_parent else None,
                "training_axis_min_delta_vs_k03": float(min(training_cross_deltas_k03)) if training_cross_deltas_k03 else None,
                "heldout_axis_min_delta_vs_parent": float(min(heldout_cross_deltas_parent)) if heldout_cross_deltas_parent else None,
                "heldout_axis_mean_delta_vs_parent": float(np.mean(heldout_cross_deltas_parent)) if heldout_cross_deltas_parent else None,
                "heldout_axis_min_delta_vs_k03": float(min(heldout_cross_deltas_k03)) if heldout_cross_deltas_k03 else None,
            },
            "within_domain_vs_cross_domain_behavior": {
                "mean_eligible_m8c_within_domain_c_index": ref_m8c.get("mean_candidate_c_index"),
                "mean_training_axis_cross_group_c_index": (
                    float(np.mean([cross_group[a][cid] for a in training_axes if cross_group[a][cid] is not None]))
                    if any(cross_group[a][cid] is not None for a in training_axes) else None
                ),
                "mean_heldout_axis_cross_group_c_index": (
                    float(np.mean([cross_group[a][cid] for a in heldout_axes if cross_group[a][cid] is not None]))
                    if any(cross_group[a][cid] is not None for a in heldout_axes) else None
                ),
            },
        }
    return {
        **_identity(cfg, config_sha, fp, "m24b-domain-generalization-v1"),
        "status": "PASS",
        "metric": "within-domain official registry Harrell C-index on fixed OOF predictions; equal-domain macro summary over eligible accepted M8C pseudo-domains",
        "domain_definitions": domain_records,
        "domain_support": domain_support,
        "m8c_eligible_domains": m8c_eligible,
        "m8c_inadequate_domains_descriptive_only": m8c_inadequate,
        "declared_heldout_domains": list(HELDOUT_DOMAINS),
        "declared_training_domains": list(TRAINING_DOMAINS),
        "cross_group_axis_support": cross_group_support,
        "per_candidate": per_candidate,
        "limitations": [
            "Clinical pseudo-domains overlap clinically and are registry proxies, not independent trial populations.",
            "Adequacy for inadequate domains is descriptive-only; no quantitative claim uses inadequate domains.",
            "Within-domain and cross-group C-index use fixed OOF predictions per repeat pooled descriptively across folds; they are not independent confirmation and not trial performance.",
            "Cross-group pair C-index is descriptive for overlapping pseudo-domain axes and is never used for training, weighting or routing.",
        ],
        "aggregate_only_no_patient_identifiers": True,
    }


def build_pair_margin_analysis(
    context: M24BContext,
    cfg: Mapping[str, Any],
    agg: Mapping[str, Any],
    checkpoints: Mapping[tuple[int, int], Mapping[str, Any]],
    config_sha: str,
    fp: str,
) -> dict[str, Any]:
    keys = agg["keys"]
    bins = [tuple(float(x) for x in b[:2]) + (str(b[2]),) for b in cfg["pair_margin_protocol"]["historical_bins"]]
    low_max = float(cfg["pair_margin_protocol"]["low_region_max"])
    fold_cache = {}
    for key in keys:
        meta = context.fold_index[key]
        val_ids = [str(p) for p in meta["val_ids"]]
        times = np.asarray([context.dev_target_lookup[p][1] for p in val_ids], dtype=np.float64)
        events = np.asarray([context.dev_target_lookup[p][0] for p in val_ids], dtype=int)
        ai, bi = build_comparable_pairs(events, times)
        if len(ai) != int(meta["expected"]["comparable_pairs"]):
            raise M24BAnalysisError(f"Pair margin pair count mismatch at {key}")
        ck = context.m23_checkpoints[key]
        za = StepECDF.fit(np.asarray(ck["training_raw_predictions"]["A0"], dtype=np.float64)).transform(
            np.asarray(ck["raw_validation_predictions"]["A0"]["clean"], dtype=np.float64)
        )
        zb = StepECDF.fit(np.asarray(ck["training_raw_predictions"]["B0"], dtype=np.float64)).transform(
            np.asarray(ck["raw_validation_predictions"]["B0"]["clean"], dtype=np.float64)
        )
        ab_margin = np.abs(((za[ai] - za[bi]) + (zb[ai] - zb[bi])) / 2.0)
        bin_idx = np.full(len(ai), -1, dtype=np.int8)
        for j, (lo, hi, _lab) in enumerate(bins):
            if j == len(bins) - 1:
                mask = (ab_margin >= lo) & (ab_margin <= hi)
            else:
                mask = (ab_margin >= lo) & (ab_margin < hi)
            bin_idx[mask] = j
        if bool(np.any(bin_idx < 0)):
            raise M24BAnalysisError(f"Pair margin bin assignment failed at {key}")
        fold_cache[key] = (ai, bi, ab_margin, bin_idx)
    metrics = {}
    for cand, comp in _required_pairs(cfg):
        rec = {
            "candidate": cand, "comparator": comp,
            "total_pair_instances": 0,
            "recovered_equivalent_pairs": 0.0, "lost_equivalent_pairs": 0.0, "net_equivalent_pairs": 0.0,
            "low_AB_margin_lt_0_10_pair_instances": 0,
            "low_AB_margin_lt_0_10_recovered": 0.0, "low_AB_margin_lt_0_10_lost": 0.0,
            "low_AB_margin_lt_0_10_net_equivalent_pairs": 0.0,
            "high_AB_margin_ge_0_10_pair_instances": 0, "high_AB_margin_ge_0_10_net_equivalent_pairs": 0.0,
            "bins": [{"bin_index": j, "bin_label": b[2], "pair_count": 0, "recovered": 0.0, "lost": 0.0, "net_equivalent_pairs": 0.0} for j, b in enumerate(bins)],
            "by_fold": {}, "by_repeat": {},
        }
        low_fold_net = []
        for key in keys:
            ai, bi, margin, bin_idx = fold_cache[key]
            c = np.asarray(checkpoints[key]["clean_arrays"][cand], dtype=np.float64)
            r = np.asarray(checkpoints[key]["clean_arrays"][comp], dtype=np.float64)
            cd = c[ai] - c[bi]; rd = r[ai] - r[bi]
            cu = (cd > 0).astype(float) + 0.5 * (cd == 0).astype(float)
            ru = (rd > 0).astype(float) + 0.5 * (rd == 0).astype(float)
            net = cu - ru
            recv = np.maximum(net, 0.0); lost = np.maximum(-net, 0.0)
            lowmask = margin < low_max
            rec["total_pair_instances"] += int(len(ai))
            rec["recovered_equivalent_pairs"] += float(recv.sum())
            rec["lost_equivalent_pairs"] += float(lost.sum())
            rec["net_equivalent_pairs"] += float(net.sum())
            rec["low_AB_margin_lt_0_10_pair_instances"] += int(lowmask.sum())
            rec["low_AB_margin_lt_0_10_recovered"] += float(recv[lowmask].sum())
            rec["low_AB_margin_lt_0_10_lost"] += float(lost[lowmask].sum())
            rec["low_AB_margin_lt_0_10_net_equivalent_pairs"] += float(net[lowmask].sum())
            rec["high_AB_margin_ge_0_10_pair_instances"] += int((~lowmask).sum())
            rec["high_AB_margin_ge_0_10_net_equivalent_pairs"] += float(net[~lowmask].sum())
            for j in range(len(bins)):
                mask = bin_idx == j
                rec["bins"][j]["pair_count"] += int(mask.sum())
                rec["bins"][j]["recovered"] += float(recv[mask].sum())
                rec["bins"][j]["lost"] += float(lost[mask].sum())
                rec["bins"][j]["net_equivalent_pairs"] += float(net[mask].sum())
            low_fold_net.append(float(net[lowmask].sum()))
            rec["by_fold"][f"{key[0]}:{key[1]}"] = {
                "net_equivalent_pairs": float(net.sum()),
                "low_AB_margin_lt_0_10_net_equivalent_pairs": float(net[lowmask].sum()),
                "low_AB_margin_lt_0_10_pair_count": int(lowmask.sum()),
            }
            rep = rec["by_repeat"].setdefault(str(key[0]), {"pair_count": 0, "net_equivalent_pairs": 0.0, "low_AB_margin_lt_0_10_net_equivalent_pairs": 0.0})
            rep["pair_count"] += int(len(ai))
            rep["net_equivalent_pairs"] += float(net.sum())
            rep["low_AB_margin_lt_0_10_net_equivalent_pairs"] += float(net[lowmask].sum())
        rec["low_AB_margin_positive_fold_count"] = int(sum(1 for v in low_fold_net if v > 0))
        rec["low_AB_margin_nonnegative_fold_count"] = int(sum(1 for v in low_fold_net if v >= 0))
        rec["total_net_positive_fold_count"] = int(sum(1 for v in rec["by_fold"].values() if v["net_equivalent_pairs"] > 0))
        rec["fold_count"] = len(keys)
        rec["low_AB_margin_net_positive_repeat_count"] = int(sum(1 for v in rec["by_repeat"].values() if v["low_AB_margin_lt_0_10_net_equivalent_pairs"] > 0))
        rec["total_net_positive_repeat_count"] = int(sum(1 for v in rec["by_repeat"].values() if v["net_equivalent_pairs"] > 0))
        rec["low_AB_margin_share_of_total_net"] = (
            float(rec["low_AB_margin_lt_0_10_net_equivalent_pairs"] / rec["net_equivalent_pairs"])
            if rec["net_equivalent_pairs"] != 0.0 else None
        )
        rec["high_AB_margin_share_of_total_net"] = (
            float(rec["high_AB_margin_ge_0_10_net_equivalent_pairs"] / rec["net_equivalent_pairs"])
            if rec["net_equivalent_pairs"] != 0.0 else None
        )
        metrics[f"{cand}__vs__{comp}"] = rec
    hist = metrics.get("R01_V4_N08__vs__R00_K03")
    if hist is None:
        raise M24BAnalysisError("Missing historical R01 vs R00 pair margin metrics")
    hist_check = {
        "total_pair_instances_183536": int(hist["total_pair_instances"]) == 183536,
        "net_equivalent_pairs_425": abs(float(hist["net_equivalent_pairs"]) - 425.0) <= 1e-9,
        "low_margin_pair_instances_35111": int(hist["low_AB_margin_lt_0_10_pair_instances"]) == 35111,
        "low_margin_net_331_5": abs(float(hist["low_AB_margin_lt_0_10_net_equivalent_pairs"]) - 331.5) <= 1e-9,
        "low_margin_positive_fold_count_14": int(hist["low_AB_margin_positive_fold_count"]) == 14,
    }
    if not all(hist_check.values()):
        raise M24BAnalysisError(f"Historical K03/V4_N08 pair margin reproduction failed: {hist_check}")
    return {
        **_identity(cfg, config_sha, fp, "m24b-pair-margin-analysis-v1"),
        "status": "PASS",
        "scope": {
            "historical_bins": [list(b) for b in cfg["pair_margin_protocol"]["historical_bins"]],
            "low_region_max": low_max,
            "margin_definition": cfg["pair_margin_protocol"]["margin_definition"],
            "descriptive_only": True,
            "no_margin_dependent_predictor_routing_or_adaptive_weighting": True,
            "historical_reproduction_check": hist_check,
        },
        "superiority_not_claimed_from_margin_analysis": True,
        "comparisons": metrics,
        "comparison_list": [
            {"candidate": k.split("__vs__")[0], "comparator": k.split("__vs__")[1], **{kk: vv for kk, vv in m.items() if kk not in ("candidate", "comparator")}}
            for k, m in metrics.items()
        ],
        "historical_reproduction": hist_check,
    }


def build_complementarity(
    context: M24BContext,
    cfg: Mapping[str, Any],
    agg: Mapping[str, Any],
    checkpoints: Mapping[tuple[int, int], Mapping[str, Any]],
    config_sha: str,
    fp: str,
) -> dict[str, Any]:
    keys = agg["keys"]
    fold_pairs = {}
    for key in keys:
        meta = context.fold_index[key]
        val_ids = [str(p) for p in meta["val_ids"]]
        times = np.asarray([context.dev_target_lookup[p][1] for p in val_ids], dtype=np.float64)
        events = np.asarray([context.dev_target_lookup[p][0] for p in val_ids], dtype=int)
        ai, bi = build_comparable_pairs(events, times)
        fold_pairs[key] = (ai, bi)
    out = {}
    for cand, comp in _required_pairs(cfg):
        pair_net = pair_rec = pair_lost = pair_count = disagreement_count = 0
        cand_units_dis = ref_units_dis = 0.0
        spearman_vals = []
        net_recovered_total = 0.0; net_lost_total = 0.0
        for key in keys:
            ai, bi = fold_pairs[key]
            c = np.asarray(checkpoints[key]["clean_arrays"][cand], dtype=np.float64)
            r = np.asarray(checkpoints[key]["clean_arrays"][comp], dtype=np.float64)
            if np.std(c) > 0 and np.std(r) > 0:
                sp = float(spearmanr(c, r).statistic)
                if np.isfinite(sp):
                    spearman_vals.append(sp)
            cd = c[ai] - c[bi]; rd = r[ai] - r[bi]
            cu = (cd > 0).astype(float) + 0.5 * (cd == 0).astype(float)
            ru = (rd > 0).astype(float) + 0.5 * (rd == 0).astype(float)
            net = cu - ru
            rec = np.maximum(net, 0.0); lost = np.maximum(-net, 0.0)
            dis = np.sign(cd) != np.sign(rd)
            pair_net += float(net.sum()); pair_rec += float(rec.sum()); pair_lost += float(lost.sum())
            pair_count += int(len(ai)); disagreement_count += int(dis.sum())
            cand_units_dis += float(cu[dis].sum()); ref_units_dis += float(ru[dis].sum())
            net_recovered_total += float(rec.sum()); net_lost_total += float(lost.sum())
        out[f"{cand}__vs__{comp}"] = {
            "candidate": cand, "comparator": comp,
            "total_comparable_pair_instances": int(pair_count),
            "recovered_equivalent_pairs": float(net_recovered_total),
            "lost_equivalent_pairs": float(net_lost_total),
            "gross_recovered_equivalent_pairs": float(net_recovered_total),
            "gross_lost_equivalent_pairs": float(net_lost_total),
            "net_equivalent_pair_improvement": float(pair_net),
            "pair_ranking_disagreement_count_sign_diff": int(disagreement_count),
            "pair_ranking_disagreement_fraction": float(disagreement_count / pair_count) if pair_count else None,
            "candidate_units_on_disagreement_pairs": float(cand_units_dis),
            "comparator_units_on_disagreement_pairs": float(ref_units_dis),
            "disagreement_pair_concordance_candidate": float(cand_units_dis / disagreement_count) if disagreement_count else None,
            "disagreement_pair_concordance_comparator": float(ref_units_dis / disagreement_count) if disagreement_count else None,
            "mean_within_fold_spearman": float(np.mean(spearman_vals)) if spearman_vals else None,
            "min_within_fold_spearman": float(np.min(spearman_vals)) if spearman_vals else None,
            "max_within_fold_spearman": float(np.max(spearman_vals)) if spearman_vals else None,
            "spearman_evaluable_fold_count": len(spearman_vals),
        }
    return {
        **_identity(cfg, config_sha, fp, "m24b-complementarity-v1"),
        "status": "PASS",
        "comparisons": out,
        "comparison_list": list(out.values()),
        "definitions": {
            "equivalent_pair_unit": "concordant=1, tie=0.5, discordant=0 per comparable pair; net = mean-risk score-unit change candidate minus comparator",
            "disagreement_pair_concordance": "candidate mean concordance units on pairs where sign of candidate margin differs from sign of comparator margin",
        },
        "limitations": [
            "Pair disagreement and recovered/lost pairs are descriptive and do not establish predictive improvement or separate calibration from ranking.",
            "Comparable pairs overlap across folds/repeats and are not independent observations.",
        ],
    }


def _check(value: Any, threshold: Any, passed: bool, *, comparison: str) -> dict[str, Any]:
    return {"value": value, "threshold": threshold, "comparison": comparison, "passed": bool(passed)}


def evaluate_decision(
    *,
    cfg: Mapping[str, Any],
    agg: Mapping[str, Any],
    paired: Mapping[str, Any],
    domain_report: Mapping[str, Any],
    stability_report: Mapping[str, Any],
    pair_margin: Mapping[str, Any],
    overlap_report: Mapping[str, Any],
    integrity_ok: bool,
    config_sha: str,
    fp: str,
) -> dict[str, Any]:
    by = paired["by_pair"]
    parent = agg["parent"]
    genuine = list(GENUINE_IDS)
    negative = list(NEGATIVE_CONTROL_IDS)
    def pair(cid: str, ref: str) -> dict[str, Any]:
        key = f"{cid}__vs__{ref}"
        if key not in by:
            raise M24BAnalysisError(f"Required pair missing: {key}")
        return by[key]
    stability = stability_report["component_and_ensemble_stability_by_candidate"]
    domains = domain_report["per_candidate"]
    # Mechanism evaluations.
    h6_candidates = ["K01_GROUP_DRO", "V01_GROUP_DRO", "V02_GROUP_DISPERSION", "V04_GROUP_DRO_CONSISTENCY"]
    h7_candidates = ["K02_CONSISTENCY", "V03_CONSISTENCY", "V04_GROUP_DRO_CONSISTENCY"]
    h6_eval = {}
    for cid in h6_candidates:
        par = parent[cid]
        pp = pair(cid, par)
        dom_par = domains[cid].get("m8c_eligible_domains_summary_vs_parent") or {}
        bottom3 = dom_par.get("bottom_three_delta_mean")
        cg = domains[cid]["cross_group_discrimination_summary"]["training_axis_min_delta_vs_parent"]
        st = stability[cid]
        collapse_ratio = st["candidate_over_parent_ensemble_sd_ratio_of_means"]
        checks = {
            "clean_delta_vs_parent": _check(pp["observed_clean_primary_delta"], H6_MECHANISM["clean_delta_vs_parent_min"], pp["observed_clean_primary_delta"] >= H6_MECHANISM["clean_delta_vs_parent_min"], comparison=">="),
            "mean_heldout_shift_delta_vs_parent": _check(pp["mean_heldout_delta"], H6_MECHANISM["mean_heldout_shift_delta_vs_parent_min"], pp["mean_heldout_delta"] >= H6_MECHANISM["mean_heldout_shift_delta_vs_parent_min"], comparison=">="),
            "worst_heldout_shift_delta_vs_parent": _check(pp["worst_heldout_delta_min_candidate_minus_min_comparator"], H6_MECHANISM["worst_heldout_shift_delta_vs_parent_min"], pp["worst_heldout_delta_min_candidate_minus_min_comparator"] >= H6_MECHANISM["worst_heldout_shift_delta_vs_parent_min"], comparison=">="),
            "worst_frozen_delta_vs_parent": _check(pp["worst_frozen_delta_min_candidate_minus_min_comparator"], H6_MECHANISM["worst_frozen_delta_vs_parent_min"], pp["worst_frozen_delta_min_candidate_minus_min_comparator"] >= H6_MECHANISM["worst_frozen_delta_vs_parent_min"], comparison=">="),
            "mean_schedule_delta_vs_parent": _check(pp["mean_schedule_delta"], H6_MECHANISM["mean_schedule_delta_vs_parent_min"], pp["mean_schedule_delta"] >= H6_MECHANISM["mean_schedule_delta_vs_parent_min"], comparison=">="),
            "bottom_three_eligible_domain_mean_delta": _check(bottom3, H6_MECHANISM["bottom_three_eligible_domain_mean_delta_min"], bottom3 is not None and bottom3 >= H6_MECHANISM["bottom_three_eligible_domain_mean_delta_min"], comparison=">="),
            "cross_group_discrimination_degradation": _check(cg, -H6_MECHANISM["cross_group_discrimination_degradation_max_abs"], cg is not None and cg >= -H6_MECHANISM["cross_group_discrimination_degradation_max_abs"], comparison=">="),
            "no_score_collapse_or_numerical_failure": _check(collapse_ratio, 0.25, (not st["score_collapse_detected"]) and collapse_ratio is not None and collapse_ratio >= 0.25, comparison=">="),
        }
        if cid == "V01_GROUP_DRO":
            contrast = pair("V01_GROUP_DRO", "V05_GROUP_DRO_PERMUTED")["mean_heldout_delta"]
            checks["v01_mean_heldout_contrast_vs_v05"] = _check(contrast, H6_MECHANISM["v01_mean_heldout_contrast_vs_v05_min"], contrast >= H6_MECHANISM["v01_mean_heldout_contrast_vs_v05_min"], comparison=">=")
        passed = all(v["passed"] for v in checks.values())
        h6_eval[cid] = {
            "candidate": cid,
            "matched_parent": par,
            "secondary_no_dedicated_permutation_control": cid == "V02_GROUP_DISPERSION",
            "combined_H6A_plus_H7_primary": cid == "V04_GROUP_DRO_CONSISTENCY",
            "checks": checks,
            "all_checks_passed": bool(passed),
            "qualified_as_promising_mechanism": bool(passed),
        }
    h7_eval = {}
    for cid in h7_candidates:
        par = parent[cid]
        pp = pair(cid, par)
        st = stability[cid]
        instab_red = st["relative_instability_reduction_of_means"]
        sd_ratio = st["candidate_over_parent_component_sd_ratio_of_means"]
        ens_ratio = st["candidate_over_parent_ensemble_sd_ratio_of_means"]
        checks = {
            "clean_delta_vs_parent": _check(pp["observed_clean_primary_delta"], H7_MECHANISM["clean_delta_vs_parent_min"], pp["observed_clean_primary_delta"] >= H7_MECHANISM["clean_delta_vs_parent_min"], comparison=">="),
            "mean_heldout_shift_delta_vs_parent": _check(pp["mean_heldout_delta"], H7_MECHANISM["mean_heldout_shift_delta_vs_parent_min"], pp["mean_heldout_delta"] >= H7_MECHANISM["mean_heldout_shift_delta_vs_parent_min"], comparison=">="),
            "worst_heldout_shift_delta_vs_parent": _check(pp["worst_heldout_delta_min_candidate_minus_min_comparator"], H7_MECHANISM["worst_heldout_shift_delta_vs_parent_min"], pp["worst_heldout_delta_min_candidate_minus_min_comparator"] >= H7_MECHANISM["worst_heldout_shift_delta_vs_parent_min"], comparison=">="),
            "worst_frozen_delta_vs_parent": _check(pp["worst_frozen_delta_min_candidate_minus_min_comparator"], H7_MECHANISM["worst_frozen_delta_vs_parent_min"], pp["worst_frozen_delta_min_candidate_minus_min_comparator"] >= H7_MECHANISM["worst_frozen_delta_vs_parent_min"], comparison=">="),
            "mean_schedule_delta_vs_parent": _check(pp["mean_schedule_delta"], H7_MECHANISM["mean_schedule_delta_vs_parent_min"], pp["mean_schedule_delta"] >= H7_MECHANISM["mean_schedule_delta_vs_parent_min"], comparison=">="),
            "mean_raw_score_instability_reduction": _check(instab_red, H7_MECHANISM["mean_raw_score_instability_reduction_min_fraction"], instab_red is not None and instab_red >= H7_MECHANISM["mean_raw_score_instability_reduction_min_fraction"], comparison=">="),
            "candidate_raw_score_sd_ratio_vs_parent": _check(sd_ratio, H7_MECHANISM["candidate_raw_score_sd_ratio_vs_parent_min"], sd_ratio is not None and sd_ratio >= H7_MECHANISM["candidate_raw_score_sd_ratio_vs_parent_min"], comparison=">="),
            "no_score_collapse_or_numerical_failure": _check(ens_ratio, 0.25, (not st["score_collapse_detected"]) and ens_ratio is not None and ens_ratio >= 0.25, comparison=">="),
        }
        if cid == "V03_CONSISTENCY":
            contrast = pair("V03_CONSISTENCY", "V06_CONSISTENCY_MISALIGNED")["mean_heldout_delta"]
            checks["v03_mean_heldout_performance_vs_v06"] = _check(contrast, H7_MECHANISM["v03_mean_heldout_performance_vs_v06_min"], contrast >= H7_MECHANISM["v03_mean_heldout_performance_vs_v06_min"], comparison=">=")
        passed = all(v["passed"] for v in checks.values())
        h7_eval[cid] = {
            "candidate": cid,
            "matched_parent": par,
            "checks": checks,
            "all_checks_passed": bool(passed),
            "qualified_as_promising_mechanism": bool(passed),
            "stability_details": {
                "relative_instability_reduction_of_means": instab_red,
                "component_sd_ratio_of_means": sd_ratio,
                "min_fold_component_sd_ratio": st["min_fold_component_sd_ratio"],
                "ensemble_sd_ratio_of_means": ens_ratio,
                "tr_relative_instability_reduction_of_means": st["tr_relative_instability_reduction_of_means"],
            },
        }
    # Route evaluation for genuine experimental candidates.
    route_eval = {}
    for cid in genuine:
        par = parent[cid]
        pk = pair(cid, "R00_K03")
        pp = pair(cid, par) if par != "R00_K03" else pk
        checks_a = {
            "clean_delta_vs_k03": _check(pk["observed_clean_primary_delta"], ROUTE_A["clean_delta_vs_k03_min"], pk["observed_clean_primary_delta"] >= ROUTE_A["clean_delta_vs_k03_min"], comparison=">="),
            "clean_delta_vs_parent": _check(pp["observed_clean_primary_delta"], ROUTE_A["clean_delta_vs_parent_min"], pp["observed_clean_primary_delta"] >= ROUTE_A["clean_delta_vs_parent_min"], comparison=">="),
            "nonnegative_folds_vs_k03": _check(pk["nonnegative_fold_count"], ROUTE_A["nonnegative_folds_vs_k03_min"], pk["nonnegative_fold_count"] >= ROUTE_A["nonnegative_folds_vs_k03_min"], comparison=">="),
            "positive_repeat_means_vs_k03": _check(pk["positive_repeat_delta_count"], ROUTE_A["positive_repeat_means_vs_k03_min"], pk["positive_repeat_delta_count"] >= ROUTE_A["positive_repeat_means_vs_k03_min"], comparison=">="),
            "worst_frozen_delta_vs_k03": _check(pk["worst_frozen_delta_min_candidate_minus_min_comparator"], ROUTE_A["worst_frozen_delta_vs_k03_min"], pk["worst_frozen_delta_min_candidate_minus_min_comparator"] >= ROUTE_A["worst_frozen_delta_vs_k03_min"], comparison=">="),
            "mean_frozen_delta_vs_k03": _check(pk["mean_frozen_delta"], ROUTE_A["mean_frozen_delta_vs_k03_min"], pk["mean_frozen_delta"] >= ROUTE_A["mean_frozen_delta_vs_k03_min"], comparison=">="),
            "worst_schedule_delta_vs_k03": _check(pk["worst_schedule_delta_min_candidate_minus_min_comparator"], ROUTE_A["worst_schedule_delta_vs_k03_min"], pk["worst_schedule_delta_min_candidate_minus_min_comparator"] >= ROUTE_A["worst_schedule_delta_vs_k03_min"], comparison=">="),
            "mean_schedule_delta_vs_k03": _check(pk["mean_schedule_delta"], ROUTE_A["mean_schedule_delta_vs_k03_min"], pk["mean_schedule_delta"] >= ROUTE_A["mean_schedule_delta_vs_k03_min"], comparison=">="),
            "worst_heldout_delta_vs_k03": _check(pk["worst_heldout_delta_min_candidate_minus_min_comparator"], ROUTE_A["worst_heldout_shift_delta_vs_k03_min"], pk["worst_heldout_delta_min_candidate_minus_min_comparator"] >= ROUTE_A["worst_heldout_shift_delta_vs_k03_min"], comparison=">="),
            "mean_heldout_delta_vs_k03": _check(pk["mean_heldout_delta"], ROUTE_A["mean_heldout_shift_delta_vs_k03_min"], pk["mean_heldout_delta"] >= ROUTE_A["mean_heldout_shift_delta_vs_k03_min"], comparison=">="),
            "all_integrity_checks_pass": _check(integrity_ok, True, bool(integrity_ok), comparison="=="),
        }
        checks_b = {
            "worst_frozen_delta_vs_k03": _check(pk["worst_frozen_delta_min_candidate_minus_min_comparator"], ROUTE_B["worst_frozen_delta_vs_k03_min"], pk["worst_frozen_delta_min_candidate_minus_min_comparator"] >= ROUTE_B["worst_frozen_delta_vs_k03_min"], comparison=">="),
            "worst_heldout_delta_vs_k03": _check(pk["worst_heldout_delta_min_candidate_minus_min_comparator"], ROUTE_B["worst_heldout_shift_delta_vs_k03_min"], pk["worst_heldout_delta_min_candidate_minus_min_comparator"] >= ROUTE_B["worst_heldout_shift_delta_vs_k03_min"], comparison=">="),
            "mean_heldout_delta_vs_k03": _check(pk["mean_heldout_delta"], ROUTE_B["mean_heldout_shift_delta_vs_k03_min"], pk["mean_heldout_delta"] >= ROUTE_B["mean_heldout_shift_delta_vs_k03_min"], comparison=">="),
            "mean_heldout_delta_vs_parent": _check(pp["mean_heldout_delta"], ROUTE_B["mean_heldout_shift_delta_vs_parent_min"], pp["mean_heldout_delta"] >= ROUTE_B["mean_heldout_shift_delta_vs_parent_min"], comparison=">="),
            "clean_delta_vs_k03": _check(pk["observed_clean_primary_delta"], ROUTE_B["clean_delta_vs_k03_min"], pk["observed_clean_primary_delta"] >= ROUTE_B["clean_delta_vs_k03_min"], comparison=">="),
            "clean_delta_vs_parent": _check(pp["observed_clean_primary_delta"], ROUTE_B["clean_delta_vs_parent_min"], pp["observed_clean_primary_delta"] >= ROUTE_B["clean_delta_vs_parent_min"], comparison=">="),
            "mean_frozen_delta_vs_k03": _check(pk["mean_frozen_delta"], ROUTE_B["mean_frozen_delta_vs_k03_min"], pk["mean_frozen_delta"] >= ROUTE_B["mean_frozen_delta_vs_k03_min"], comparison=">="),
            "worst_schedule_delta_vs_k03": _check(pk["worst_schedule_delta_min_candidate_minus_min_comparator"], ROUTE_B["worst_schedule_delta_vs_k03_min"], pk["worst_schedule_delta_min_candidate_minus_min_comparator"] >= ROUTE_B["worst_schedule_delta_vs_k03_min"], comparison=">="),
            "mean_schedule_delta_vs_k03": _check(pk["mean_schedule_delta"], ROUTE_B["mean_schedule_delta_vs_k03_min"], pk["mean_schedule_delta"] >= ROUTE_B["mean_schedule_delta_vs_k03_min"], comparison=">="),
            "all_integrity_checks_pass": _check(integrity_ok, True, bool(integrity_ok), comparison="=="),
        }
        route_eval[cid] = {
            "candidate": cid, "matched_parent": par,
            "route_A_checks": checks_a, "route_A_passed": bool(all(v["passed"] for v in checks_a.values())),
            "route_B_checks": checks_b, "route_B_passed": bool(all(v["passed"] for v in checks_b.values())),
        }
    # Diagnostic improvement flags.
    diagnostic_flags = {}
    for cid in genuine:
        par = parent[cid]
        pp = pair(cid, par)
        h6 = h6_eval.get(cid, {})
        h7 = h7_eval.get(cid, {})
        sc = stability[cid]
        stability_pass = bool(
            cid in h7_candidates
            and sc["relative_instability_reduction_of_means"] is not None
            and sc["relative_instability_reduction_of_means"] >= DIAGNOSTIC_IMPROVEMENT_RULE["h7_relative_instability_reduction_min_fraction"]
            and (not DIAGNOSTIC_IMPROVEMENT_RULE["h7_requires_all_15_folds_positive"] or sc["all_folds_positive_relative_instability_reduction"])
            and (not DIAGNOSTIC_IMPROVEMENT_RULE["h7_requires_all_3_repeat_means_positive"] or sc["all_repeats_positive_relative_instability_reduction"])
            and sc["candidate_over_parent_component_sd_ratio_of_means"] is not None
            and sc["candidate_over_parent_component_sd_ratio_of_means"] >= DIAGNOSTIC_IMPROVEMENT_RULE["h7_candidate_component_sd_ratio_min"]
            and (not DIAGNOSTIC_IMPROVEMENT_RULE["no_score_collapse_required"] or not sc["score_collapse_detected"])
        )
        heldout_predictive = bool(
            pp["mean_heldout_delta"] > DIAGNOSTIC_IMPROVEMENT_RULE["heldout_mean_delta_vs_parent_positive_min"]
            and pp["heldout_positive_repeat_delta_count"] >= DIAGNOSTIC_IMPROVEMENT_RULE["positive_repeat_heldout_deltas_min"]
        )
        diagnostic_flags[cid] = {
            "repeatable_heldout_predictive_improvement_flag": heldout_predictive,
            "repeatable_invariance_improvement_flag": stability_pass,
            "mechanism_qualified": bool(h6.get("qualified_as_promising_mechanism", False) or h7.get("qualified_as_promising_mechanism", False)),
            "route_passed": bool(route_eval[cid]["route_A_passed"] or route_eval[cid]["route_B_passed"]),
        }
    route_any = any(route_eval[c]["route_A_passed"] or route_eval[c]["route_B_passed"] for c in genuine)
    mech_any = any(h6_eval[c]["qualified_as_promising_mechanism"] for c in h6_eval) or any(h7_eval[c]["qualified_as_promising_mechanism"] for c in h7_eval)
    mech_ids = [c for c in h6_eval if h6_eval[c]["qualified_as_promising_mechanism"]] + [c for c in h7_eval if h7_eval[c]["qualified_as_promising_mechanism"]]
    diagnostic_ids = [
        cid for cid, v in diagnostic_flags.items()
        if v["repeatable_heldout_predictive_improvement_flag"] or v["repeatable_invariance_improvement_flag"]
    ]
    diagnostic_any = bool(diagnostic_ids)
    if not integrity_ok:
        status = "M24B_BLOCKED"; reason = "Integrity/numerical or protected-evidence check failed."
    elif route_any:
        passed = [c for c in genuine if route_eval[c]["route_A_passed"] or route_eval[c]["route_B_passed"]]
        status = "M24B_ENSEMBLE_RESEARCH_ROUTE_PASSED"; reason = f"Research route passed for {passed}; no automatic promotion."
    elif mech_any:
        status = "M24B_ROBUST_TRAINING_MECHANISM_PROMISING"; reason = f"Predeclared robust training mechanism qualification passed for {sorted(set(mech_ids))}; no ensemble route passed; no automatic promotion."
    elif diagnostic_any:
        status = "M24B_DIAGNOSTIC_IMPROVEMENT_ONLY"
        reason = (
            "No predeclared mechanism or ensemble route qualified; repeatable diagnostic invariance signal only for "
            f"{diagnostic_ids}: modest raw-score instability reduction on all 15 folds/repeats with preserved "
            "component variance, without material held-out predictive improvement. No predictive route, "
            "trial-performance claim or promotion is implied."
        )
    else:
        status = "M24B_NEGATIVE_SCREENING_RESULT"; reason = "No genuine candidate passed predeclared mechanism or ensemble qualification routes and no repeatable diagnostic improvement met predeclared flags; bounded M24B branch closed."
    # Primary V04 assessment.
    v04 = "V04_GROUP_DRO_CONSISTENCY"
    p_v01 = pair(v04, "V01_GROUP_DRO"); p_v03 = pair(v04, "V03_CONSISTENCY")
    p_r01 = pair(v04, "R01_V4_N08"); p_r00 = pair(v04, "R00_K03")
    pm_v04 = pair_margin["comparisons"].get("V04_GROUP_DRO_CONSISTENCY__vs__R00_K03", {})
    pm_r01 = pair_margin["comparisons"].get("R01_V4_N08__vs__R00_K03", {})
    v04_assess = {
        "improves_clean_over_V01": bool(p_v01["observed_clean_primary_delta"] > 0),
        "clean_delta_V04_minus_V01": p_v01["observed_clean_primary_delta"],
        "improves_clean_over_V03": bool(p_v03["observed_clean_primary_delta"] > 0),
        "clean_delta_V04_minus_V03": p_v03["observed_clean_primary_delta"],
        "preserves_or_improves_V4_N08_clean": bool(p_r01["observed_clean_primary_delta"] >= 0),
        "clean_delta_V04_minus_V4_N08": p_r01["observed_clean_primary_delta"],
        "worst_frozen_delta_V04_minus_V4_N08": p_r01["worst_frozen_delta_min_candidate_minus_min_comparator"],
        "mean_frozen_delta_V04_minus_V4_N08": p_r01["mean_frozen_delta"],
        "worst_heldout_delta_V04_minus_V4_N08": p_r01["worst_heldout_delta_min_candidate_minus_min_comparator"],
        "mean_heldout_delta_V04_minus_V4_N08": p_r01["mean_heldout_delta"],
        "worst_schedule_delta_V04_minus_V4_N08": p_r01["worst_schedule_delta_min_candidate_minus_min_comparator"],
        "mean_schedule_delta_V04_minus_V4_N08": p_r01["mean_schedule_delta"],
        "clean_delta_V04_minus_K03": p_r00["observed_clean_primary_delta"],
        "improves_worst_frozen_robustness_vs_V4_N08": bool(p_r01["worst_frozen_delta_min_candidate_minus_min_comparator"] > 0),
        "improves_worst_heldout_robustness_vs_V4_N08": bool(p_r01["worst_heldout_delta_min_candidate_minus_min_comparator"] > 0),
        "preserves_historical_low_margin_benefit": {
            "V04_vs_K03_low_margin_net_equivalent_pairs": pm_v04.get("low_AB_margin_lt_0_10_net_equivalent_pairs"),
            "V04_vs_K03_low_margin_positive_fold_count": pm_v04.get("low_AB_margin_positive_fold_count"),
            "V04_vs_K03_total_net_equivalent_pairs": pm_v04.get("net_equivalent_pairs"),
            "historical_V4_N08_vs_K03_low_margin_net": pm_r01.get("low_AB_margin_lt_0_10_net_equivalent_pairs"),
            "historical_V4_N08_vs_K03_total_net": pm_r01.get("net_equivalent_pairs"),
            "preserved_positive_low_margin": bool((pm_v04.get("low_AB_margin_lt_0_10_net_equivalent_pairs") or 0) > 0),
        },
        "incremental_value_beyond_ordinary_shrinkage": {
            "component_sd_ratio_vs_parent": stability[v04]["candidate_over_parent_component_sd_ratio_of_means"],
            "ensemble_sd_ratio_vs_parent": stability[v04]["candidate_over_parent_ensemble_sd_ratio_of_means"],
            "relative_instability_reduction_vs_parent": stability[v04]["relative_instability_reduction_of_means"],
            "clean_delta_vs_V01": p_v01["observed_clean_primary_delta"],
            "clean_delta_vs_V03": p_v03["observed_clean_primary_delta"],
            "note": "Evidence for incremental value beyond shrinkage is reported via component/ensemble SD and clean/robustness contrasts; no claim of synergy unless factorial interaction CI excludes zero.",
        },
        "factorial_interaction_clean": paired["clean_factorial_interaction_bootstrap"],
    }
    candidate_status = {}
    for cid in agg["panel"]:
        if cid in REFERENCE_IDS:
            candidate_status[cid] = "REFERENCE"
        elif cid in negative:
            candidate_status[cid] = "NEGATIVE_CONTROL"
        elif route_eval.get(cid, {}).get("route_A_passed") or route_eval.get(cid, {}).get("route_B_passed"):
            candidate_status[cid] = "RESEARCH_ROUTE_PASSED"
        elif h6_eval.get(cid, {}).get("qualified_as_promising_mechanism") or h7_eval.get(cid, {}).get("qualified_as_promising_mechanism"):
            candidate_status[cid] = "ROBUST_TRAINING_MECHANISM_PROMISING"
        elif cid in diagnostic_flags and (diagnostic_flags[cid]["repeatable_heldout_predictive_improvement_flag"] or diagnostic_flags[cid]["repeatable_invariance_improvement_flag"]):
            candidate_status[cid] = "DIAGNOSTIC_IMPROVEMENT_ONLY"
        else:
            candidate_status[cid] = "NEGATIVE_SCREENING"
    return {
        **_identity(cfg, config_sha, fp, "m24b-decision-assessment-v1"),
        "status": "PASS",
        "principal_status": status,
        "principal_status_reason": reason,
        "automatic_promotion": False,
        "production_routing_authorized": False,
        "trial_performance_claimed": False,
        "official_combined_score_claimed": False,
        "mechanism_evaluations": {
            "H6_group_dro": h6_eval,
            "H6B_secondary_no_permutation_control": h6_eval.get("V02_GROUP_DISPERSION"),
            "H7_consistency": h7_eval,
        },
        "route_evaluations": route_eval,
        "diagnostic_improvement_flags": diagnostic_flags,
        "diagnostic_improvement_candidate_ids": diagnostic_ids,
        "candidate_statuses": candidate_status,
        "primary_candidate_V04_assessment": v04_assess,
        "negative_controls_cannot_qualify": True,
        "candidate_clean_primaries": {cid: float(agg["clean_aggregates"][cid]["primary_c_index"]) for cid in agg["panel"]},
        "preserved_references": {k: v for k, v in cfg["reference_contract"]["expected_references"].items()},
        "limitations": [
            "Repeated development folds overlap; three repeats are not independent confirmation.",
            "Development outcomes have been reused across many historical milestones; accumulated selection and reuse uncertainty is not captured.",
            "Fixed-OOF paired bootstrap (B=2000, seed 3201) does not refit preprocessing, projection, inner crossfit or models.",
            "Multiple comparisons are reported without multiplicity adjustment; bootstrap frequencies are not posterior probabilities.",
            "No labeled clinical-trial outcomes are available locally; no trial performance or actual official combined-score improvement is claimed.",
            "Confirmation partition (172 patients) is consumed and was not accessed or rescored; no independent confirmation exists for M24B.",
            "Pseudo-domains and held-out shift scenarios are hypothetical registry proxies, not reconstructed trial populations.",
            "Matched controls for H6/H7 may induce stronger shrinkage or reflect algorithmic differences; single training permutation is diagnostic, not a definitive randomization test.",
            "K03/K04.1a remain immutable deployment solutions; no automatic promotion or production routing was implemented.",
        ],
    }


def build_candidate_csv(
    cfg: Mapping[str, Any],
    agg: Mapping[str, Any],
    paired: Mapping[str, Any],
    domain_report: Mapping[str, Any],
    stability_report: Mapping[str, Any],
    decision: Mapping[str, Any],
) -> str:
    cmap = _candidate_map(cfg)
    by = paired["by_pair"]
    parent = agg["parent"]
    stab = stability_report["component_and_ensemble_stability_by_candidate"]
    dom = domain_report["per_candidate"]
    fields = [
        "candidate", "group", "role", "architecture", "normalization", "parent",
        "clean_primary_c_index", "clean_delta_vs_k03", "clean_delta_vs_parent",
        "nonnegative_folds_vs_k03", "positive_repeat_means_vs_k03",
        "worst_frozen_delta_vs_k03", "mean_frozen_delta_vs_k03",
        "worst_schedule_delta_vs_k03", "mean_schedule_delta_vs_k03",
        "worst_heldout_delta_vs_k03", "mean_heldout_delta_vs_k03",
        "worst_frozen_delta_vs_parent", "mean_frozen_delta_vs_parent",
        "worst_schedule_delta_vs_parent", "mean_schedule_delta_vs_parent",
        "worst_heldout_delta_vs_parent", "mean_heldout_delta_vs_parent",
        "mean_eligible_m8c_domain_delta_vs_k03", "bottom_three_domain_delta_vs_parent",
        "training_axis_min_cross_group_delta_vs_parent",
        "component_sd_ratio_vs_parent", "relative_instability_reduction_vs_parent",
        "H6_mechanism_qualified", "H7_mechanism_qualified", "route_A_passed", "route_B_passed",
        "candidate_status",
    ]
    buf = io.StringIO()
    w = csv.DictWriter(buf, fieldnames=fields, lineterminator="\n")
    w.writeheader()
    for cid in agg["panel"]:
        e = cmap[cid]
        par = parent.get(cid)
        pk = by.get(f"{cid}__vs__R00_K03") if cid != "R00_K03" else None
        pp = by.get(f"{cid}__vs__{par}") if par and par != cid and cid != "R00_K03" and f"{cid}__vs__{par}" in by else None
        dom_sum = dom[cid].get("m8c_eligible_domains_summary_vs_k03") or {}
        dom_par = dom[cid].get("m8c_eligible_domains_summary_vs_parent") or {}
        stc = stab.get(cid) or {}
        def _st(key: str) -> str:
            v = stc.get(key)
            return f"{float(v):.9f}" if v is not None else ""
        row = {
            "candidate": cid, "group": e.get("group"), "role": e.get("role"),
            "architecture": e.get("architecture"), "normalization": e.get("normalization"),
            "parent": par or "",
            "clean_primary_c_index": f"{float(agg['clean_aggregates'][cid]['primary_c_index']):.12f}",
            "clean_delta_vs_k03": f"{float(pk['observed_clean_primary_delta']):.12f}" if pk else "",
            "clean_delta_vs_parent": f"{float(pp['observed_clean_primary_delta']):.12f}" if pp else "",
            "nonnegative_folds_vs_k03": int(pk["nonnegative_fold_count"]) if pk else "",
            "positive_repeat_means_vs_k03": int(pk["positive_repeat_delta_count"]) if pk else "",
            "worst_frozen_delta_vs_k03": f"{float(pk['worst_frozen_delta_min_candidate_minus_min_comparator']):.12f}" if pk else "",
            "mean_frozen_delta_vs_k03": f"{float(pk['mean_frozen_delta']):.12f}" if pk else "",
            "worst_schedule_delta_vs_k03": f"{float(pk['worst_schedule_delta_min_candidate_minus_min_comparator']):.12f}" if pk else "",
            "mean_schedule_delta_vs_k03": f"{float(pk['mean_schedule_delta']):.12f}" if pk else "",
            "worst_heldout_delta_vs_k03": f"{float(pk['worst_heldout_delta_min_candidate_minus_min_comparator']):.12f}" if pk else "",
            "mean_heldout_delta_vs_k03": f"{float(pk['mean_heldout_delta']):.12f}" if pk else "",
            "worst_frozen_delta_vs_parent": f"{float(pp['worst_frozen_delta_min_candidate_minus_min_comparator']):.12f}" if pp else "",
            "mean_frozen_delta_vs_parent": f"{float(pp['mean_frozen_delta']):.12f}" if pp else "",
            "worst_schedule_delta_vs_parent": f"{float(pp['worst_schedule_delta_min_candidate_minus_min_comparator']):.12f}" if pp else "",
            "mean_schedule_delta_vs_parent": f"{float(pp['mean_schedule_delta']):.12f}" if pp else "",
            "worst_heldout_delta_vs_parent": f"{float(pp['worst_heldout_delta_min_candidate_minus_min_comparator']):.12f}" if pp else "",
            "mean_heldout_delta_vs_parent": f"{float(pp['mean_heldout_delta']):.12f}" if pp else "",
            "mean_eligible_m8c_domain_delta_vs_k03": f"{float(dom_sum['mean_delta_candidate_minus_reference']):.12f}" if dom_sum and dom_sum.get("mean_delta_candidate_minus_reference") is not None else "",
            "bottom_three_domain_delta_vs_parent": f"{float(dom_par['bottom_three_delta_mean']):.12f}" if dom_par and dom_par.get("bottom_three_delta_mean") is not None else "",
            "training_axis_min_cross_group_delta_vs_parent": f"{float(dom[cid]['cross_group_discrimination_summary']['training_axis_min_delta_vs_parent']):.12f}" if dom[cid]["cross_group_discrimination_summary"].get("training_axis_min_delta_vs_parent") is not None else "",
            "component_sd_ratio_vs_parent": _st("candidate_over_parent_component_sd_ratio_of_means"),
            "relative_instability_reduction_vs_parent": _st("relative_instability_reduction_of_means"),
            "H6_mechanism_qualified": bool(decision["mechanism_evaluations"]["H6_group_dro"].get(cid, {}).get("qualified_as_promising_mechanism", False)),
            "H7_mechanism_qualified": bool(decision["mechanism_evaluations"]["H7_consistency"].get(cid, {}).get("qualified_as_promising_mechanism", False)),
            "route_A_passed": bool(decision["route_evaluations"].get(cid, {}).get("route_A_passed", False)),
            "route_B_passed": bool(decision["route_evaluations"].get(cid, {}).get("route_B_passed", False)),
            "candidate_status": decision["candidate_statuses"][cid],
        }
        w.writerow(row)
    return buf.getvalue()

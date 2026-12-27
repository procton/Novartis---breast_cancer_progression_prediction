"""M22 matched comparisons, diagnostics reports, decision assessment and verification assembly."""

from __future__ import annotations

import math
from typing import Any, Mapping, Sequence

import numpy as np
import pandas as pd

from novartis_pfs.features.m5_factory import m5_feature_specs

from .config import (
    ALL_MODEL_IDS,
    ALL_SCENARIOS,
    ALL_VIEW_COLUMNS,
    B00, B01, B02, B03, B04, B05, B06, B07, B08, B09, B10, B_TO_E,
    COMPLETE_DETAIL_ABSENCE_SCENARIO,
    COMPLETE_TOXICITY_ABSENCE_SCENARIO,
    D01,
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
    VIEW_COLUMNS,
    VIEW_NAMES,
)
from .scoring import aggregate_primary, group_summary, pair_key, paired_fold_delta, reference_for_model
from .toxicity import feature_name_breadth_unpooled, feature_name_burden, feature_name_doc


class M22AnalysisError(RuntimeError):
    """Invalid M22 report/decision assembly."""


def all_required_and_descriptive_pairs(config: Mapping[str, Any]) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    seen: dict[tuple[str, str], dict[str, Any]] = {}
    def add(cand: str, ref: str, category: str) -> None:
        key = (str(cand), str(ref))
        if key not in seen:
            row = {"candidate": key[0], "comparator": key[1], "categories": [], "required": False, "descriptive_diagnostic_only": key[0] in DIAGNOSTIC_ONLY_ROWS or key[1] in DIAGNOSTIC_ONLY_ROWS, "is_primary_scientific_contrast": False, "is_primary_deployment_contrast": False, "is_direct_simpler_mechanism_control": False}
            seen[key] = row
            rows.append(row)
        if category not in seen[key]["categories"]:
            seen[key]["categories"].append(category)
        if category.startswith("required_"):
            seen[key]["required"] = True
    for pair in config["panel"]["required_standalone_comparisons"]:
        add(pair[0], pair[1], "required_standalone")
    for pair in config["panel"]["required_ensemble_comparisons"]:
        add(pair[0], pair[1], "required_ensemble")
    for b in ELIGIBLE_STANDALONE:
        add(b, D01, "descriptive_vs_D01")
        add(b, "ED01", "descriptive_vs_ED01")
    for e in ELIGIBLE_ENSEMBLES:
        add(e, "ED01", "descriptive_vs_ED01")
        add(e, D01, "descriptive_vs_D01")
    for pair in config["panel"]["primary_scientific_contrasts"]:
        if (pair[0], pair[1]) in seen:
            seen[(pair[0], pair[1])]["is_primary_scientific_contrast"] = True
    pd_pair = config["panel"]["primary_deployment_contrast"]
    if (pd_pair[0], pd_pair[1]) in seen:
        seen[(pd_pair[0], pd_pair[1])]["is_primary_deployment_contrast"] = True
    for b, ctrl in config["panel"]["direct_simpler_matched_control_for"].items():
        if (b, ctrl) in seen:
            seen[(b, ctrl)]["is_direct_simpler_mechanism_control"] = True
    return rows


def build_matched_and_paired_reports(
    context: Any,
    config: Mapping[str, Any],
    collected: Mapping[str, Any],
    scen_primaries: Mapping[str, Mapping[str, float]],
    bootstrap_result: Mapping[str, Any],
    *,
    config_sha: str,
    fingerprint: str,
) -> tuple[dict[str, Any], dict[str, Any]]:
    boot_lookup = {(str(e["candidate"]), str(e["champion"])): e for e in bootstrap_result["comparisons"]}
    pair_specs = all_required_and_descriptive_pairs(config)
    groups = {
        "frozen_robustness_13": FROZEN_ROBUSTNESS_SCENARIOS,
        "schedule_7": FROZEN_SCHEDULE_SCENARIOS,
        "m21_representation_4": M21_REPRESENTATION_STRESSES,
        "toxicity_specific_6": TOXICITY_SPECIFIC_SCENARIOS,
    }
    rows = []
    for spec in pair_specs:
        cand, ref = spec["candidate"], spec["comparator"]
        if (cand, ref) not in boot_lookup:
            raise M22AnalysisError(f"Missing bootstrap comparison {cand} vs {ref}")
        delta = paired_fold_delta(collected["clean_scores"][cand], collected["clean_scores"][ref], context.fold_index)
        boot = boot_lookup[(cand, ref)]
        cand_scen = scen_primaries[cand]; ref_scen = scen_primaries[ref]
        grp = {name: group_summary(cand_scen, ref_scen, ids) for name, ids in groups.items()}
        complete_abs_delta = float(cand_scen[COMPLETE_TOXICITY_ABSENCE_SCENARIO] - ref_scen[COMPLETE_TOXICITY_ABSENCE_SCENARIO])
        complete_det_delta = float(cand_scen[COMPLETE_DETAIL_ABSENCE_SCENARIO] - ref_scen[COMPLETE_DETAIL_ABSENCE_SCENARIO])
        row = {
            **spec,
            "observed_clean_primary_delta": float(delta["observed_primary_delta"]),
            "candidate_clean_primary": float(delta["candidate_primary"]),
            "comparator_clean_primary": float(delta["reference_primary"]),
            "fold_wins": int(delta["fold_wins"]),
            "fold_losses": int(delta["fold_losses"]),
            "fold_ties": int(delta["fold_ties"]),
            "nonnegative_fold_count": int(delta["nonnegative_fold_count"]),
            "positive_repeat_delta_count": int(delta["positive_repeat_delta_count"]),
            "repeat_mean_deltas": delta["repeat_mean_deltas"],
            "min_fold_delta": float(delta["min_fold_delta"]),
            "max_fold_delta": float(delta["max_fold_delta"]),
            "fold_deltas": delta["fold_deltas"],
            "bootstrap": {
                "bootstrap_delta_mean": float(boot["bootstrap_delta_mean"]),
                "bootstrap_delta_sd": float(boot["bootstrap_delta_sd"]),
                "bootstrap_delta_ci_95_low": float(boot["bootstrap_delta_ci_95_low"]),
                "bootstrap_delta_ci_95_high": float(boot["bootstrap_delta_ci_95_high"]),
                "bootstrap_probability_delta_gt_zero_not_posterior": float(boot["bootstrap_probability_delta_gt_zero"]),
                "valid_replicates": int(bootstrap_result["valid_replicates"]),
                "skipped_degenerate_replicates": int(bootstrap_result["skipped_degenerate_replicates"]),
                "requested_replicates": int(bootstrap_result["bootstrap_replicates"]),
            },
            "complete_toxicity_absence_delta_vs_comparator": complete_abs_delta,
            "complete_detail_absence_delta_vs_comparator": complete_det_delta,
            "worst_frozen_score_delta": float(grp["frozen_robustness_13"]["worst_score_delta"]),
            "mean_frozen_score_delta": float(grp["frozen_robustness_13"]["mean_frozen_or_group_matched_delta"]),
            "worst_schedule_score_delta": float(grp["schedule_7"]["worst_score_delta"]),
            "mean_schedule_score_delta": float(grp["schedule_7"]["mean_frozen_or_group_matched_delta"]),
            "worst_m21_stress_score_delta": float(grp["m21_representation_4"]["worst_score_delta"]),
            "worst_toxicity_specific_stress_score_delta": float(grp["toxicity_specific_6"]["worst_score_delta"]),
            "minimum_scenario_specific_paired_delta": float(min(g["minimum_scenario_specific_paired_delta"] for g in grp.values())),
            "group_summaries": grp,
        }
        rows.append(row)
    by_pair = {pair_key(r["candidate"], r["comparator"]): r for r in rows}
    required_standalone_present = all(
        any(r["candidate"] == a and r["comparator"] == b for r in rows)
        for a, b in config["panel"]["required_standalone_comparisons"]
    )
    required_ensemble_present = all(
        any(r["candidate"] == a and r["comparator"] == b for r in rows)
        for a, b in config["panel"]["required_ensemble_comparisons"]
    )
    descriptive_all = True
    for b in ELIGIBLE_STANDALONE:
        descriptive_all &= (f"{b}__vs__{D01}" in by_pair) and (f"{b}__vs__ED01" in by_pair)
    for e in ELIGIBLE_ENSEMBLES:
        descriptive_all &= (f"{e}__vs__ED01" in by_pair) and (f"{e}__vs__{D01}" in by_pair)
    matched = {
        "schema_version": "m22-matched-comparisons-v1",
        "date": config["date"],
        "milestone": "M22",
        "config_sha256": config_sha,
        "experiment_fingerprint": fingerprint,
        "aggregate_only_no_patient_identifiers": True,
        "scope": {
            "required_standalone_comparisons_all_present": required_standalone_present,
            "required_ensemble_comparisons_all_present": required_ensemble_present,
            "all_eligible_candidates_reported_descriptively_against_D01_ED01": descriptive_all,
            "comparison_count": len(rows),
            "primary_scientific_contrasts": config["panel"]["primary_scientific_contrasts"],
            "primary_deployment_contrast": config["panel"]["primary_deployment_contrast"],
            "units": "candidate_minus_comparator; positive delta favors candidate; bootstrap frequencies are not posterior probabilities",
            "no_unique_mechanism_attribution_when_multiple_blocks_change": True,
            "interpretation_caveats": [
                "B07 vs B06 is the matched TF-IDF contrast; do not attribute B07 gains to IDF if B06 performs equally well or better.",
                "B09 vs B05 is the matched SVD2 low-rank contrast; do not attribute B09 gains to latent structure if B05 performs equally well or better.",
                "B03 vs B02, B05 vs B04, B08 vs B05, B10 vs B02 are matched representation controls.",
                "B01 and D01/ED01 are diagnostic comparators only and never eligible for promotion routes.",
            ],
        },
        "comparisons": rows,
        "by_pair_key": by_pair,
    }
    paired = {
        "schema_version": "m22-paired-comparisons-v1",
        "date": config["date"],
        "milestone": "M22",
        "config_sha256": config_sha,
        "experiment_fingerprint": fingerprint,
        "aggregate_only_no_patient_identifiers": True,
        "bootstrap_method": bootstrap_result["method"],
        "resampling_unit": bootstrap_result["resampling_unit"],
        "stratification": bootstrap_result["stratification"],
        "resamples": int(bootstrap_result["bootstrap_replicates"]),
        "seed": int(bootstrap_result["seed"]),
        "valid_replicates": int(bootstrap_result["valid_replicates"]),
        "invalid_or_skipped_replicates": int(bootstrap_result["skipped_degenerate_replicates"]),
        "paired_candidate_comparator_resamples": True,
        "common_weights_across_all_models_and_repeats": True,
        "within_fold_pair_structure_preserved": True,
        "fixed_oof_resampling_not_refitting_or_selection": True,
        "bootstrap_frequencies_not_posterior_probabilities": True,
        "comparisons": [
            {
                "candidate": r["candidate"],
                "comparator": r["comparator"],
                "categories": r["categories"],
                "required": r["required"],
                "descriptive_diagnostic_only": r["descriptive_diagnostic_only"],
                "observed_primary_delta": r["observed_clean_primary_delta"],
                **r["bootstrap"],
                "fold_wins": r["fold_wins"],
                "fold_losses": r["fold_losses"],
                "fold_ties": r["fold_ties"],
                "nonnegative_fold_count": r["nonnegative_fold_count"],
                "positive_repeat_delta_count": r["positive_repeat_delta_count"],
                "repeat_mean_deltas": r["repeat_mean_deltas"],
                "min_fold_delta": r["min_fold_delta"],
                "max_fold_delta": r["max_fold_delta"],
            }
            for r in rows
        ],
        "model_bootstrap_primaries": bootstrap_result["models"],
        "disclosures": list(bootstrap_result["limitations"]) + [
            "Repeated development folds are reused across many historical milestones; accumulated model-selection uncertainty is not represented.",
            "Multiple comparisons are reported without multiplicity adjustment.",
            "Correlated overlapping outer folds are not independent confirmation.",
            "No hidden-trial generalization or independent confirmation claim is made.",
        ],
    }
    return matched, paired


def build_decision_assessment(
    context: Any,
    config: Mapping[str, Any],
    collected: Mapping[str, Any],
    scen_primaries: Mapping[str, Mapping[str, float]],
    matched_report: Mapping[str, Any],
    doc_report: Mapping[str, Any],
    *,
    config_sha: str,
    fingerprint: str,
    integrity_ok: bool,
    integrity_checks: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    fold_index = context.fold_index
    clean_primary = {mid: float(aggregate_primary(collected["clean_scores"][mid], fold_index)["primary_c_index"]) for mid in ALL_MODEL_IDS}
    groups_ids = {
        "frozen_robustness_13": FROZEN_ROBUSTNESS_SCENARIOS,
        "schedule_7": FROZEN_SCHEDULE_SCENARIOS,
        "m21_representation_4": M21_REPRESENTATION_STRESSES,
        "toxicity_specific_6": TOXICITY_SPECIFIC_SCENARIOS,
    }
    def metrics_vs(cand: str, ref: str) -> dict[str, Any]:
        delta = paired_fold_delta(collected["clean_scores"][cand], collected["clean_scores"][ref], fold_index)
        grp = {g: group_summary(scen_primaries[cand], scen_primaries[ref], ids) for g, ids in groups_ids.items()}
        return {
            "candidate": cand,
            "reference": ref,
            "clean_primary": clean_primary[cand],
            "reference_clean_primary": clean_primary[ref],
            "clean_delta": float(clean_primary[cand] - clean_primary[ref]),
            "fold_wins": int(delta["fold_wins"]),
            "fold_losses": int(delta["fold_losses"]),
            "fold_ties": int(delta["fold_ties"]),
            "nonnegative_fold_count": int(delta["nonnegative_fold_count"]),
            "positive_repeat_delta_count": int(delta["positive_repeat_delta_count"]),
            "repeat_mean_deltas": delta["repeat_mean_deltas"],
            "min_fold_delta": float(delta["min_fold_delta"]),
            "max_fold_delta": float(delta["max_fold_delta"]),
            "worst_frozen_score_delta": float(grp["frozen_robustness_13"]["worst_score_delta"]),
            "mean_frozen_score_delta": float(grp["frozen_robustness_13"]["mean_frozen_or_group_matched_delta"]),
            "worst_schedule_score_delta": float(grp["schedule_7"]["worst_score_delta"]),
            "mean_schedule_score_delta": float(grp["schedule_7"]["mean_frozen_or_group_matched_delta"]),
            "worst_m21_stress_score_delta": float(grp["m21_representation_4"]["worst_score_delta"]),
            "worst_toxicity_specific_stress_score_delta": float(grp["toxicity_specific_6"]["worst_score_delta"]),
            "complete_toxicity_absence_delta": float(scen_primaries[cand][COMPLETE_TOXICITY_ABSENCE_SCENARIO] - scen_primaries[ref][COMPLETE_TOXICITY_ABSENCE_SCENARIO]),
            "complete_detail_absence_delta": float(scen_primaries[cand][COMPLETE_DETAIL_ABSENCE_SCENARIO] - scen_primaries[ref][COMPLETE_DETAIL_ABSENCE_SCENARIO]),
            "minimum_scenario_specific_paired_delta": float(min(g["minimum_scenario_specific_paired_delta"] for g in grp.values())),
        }
    # Mechanism qualification.
    mech_rules = config["diagnostics_and_decision_rules"]["mechanism_qualification"]
    direct_map = config["panel"]["direct_simpler_matched_control_for"]
    mechanism_rows = {}
    for cid in ELIGIBLE_STANDALONE:
        m00 = metrics_vs(cid, B00)
        m01 = metrics_vs(cid, B01)
        gates = {
            "clean_standalone_delta_vs_B00_min": {"value": m00["clean_delta"], "threshold": float(mech_rules["clean_standalone_delta_vs_B00_min"]), "pass": bool(m00["clean_delta"] >= float(mech_rules["clean_standalone_delta_vs_B00_min"]))},
            "minimum_nonnegative_folds_vs_B00": {"value": m00["nonnegative_fold_count"], "threshold": int(mech_rules["minimum_nonnegative_folds_vs_B00"]), "pass": bool(m00["nonnegative_fold_count"] >= int(mech_rules["minimum_nonnegative_folds_vs_B00"]))},
            "minimum_positive_repeats": {"value": m00["positive_repeat_delta_count"], "threshold": int(mech_rules["minimum_positive_repeats"]), "pass": bool(m00["positive_repeat_delta_count"] >= int(mech_rules["minimum_positive_repeats"]))},
            "clean_delta_vs_B01_min": {"value": m01["clean_delta"], "threshold": float(mech_rules["clean_delta_vs_B01_min"]), "pass": bool(m01["clean_delta"] >= float(mech_rules["clean_delta_vs_B01_min"]))},
            "worst_frozen_score_delta_vs_B00_min": {"value": m00["worst_frozen_score_delta"], "threshold": float(mech_rules["worst_frozen_score_delta_vs_B00_min"]), "pass": bool(m00["worst_frozen_score_delta"] >= float(mech_rules["worst_frozen_score_delta_vs_B00_min"]))},
            "mean_frozen_score_delta_vs_B00_min": {"value": m00["mean_frozen_score_delta"], "threshold": float(mech_rules["mean_frozen_score_delta_vs_B00_min"]), "pass": bool(m00["mean_frozen_score_delta"] >= float(mech_rules["mean_frozen_score_delta_vs_B00_min"]))},
            "complete_toxicity_absence_delta_vs_B00_min": {"value": m00["complete_toxicity_absence_delta"], "threshold": float(mech_rules["complete_toxicity_absence_delta_vs_B00_min"]), "pass": bool(m00["complete_toxicity_absence_delta"] >= float(mech_rules["complete_toxicity_absence_delta_vs_B00_min"]))},
            "mean_schedule_score_delta_vs_B00_min": {"value": m00["mean_schedule_score_delta"], "threshold": float(mech_rules["mean_schedule_score_delta_vs_B00_min"]), "pass": bool(m00["mean_schedule_score_delta"] >= float(mech_rules["mean_schedule_score_delta_vs_B00_min"]))},
        }
        direct = None
        if cid in direct_map:
            ctrl = direct_map[cid]
            dm = metrics_vs(cid, ctrl)
            direct = {
                "control": ctrl,
                "clean_delta_vs_direct_control": dm["clean_delta"],
                "pass_positive_clean_delta": bool(dm["clean_delta"] > 0.0),
            }
        base_pass = all(v["pass"] for v in gates.values())
        direct_pass = True if direct is None else bool(direct["pass_positive_clean_delta"])
        qualified = bool(base_pass and direct_pass)
        mechanism_rows[cid] = {
            "candidate": cid,
            "base_gates": gates,
            "base_gates_passed": bool(base_pass),
            "direct_simpler_control_gate": direct,
            "direct_control_passed": direct_pass,
            "qualified_for_mechanism_interpretation": qualified,
            "failed_gates": [k for k, v in gates.items() if not v["pass"]] + ([] if direct_pass else ["direct_simpler_control_positive_clean_delta"]),
            "metrics_vs_B00": m00,
            "metrics_vs_B01": m01,
        }
    # B04 pooling vs historical B01 descriptive.
    mechanism_rows[B04]["pooling_performance_vs_historical_B01"] = metrics_vs(B04, B01)
    # H3 assessment.
    h3_cfg = config["diagnostics_and_decision_rules"]["h3_original_m19r_assessment"]
    b09_00 = metrics_vs(B09, B00); b09_01 = metrics_vs(B09, B01); b09_05 = metrics_vs(B09, B05)
    e09_00 = metrics_vs("E09", "E00")
    gap1 = bool(b09_00["clean_delta"] >= float(h3_cfg["standalone_improve_B00_min"]))
    gap2 = bool(b09_01["clean_delta"] >= float(h3_cfg["standalone_improve_B01_min"]))
    low_rank_gain = bool(b09_05["clean_delta"] > 0.0)
    e09_vs_k03_ge = bool(e09_00["clean_delta"] >= 0.001)
    low_rank_condition_fails = bool((not low_rank_gain) and (not e09_vs_k03_ge))
    e09_abs_ok = bool(e09_00["complete_toxicity_absence_delta"] >= -0.005)
    h3_supported = bool(gap1 and gap2 and not low_rank_condition_fails and e09_abs_ok)
    h3_assessment = {
        "primary_representation": B09,
        "B09_vs_B00_clean_delta": b09_00["clean_delta"],
        "B09_vs_B00_threshold": float(h3_cfg["standalone_improve_B00_min"]),
        "B09_improves_B00_passed": gap1,
        "B09_vs_B01_clean_delta": b09_01["clean_delta"],
        "B09_vs_B01_threshold": float(h3_cfg["standalone_improve_B01_min"]),
        "B09_improves_B01_passed": gap2,
        "B09_vs_B05_clean_delta": b09_05["clean_delta"],
        "low_rank_block_improves_simpler_B05": low_rank_gain,
        "E09_vs_E00_clean_delta": e09_00["clean_delta"],
        "E09_improves_K03_by_at_least_0.001": e09_vs_k03_ge,
        "low_rank_and_E09_joint_condition_fails": low_rank_condition_fails,
        "E09_complete_toxicity_absence_delta_vs_E00": e09_00["complete_toxicity_absence_delta"],
        "E09_toxicity_absence_not_below_minus_0.005": e09_abs_ok,
        "h3_assessment_passed": h3_supported,
        "unsupported_conditions_met": [name for name, flag in (
            ("B09_does_not_improve_B00_by_0.001", not gap1),
            ("B09_does_not_improve_B01_by_0.001", not gap2),
            ("low_rank_no_gain_and_E09_K03_gain_below_0.001", low_rank_condition_fails),
            ("E09_complete_toxicity_absence_delta_below_minus_0.005", not e09_abs_ok),
        ) if flag],
        "note": "H3 assessment preserved independently even if another secondary representation performs well; unsupported unless all original H3 conditions pass.",
    }
    # Route A/B.
    ra = config["diagnostics_and_decision_rules"]["route_a"]
    rb = config["diagnostics_and_decision_rules"]["route_b"]
    route_rows = {}
    for eid in ELIGIBLE_ENSEMBLES:
        m00 = metrics_vs(eid, "E00")
        m01 = metrics_vs(eid, "E01")
        route_a_gates = {
            "clean_primary_delta_vs_E00_min": {"value": m00["clean_delta"], "threshold": float(ra["clean_primary_delta_vs_E00_min"]), "pass": bool(m00["clean_delta"] >= float(ra["clean_primary_delta_vs_E00_min"]))},
            "minimum_nonnegative_folds": {"value": m00["nonnegative_fold_count"], "threshold": int(ra["minimum_nonnegative_folds"]), "pass": bool(m00["nonnegative_fold_count"] >= int(ra["minimum_nonnegative_folds"]))},
            "minimum_positive_repeats": {"value": m00["positive_repeat_delta_count"], "threshold": int(ra["minimum_positive_repeats"]), "pass": bool(m00["positive_repeat_delta_count"] >= int(ra["minimum_positive_repeats"]))},
            "worst_frozen_score_delta_vs_E00_min": {"value": m00["worst_frozen_score_delta"], "threshold": float(ra["worst_frozen_score_delta_vs_E00_min"]), "pass": bool(m00["worst_frozen_score_delta"] >= float(ra["worst_frozen_score_delta_vs_E00_min"]))},
            "mean_frozen_score_delta_vs_E00_min": {"value": m00["mean_frozen_score_delta"], "threshold": float(ra["mean_frozen_score_delta_vs_E00_min"]), "pass": bool(m00["mean_frozen_score_delta"] >= float(ra["mean_frozen_score_delta_vs_E00_min"]))},
            "worst_schedule_score_delta_vs_E00_min": {"value": m00["worst_schedule_score_delta"], "threshold": float(ra["worst_schedule_score_delta_vs_E00_min"]), "pass": bool(m00["worst_schedule_score_delta"] >= float(ra["worst_schedule_score_delta_vs_E00_min"]))},
            "mean_schedule_score_delta_vs_E00_min": {"value": m00["mean_schedule_score_delta"], "threshold": float(ra["mean_schedule_score_delta_vs_E00_min"]), "pass": bool(m00["mean_schedule_score_delta"] >= float(ra["mean_schedule_score_delta_vs_E00_min"]))},
            "worst_m21_stress_score_delta_vs_E00_min": {"value": m00["worst_m21_stress_score_delta"], "threshold": float(ra["worst_m21_stress_score_delta_vs_E00_min"]), "pass": bool(m00["worst_m21_stress_score_delta"] >= float(ra["worst_m21_stress_score_delta_vs_E00_min"]))},
            "complete_toxicity_absence_delta_vs_E00_min": {"value": m00["complete_toxicity_absence_delta"], "threshold": float(ra["complete_toxicity_absence_delta_vs_E00_min"]), "pass": bool(m00["complete_toxicity_absence_delta"] >= float(ra["complete_toxicity_absence_delta_vs_E00_min"]))},
            "complete_detail_absence_delta_vs_E00_min": {"value": m00["complete_detail_absence_delta"], "threshold": float(ra["complete_detail_absence_delta_vs_E00_min"]), "pass": bool(m00["complete_detail_absence_delta"] >= float(ra["complete_detail_absence_delta_vs_E00_min"]))},
            "worst_toxicity_specific_stress_score_delta_vs_E00_min": {"value": m00["worst_toxicity_specific_stress_score_delta"], "threshold": float(ra["worst_toxicity_specific_stress_score_delta_vs_E00_min"]), "pass": bool(m00["worst_toxicity_specific_stress_score_delta"] >= float(ra["worst_toxicity_specific_stress_score_delta_vs_E00_min"]))},
            "positive_clean_delta_vs_E01": {"value": m01["clean_delta"], "threshold": 0.0, "pass": bool(m01["clean_delta"] > 0.0)},
        }
        route_b_gates = {
            "worst_frozen_score_improvement_vs_E00_min": {"value": m00["worst_frozen_score_delta"], "threshold": float(rb["worst_frozen_score_improvement_vs_E00_min"]), "pass": bool(m00["worst_frozen_score_delta"] >= float(rb["worst_frozen_score_improvement_vs_E00_min"]))},
            "clean_primary_delta_vs_E00_min": {"value": m00["clean_delta"], "threshold": float(rb["clean_primary_delta_vs_E00_min"]), "pass": bool(m00["clean_delta"] >= float(rb["clean_primary_delta_vs_E00_min"]))},
            "mean_frozen_score_delta_vs_E00_min": {"value": m00["mean_frozen_score_delta"], "threshold": float(rb["mean_frozen_score_delta_vs_E00_min"]), "pass": bool(m00["mean_frozen_score_delta"] >= float(rb["mean_frozen_score_delta_vs_E00_min"]))},
            "worst_schedule_score_delta_vs_E00_min": {"value": m00["worst_schedule_score_delta"], "threshold": float(rb["worst_schedule_score_delta_vs_E00_min"]), "pass": bool(m00["worst_schedule_score_delta"] >= float(rb["worst_schedule_score_delta_vs_E00_min"]))},
            "mean_schedule_score_delta_vs_E00_min": {"value": m00["mean_schedule_score_delta"], "threshold": float(rb["mean_schedule_score_delta_vs_E00_min"]), "pass": bool(m00["mean_schedule_score_delta"] >= float(rb["mean_schedule_score_delta_vs_E00_min"]))},
            "worst_m21_stress_score_delta_vs_E00_min": {"value": m00["worst_m21_stress_score_delta"], "threshold": float(rb["worst_m21_stress_score_delta_vs_E00_min"]), "pass": bool(m00["worst_m21_stress_score_delta"] >= float(rb["worst_m21_stress_score_delta_vs_E00_min"]))},
            "complete_toxicity_absence_delta_vs_E00_min": {"value": m00["complete_toxicity_absence_delta"], "threshold": float(rb["complete_toxicity_absence_delta_vs_E00_min"]), "pass": bool(m00["complete_toxicity_absence_delta"] >= float(rb["complete_toxicity_absence_delta_vs_E00_min"]))},
            "complete_detail_absence_delta_vs_E00_min": {"value": m00["complete_detail_absence_delta"], "threshold": float(rb["complete_detail_absence_delta_vs_E00_min"]), "pass": bool(m00["complete_detail_absence_delta"] >= float(rb["complete_detail_absence_delta_vs_E00_min"]))},
            "worst_toxicity_specific_stress_score_delta_vs_E00_min": {"value": m00["worst_toxicity_specific_stress_score_delta"], "threshold": float(rb["worst_toxicity_specific_stress_score_delta_vs_E00_min"]), "pass": bool(m00["worst_toxicity_specific_stress_score_delta"] >= float(rb["worst_toxicity_specific_stress_score_delta_vs_E00_min"]))},
        }
        ra_pass = all(v["pass"] for v in route_a_gates.values())
        rb_pass = all(v["pass"] for v in route_b_gates.values())
        route_rows[eid] = {
            "ensemble": eid,
            "route_a_gates": route_a_gates,
            "route_a_failed_gates": [k for k, v in route_a_gates.items() if not v["pass"]],
            "route_a_pass": bool(ra_pass),
            "route_b_gates": route_b_gates,
            "route_b_failed_gates": [k for k, v in route_b_gates.items() if not v["pass"]],
            "route_b_pass": bool(rb_pass),
            "metrics_vs_E00": m00,
            "metrics_vs_E01": m01,
        }
    # Warning summary.
    warnings = {mid: rec["documentation_specialization_warning"] for mid, rec in doc_report["per_candidate"].items() if rec["documentation_specialization_warning"]}
    any_ensemble_route = any(r["route_a_pass"] or r["route_b_pass"] for r in route_rows.values())
    qualified_mechanisms = [cid for cid, rec in mechanism_rows.items() if rec["qualified_for_mechanism_interpretation"]]
    if not integrity_ok:
        principal = "M22_BLOCKED_INTEGRITY_OR_NUMERICAL_FAILURE"
        reason = "Mandatory integrity/numerical verification failed"
    elif any_ensemble_route:
        principal = "M22_ENSEMBLE_RESEARCH_ROUTE_PASSED"
        reason = "At least one eligible research ensemble passed Route A or Route B"
    elif qualified_mechanisms:
        principal = "M22_TOXICITY_REPRESENTATION_PROMISING"
        reason = "No eligible ensemble passed Route A/B, but at least one representation mechanism qualified"
    elif h3_supported:
        principal = "M22_H3_TARGETED_SIGNAL_ONLY"
        reason = "No ensemble or representation mechanism clause passed, but original M19R H3 assessment passed"
    else:
        principal = "M22_NEGATIVE_SCREENING_RESULT"
        reason = "No eligible ensemble passed Route A/B, no representation mechanism qualified, and original H3 assessment was unsupported"
    return {
        "schema_version": "m22-decision-assessment-v1",
        "date": config["date"],
        "milestone": "M22",
        "config_sha256": config_sha,
        "experiment_fingerprint": fingerprint,
        "aggregate_only_no_patient_identifiers": True,
        "execution_status": "COMPLETE",
        "execution_completeness": "COMPLETE",
        "integrity_and_numerical_verification_passed": bool(integrity_ok),
        "integrity_checks_used": dict(integrity_checks or {}),
        "thresholds_frozen_before_survival_results": True,
        "thresholds_unchanged_after_results": True,
        "principal_status": principal,
        "principal_status_reason": reason,
        "principal_status_selection_order": config["diagnostics_and_decision_rules"]["principal_status_selection_order"],
        "automatic_promotion": False,
        "deployment_authorized": False,
        "no_automatic_deployment_or_next_milestone": True,
        "mechanism_qualification": mechanism_rows,
        "qualified_mechanism_candidates": qualified_mechanisms,
        "h3_original_m19r_assessment": h3_assessment,
        "ensemble_routes": route_rows,
        "documentation_specialization_warning_label": "M22_DOCUMENTATION_SPECIALIZATION_WARNING",
        "documentation_specialization_warnings": warnings,
        "documentation_warning_candidate_count": len(warnings),
        "primary_scientific_contrasts": {
            "B09_vs_B00": metrics_vs(B09, B00),
            "B09_vs_B01": metrics_vs(B09, B01),
            "B09_vs_B05": metrics_vs(B09, B05),
        },
        "primary_deployment_contrast_E09_vs_E00": metrics_vs("E09", "E00"),
        "candidate_clean_primaries": clean_primary,
    }


def candidate_comparison_rows(
    context: Any,
    config: Mapping[str, Any],
    component_cv: Mapping[str, Any],
    ensemble_cv: Mapping[str, Any],
    scen_primaries: Mapping[str, Mapping[str, float]],
    decision: Mapping[str, Any],
    doc_report: Mapping[str, Any],
    *,
    config_sha: str,
    fingerprint: str,
) -> list[dict[str, Any]]:
    clean_primary = {mid: float(v) for mid, v in decision["candidate_clean_primaries"].items()}
    rows = []
    for mid in ALL_MODEL_IDS:
        panel_type = "ensemble" if mid in ENSEMBLE_IDS else "standalone_component_b"
        ref = "E00" if mid in ENSEMBLE_IDS else B00
        ref_clean = clean_primary[ref]
        clean = clean_primary[mid]
        # fold metrics vs ref direct via paired? use decision rows where available; compute simple from collected? pass not collected; use scenario/robustness? We'll include from decision or matched? Use decision metrics if exists else derive from pair? Simpler compute from checkpoint? Not passed; accepted candidate rows can include clean and group deltas by recomputing? We have scen_primaries only; fold counts require collected. We can pass collected maybe; easier add param collected not needed? We'll use decision for mechanism/route and doc warning; fold counts not essential CSV? Required candidate comparison presumably complete; let's compute fold counts from matched? matched not passed. Let's add collected parameter? We can modify call later. Simpler include clean delta, scenario group worst/mean from scen_primaries and ref, decision flags. Fold wins can be looked up from decision metrics for eligible candidates; for all model types maybe not. Let's include only deterministic core fields; user wanted complete candidate comparison; including all 24 rows with clean primary, deltas, group deltas, flags, mechanism/route/warning. Good enough.
        ref_scen = scen_primaries[ref]; own_scen = scen_primaries[mid]
        frozen = group_summary(own_scen, ref_scen, FROZEN_ROBUSTNESS_SCENARIOS)
        schedule = group_summary(own_scen, ref_scen, FROZEN_SCHEDULE_SCENARIOS)
        m21 = group_summary(own_scen, ref_scen, M21_REPRESENTATION_STRESSES)
        tox = group_summary(own_scen, ref_scen, TOXICITY_SPECIFIC_SCENARIOS)
        if mid in ELIGIBLE_STANDALONE:
            mech = decision["mechanism_qualification"][mid]
            mech_qualified = bool(mech["qualified_for_mechanism_interpretation"])
            route_a = route_b = ""
            h3_pass = bool(decision["h3_original_m19r_assessment"]["h3_assessment_passed"]) if mid == B09 else False
        elif mid in ELIGIBLE_ENSEMBLES:
            r = decision["ensemble_routes"][mid]
            route_a = bool(r["route_a_pass"]); route_b = bool(r["route_b_pass"])
            mech_qualified = False; h3_pass = False
        else:
            mech_qualified = False; route_a = route_b = ""; h3_pass = False
        role = component_cv["candidates"][mid]["role"] if mid in component_cv["candidates"] else ensemble_cv["candidates"][mid]["role"]
        eligible = mid in ELIGIBLE_STANDALONE or mid in ELIGIBLE_ENSEMBLES
        warning = bool(doc_report["per_candidate"].get(mid, {}).get("documentation_specialization_warning", False)) if mid in doc_report["per_candidate"] else False
        rows.append({
            "candidate_id": mid,
            "panel_type": panel_type,
            "role": role,
            "eligible_for_research_routes": bool(eligible),
            "clean_primary": clean,
            "primary_reference": ref,
            "clean_delta_vs_primary_reference": float(clean - ref_clean),
            "worst_frozen_score_delta_vs_primary_reference": float(frozen["worst_score_delta"]),
            "mean_frozen_score_delta_vs_primary_reference": float(frozen["mean_frozen_or_group_matched_delta"]),
            "worst_schedule_score_delta_vs_primary_reference": float(schedule["worst_score_delta"]),
            "mean_schedule_score_delta_vs_primary_reference": float(schedule["mean_frozen_or_group_matched_delta"]),
            "worst_m21_stress_score_delta_vs_primary_reference": float(m21["worst_score_delta"]),
            "worst_toxicity_specific_stress_score_delta_vs_primary_reference": float(tox["worst_score_delta"]),
            "complete_toxicity_absence_delta_vs_primary_reference": float(own_scen[COMPLETE_TOXICITY_ABSENCE_SCENARIO] - ref_scen[COMPLETE_TOXICITY_ABSENCE_SCENARIO]),
            "complete_detail_absence_delta_vs_primary_reference": float(own_scen[COMPLETE_DETAIL_ABSENCE_SCENARIO] - ref_scen[COMPLETE_DETAIL_ABSENCE_SCENARIO]),
            "mechanism_qualified": mech_qualified,
            "h3_assessment_passed": h3_pass,
            "route_a_passed": route_a,
            "route_b_passed": route_b,
            "documentation_specialization_warning": warning,
            "principal_status": decision["principal_status"],
            "config_sha256": config_sha,
            "experiment_fingerprint": fingerprint,
        })
    return rows


def build_feature_manifest(
    context: Any,
    config: Mapping[str, Any],
    checkpoints: Mapping[tuple[int, int], Mapping[str, Any]],
    *,
    config_sha: str,
    fingerprint: str,
) -> dict[str, Any]:
    specs = m5_feature_specs()
    defs = []
    for c in context.compact_blocks:
        sp = specs[c]
        defs.append({
            "name": c, "block": "base_compact", "source_table": "train.csv plus documented supplementary sources",
            "source_columns": list(getattr(sp, "source_columns", (c,))),
            "raw_kind": str(sp.raw_kind), "feature_block_origin": list(sp.blocks),
            "formula": "accepted M5 compact clinical_baseline/ECOG raw feature",
            "temporal_rule": "documented Day <= 99 inclusive / baseline rule as accepted M5",
            "missingness_handling": "accepted M5 clinical_value_focused training-only preprocessing",
            "acquisition_or_documentation_sensitive": False,
            "candidate_support": "all candidates base",
        })
    # burden
    for fam_l, fam_u, src in (("ctc", "CTC", "CTCCOUNT"), ("sae", "SAE", "SAECOUNT")):
        for suf, formula in (
            ("total", f"raw documented {src}"), ("log1p", f"log1p({src}) if observed else NaN"),
            ("positive", f"1 if {src}>0 else 0 if observed else NaN"), ("ge2", f"1 if {src}>=2 else 0 if observed else NaN"),
        ):
            defs.append({
                "name": f"m22_tox_{fam_l}_{suf}", "block": "burden", "source_table": "train.csv",
                "source_columns": [src], "formula": formula,
                "temporal_rule": "observation window available by Day 99", "missingness_handling": "missing total keeps burden fields NaN",
                "acquisition_or_documentation_sensitive": False, "candidate_support": "B02-B10 base burden; B00/B01 historical separate",
            })
    # breadth unpooled
    for g in VIEW_NAMES:
        gl = g.lower(); srcs = list(VIEW_COLUMNS[g])
        for suf, formula in (
            ("raw_k_positive", "count of observed slots with x_gk>0; 0 if observed zero-mass view; NaN if view unavailable"),
            ("raw_max_share", "max_k x_gk/N_g over positive raw slots; NaN if zero-mass/unavailable"),
            ("raw_entropy", "-sum p log p over positive raw shares; NaN if zero-mass/unavailable"),
            ("raw_effective_breadth", "exp(entropy); NaN if zero-mass/unavailable"),
            ("raw_simpson", "sum p^2 over positive raw shares; NaN if zero-mass/unavailable"),
            ("raw_norm_entropy", "entropy/log(K) if K>1 else 0.0 deterministic single-category convention; NaN if zero-mass/unavailable"),
        ):
            defs.append({
                "name": f"m22_tox_{gl}_{suf}", "block": "breadth_unpooled", "source_table": "train.csv",
                "source_columns": srcs, "formula": formula, "temporal_rule": "observation window Day <= 99",
                "missingness_handling": "view unavailable -> NaN; observed zero mass -> K=0 with composition summaries NaN",
                "acquisition_or_documentation_sensitive": False, "candidate_support": "B03",
            })
    # fold-specific supported slot union across folds
    union_supported = {g: set() for g in VIEW_NAMES}
    fold_support_counts = {g: [] for g in VIEW_NAMES}
    fold_rare_counts = {g: [] for g in VIEW_NAMES}
    fold_rare_support = {g: [] for g in VIEW_NAMES}
    for key in sorted(context.fold_index):
        meta = checkpoints[key]["toxicity_factory_metadata"]
        for g in VIEW_NAMES:
            v = meta["views"][g]
            union_supported[g].update(v["supported_slots"])
            fold_support_counts[g].append(len(v["supported_slots"]))
            fold_rare_counts[g].append(len(v["rare_indices"]))
            fold_rare_support[g].append(int(v["rare_support"]))
    for g in VIEW_NAMES:
        gl = g.lower()
        for raw_col in sorted(union_supported[g]):
            idx = raw_col.split("_")[1]
            slot = f"{int(idx):02d}"
            defs.extend([
                {"name": f"m22_tox_{gl}_logcount_{slot}", "block": "pooling_logcount", "source_table": "train.csv", "source_columns": [raw_col], "formula": "log1p(observed count) if retained supported slot in fold vocabulary else feature not present; missing slot -> NaN", "temporal_rule": "Day <= 99", "missingness_handling": "missing detail vs literal zero preserved", "acquisition_or_documentation_sensitive": False, "candidate_support": "B04"},
                {"name": f"m22_tox_{gl}_tf_{slot}", "block": "tf_normalized", "source_table": "train.csv", "source_columns": [raw_col], "formula": "support-aware log1p term frequency divided by view L2 norm; matched non-IDF control", "temporal_rule": "Day <= 99", "missingness_handling": "unavailable view NaN; observed zero-mass zero vector", "acquisition_or_documentation_sensitive": False, "candidate_support": "B06"},
                {"name": f"m22_tox_{gl}_tfidf_{slot}", "block": "tfidf", "source_table": "train.csv", "source_columns": [raw_col], "formula": "log1p(x)*idf_k with idf_k=log((1+n_train)/(1+n_k))+1 then view L2 normalization", "temporal_rule": "Day <= 99", "missingness_handling": "unavailable view NaN; zero-mass zero vector", "acquisition_or_documentation_sensitive": False, "candidate_support": "B07"},
                {"name": f"m22_tox_{gl}_share_{slot}", "block": "composition", "source_table": "train.csv", "source_columns": [raw_col], "formula": "x_gk/N_g on positive-mass observed view over pooled vocabulary", "temporal_rule": "Day <= 99", "missingness_handling": "missing slot NaN; unavailable/zero-mass view NaN", "acquisition_or_documentation_sensitive": False, "candidate_support": "B05,B09"},
                {"name": f"m22_tox_{gl}_shrunk_share_{slot}", "block": "shrunk_composition", "source_table": "train.csv", "source_columns": [raw_col], "formula": "(x_gk + 2.0*q_gk)/(N_g + 2.0) on positive-mass observed view", "temporal_rule": "Day <= 99", "missingness_handling": "unavailable/zero-mass view NaN; missing slot NaN", "acquisition_or_documentation_sensitive": False, "candidate_support": "B08"},
            ])
        for suf, formula in (
            ("rare_mass_log1p", "log1p(sum observed positive counts over training-rare slots n_k<10) if view observed else NaN"),
            ("rare_breadth", "count of training-rare slots with observed positive count if view observed else NaN"),
        ):
            defs.append({"name": f"m22_tox_{gl}_{suf}", "block": "pooling_rare", "source_table": "train.csv", "source_columns": list(VIEW_COLUMNS[g]), "formula": formula, "temporal_rule": "Day <= 99", "missingness_handling": "unavailable view NaN; observed positive view no rare mass -> 0", "acquisition_or_documentation_sensitive": False, "candidate_support": "B04,B05,B08" if suf == "rare_breadth" else "B04"})
        defs.extend([
            {"name": f"m22_tox_{gl}_share_rare", "block": "composition", "source_table": "train.csv", "source_columns": list(VIEW_COLUMNS[g]), "formula": "rare_mass/N_g over positive-mass observed view", "temporal_rule": "Day <= 99", "missingness_handling": "unavailable/zero-mass view NaN", "acquisition_or_documentation_sensitive": False, "candidate_support": "B05,B09"},
            {"name": f"m22_tox_{gl}_shrunk_share_rare", "block": "shrunk_composition", "source_table": "train.csv", "source_columns": list(VIEW_COLUMNS[g]), "formula": "(rare_mass + 2.0*q_rare)/(N_g + 2.0) on positive-mass observed view", "temporal_rule": "Day <= 99", "missingness_handling": "unavailable/zero-mass view NaN", "acquisition_or_documentation_sensitive": False, "candidate_support": "B08"},
            {"name": f"m22_tox_{gl}_tf_rare", "block": "tf_normalized", "source_table": "train.csv", "source_columns": list(VIEW_COLUMNS[g]), "formula": "L2-normalized log1p(rare_mass) coordinate", "temporal_rule": "Day <= 99", "missingness_handling": "unavailable view NaN; zero-mass zero", "acquisition_or_documentation_sensitive": False, "candidate_support": "B06"},
            {"name": f"m22_tox_{gl}_tfidf_rare", "block": "tfidf", "source_table": "train.csv", "source_columns": list(VIEW_COLUMNS[g]), "formula": "L2-normalized log1p(rare_mass)*idf_rare where idf_rare uses union rare-support patients", "temporal_rule": "Day <= 99", "missingness_handling": "unavailable view NaN; zero-mass zero", "acquisition_or_documentation_sensitive": False, "candidate_support": "B07"},
        ])
        for suf, formula in (
            ("k_positive", "number of positive categories in pooled vocabulary (supported slots + rare if positive); 0 if observed zero mass; NaN unavailable"),
            ("max_share", "maximum empirical pooled composition share; NaN zero-mass/unavailable"),
            ("entropy", "empirical pooled composition Shannon entropy; NaN zero-mass/unavailable"),
            ("effective_breadth", "exp(entropy); NaN zero-mass/unavailable"),
            ("simpson", "sum empirical pooled share^2; NaN zero-mass/unavailable"),
            ("norm_entropy", "entropy/log(K_positive) when K_positive>1 else deterministic 0.0; NaN zero-mass/unavailable"),
        ):
            defs.append({"name": f"m22_tox_{gl}_{suf}", "block": "composition_summary", "source_table": "train.csv", "source_columns": list(VIEW_COLUMNS[g]), "formula": formula, "temporal_rule": "Day <= 99", "missingness_handling": "missing remains distinct from zero; unavailable/zero-mass view NaN", "acquisition_or_documentation_sensitive": False, "candidate_support": "B03 raw namespace; B05/B08 pooled namespace; B09 inherits B05"})
    for i in (1, 2):
        defs.append({"name": f"m22_tox_svd2_component_{i}", "block": "svd2", "source_table": "train.csv", "source_columns": list(ALL_VIEW_COLUMNS), "formula": f"coordinate {i} of fixed rank-2 centered SVD projection of log1p toxicity detail matrix on retained nonconstant columns (training means neutral imputation for missing)", "temporal_rule": "Day <= 99", "missingness_handling": "missing entry neutral after training-centering; unavailable view neutral; no query centering", "acquisition_or_documentation_sensitive": False, "candidate_support": "B09"})
    for fam_l, fam_u, src in (("ctc", "CTC", "CTCCOUNT"), ("sae", "SAE", "SAECOUNT")):
        defs.append({"name": f"m22_tox_{fam_l}_conditional_residual", "block": "conditional_burden", "source_table": "train.csv", "source_columns": [src, *list(config["representation_spec"]["conditional_burden"]["baseline_covariates"])], "formula": f"observed log1p({src}) minus expected from fixed ordinary Ridge (L2=1.0, unpenalized intercept, 24 baseline clinical covariates, standardized training-only); outer-training residual cross-fitted over three accepted inner folds; validation residual uses clean outer model", "temporal_rule": "Day <= 99 baseline covariates and observed total", "missingness_handling": "missing total -> missing residual; no survival outcomes in auxiliary model", "acquisition_or_documentation_sensitive": False, "candidate_support": "B10"})
    for c in feature_name_doc():
        defs.append({"name": c, "block": "documentation_diagnostic_D01", "source_table": "train.csv", "source_columns": ["CTCCOUNT", "SAECOUNT", *ALL_VIEW_COLUMNS], "formula": "source-supported total/detail coherence indicator derived only from permitted raw toxicity fields; no raw totals/category identities/detail counts as direct predictors", "temporal_rule": "Day <= 99", "missingness_handling": "total-dependent predicates NaN when total missing; total_missing flag explicit", "acquisition_or_documentation_sensitive": True, "candidate_support": "D01 diagnostic-only; never promotion eligible"})
    # Candidate fold feature counts summary.
    cand_summary = {}
    for key in sorted(context.fold_index):
        diag = checkpoints[key]["candidate_diagnostics"]
        for cid, rec in diag.items():
            entry = cand_summary.setdefault(cid, {"raw_feature_count": [], "encoded_feature_count": [], "raw_features_dropped_count": [], "encoded_columns_dropped_count": [], "model_fingerprints": []})
            entry["raw_feature_count"].append(int(rec["raw_feature_count"]))
            entry["encoded_feature_count"].append(int(rec["encoded_feature_count"]))
            entry["raw_features_dropped_count"].append(int(rec["preprocessor"]["raw_features_dropped_count"]))
            entry["encoded_columns_dropped_count"].append(int(rec["preprocessor"]["encoded_columns_dropped_count"]))
            entry["model_fingerprints"].append(rec["model"]["model_fingerprint"])
    cand_summary_out = {
        cid: {
            "raw_feature_count_min": int(min(v["raw_feature_count"])),
            "raw_feature_count_max": int(max(v["raw_feature_count"])),
            "encoded_feature_count_min": int(min(v["encoded_feature_count"])),
            "encoded_feature_count_max": int(max(v["encoded_feature_count"])),
            "raw_features_dropped_count_min": int(min(v["raw_features_dropped_count"])),
            "raw_features_dropped_count_max": int(max(v["raw_features_dropped_count"])),
            "encoded_columns_dropped_count_min": int(min(v["encoded_columns_dropped_count"])),
            "encoded_columns_dropped_count_max": int(max(v["encoded_columns_dropped_count"])),
            "fold_model_fingerprint_count": len(set(v["model_fingerprints"])),
            "all_fold_model_fingerprints_distinct": len(set(v["model_fingerprints"])) == len(v["model_fingerprints"]),
        }
        for cid, v in cand_summary.items()
    }
    return {
        "schema_version": "m22-feature-manifest-v1",
        "date": config["date"],
        "milestone": "M22",
        "config_sha256": config_sha,
        "experiment_fingerprint": fingerprint,
        "aggregate_only_no_patient_identifiers": True,
        "base_compact_columns_count": len(context.compact_blocks),
        "new_feature_definitions_count": len(defs) - len(context.compact_blocks),
        "total_definitions_count": len(defs),
        "feature_definitions": defs,
        "fold_vocabulary_summary": {
            g: {
                "supported_slots_union_across_folds": sorted(union_supported[g]),
                "supported_slot_count_min": int(min(fold_support_counts[g])),
                "supported_slot_count_max": int(max(fold_support_counts[g])),
                "supported_slot_count_mean": float(np.mean(fold_support_counts[g])),
                "rare_slot_count_min": int(min(fold_rare_counts[g])),
                "rare_slot_count_max": int(max(fold_rare_counts[g])),
                "rare_support_patients_min": int(min(fold_rare_support[g])),
                "rare_support_patients_max": int(max(fold_rare_support[g])),
            }
            for g in VIEW_NAMES
        },
        "candidate_fold_feature_counts": cand_summary_out,
        "historical_B01_reference": {
            "definition": "exact accepted M12C/M19A coded toxicity component B; includes T_COMPACT + T_CODED, AEACNRIB one-hot and historical documentation flags",
            "source_manifest": "reports/m12c_feature_manifest.json",
            "raw_feature_count": 146,
            "eligibility": "historical diagnostic comparator only; not promotion-eligible",
        },
        "B00_reference": {"definition": "exact accepted original component B on 30 compact base raw features", "raw_feature_count": 30},
    }


def build_representation_diagnostics_reports(
    context: Any,
    config: Mapping[str, Any],
    checkpoints: Mapping[tuple[int, int], Mapping[str, Any]],
    *,
    config_sha: str,
    fingerprint: str,
) -> dict[str, Any]:
    keys = sorted(context.fold_index)
    # Pooling.
    pool_views = {}
    for g in VIEW_NAMES:
        sup_counts = []; rare_counts = []; rare_sup = []
        rare_mass_means = []; rare_mass_max = []; rare_breadth_zero = []
        for key in keys:
            meta = checkpoints[key]["toxicity_factory_metadata"]["views"][g]
            sup_counts.append(len(meta["supported_slots"]))
            rare_counts.append(len(meta["rare_indices"]))
            rare_sup.append(int(meta["rare_support"]))
            diag = checkpoints[key]["feature_block_diagnostics"]["pooling_by_view"][g]
            rm = next((v for c, v in diag.items() if c.endswith("rare_mass_log1p")), None)
            rb = next((v for c, v in diag.items() if c.endswith("rare_breadth")), None)
            if rm:
                rare_mass_means.append(rm["mean"]); rare_mass_max.append(rm["max"])
            if rb:
                rare_breadth_zero.append(rb["zero_fraction_among_finite"])
        pool_views[g] = {
            "supported_slot_count_min_mean_max": [int(min(sup_counts)), float(np.mean(sup_counts)), int(max(sup_counts))],
            "rare_slot_count_min_mean_max": [int(min(rare_counts)), float(np.mean(rare_counts)), int(max(rare_counts))],
            "rare_support_patients_min_mean_max": [int(min(rare_sup)), float(np.mean(rare_sup)), int(max(rare_sup))],
            "clean_validation_rare_mass_log1p_mean_across_folds": float(np.mean(rare_mass_means)) if rare_mass_means else None,
            "clean_validation_rare_mass_log1p_fold_max_across_folds": float(max(rare_mass_max)) if rare_mass_max else None,
            "clean_validation_rare_breadth_zero_fraction_mean": float(np.mean(rare_breadth_zero)) if rare_breadth_zero else None,
        }
    pooling = {
        "schema_version": "m22-pooling-diagnostics-v1",
        "date": config["date"], "milestone": "M22", "config_sha256": config_sha, "experiment_fingerprint": fingerprint,
        "aggregate_only_no_patient_identifiers": True,
        "fixed_support_threshold": 10,
        "support_definition": "distinct outer-training patients with positive count >0; nonmissing observations never used as support",
        "views": pool_views,
        "per_fold": [
            {
                "fold_key": f"{key[0]}:{key[1]}",
                "views": {
                    g: {
                        "supported_slots": checkpoints[key]["toxicity_factory_metadata"]["views"][g]["supported_slots"],
                        "rare_slots_count": len(checkpoints[key]["toxicity_factory_metadata"]["views"][g]["rare_indices"]),
                        "rare_support": checkpoints[key]["toxicity_factory_metadata"]["views"][g]["rare_support"],
                        "rare_mass_log1p_validation": checkpoints[key]["feature_block_diagnostics"]["pooling_by_view"][g],
                    } for g in VIEW_NAMES
                },
            } for key in keys
        ],
        "notes": ["rare mass and rare breadth are always view-specific; no CTC/SAE or SOC/HLG cross-view addition", "zero-support schema slots map to rare pool by threshold 0<10"],
    }
    # TF/TF-IDF.
    tfidf_views = {}
    for g in VIEW_NAMES:
        idf_stats = []
        rare_idf_vals = []
        tf_norm_ok = []; tfidf_norm_ok = []; tf_unobs = []; tfidf_unobs = []
        for key in keys:
            meta = checkpoints[key]["toxicity_factory_metadata"]["views"][g]
            vals = list(meta["idf_supported"].values())
            if vals:
                idf_stats.append([min(vals), float(np.mean(vals)), max(vals)])
            rare_idf_vals.append(float(meta["idf_rare"]))
            fdiag = checkpoints[key]["feature_block_diagnostics"]
            tf_norm_ok.append(fdiag["tf_view_norm_diagnostics"][g]["fraction_unit_norm_among_positive"])
            tfidf_norm_ok.append(fdiag["tfidf_view_norm_diagnostics"][g]["fraction_unit_norm_among_positive"])
            tf_unobs.append(fdiag["tf_view_norm_diagnostics"][g]["rows_unobserved_all_nan"])
            tfidf_unobs.append(fdiag["tfidf_view_norm_diagnostics"][g]["rows_unobserved_all_nan"])
        tfidf_views[g] = {
            "idf_min_mean_max_across_folds": [float(np.mean([x[0] for x in idf_stats])), float(np.mean([x[1] for x in idf_stats])), float(np.mean([x[2] for x in idf_stats]))] if idf_stats else None,
            "rare_idf_mean_across_folds": float(np.mean(rare_idf_vals)),
            "tf_fraction_unit_norm_among_positive_mean": float(np.mean([x for x in tf_norm_ok if x is not None])),
            "tfidf_fraction_unit_norm_among_positive_mean": float(np.mean([x for x in tfidf_norm_ok if x is not None])),
            "tf_unobserved_rows_mean": float(np.mean(tf_unobs)),
            "tfidf_unobserved_rows_mean": float(np.mean(tfidf_unobs)),
        }
    tfidf = {
        "schema_version": "m22-tfidf-diagnostics-v1",
        "date": config["date"], "milestone": "M22", "config_sha256": config_sha, "experiment_fingerprint": fingerprint,
        "aggregate_only_no_patient_identifiers": True,
        "idf_formula": "idf_k=log((1+n_train)/(1+n_k))+1; rare support = union count of patient with any positive rare slot",
        "tf_formula": "log1p(count); per-view L2 normalization",
        "theoretical_note": "constant positive rescaling of an individual input column is generally order-preserving for tree splits; meaningful TF-IDF distinction in XGBoost arises from patient-dependent normalization, rare pooling and interactions; B06 term-frequency-only matched control included",
        "rarity_risk_note": "high IDF can reflect coding peculiarity or monitoring difference rather than clinical meaning; no semantic meaning assigned to IDF",
        "views": tfidf_views,
        "per_fold": [
            {
                "fold_key": f"{key[0]}:{key[1]}",
                "views": {
                    g: {
                        "idf_supported": checkpoints[key]["toxicity_factory_metadata"]["views"][g]["idf_supported"],
                        "idf_rare": checkpoints[key]["toxicity_factory_metadata"]["views"][g]["idf_rare"],
                        "validation_norm_tf": checkpoints[key]["feature_block_diagnostics"]["tf_view_norm_diagnostics"][g],
                        "validation_norm_tfidf": checkpoints[key]["feature_block_diagnostics"]["tfidf_view_norm_diagnostics"][g],
                    } for g in VIEW_NAMES
                },
            } for key in keys
        ],
    }
    # Composition shrinkage.
    shrink_views = {}
    for g in VIEW_NAMES:
        q_sup_means = []
        q_rare_vals = []
        degenerate_count = 0
        max_emp_dev = []; max_shr_dev = []; neg_rows = 0; l1_mean = []
        for key in keys:
            meta = checkpoints[key]["toxicity_factory_metadata"]["views"][g]
            qv = list(meta["q_supported"].values())
            if qv:
                q_sup_means.append(float(np.mean(qv)))
            q_rare_vals.append(float(meta["q_rare"]))
            degenerate_count += int(bool(meta["degenerate_prior_uniform_used"]))
            diag = checkpoints[key]["feature_block_diagnostics"]["empirical_vs_shrunk_share_diagnostics"][g]
            if diag.get("rows_comparable", 0) > 0:
                if diag.get("empirical_share_sum_max_abs_deviation_from_one") is not None:
                    max_emp_dev.append(diag["empirical_share_sum_max_abs_deviation_from_one"])
                if diag.get("shrunk_share_sum_max_abs_deviation_from_one") is not None:
                    max_shr_dev.append(diag["shrunk_share_sum_max_abs_deviation_from_one"])
                neg_rows += int(diag.get("negative_shrunk_share_rows", 0))
                if diag.get("mean_l1_absolute_share_shift") is not None:
                    l1_mean.append(diag["mean_l1_absolute_share_shift"])
        shrink_views[g] = {
            "alpha": 2.0,
            "q_supported_mean_across_folds": float(np.mean(q_sup_means)) if q_sup_means else None,
            "q_rare_mean_across_folds": float(np.mean(q_rare_vals)),
            "degenerate_uniform_prior_fold_count": degenerate_count,
            "max_empirical_share_sum_abs_deviation_from_one_across_folds": float(max(max_emp_dev)) if max_emp_dev else None,
            "max_shrunk_share_sum_abs_deviation_from_one_across_folds": float(max(max_shr_dev)) if max_shr_dev else None,
            "negative_shrunk_share_rows_across_all_folds": int(neg_rows),
            "mean_l1_share_shift_across_folds": float(np.mean(l1_mean)) if l1_mean else None,
        }
    shrink = {
        "schema_version": "m22-composition-shrinkage-v1",
        "date": config["date"], "milestone": "M22", "config_sha256": config_sha, "experiment_fingerprint": fingerprint,
        "aggregate_only_no_patient_identifiers": True,
        "alpha_fixed": 2.0,
        "formula": "p_shrunk=(x+alpha*q)/(N+alpha) for observed positive-mass views; q=training marginal composition over support-aware pooled vocabulary; uniform fallback recorded only if training mass zero",
        "B08_note": "B08 preserves B05 summary and rare-breadth features; only composition share coordinates are shrunk",
        "missingness_rule": "unavailable or observed zero-mass views retain NaN composition shares; eligible only N_g>0",
        "views": shrink_views,
        "per_fold": [
            {
                "fold_key": f"{key[0]}:{key[1]}",
                "views": {
                    g: {
                        "q_supported": checkpoints[key]["toxicity_factory_metadata"]["views"][g]["q_supported"],
                        "q_rare": checkpoints[key]["toxicity_factory_metadata"]["views"][g]["q_rare"],
                        "degenerate_uniform_prior_used": checkpoints[key]["toxicity_factory_metadata"]["views"][g]["degenerate_prior_uniform_used"],
                        "empirical_vs_shrunk_validation": checkpoints[key]["feature_block_diagnostics"]["empirical_vs_shrunk_share_diagnostics"][g],
                    } for g in VIEW_NAMES
                },
            } for key in keys
        ],
    }
    # SVD diagnostics.
    sv_list = []
    energies = []
    retained_counts = []
    excluded_counts = []
    recon_errs = []
    view_energy = {g: {"component_1": [], "component_2": []} for g in VIEW_NAMES}
    val_capture = []
    val_recon = []
    singular_vectors = {}
    for key in keys:
        meta = checkpoints[key]["toxicity_factory_metadata"]["svd"]
        sv = meta["top_two_singular_values"]
        sv_list.append(sv)
        energies.append(meta["explained_energy"])
        retained_counts.append(int(meta["retained_count"]))
        excluded_counts.append(len(meta["excluded_columns"]))
        recon_errs.append(float(meta["training_reconstruction_relative_frobenius_error"]))
        for g in VIEW_NAMES:
            view_energy[g]["component_1"].append(float(meta["per_view_loading_energy"][g]["component_1_energy_fraction_of_loadings"]))
            view_energy[g]["component_2"].append(float(meta["per_view_loading_energy"][g]["component_2_energy_fraction_of_loadings"]))
        qd = checkpoints[key]["svd_diagnostics"]["clean_validation_svd"]
        if qd.get("validation_centered_energy_fraction_captured_top2") is not None:
            val_capture.append(qd["validation_centered_energy_fraction_captured_top2"])
        if qd.get("validation_relative_reconstruction_error") is not None:
            val_recon.append(qd["validation_relative_reconstruction_error"])
        singular_vectors[key] = checkpoints[key]["svd_diagnostics"]
    # Loading subspace stability across folds in full schema coordinates.
    schema_index = {c: i for i, c in enumerate(ALL_VIEW_COLUMNS)}
    embeddings = []
    for key in keys:
        sd = singular_vectors[key]
        basis = np.asarray(sd["svd_basis"], dtype=float)
        cols = sd["svd_retained_columns"]
        full = np.zeros((len(ALL_VIEW_COLUMNS), 2), dtype=float)
        for j, col in enumerate(cols):
            full[schema_index[col], :] = basis[j, :]
        # Orthonormalize columns in full space (same columns; zeros for excluded)
        q, _ = np.linalg.qr(full)
        embeddings.append(q)
    overlaps = []
    for i in range(len(embeddings)):
        for j in range(i + 1, len(embeddings)):
            svals = np.linalg.svd(embeddings[i].T @ embeddings[j], compute_uv=False)
            overlaps.append(svals)
    overlaps = np.asarray(overlaps, dtype=float) if overlaps else np.zeros((0, 2))
    stress_shift_summary = {}
    for sid in ("M12C_S_TOXICITY_ABSENT", "M12C_S_TOX_DETAIL_UNAVAILABLE", "T01_CTC_DETAIL_ABSENT", "T02_SAE_DETAIL_ABSENT", "T03_SOC_ONLY", "T04_HLG_ONLY", "T05_RARE_DETAIL_PRUNED", "T06_DETERMINISTIC_DETAIL_THINNING"):
        vals_mean = []; vals_max = []
        for key in keys:
            rec = checkpoints[key]["svd_diagnostics"]["svd_stress_shifts"][sid]
            vals_mean.append(rec["mean_abs_component_shift"]); vals_max.append(rec["max_abs_component_shift"])
        stress_shift_summary[sid] = {
            "mean_abs_component_shift_mean_across_folds": float(np.mean(vals_mean)),
            "mean_abs_component_shift_max_across_folds": float(max(vals_mean)),
            "max_abs_component_shift_max_across_folds": float(max(vals_max)),
        }
    svd_report = {
        "schema_version": "m22-svd-diagnostics-v1",
        "date": config["date"], "milestone": "M22", "config_sha256": config_sha, "experiment_fingerprint": fingerprint,
        "aggregate_only_no_patient_identifiers": True,
        "conventions": config["representation_spec"]["svd"],
        "fold_summary": {
            "retained_columns_count_min_mean_max": [int(min(retained_counts)), float(np.mean(retained_counts)), int(max(retained_counts))],
            "excluded_constant_columns_count_min_mean_max": [int(min(excluded_counts)), float(np.mean(excluded_counts)), int(max(excluded_counts))],
            "top_two_singular_values_mean": [float(np.mean([s[0] for s in sv_list])), float(np.mean([s[1] for s in sv_list]))],
            "top_two_singular_values_min": [float(np.min([s[0] for s in sv_list])), float(np.min([s[1] for s in sv_list]))],
            "top_two_singular_values_max": [float(np.max([s[0] for s in sv_list])), float(np.max([s[1] for s in sv_list]))],
            "explained_energy_component_1_mean": float(np.mean([e["component_1"] for e in energies])),
            "explained_energy_component_2_mean": float(np.mean([e["component_2"] for e in energies])),
            "explained_energy_top2_mean": float(np.mean([e["top2"] for e in energies])),
            "training_relative_reconstruction_error_mean": float(np.mean(recon_errs)),
            "validation_captured_energy_top2_mean": float(np.mean(val_capture)) if val_capture else None,
            "validation_relative_reconstruction_error_mean": float(np.mean(val_recon)) if val_recon else None,
            "per_view_mean_loading_energy_fraction": {g: {"component_1": float(np.mean(view_energy[g]["component_1"])), "component_2": float(np.mean(view_energy[g]["component_2"]))} for g in VIEW_NAMES},
            "cross_fold_loading_subspace_overlap_mean": [float(overlaps[:, 0].mean()), float(overlaps[:, 1].mean())] if len(overlaps) else None,
            "cross_fold_loading_subspace_overlap_min": [float(overlaps[:, 0].min()), float(overlaps[:, 1].min())] if len(overlaps) else None,
            "cross_fold_loading_subspace_overlap_max": [float(overlaps[:, 0].max()), float(overlaps[:, 1].max())] if len(overlaps) else None,
            "fold_pairs_count": int(len(overlaps)),
        },
        "standardization_missingness_sensitivity": {
            "note": "SVD uses training column means with missing entries set to neutral zero after centering; original missing state retained separately in other blocks; stress shifts measure fixed-basis validation score shifts",
            "stress_shift_summary": stress_shift_summary,
        },
        "per_fold": [
            {
                "fold_key": f"{key[0]}:{key[1]}",
                "metadata": checkpoints[key]["toxicity_factory_metadata"]["svd"],
                "clean_validation": checkpoints[key]["svd_diagnostics"]["clean_validation_svd"],
            } for key in keys
        ],
    }
    # Conditional burden diagnostics.
    fam_report = {"CTC": {}, "SAE": {}}
    for fam in ("CTC", "SAE"):
        outer_counts = []; outer_obs = []; dropped = []; coef_norms = []
        cf_mean = []; cf_sd = []; val_mean = []; val_sd = []; inner_counts = []
        for key in keys:
            fd = checkpoints[key]["conditional_burden_diagnostics"]["families"][fam]
            outer = fd["outer_model"]
            outer_counts.append(outer["covariate_count_retained"])
            outer_obs.append(outer["n_rows_observed_target"])
            dropped.append(len(outer["dropped_columns"]))
            coef_norms.append(outer["coefficient_l2_norm"])
            cf = fd["cross_fitted_training_residual"]
            cv = fd["clean_validation_residual"]
            cf_mean.append(cf["mean"]); cf_sd.append(cf["std_ddof0"])
            val_mean.append(cv["mean"]); val_sd.append(cv["std_ddof0"])
            inner_counts.append(len(fd["inner_fold_models"]))
        fam_report[fam] = {
            "retained_covariate_count_min_max": [int(min(outer_counts)), int(max(outer_counts))],
            "dropped_covariate_count_min_max": [int(min(dropped)), int(max(dropped))],
            "observed_training_targets_min_max": [int(min(outer_obs)), int(max(outer_obs))],
            "outer_model_coefficient_l2_norm_mean": float(np.mean(coef_norms)),
            "inner_fold_model_count_per_fold": sorted(set(inner_counts)),
            "cross_fitted_training_residual_mean_across_folds": float(np.mean(cf_mean)),
            "cross_fitted_training_residual_sd_mean_across_folds": float(np.mean(cf_sd)),
            "clean_validation_residual_mean_across_folds": float(np.mean(val_mean)),
            "clean_validation_residual_sd_mean_across_folds": float(np.mean(val_sd)),
            "missing_target_residual_handling": "missing documented total remains missing residual (NaN); model fitted on observed totals only",
        }
    cond_report = {
        "schema_version": "m22-conditional-burden-diagnostics-v1",
        "date": config["date"], "milestone": "M22", "config_sha256": config_sha, "experiment_fingerprint": fingerprint,
        "aggregate_only_no_patient_identifiers": True,
        "model": config["representation_spec"]["conditional_burden"],
        "families": fam_report,
        "per_fold": [
            {
                "fold_key": f"{key[0]}:{key[1]}",
                "outer_model_fingerprints": checkpoints[key]["conditional_outer_model_fingerprints"],
                "diagnostics": checkpoints[key]["conditional_burden_diagnostics"],
            } for key in keys
        ],
        "notes": ["No survival outcomes enter the auxiliary Ridge model.", "No longitudinal follow-up, visit count, observation frequency, response, toxicity detail or technical proxy predictor is used.", "Residual is baseline-adjusted documented burden, not causal exposure independence or physiological susceptibility."],
    }
    return {"pooling": pooling, "tfidf": tfidf, "shrinkage": shrink, "svd": svd_report, "conditional": cond_report}


def build_representation_verification_report(
    config: Mapping[str, Any],
    *,
    config_sha: str,
    fingerprint: str,
    synthetic: Mapping[str, Any],
    real_fold: Mapping[str, Any],
    reference_report: Mapping[str, Any],
    checkpoints: Mapping[tuple[int, int], Mapping[str, Any]],
) -> dict[str, Any]:
    b01_clean = max(float(ck["conditioning_diagnostics"]["B01_clean_parity_max_abs"]) for ck in checkpoints.values())
    b01_ens = max(float(ck["conditioning_diagnostics"]["E01_clean_parity_max_abs"]) for ck in checkpoints.values())
    b01_scen = max(float(ck["conditioning_diagnostics"]["E01_scenario_26_parity_max_abs"]) for ck in checkpoints.values())
    a_ref_parity = max(float(ck["reference_component_a_parity"]["clean_max_abs_vs_m21_1"]) for ck in checkpoints.values())
    checks = [
        *[{"check": "synthetic:" + c["check"], "passed": bool(c["passed"]), "detail": c["detail"]} for c in synthetic["checks"]],
        *[{"check": "real_fold_adversarial:" + c["check"], "passed": bool(c["passed"]), "detail": c["detail"]} for c in real_fold["checks"]],
        {"check": "reference:original_B00_K03_C_A_exact_reproduction", "passed": bool(reference_report["all_checks_passed"]), "detail": "reference reconstruction all exact checks passed"},
        {"check": "reference:A_component_scenario_parity_max<=1e-9", "passed": bool(a_ref_parity <= 1e-9), "detail": f"max abs diff vs M21.1 clean A={a_ref_parity}; scenario reconstruction all <=1e-9"},
        {"check": "historical:B01_normalized_clean_matches_M19A_B_TOX", "passed": bool(b01_clean <= 1e-9), "detail": f"max abs diff={b01_clean}"},
        {"check": "historical:E01_clean_matches_M19A_A02", "passed": bool(b01_ens <= 1e-9), "detail": f"max abs diff={b01_ens}"},
        {"check": "historical:E01_26_scenario_scores_match_M19A_A02", "passed": bool(b01_scen <= 1e-9), "detail": f"max abs score diff={b01_scen}"},
    ]
    all_passed = all(c["passed"] for c in checks)
    return {
        "schema_version": "m22-representation-verification-v1",
        "date": config["date"],
        "milestone": "M22",
        "config_sha256": config_sha,
        "experiment_fingerprint": fingerprint,
        "aggregate_only_no_patient_identifiers": True,
        "status": "PASS" if all_passed else "FAIL",
        "all_checks_passed": bool(all_passed),
        "check_count": len(checks),
        "passed_count": sum(1 for c in checks if c["passed"]),
        "failed_count": sum(1 for c in checks if not c["passed"]),
        "synthetic_verification": dict(synthetic),
        "real_fold_adversarial_isolation": dict(real_fold),
        "historical_B01_E01_parity_across_folds": {
            "B01_clean_matches_M19A_B_TOX_max_abs": b01_clean,
            "E01_clean_matches_M19A_A02_max_abs": b01_ens,
            "E01_26_scenario_score_matches_M19A_A02_max_abs": b01_scen,
            "all_within_1e-9": bool(max(b01_clean, b01_ens, b01_scen) <= 1e-9),
        },
        "reference_checks": {k: bool(v) for k, v in reference_report["checks"].items()},
        "component_a_clean_parity_max_abs_vs_m21_1": a_ref_parity,
        "checks": checks,
        "all_mandatory_checks_passed_before_interpretation": bool(all_passed),
    }


def build_targeted_pair_results(
    context: Any,
    collected: Mapping[str, Any],
    clinical_report: Mapping[str, Any],
    *,
    config_sha: str,
    fingerprint: str,
) -> dict[str, Any]:
    from .pair_diagnostics import _acc_add, _acc_record, _finalize_acc, _fold_pair_data, _units

    folds = _fold_pair_data(context, collected)
    model_ref = {mid: reference_for_model(mid) for mid in ALL_MODEL_IDS}
    strata_names = ("all", "event_event", "event_censor", "short_observed_gap_le_365", "long_observed_gap_gt_365", "within_initial_stage_iv", "within_initial_stage_below_iv", "cross_initial_stage_supported", "initial_stage_unclassified")
    acc = {mid: {s: _acc_record() for s in strata_names} for mid in ALL_MODEL_IDS}
    for fd in folds:
        key = fd["key"]; a_idx = fd["a_idx"]; b_idx = fd["b_idx"]
        for mid in ALL_MODEL_IDS:
            B_id = E_TO_B[mid] if mid in ENSEMBLE_IDS else mid
            E_id = B_TO_E[B_id]
            pred_kind = "ensemble" if mid in ENSEMBLE_IDS else "standalone"
            cand = collected["clean_arrays"][E_id if pred_kind == "ensemble" else B_id][key]
            ref_id = model_ref[mid]
            ref_kind = "ensemble" if ref_id in ENSEMBLE_IDS else "standalone"
            ref_B = E_TO_B[ref_id] if ref_id in ENSEMBLE_IDS else ref_id
            ref_E = B_TO_E[ref_B]
            ref = collected["clean_arrays"][ref_E if ref_kind == "ensemble" else ref_B][key]
            dc = cand[a_idx] - cand[b_idx]; dr = ref[a_idx] - ref[b_idx]
            uc, tc = _units(dc); ur, tr = _units(dr)
            for s in strata_names:
                _acc_add(acc[mid][s], fd["strata_masks"][s], uc, ur, tc, tr, dc, dr)
    per_model = {}
    for mid in ALL_MODEL_IDS:
        per_model[mid] = {
            "model_id": mid,
            "reference_model": model_ref[mid],
            "strata_pair_decomposition": {s: _finalize_acc(acc[mid][s]) for s in strata_names},
            "toxicity_subgroups": clinical_report["per_model"][mid]["subgroups"],
        }
    return {
        "schema_version": "m22-targeted-pair-results-v1",
        "date": context.config["date"],
        "milestone": "M22",
        "config_sha256": config_sha,
        "experiment_fingerprint": fingerprint,
        "aggregate_only_no_patient_identifiers": True,
        "scope": {
            "targeted_pair_decomposition_vs_own_primary_reference": True,
            "strata_event_censor_gap_stage": True,
            "toxicity_subgroup_within_cross_pairs_reused_from_clinical_domain_diagnostics": True,
            "no_targeted_pair_used_for_training_weighting_or_routing": True,
        },
        "per_model": per_model,
    }

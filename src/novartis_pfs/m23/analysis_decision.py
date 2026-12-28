"""M23 prospective decision gates, principal status and candidate comparison rows."""

from __future__ import annotations

from typing import Any, Mapping, Sequence

import numpy as np

from .analysis_performance import evaluate_pair_gates
from .collection import clean_primaries, primaries_all_scenarios
from .config import (
    ALL_CONFIG_IDS,
    ALL_SCENARIOS,
    M23A_CONFIG_IDS,
    M23B_CONFIG_IDS,
    M23_CONFIG_PATH,
    M23_STARTING_CHECKPOINT,
    parse_configuration_id,
)
from .metrics import paired_fold_delta


class M23DecisionError(RuntimeError):
    """Invalid decision-rule evidence or threshold evaluation."""


def _identity(context: Any, schema: str, config_sha: str, fingerprint: str) -> dict[str, Any]:
    return {
        "schema_version": schema,
        "date": context.config["date"],
        "milestone": "M23",
        "config_sha256": config_sha,
        "experiment_fingerprint": fingerprint,
        "aggregate_only_no_patient_identifiers": True,
    }


def _h4_interpolation_ordering_audit(
    context: Any,
    collected: Mapping[str, Any],
) -> dict[str, Any]:
    """Verify continuous N01 preserves raw standalone ordering on clean validation."""
    tol = float(context.config["numerical_tolerances"]["strict_ordering_eps"])
    stats = {comp: {"pairs_checked": 0, "strict_reversals": 0, "raw_ties_changed": 0, "numerical_saturation_ties": 0, "max_abs_monotone_violation": 0.0} for comp in ("A0", "B0", "C0")}
    for key in collected["keys"]:
        st = collected["states"][key]["V0_N01"]
        for comp, k in (("A0", "A"), ("B0", "B"), ("C0", "C")):
            raw = collected["raw_val"][comp]["clean"][key]
            trans = st.transform_component(k, raw)
            n = len(raw)
            if n < 2:
                continue
            i, j = np.triu_indices(n, 1)
            rd = raw[i] - raw[j]
            td = trans[i] - trans[j]
            rs = np.sign(rd); ts = np.sign(td)
            reverse = ((rs > 0) & (ts < 0)) | ((rs < 0) & (ts > 0))
            raw_tie_changed = (rs == 0) & (ts != 0)
            sat_tie = (rs != 0) & (ts == 0)
            rec = stats[comp]
            rec["pairs_checked"] += int(len(i))
            rec["strict_reversals"] += int(reverse.sum())
            rec["raw_ties_changed"] += int(raw_tie_changed.sum())
            rec["numerical_saturation_ties"] += int(sat_tie.sum())
            # Monotone violation in signed direction: if raw_i>raw_j, trans_i-trans_j should >= -tol.
            valid = rs > 0
            if valid.any():
                worst = float(np.max(np.maximum(0.0, -td[valid])))
                rec["max_abs_monotone_violation"] = max(rec["max_abs_monotone_violation"], worst)
    for comp in stats:
        stats[comp]["ordering_preserved_within_tolerance"] = bool(
            stats[comp]["strict_reversals"] == 0 and stats[comp]["raw_ties_changed"] == 0
            and stats[comp]["max_abs_monotone_violation"] <= tol
        )
    all_ok = all(v["ordering_preserved_within_tolerance"] for v in stats.values())
    return {"all_components_ordering_preserved": bool(all_ok), "tolerance": tol, "per_component": stats}


def build_decision_assessment(
    context: Any,
    config: Mapping[str, Any],
    collected: Mapping[str, Any],
    primaries: Mapping[str, Mapping[str, float]],
    clean_agg: Mapping[str, Mapping[str, Any]],
    matched: Mapping[str, Any],
    bootstrap: Mapping[str, Any],
    factorial: Mapping[str, Any],
    mismatch: Mapping[str, Any],
    pair_reports: Mapping[str, Any],
    *,
    config_sha: str,
    fingerprint: str,
    protected: Mapping[str, Any],
    reference: Mapping[str, Any],
    math_verification: Mapping[str, Any],
    crossfit_integrity: Mapping[str, Any],
) -> dict[str, Any]:
    rules = config["decision_rules"]
    by_pair = matched["by_pair_key"]
    boot_lookup = {(e["candidate"], e["comparator"]): e for e in bootstrap["comparisons"]}
    integrity_ok = bool(
        protected.get("status") == "PASS"
        and reference.get("status") == "PASS"
        and math_verification.get("all_checks_passed") is True
        and crossfit_integrity.get("status") == "PASS"
        and int(bootstrap["valid_replicates"]) == 2000
        and int(bootstrap["skipped_degenerate_replicates"]) == 0
    )
    # H4 interpolation technical qualification.
    interp = pair_reports["pair_tie_diagnostics"]["interpolation_comparison"]
    order_audit = _h4_interpolation_ordering_audit(context, collected)
    n01_row = by_pair["V0_N01__vs__V0_N00"]
    n03_row = by_pair["V0_N03__vs__V0_N02"]
    new_ties_reduced = bool(
        interp["V0_N01_vs_V0_N00"]["continuous_has_fewer_new_ties"]
        and interp["V0_N03_vs_V0_N02"]["continuous_has_fewer_new_ties"]
    )
    allowance = float(rules["h4_interpolation_technical_qualification"]["clean_concordance_regression_allowance"])
    robustness_improvement = bool(
        n01_row["worst_frozen_score_delta"] > 0.0
        or n01_row["mean_frozen_score_delta"] > 0.0
        or n01_row["worst_schedule_score_delta"] > 0.0
        or n01_row["mean_schedule_score_delta"] > 0.0
    )
    clean_regression_ok = bool(n01_row["observed_clean_primary_delta"] >= allowance or robustness_improvement)
    finite_ok = all(
        bool(np.isfinite(collected["clean_arrays"][cid][key]).all())
        for cid in ALL_CONFIG_IDS for key in collected["keys"]
    )
    interp_technical = bool(new_ties_reduced and order_audit["all_components_ordering_preserved"] and finite_ok and clean_regression_ok)
    h4_interp = {
        "newly_introduced_ties_reduced": new_ties_reduced,
        "interpolation_comparison": interp,
        "raw_ordering_preserved": bool(order_audit["all_components_ordering_preserved"]),
        "raw_ordering_audit": order_audit,
        "all_predictions_finite": bool(finite_ok),
        "clean_concordance_regression_allowance": allowance,
        "clean_delta_N01_vs_N00": float(n01_row["observed_clean_primary_delta"]),
        "corresponding_robustness_improvement_present": robustness_improvement,
        "clean_regression_gate_passed": clean_regression_ok,
        "technical_qualification": interp_technical,
        "technical_qualification_does_not_imply_predictive_improvement": True,
    }
    # Cross-fitted reference qualification.
    crossfit_qual_cfg = rules["crossfit_reference_qualification"]
    n02_row = by_pair["V0_N02__vs__V0_N00"]
    n03_ins_row = by_pair["V0_N03__vs__V0_N01"]
    matched_clean = {
        "V0_N02_vs_V0_N00": float(n02_row["observed_clean_primary_delta"]),
        "V0_N03_vs_V0_N01": float(n03_ins_row["observed_clean_primary_delta"]),
    }
    all_matched_nonneg = all(v >= float(crossfit_qual_cfg["clean_delta_vs_matched_insample_min"]) for v in matched_clean.values())
    def no_material_reg(row: Mapping[str, Any]) -> dict[str, Any]:
        return {
            "worst_frozen_score_delta": float(row["worst_frozen_score_delta"]),
            "mean_frozen_score_delta": float(row["mean_frozen_score_delta"]),
            "worst_schedule_score_delta": float(row["worst_schedule_score_delta"]),
            "mean_schedule_score_delta": float(row["mean_schedule_score_delta"]),
            "passed": bool(
                row["worst_frozen_score_delta"] >= float(crossfit_qual_cfg["worst_frozen_score_delta_min"])
                and row["mean_frozen_score_delta"] >= float(crossfit_qual_cfg["mean_frozen_score_delta_min"])
                and row["worst_schedule_score_delta"] >= float(crossfit_qual_cfg["worst_schedule_score_delta_min"])
                and row["mean_schedule_score_delta"] >= float(crossfit_qual_cfg["mean_schedule_score_delta_min"])
            ),
        }
    rob_n02 = no_material_reg(n02_row); rob_n03 = no_material_reg(n03_ins_row)
    mismatch_qual = bool(mismatch["distribution_mismatch_reduction_qualification_met"])
    crossfit_qualified = bool(mismatch_qual and all_matched_nonneg and rob_n02["passed"] and rob_n03["passed"])
    h4_crossfit = {
        "distribution_mismatch_qualification_met": mismatch_qual,
        "crossfit_vs_insample_targeted_summary": mismatch["crossfit_vs_insample_targeted_summary"],
        "components_with_crossfit_lower_mean_ks_count": int(mismatch["components_with_crossfit_lower_mean_ks_count"]),
        "required_components": int(mismatch["required_components_for_distribution_mismatch_qualification"]),
        "matched_clean_deltas": matched_clean,
        "all_matched_clean_deltas_nonnegative": bool(all_matched_nonneg),
        "no_material_frozen_or_schedule_regression": {"V0_N02_vs_V0_N00": rob_n02, "V0_N03_vs_V0_N01": rob_n03},
        "crossfit_reference_qualification": crossfit_qualified,
    }
    h4_assessment = {
        "original_H4_four_condition_interpolation_reference_experiment": {
            "cells": {
                "in_sample_step": "V0_N00", "in_sample_continuous": "V0_N01",
                "crossfit_step": "V0_N02", "crossfit_continuous": "V0_N03",
            },
            "factorial_table": factorial["m23a_reference_interpolation_factorial"],
            "interaction": factorial["m23a_reference_interpolation_factorial"]["interaction"],
        },
        "interpolation_technical_assessment": h4_interp,
        "crossfit_reference_assessment": h4_crossfit,
        "H4_mechanism_technically_supported": bool(interp_technical),
        "H4_mechanism_predictively_supported": bool(crossfit_qualified),
        "extended_geometry_hypotheses_separate_from_original_H4": True,
    }
    # Normalization mechanism qualification for V0_N01..V0_N09.
    norm_cfg = rules["normalization_mechanism_qualification"]
    norm_gates = {}
    norm_qualified = []
    for cid in ("V0_N01", "V0_N02", "V0_N03", "V0_N04", "V0_N05", "V0_N06", "V0_N07", "V0_N08", "V0_N09"):
        row = by_pair[f"{cid}__vs__V0_N00"]
        g = {
            "clean_primary_delta_min": row["observed_clean_primary_delta"] >= float(norm_cfg["clean_primary_delta_min"]),
            "minimum_nonnegative_folds": int(row["nonnegative_fold_count"]) >= int(norm_cfg["minimum_nonnegative_folds"]),
            "minimum_positive_repeat_deltas": int(row["positive_repeat_delta_count"]) >= int(norm_cfg["minimum_positive_repeat_deltas"]),
            "worst_frozen_score_delta_min": row["worst_frozen_score_delta"] >= float(norm_cfg["worst_frozen_score_delta_min"]),
            "mean_frozen_score_delta_min": row["mean_frozen_score_delta"] >= float(norm_cfg["mean_frozen_score_delta_min"]),
            "worst_schedule_score_delta_min": row["worst_schedule_score_delta"] >= float(norm_cfg["worst_schedule_score_delta_min"]),
            "mean_schedule_score_delta_min": row["mean_schedule_score_delta"] >= float(norm_cfg["mean_schedule_score_delta_min"]),
            "worst_m21_stress_score_delta_min": row["worst_m21_stress_score_delta"] >= float(norm_cfg["worst_m21_stress_score_delta_min"]),
        }
        passed = bool(all(g.values()))
        norm_gates[cid] = {
            "candidate_id": cid,
            "reference": "V0_N00",
            "clean_primary_delta": float(row["observed_clean_primary_delta"]),
            "nonnegative_fold_count": int(row["nonnegative_fold_count"]),
            "positive_repeat_delta_count": int(row["positive_repeat_delta_count"]),
            "worst_frozen_score_delta": float(row["worst_frozen_score_delta"]),
            "mean_frozen_score_delta": float(row["mean_frozen_score_delta"]),
            "worst_schedule_score_delta": float(row["worst_schedule_score_delta"]),
            "mean_schedule_score_delta": float(row["mean_schedule_score_delta"]),
            "worst_m21_stress_score_delta": float(row["worst_m21_stress_score_delta"]),
            "gates": g,
            "failed_gates": [k for k, v in g.items() if not v],
            "qualified": passed,
            "independent_confirmation_not_claimed_for_V0_N07": cid == "V0_N07",
        }
        if passed:
            norm_qualified.append(cid)
    # Component integration qualification.
    int_cfg = rules["component_integration_qualification"]
    int_gates = {}
    int_qualified = []
    single_controls = {"V4": ["V2", "V1"], "V5": ["V3", "V1"]}
    for vid in ("V4", "V5"):
        for nid in ("N00", "N07", "N08"):
            cid = f"{vid}_{nid}"
            row = by_pair[f"{cid}__vs__V0_{nid}"]
            controls = {}
            for ctrl_vid in single_controls[vid]:
                ctrl_id = f"{ctrl_vid}_{nid}"
                crow = by_pair.get(f"{cid}__vs__{ctrl_id}")
                if crow is None:
                    delta = float(clean_agg[cid]["primary_c_index"] - clean_agg[ctrl_id]["primary_c_index"])
                else:
                    delta = float(crow["observed_clean_primary_delta"])
                controls[ctrl_id] = {
                    "clean_delta_vs_single_replacement": delta,
                    "positive": bool(delta > 0.0),
                }
            g = {
                "clean_primary_delta_vs_matched_V0_min": row["observed_clean_primary_delta"] >= float(int_cfg["clean_primary_delta_vs_matched_V0_min"]),
                "positive_clean_delta_vs_both_single_component_replacements": all(v["positive"] for v in controls.values()),
                "minimum_nonnegative_folds": int(row["nonnegative_fold_count"]) >= int(int_cfg["minimum_nonnegative_folds"]),
                "minimum_positive_repeat_deltas": int(row["positive_repeat_delta_count"]) >= int(int_cfg["minimum_positive_repeat_deltas"]),
                "worst_frozen_score_delta_min": row["worst_frozen_score_delta"] >= float(int_cfg["worst_frozen_score_delta_min"]),
                "mean_frozen_score_delta_min": row["mean_frozen_score_delta"] >= float(int_cfg["mean_frozen_score_delta_min"]),
                "complete_toxicity_absence_delta_min": row["complete_toxicity_absence_delta_vs_comparator"] >= float(int_cfg["complete_toxicity_absence_delta_min"]),
                "mean_schedule_score_delta_min": row["mean_schedule_score_delta"] >= float(int_cfg["mean_schedule_score_delta_min"]),
            }
            passed = bool(all(g.values()))
            int_gates[cid] = {
                "candidate_id": cid,
                "matched_reference": f"V0_{nid}",
                "clean_primary_delta_vs_matched_V0": float(row["observed_clean_primary_delta"]),
                "single_component_replacement_controls": controls,
                "nonnegative_fold_count": int(row["nonnegative_fold_count"]),
                "positive_repeat_delta_count": int(row["positive_repeat_delta_count"]),
                "worst_frozen_score_delta": float(row["worst_frozen_score_delta"]),
                "mean_frozen_score_delta": float(row["mean_frozen_score_delta"]),
                "complete_toxicity_absence_delta": float(row["complete_toxicity_absence_delta_vs_comparator"]),
                "mean_schedule_score_delta": float(row["mean_schedule_score_delta"]),
                "gates": g,
                "failed_gates": [k for k, v in g.items() if not v],
                "qualified": passed,
            }
            if passed:
                int_qualified.append(cid)
    # Route A/B for all nonreference configurations vs V0_N00.
    route_gates = {}
    route_passed = []
    for cid in ALL_CONFIG_IDS:
        if cid == "V0_N00":
            continue
        row = by_pair[f"{cid}__vs__V0_N00"]
        gates = evaluate_pair_gates(pair_rec=row, scen_primaries=primaries, rules=rules)
        rec = {
            "candidate_id": cid,
            "reference": "V0_N00",
            "clean_primary_delta": float(row["observed_clean_primary_delta"]),
            "nonnegative_fold_count": int(row["nonnegative_fold_count"]),
            "positive_repeat_delta_count": int(row["positive_repeat_delta_count"]),
            "worst_frozen_score_delta": float(row["worst_frozen_score_delta"]),
            "mean_frozen_score_delta": float(row["mean_frozen_score_delta"]),
            "worst_schedule_score_delta": float(row["worst_schedule_score_delta"]),
            "mean_schedule_score_delta": float(row["mean_schedule_score_delta"]),
            "worst_m21_stress_score_delta": float(row["worst_m21_stress_score_delta"]),
            "complete_toxicity_absence_delta": float(row["complete_toxicity_absence_delta_vs_comparator"]),
            "worst_toxicity_specific_stress_score_delta": float(row["worst_toxicity_specific_stress_score_delta"]),
            **gates,
        }
        route_gates[cid] = rec
        if rec["route_a_pass"] or rec["route_b_pass"]:
            route_passed.append(cid)
    # Principal status selection.
    if not integrity_ok:
        status = "M23_BLOCKED_INTEGRITY_OR_NUMERICAL_FAILURE"
        reason = "Mandatory mathematical, reference-reproduction, parity, protected-evidence or numerical isolation checks failed."
    elif route_passed:
        status = "M23_ENSEMBLE_RESEARCH_ROUTE_PASSED"
        reason = f"At least one nonreference configuration passed predeclared Route A or Route B: {', '.join(route_passed)}."
    elif norm_qualified and int_qualified:
        status = "M23_NORMALIZATION_AND_INTEGRATION_PROMISING"
        reason = f"No candidate passed deployment research Route A/B, but normalization mechanisms {', '.join(norm_qualified)} and component integrations {', '.join(int_qualified)} passed their predeclared qualification gates."
    elif norm_qualified:
        status = "M23_NORMALIZATION_MECHANISM_PROMISING"
        reason = f"No candidate passed Route A/B or component integration gates; normalization mechanisms {', '.join(norm_qualified)} passed predeclared qualification gates."
    elif int_qualified:
        status = "M23_COMPONENT_INTEGRATION_PROMISING"
        reason = f"No candidate passed Route A/B or normalization mechanism gates; component integrations {', '.join(int_qualified)} passed predeclared qualification gates."
    elif interp_technical:
        status = "M23_TECHNICAL_NORMALIZATION_REPAIR_ONLY"
        reason = "No predictive normalization/integration mechanism passed; continuous ECDF interpolation met only the technical normalization repair criteria."
    else:
        status = "M23_NEGATIVE_SCREENING_RESULT"
        reason = "No predeclared predictive mechanism, component integration, ensemble route or technical interpolation repair qualification passed."
    decision = {
        **_identity(context, "m23-decision-assessment-v1", config_sha, fingerprint),
        "status": "PASS" if integrity_ok else "FAIL",
        "execution_status": "COMPLETE" if integrity_ok else "BLOCKED_OR_FAILED",
        "execution_completeness": {"complete": bool(integrity_ok), "status": "COMPLETE" if integrity_ok else "BLOCKED_OR_FAILED"},
        "principal_status": status,
        "principal_status_reason": reason,
        "principal_status_selection_order": list(config["decision_rules"]["principal_status_precedence"]),
        "thresholds_frozen_before_survival_evaluation": True,
        "thresholds_unchanged_after_results": True,
        "integrity_and_numerical_verification_passed": bool(integrity_ok),
        "integrity_checks_used": {
            "protected_evidence_status": protected.get("status"),
            "reference_reconstruction_status": reference.get("status"),
            "mathematical_verification_all_checks_passed": math_verification.get("all_checks_passed"),
            "crossfit_integrity_status": crossfit_integrity.get("status"),
            "bootstrap_valid_replicates": int(bootstrap["valid_replicates"]),
            "bootstrap_invalid_or_skipped": int(bootstrap["skipped_degenerate_replicates"]),
        },
        "automatic_promotion": False,
        "deployment_authorized": False,
        "no_automatic_deployment_or_next_milestone": True,
        "candidate_clean_primaries": {cid: float(clean_agg[cid]["primary_c_index"]) for cid in ALL_CONFIG_IDS},
        "candidate_repeat_means": {cid: clean_agg[cid]["repeat_means"] for cid in ALL_CONFIG_IDS},
        "H4_original_m19r_assessment": h4_assessment,
        "normalization_mechanism_qualification": norm_gates,
        "qualified_normalization_mechanisms": norm_qualified,
        "component_integration_qualification": int_gates,
        "qualified_component_integrations": int_qualified,
        "ensemble_routes": route_gates,
        "route_passed_candidates": route_passed,
        "primary_scientific_contrasts_declared": config["comparison_protocol"]["primary_scientific_contrasts"],
        "primary_deployment_contrast_declared": config["comparison_protocol"]["primary_deployment_contrast"],
        "secondary_deployment_contrast_declared": config["comparison_protocol"]["secondary_deployment_contrast"],
        "previously_observed_diagnostics_disclosure": config["comparison_protocol"]["previously_observed_diagnostics_disclosure"],
        "factorial_interactions": {r["name"]: r for r in factorial["interactions"]},
        "uncertainty_disclosures": [
            "Bootstrap frequencies are not posterior probabilities.",
            "Repeated development folds are reused across many historical milestones; accumulated model-selection uncertainty is not represented.",
            "Previously observed surrogate diagnostics V0_N07/V2_N07/V3_N07 are not independent discoveries.",
            "Multiple comparisons are reported without multiplicity adjustment.",
            "Correlated outer folds are not independent confirmation.",
            "Fixed-OOF paired bootstrap does not refit normalization states or models.",
            "No hidden trial domain outcomes are observable; no official combined-score or trial-performance claim is made.",
            "Confirmation partition is consumed and unavailable for this research.",
        ],
    }
    return decision


def candidate_comparison_rows(
    context: Any,
    config: Mapping[str, Any],
    clean_agg: Mapping[str, Mapping[str, Any]],
    matched: Mapping[str, Any],
    decision: Mapping[str, Any],
    *,
    config_sha: str,
    fingerprint: str,
) -> list[dict[str, Any]]:
    by_pair = matched["by_pair_key"]
    rows = []
    for cid in ALL_CONFIG_IDS:
        vid, nid, comps = parse_configuration_id(cid)
        agg = clean_agg[cid]
        if cid == "V0_N00":
            row = {
                "clean_delta_vs_V0_N00": 0.0,
                "fold_wins_vs_V0_N00": 0, "fold_losses_vs_V0_N00": 0, "fold_ties_vs_V0_N00": 15,
                "nonnegative_fold_count_vs_V0_N00": 15, "positive_repeat_delta_count_vs_V0_N00": 0,
                "worst_frozen_score_delta_vs_V0_N00": 0.0,
                "mean_frozen_score_delta_vs_V0_N00": 0.0,
                "worst_schedule_score_delta_vs_V0_N00": 0.0,
                "mean_schedule_score_delta_vs_V0_N00": 0.0,
                "worst_m21_stress_score_delta_vs_V0_N00": 0.0,
                "worst_toxicity_specific_stress_score_delta_vs_V0_N00": 0.0,
                "complete_toxicity_absence_delta_vs_V0_N00": 0.0,
                "complete_detail_absence_delta_vs_V0_N00": 0.0,
                "bootstrap_ci_low_vs_V0_N00": 0.0,
                "bootstrap_ci_high_vs_V0_N00": 0.0,
                "bootstrap_probability_positive_not_posterior_vs_V0_N00": 0.0,
                "primary_scientific_contrast_vs_V0_N00": False,
                "primary_deployment_contrast_vs_V0_N00": False,
            }
            role = "reference_K03_reproduction"
            panel = "shared_M23A_M23B_reference"
        else:
            m = by_pair[f"{cid}__vs__V0_N00"]
            b = m["bootstrap"]
            row = {
                "clean_delta_vs_V0_N00": float(m["observed_clean_primary_delta"]),
                "fold_wins_vs_V0_N00": int(m["fold_wins"]),
                "fold_losses_vs_V0_N00": int(m["fold_losses"]),
                "fold_ties_vs_V0_N00": int(m["fold_ties"]),
                "nonnegative_fold_count_vs_V0_N00": int(m["nonnegative_fold_count"]),
                "positive_repeat_delta_count_vs_V0_N00": int(m["positive_repeat_delta_count"]),
                "worst_frozen_score_delta_vs_V0_N00": float(m["worst_frozen_score_delta"]),
                "mean_frozen_score_delta_vs_V0_N00": float(m["mean_frozen_score_delta"]),
                "worst_schedule_score_delta_vs_V0_N00": float(m["worst_schedule_score_delta"]),
                "mean_schedule_score_delta_vs_V0_N00": float(m["mean_schedule_score_delta"]),
                "worst_m21_stress_score_delta_vs_V0_N00": float(m["worst_m21_stress_score_delta"]),
                "worst_toxicity_specific_stress_score_delta_vs_V0_N00": float(m["worst_toxicity_specific_stress_score_delta"]),
                "complete_toxicity_absence_delta_vs_V0_N00": float(m["complete_toxicity_absence_delta_vs_comparator"]),
                "complete_detail_absence_delta_vs_V0_N00": float(m["complete_detail_absence_delta_vs_comparator"]),
                "bootstrap_ci_low_vs_V0_N00": float(b["bootstrap_delta_ci_95_low"]),
                "bootstrap_ci_high_vs_V0_N00": float(b["bootstrap_delta_ci_95_high"]),
                "bootstrap_probability_positive_not_posterior_vs_V0_N00": float(b["bootstrap_probability_delta_gt_zero_not_posterior"]),
                "primary_scientific_contrast_vs_V0_N00": bool(m["is_primary_scientific_contrast"]),
                "primary_deployment_contrast_vs_V0_N00": bool(m["is_primary_deployment_contrast"]),
            }
            if cid in M23A_CONFIG_IDS and cid in M23B_CONFIG_IDS:
                panel = "M23A_and_M23B_shared"
                role = "shared_normalization_and_integration_configuration"
            elif cid in M23A_CONFIG_IDS:
                panel = "M23A"
                role = "M23A_normalization_candidate"
            else:
                panel = "M23B"
                role = "M23B_component_integration_candidate"
        children = row
        rows.append({
            "candidate_id": cid,
            "architecture": vid,
            "components": "+".join(comps),
            "normalization": nid,
            "normalization_definition_id": config["normalization_definitions"][
                [k for k in config["normalization_definitions"] if k.startswith(nid + "_")][0]
            ]["method"],
            "panel_membership": panel,
            "role": role,
            "clean_primary": float(agg["primary_c_index"]),
            "repeat_2027_mean": float(agg["repeat_means"]["2027"]),
            "repeat_2028_mean": float(agg["repeat_means"]["2028"]),
            "repeat_2029_mean": float(agg["repeat_means"]["2029"]),
            "fold_sd_ddof1": float(agg["fold_sd_ddof1"]),
            "fold_min": float(agg["fold_min"]),
            "fold_max": float(agg["fold_max"]),
            "normalization_mechanism_qualified": bool(decision["normalization_mechanism_qualification"].get(cid, {}).get("qualified", False)),
            "component_integration_qualified": bool(decision["component_integration_qualification"].get(cid, {}).get("qualified", False)),
            "route_a_pass": bool(decision["ensemble_routes"].get(cid, {}).get("route_a_pass", False)),
            "route_b_pass": bool(decision["ensemble_routes"].get(cid, {}).get("route_b_pass", False)),
            "principal_status": decision["principal_status"],
            "config_sha256": config_sha,
            "experiment_fingerprint": fingerprint,
            **children,
        })
    return rows

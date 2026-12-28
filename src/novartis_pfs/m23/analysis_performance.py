"""M23 candidate comparisons, factorial interactions, robustness and uncertainty."""

from __future__ import annotations

import itertools
from typing import Any, Mapping, Sequence

import numpy as np

from .collection import clean_primaries, primaries_all_scenarios
from .config import (
    ALL_CONFIG_IDS,
    ALL_SCENARIOS,
    COMPLETE_DETAIL_ABSENCE_SCENARIO,
    COMPLETE_TOXICITY_ABSENCE_SCENARIO,
    FROZEN_ROBUSTNESS_SCENARIOS,
    FROZEN_SCHEDULE_SCENARIOS,
    M12C_FEATURE_BLOCK_SCENARIOS,
    M21_REPRESENTATION_STRESSES,
    M23A_CONFIG_IDS,
    M23B_CONFIG_IDS,
    TOXICITY_SPECIFIC_SCENARIOS,
    parse_configuration_id,
)
from novartis_pfs.validation.metric import fold_registry_concordance

from .metrics import aggregate_scores, group_summary, paired_bootstrap_with_interactions, paired_fold_delta


class M23PerformanceAnalysisError(RuntimeError):
    """Invalid M23 performance, factorial or robustness analysis input."""


def _identity(context: Any, schema: str, config_sha: str, fingerprint: str) -> dict[str, Any]:
    return {
        "schema_version": schema,
        "date": context.config["date"],
        "milestone": "M23",
        "config_sha256": config_sha,
        "experiment_fingerprint": fingerprint,
        "aggregate_only_no_patient_identifiers": True,
    }


def build_comparison_specs(config: Mapping[str, Any]) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    seen: dict[tuple[str, str], dict[str, Any]] = {}

    def add(cand: str, ref: str, category: str, *, required: bool = True) -> None:
        key = (str(cand), str(ref))
        if key not in seen:
            row = {
                "candidate": key[0], "comparator": key[1], "categories": [],
                "required": bool(required), "descriptive_only": False,
                "is_primary_scientific_contrast": False,
                "is_primary_deployment_contrast": False,
                "is_secondary_deployment_contrast": False,
                "is_secondary_exploratory": True,
            }
            seen[key] = row
            rows.append(row)
        if category not in seen[key]["categories"]:
            seen[key]["categories"].append(category)

    cp = config["comparison_protocol"]
    for pair in cp["m23a_h4_factorial"]["pairs"]:
        add(pair[0], pair[1], "m23a_h4_interpolation_reference_factorial")
    for pair in cp["m23a_distribution_normalization_pairs"]:
        add(pair[0], pair[1], "m23a_distribution_normalization")
    for pair in cp["m23a_geometry_scale_pairs"]:
        add(pair[0], pair[1], "m23a_geometry_scale_factorial")
    b = cp["m23b_factorial_contrasts"]
    for norm in b["normalizations"]:
        for group_name, pairs in (
            ("B2_effect_with_original_C", b["B2_effect_with_original_C"]),
            ("C7_effect_with_original_B", b["C7_effect_with_original_B"]),
            ("C7_effect_with_burden_B", b["C7_effect_with_burden_B"]),
            ("C8_effect_with_original_B", b["C8_effect_with_original_B"]),
            ("C8_effect_with_burden_B", b["C8_effect_with_burden_B"]),
            ("projected_geometry_versus_clinical_ridge", b["projected_geometry_versus_clinical_ridge"]),
            ("joint_replacement_versus_reference", b["joint_replacement_versus_reference"]),
        ):
            for a, bb in pairs:
                add(f"{a}_{norm}", f"{bb}_{norm}", f"m23b_{group_name}")
        for vid in ("V0", "V1", "V2", "V3", "V4", "V5"):
            add(f"{vid}_N07", f"{vid}_N00", "m23b_architecture_normalization_N07_minus_N00")
            add(f"{vid}_N08", f"{vid}_N00", "m23b_architecture_normalization_N08_minus_N00")
            add(f"{vid}_N07", f"{vid}_N08", "m23b_architecture_normalization_N07_minus_N08")
    # All nonreference candidates versus V0_N00.
    for cid in ALL_CONFIG_IDS:
        if cid != "V0_N00":
            add(cid, "V0_N00", "all_nonreference_candidates_vs_V0_N00")
    for pair in cp["primary_scientific_contrasts"]:
        add(pair[0], pair[1], "primary_scientific_contrast")
        if (pair[0], pair[1]) in seen:
            seen[(pair[0], pair[1])]["is_primary_scientific_contrast"] = True
            seen[(pair[0], pair[1])]["is_secondary_exploratory"] = False
    for key, flag in (("primary_deployment_contrast", "is_primary_deployment_contrast"), ("secondary_deployment_contrast", "is_secondary_deployment_contrast")):
        pair = cp[key]
        add(pair[0], pair[1], "deployment_oriented_contrast")
        seen[(pair[0], pair[1])][flag] = True
        seen[(pair[0], pair[1])]["is_secondary_exploratory"] = False
    return rows


def build_interaction_specs(config: Mapping[str, Any]) -> list[dict[str, Any]]:
    out: list[dict[str, Any]] = []
    def add(name: str, formula: str, terms: Sequence[tuple[str, float]]) -> None:
        out.append({"name": name, "formula": formula, "terms": [[m, float(c)] for m, c in terms]})
    add(
        "I_reference_interpolation",
        "(V0_N03 - V0_N02) - (V0_N01 - V0_N00)",
        [("V0_N03", 1.0), ("V0_N02", -1.0), ("V0_N01", -1.0), ("V0_N00", 1.0)],
    )
    add(
        "I_geometry_scale",
        "(V0_N07 - V0_N08) - (V0_N09 - V0_N00)",
        [("V0_N07", 1.0), ("V0_N08", -1.0), ("V0_N09", -1.0), ("V0_N00", 1.0)],
    )
    for norm in ("N00", "N07", "N08"):
        add(
            f"I_B2_C7_{norm}",
            f"V4_{norm} - V2_{norm} - V1_{norm} + V0_{norm}",
            [(f"V4_{norm}", 1.0), (f"V2_{norm}", -1.0), (f"V1_{norm}", -1.0), (f"V0_{norm}", 1.0)],
        )
        add(
            f"I_B2_C8_{norm}",
            f"V5_{norm} - V3_{norm} - V1_{norm} + V0_{norm}",
            [(f"V5_{norm}", 1.0), (f"V3_{norm}", -1.0), (f"V1_{norm}", -1.0), (f"V0_{norm}", 1.0)],
        )
    return out


def build_bootstrap_result(
    context: Any,
    config: Mapping[str, Any],
    collected: Mapping[str, Any],
    clean_agg: Mapping[str, Mapping[str, Any]],
) -> dict[str, Any]:
    specs = build_comparison_specs(config)
    interactions = build_interaction_specs(config)
    observed = {cid: float(clean_agg[cid]["primary_c_index"]) for cid in ALL_CONFIG_IDS}
    comparisons = [(r["candidate"], r["comparator"]) for r in specs]
    return paired_bootstrap_with_interactions(
        context=context,
        clean_arrays=collected["clean_arrays"],
        model_ids=list(ALL_CONFIG_IDS),
        comparisons=comparisons,
        interactions=interactions,
        observed_primaries=observed,
    )


def _compact_group(g: Mapping[str, Any]) -> dict[str, Any]:
    return {
        "scenario_count": int(g["scenario_count"]),
        "worst_candidate_scenario": g["worst_candidate_scenario"],
        "worst_candidate_score": float(g["worst_candidate_score"]),
        "worst_reference_scenario": g["worst_reference_scenario"],
        "worst_reference_score": float(g["worst_reference_score"]),
        "worst_score_delta_candidate_min_minus_reference_min": float(g["worst_score_delta_candidate_min_minus_reference_min"]),
        "mean_candidate_score": float(g["mean_candidate_score"]),
        "mean_reference_score": float(g["mean_reference_score"]),
        "mean_matched_delta": float(g["mean_matched_delta"]),
        "minimum_scenario_specific_paired_delta": float(g["minimum_scenario_specific_paired_delta"]),
        "minimum_scenario_specific_paired_delta_scenario": g["minimum_scenario_specific_paired_delta_scenario"],
        "positive_scenario_delta_count": int(g["positive_scenario_delta_count"]),
        "nonnegative_scenario_delta_count": int(g["nonnegative_scenario_delta_count"]),
    }


def build_matched_comparisons(
    context: Any,
    config: Mapping[str, Any],
    collected: Mapping[str, Any],
    primaries: Mapping[str, Mapping[str, float]],
    clean_agg: Mapping[str, Mapping[str, Any]],
    bootstrap: Mapping[str, Any],
    *,
    config_sha: str,
    fingerprint: str,
) -> dict[str, Any]:
    specs = build_comparison_specs(config)
    boot_lookup = {(e["candidate"], e["comparator"]): e for e in bootstrap["comparisons"]}
    groups = {
        "frozen_robustness_13": FROZEN_ROBUSTNESS_SCENARIOS,
        "schedule_7": FROZEN_SCHEDULE_SCENARIOS,
        "m12c_feature_block_6": M12C_FEATURE_BLOCK_SCENARIOS,
        "m21_representation_4": M21_REPRESENTATION_STRESSES,
        "toxicity_specific_6": TOXICITY_SPECIFIC_SCENARIOS,
        "all_36_stresses": ALL_SCENARIOS,
    }
    rows = []
    for spec in specs:
        c, r = spec["candidate"], spec["comparator"]
        if (c, r) not in boot_lookup:
            raise M23PerformanceAnalysisError(f"Missing bootstrap comparison {c} vs {r}")
        delta = paired_fold_delta(collected["clean_scores"][c], collected["clean_scores"][r], context.fold_index)
        boot = boot_lookup[(c, r)]
        gs = {g: group_summary(primaries[c], primaries[r], ids) for g, ids in groups.items()}
        rows.append({
            **spec,
            "observed_clean_primary_delta": float(delta["observed_primary_delta"]),
            "candidate_clean_primary": float(clean_agg[c]["primary_c_index"]),
            "comparator_clean_primary": float(clean_agg[r]["primary_c_index"]),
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
                "bootstrap_probability_delta_gt_zero_not_posterior": float(boot["bootstrap_probability_delta_gt_zero_not_posterior"]),
                "valid_replicates": int(boot["valid_replicates"]),
                "skipped_degenerate_replicates": int(boot["invalid_or_skipped_replicates"]),
                "requested_replicates": int(boot["requested_replicates"]),
            },
            "complete_toxicity_absence_delta_vs_comparator": float(primaries[c][COMPLETE_TOXICITY_ABSENCE_SCENARIO] - primaries[r][COMPLETE_TOXICITY_ABSENCE_SCENARIO]),
            "complete_detail_absence_delta_vs_comparator": float(primaries[c][COMPLETE_DETAIL_ABSENCE_SCENARIO] - primaries[r][COMPLETE_DETAIL_ABSENCE_SCENARIO]),
            "worst_frozen_score_delta": float(gs["frozen_robustness_13"]["worst_score_delta_candidate_min_minus_reference_min"]),
            "mean_frozen_score_delta": float(gs["frozen_robustness_13"]["mean_matched_delta"]),
            "worst_schedule_score_delta": float(gs["schedule_7"]["worst_score_delta_candidate_min_minus_reference_min"]),
            "mean_schedule_score_delta": float(gs["schedule_7"]["mean_matched_delta"]),
            "worst_m21_stress_score_delta": float(gs["m21_representation_4"]["worst_score_delta_candidate_min_minus_reference_min"]),
            "worst_toxicity_specific_stress_score_delta": float(gs["toxicity_specific_6"]["worst_score_delta_candidate_min_minus_reference_min"]),
            "minimum_scenario_specific_paired_delta": float(min(g["minimum_scenario_specific_paired_delta"] for g in gs.values())),
            "groups": {g: _compact_group(v) for g, v in gs.items()},
        })
    by_pair = {f"{r['candidate']}__vs__{r['comparator']}": r for r in rows}
    return {
        **_identity(context, "m23-matched-comparisons-v1", config_sha, fingerprint),
        "status": "PASS",
        "scope": {
            "comparison_count": len(rows),
            "primary_scientific_contrasts": config["comparison_protocol"]["primary_scientific_contrasts"],
            "primary_deployment_contrast": config["comparison_protocol"]["primary_deployment_contrast"],
            "secondary_deployment_contrast": config["comparison_protocol"]["secondary_deployment_contrast"],
            "units": "candidate_minus_comparator; positive delta favors candidate; bootstrap frequencies not posterior probabilities",
            "worst_score_gate_definition": config["decision_rules"]["worst_score_gate_definition"],
            "all_nonreference_configurations_compared_to_V0_N00": True,
            "all_additional_comparisons_are_secondary_exploratory_except_marked_primary": True,
            "historical_V0_N07_V2_N07_V3_N07_are_previously_observed_diagnostics_not_independent_discoveries": True,
        },
        "comparisons": rows,
        "by_pair_key": by_pair,
    }


def _bootstrap_block(entry: Mapping[str, Any]) -> dict[str, Any]:
    return {
        "bootstrap_delta_mean": float(entry["bootstrap_delta_mean"]),
        "bootstrap_delta_sd": float(entry["bootstrap_delta_sd"]),
        "bootstrap_delta_ci_95_low": float(entry["bootstrap_delta_ci_95_low"]),
        "bootstrap_delta_ci_95_high": float(entry["bootstrap_delta_ci_95_high"]),
        "bootstrap_probability_delta_gt_zero_not_posterior": float(entry["bootstrap_probability_delta_gt_zero_not_posterior"]),
        "valid_replicates": int(entry["valid_replicates"]),
        "skipped_degenerate_replicates": int(entry["invalid_or_skipped_replicates"]),
        "requested_replicates": int(entry["requested_replicates"]),
    }


def build_m23a_cv_results(
    context: Any,
    config: Mapping[str, Any],
    collected: Mapping[str, Any],
    primaries: Mapping[str, Mapping[str, float]],
    clean_agg: Mapping[str, Mapping[str, Any]],
    matched: Mapping[str, Any],
    bootstrap: Mapping[str, Any],
    *,
    config_sha: str,
    fingerprint: str,
) -> dict[str, Any]:
    boot_lookup = {(e["candidate"], e["comparator"]): e for e in bootstrap["comparisons"]}
    rows = {}
    for cid in M23A_CONFIG_IDS:
        nid = parse_configuration_id(cid)[1]
        delta = None if cid == "V0_N00" else paired_fold_delta(collected["clean_scores"][cid], collected["clean_scores"]["V0_N00"], context.fold_index)
        base = {
            "candidate_id": cid,
            "normalization_id": nid,
            "architecture": "V0",
            "components": ["A0", "B0", "C0"],
            "role": "reference_historical_K03_reproduction" if cid == "V0_N00" else "m23a_normalization_research_candidate",
            "primary": clean_agg[cid],
            "scenario_primaries": primaries[cid],
            "paired_delta_vs_V0_N00": distance_to_dict(delta) if delta is not None else None,
            "bootstrap_vs_V0_N00": _bootstrap_block(boot_lookup[(cid, "V0_N00")]) if cid != "V0_N00" else None,
            "clean_primary_delta_vs_V0_N00": 0.0 if cid == "V0_N00" else float(delta["observed_primary_delta"]),
        }
        if cid == "V0_N07":
            und_scores: dict[tuple[int, int], float] = {}
            for key in collected["keys"]:
                meta = context.fold_index[key]
                val_ids = list(meta["val_ids"])
                events = np.asarray([context.dev_target_lookup[p][0] for p in val_ids], dtype=int)
                times = np.asarray([context.dev_target_lookup[p][1] for p in val_ids], dtype=float)
                arr = 3.0 * np.asarray(collected["clean_arrays"][cid][key], dtype=np.float64)
                und_scores[key] = float(fold_registry_concordance(times, arr, events).c_index)
            und_agg = aggregate_scores(und_scores, context.fold_index)
            base["historical_undivided_surrogate"] = {
                "formula": "F_A(a)+F_B(b)+c_raw = 3*S_V0_N07",
                "primary": und_agg,
                "rankings_identical_to_divided_by_three_verified": bool(abs(und_agg["primary_c_index"] - base["primary"]["primary_c_index"]) <= 1e-12),
            }
        rows[cid] = base
    return {
        **_identity(context, "m23a-normalization-cv-results-v1", config_sha, fingerprint),
        "status": "PASS",
        "scope": {
            "panel": list(M23A_CONFIG_IDS),
            "development_patients": 974,
            "frozen_outer_folds": 15,
            "repeat_seeds": [2027, 2028, 2029],
            "primary_metric": "mean of five outer-fold registry C-indices within repeat, then mean over three repeats",
            "secondary_metric": "comparable-pair-count-weighted within-fold concordance sensitivity",
            "all_15_folds_evaluated_directly": True,
            "no_single_repeat_terminal_screening": True,
            "components_fixed_A0_B0_C0": True,
            "equal_nominal_weights": [1.0 / 3.0, 1.0 / 3.0, 1.0 / 3.0],
        },
        "candidates": rows,
    }


def distance_to_dict(delta: Mapping[str, Any]) -> dict[str, Any]:
    return {
        "observed_primary_delta": float(delta["observed_primary_delta"]),
        "candidate_primary": float(delta["candidate_primary"]),
        "reference_primary": float(delta["reference_primary"]),
        "fold_wins": int(delta["fold_wins"]),
        "fold_losses": int(delta["fold_losses"]),
        "fold_ties": int(delta["fold_ties"]),
        "nonnegative_fold_count": int(delta["nonnegative_fold_count"]),
        "positive_repeat_delta_count": int(delta["positive_repeat_delta_count"]),
        "repeat_mean_deltas": delta["repeat_mean_deltas"],
        "min_fold_delta": float(delta["min_fold_delta"]),
        "max_fold_delta": float(delta["max_fold_delta"]),
        "fold_deltas": delta["fold_deltas"],
    }


def build_m23b_results(
    context: Any,
    config: Mapping[str, Any],
    collected: Mapping[str, Any],
    primaries: Mapping[str, Mapping[str, float]],
    clean_agg: Mapping[str, Mapping[str, Any]],
    bootstrap: Mapping[str, Any],
    *,
    config_sha: str,
    fingerprint: str,
) -> dict[str, Any]:
    boot_lookup = {(e["candidate"], e["comparator"]): e for e in bootstrap["comparisons"]}
    rows = {}
    for cid in M23B_CONFIG_IDS:
        vid, nid, comps = parse_configuration_id(cid)
        same_arch_n00 = f"{vid}_N00"
        delta_to_arch_n00 = None if cid == same_arch_n00 else paired_fold_delta(collected["clean_scores"][cid], collected["clean_scores"][same_arch_n00], context.fold_index)
        delta_to_v0 = None if cid == "V0_N00" else paired_fold_delta(collected["clean_scores"][cid], collected["clean_scores"]["V0_N00"], context.fold_index)
        rows[cid] = {
            "candidate_id": cid,
            "architecture_id": vid,
            "normalization_id": nid,
            "components": list(comps),
            "shared_with_m23a": cid in M23A_CONFIG_IDS,
            "role": "reference_V0_N00" if cid == "V0_N00" else ("shared_reference_architecture_configuration" if vid == "V0" else "m23b_component_integration_candidate"),
            "primary": clean_agg[cid],
            "scenario_primaries": primaries[cid],
            "paired_delta_vs_same_architecture_N00": distance_to_dict(delta_to_arch_n00) if delta_to_arch_n00 is not None else None,
            "paired_delta_vs_V0_N00": distance_to_dict(delta_to_v0) if delta_to_v0 is not None else None,
            "bootstrap_vs_same_architecture_N00": _bootstrap_block(boot_lookup[(cid, same_arch_n00)]) if cid != same_arch_n00 else None,
            "bootstrap_vs_V0_N00": _bootstrap_block(boot_lookup[(cid, "V0_N00")]) if cid != "V0_N00" else None,
            "clean_delta_vs_same_architecture_N00": 0.0 if cid == same_arch_n00 else float(delta_to_arch_n00["observed_primary_delta"]),
            "clean_delta_vs_V0_N00": 0.0 if cid == "V0_N00" else float(delta_to_v0["observed_primary_delta"]),
        }
    return {
        **_identity(context, "m23b-component-integration-results-v1", config_sha, fingerprint),
        "status": "PASS",
        "scope": {
            "panel": list(M23B_CONFIG_IDS),
            "architecture_count": 6,
            "normalizations_per_architecture": ["N00", "N07", "N08"],
            "unique_configurations_in_m23b_panel": len(M23B_CONFIG_IDS),
            "unique_configurations_with_shared_v0": 25,
            "shared_with_m23a": ["V0_N00", "V0_N07", "V0_N08"],
            "components_definition": config["architectures"],
            "all_15_folds_evaluated_directly": True,
            "no_retrospective_architecture_selection": True,
            "no_e10_conditional_burden_or_m22_detail_category_models": True,
            "equal_nominal_weights": [1.0 / 3.0, 1.0 / 3.0, 1.0 / 3.0],
            "B2_C7_C8_use_own_reference_moments": True,
        },
        "candidates": rows,
    }


def build_factorial_interactions(
    context: Any,
    config: Mapping[str, Any],
    collected: Mapping[str, Any],
    primaries: Mapping[str, Mapping[str, float]],
    clean_agg: Mapping[str, Mapping[str, Any]],
    matched: Mapping[str, Any],
    bootstrap: Mapping[str, Any],
    *,
    config_sha: str,
    fingerprint: str,
) -> dict[str, Any]:
    boot_lookup = {(e["candidate"], e["comparator"]): e for e in bootstrap["comparisons"]}
    interaction_boot = {e["name"]: e for e in bootstrap["interactions"]}
    interaction_records = []
    for item in build_interaction_specs(config):
        name = item["name"]
        terms = [(m, float(c)) for m, c in item["terms"]]
        fold_vals = {}
        for key in collected["keys"]:
            v = 0.0
            for m, c in terms:
                v += c * float(collected["clean_scores"][m][key])
            fold_vals[key] = float(v)
        vals = np.asarray(list(fold_vals.values()), dtype=np.float64)
        by_rep: dict[str, list[float]] = {}
        for (seed, _f), v in fold_vals.items():
            by_rep.setdefault(str(seed), []).append(float(v))
        rep_means = {s: float(np.mean(v)) for s, v in sorted(by_rep.items())}
        ib = interaction_boot[name]
        interaction_records.append({
            "name": name,
            "formula": item["formula"],
            "terms": [{"model_id": m, "coefficient": c} for m, c in terms],
            "fold_level_interaction": {f"{k[0]}:{k[1]}": float(v) for k, v in fold_vals.items()},
            "repeat_mean_interaction": rep_means,
            "observed_primary_interaction": float(np.mean(list(rep_means.values()))),
            "fold_count": len(vals),
            "fold_min": float(vals.min()),
            "fold_max": float(vals.max()),
            "fold_sd_ddof1": float(np.std(vals, ddof=1)),
            "fold_positive_count": int(np.sum(vals > 1e-12)),
            "fold_negative_count": int(np.sum(vals < -1e-12)),
            "bootstrap": {
                "bootstrap_mean": float(ib["bootstrap_mean"]),
                "bootstrap_sd": float(ib["bootstrap_sd"]),
                "bootstrap_ci_95_low": float(ib["bootstrap_ci_95_low"]),
                "bootstrap_ci_95_high": float(ib["bootstrap_ci_95_high"]),
                "bootstrap_probability_positive_not_posterior": float(ib["bootstrap_probability_positive_not_posterior"]),
                "valid_replicates": int(ib["valid_replicates"]),
                "skipped_degenerate_replicates": int(ib["invalid_or_skipped_replicates"]),
                "requested_replicates": int(ib["requested_replicates"]),
                "common_weights_as_all_models": True,
            },
        })
    def pair_entry(a: str, b: str) -> dict[str, Any]:
        rec = matched["by_pair_key"][f"{a}__vs__{b}"]
        return {
            "candidate": a, "comparator": b,
            "clean_primary_delta": float(rec["observed_clean_primary_delta"]),
            "fold_wins": int(rec["fold_wins"]),
            "fold_losses": int(rec["fold_losses"]),
            "fold_ties": int(rec["fold_ties"]),
            "nonnegative_fold_count": int(rec["nonnegative_fold_count"]),
            "positive_repeat_delta_count": int(rec["positive_repeat_delta_count"]),
            "repeat_mean_deltas": rec["repeat_mean_deltas"],
            "min_fold_delta": float(rec["min_fold_delta"]),
            "max_fold_delta": float(rec["max_fold_delta"]),
            "fold_deltas": rec["fold_deltas"],
            "bootstrap": rec["bootstrap"],
        }
    h4_table = {
        "values": {cid: float(clean_agg[cid]["primary_c_index"]) for cid in ("V0_N00", "V0_N01", "V0_N02", "V0_N03")},
        "effects": {
            "N01_minus_N00": pair_entry("V0_N01", "V0_N00"),
            "N03_minus_N02": pair_entry("V0_N03", "V0_N02"),
            "N02_minus_N00": pair_entry("V0_N02", "V0_N00"),
            "N03_minus_N01": pair_entry("V0_N03", "V0_N01"),
            "N03_minus_N00": pair_entry("V0_N03", "V0_N00"),
        },
        "interaction": next(r for r in interaction_records if r["name"] == "I_reference_interpolation"),
    }
    geom_table = {
        "values": {cid: float(clean_agg[cid]["primary_c_index"]) for cid in ("V0_N00", "V0_N07", "V0_N08", "V0_N09")},
        "effects": {
            "N07_minus_N00": pair_entry("V0_N07", "V0_N00"),
            "N08_minus_N00": pair_entry("V0_N08", "V0_N00"),
            "N09_minus_N00": pair_entry("V0_N09", "V0_N00"),
            "N07_minus_N08": pair_entry("V0_N07", "V0_N08"),
            "N07_minus_N09": pair_entry("V0_N07", "V0_N09"),
            "N08_minus_N09": pair_entry("V0_N08", "V0_N09"),
        },
        "interaction": next(r for r in interaction_records if r["name"] == "I_geometry_scale"),
    }
    b_factorial = {}
    for norm in ("N00", "N07", "N08"):
        rec = {
            "values": {vid: float(clean_agg[f"{vid}_{norm}"]["primary_c_index"]) for vid in ("V0", "V1", "V2", "V3", "V4", "V5")},
            "effects": {
                "B2_with_original_C_V1_minus_V0": pair_entry(f"V1_{norm}", f"V0_{norm}"),
                "B2_with_projected_C_V4_minus_V2": pair_entry(f"V4_{norm}", f"V2_{norm}"),
                "B2_with_clinical_C_V5_minus_V3": pair_entry(f"V5_{norm}", f"V3_{norm}"),
                "C7_with_original_B_V2_minus_V0": pair_entry(f"V2_{norm}", f"V0_{norm}"),
                "C7_with_burden_B_V4_minus_V1": pair_entry(f"V4_{norm}", f"V1_{norm}"),
                "C8_with_original_B_V3_minus_V0": pair_entry(f"V3_{norm}", f"V0_{norm}"),
                "C8_with_burden_B_V5_minus_V1": pair_entry(f"V5_{norm}", f"V1_{norm}"),
                "projected_vs_clinical_original_V2_minus_V3": pair_entry(f"V2_{norm}", f"V3_{norm}"),
                "projected_vs_clinical_burden_V4_minus_V5": pair_entry(f"V4_{norm}", f"V5_{norm}"),
                "joint_projected_V4_minus_V0": pair_entry(f"V4_{norm}", f"V0_{norm}"),
                "joint_clinical_V5_minus_V0": pair_entry(f"V5_{norm}", f"V0_{norm}"),
            },
            "interactions": {
                "I_B2_C7": next(r for r in interaction_records if r["name"] == f"I_B2_C7_{norm}"),
                "I_B2_C8": next(r for r in interaction_records if r["name"] == f"I_B2_C8_{norm}"),
            },
        }
        b_factorial[norm] = rec
    arch_norm_effects = {}
    for vid in ("V0", "V1", "V2", "V3", "V4", "V5"):
        arch_norm_effects[vid] = {
            "N07_minus_N00": pair_entry(f"{vid}_N07", f"{vid}_N00"),
            "N08_minus_N00": pair_entry(f"{vid}_N08", f"{vid}_N00"),
            "N07_minus_N08": pair_entry(f"{vid}_N07", f"{vid}_N08"),
        }
    return {
        **_identity(context, "m23-factorial-interactions-v1", config_sha, fingerprint),
        "status": "PASS",
        "scope": {
            "all_effects_paired_fold_level": True,
            "all_interactions_use_common_patient_bootstrap_weights": True,
            "interactions_never_computed_by_combining_independent_intervals": True,
            "M23A_extends_original_M19R_H4_with_separately_identified_distribution_geometry_hypotheses": True,
            "original_H4_four_condition_assessment_preserved_separately": True,
            "no_retrospective_primary_definition_change": True,
        },
        "interactions": interaction_records,
        "m23a_reference_interpolation_factorial": h4_table,
        "m23a_geometry_scale_factorial": geom_table,
        "m23b_component_factorials_by_normalization": b_factorial,
        "m23b_architecture_normalization_effects": arch_norm_effects,
        "historical_surrogate_disclosure": config["comparison_protocol"]["previously_observed_diagnostics_disclosure"],
    }


def build_paired_comparisons_report(
    context: Any,
    config: Mapping[str, Any],
    bootstrap: Mapping[str, Any],
    *,
    config_sha: str,
    fingerprint: str,
    matched: Mapping[str, Any] | None = None,
    factorial: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    by_pair = matched["by_pair_key"] if matched is not None else {}
    comparisons = []
    for entry in bootstrap["comparisons"]:
        rec = dict(entry)
        m = by_pair.get(f"{entry['candidate']}__vs__{entry['comparator']}")
        if m is not None:
            rec.update({
                "fold_wins": int(m["fold_wins"]),
                "fold_losses": int(m["fold_losses"]),
                "fold_ties": int(m["fold_ties"]),
                "nonnegative_fold_count": int(m["nonnegative_fold_count"]),
                "positive_repeat_delta_count": int(m["positive_repeat_delta_count"]),
                "repeat_mean_deltas": m["repeat_mean_deltas"],
                "min_fold_delta": float(m["min_fold_delta"]),
                "max_fold_delta": float(m["max_fold_delta"]),
                "fold_deltas": m["fold_deltas"],
                "candidate_clean_primary": float(m["candidate_clean_primary"]),
                "comparator_clean_primary": float(m["comparator_clean_primary"]),
            })
        comparisons.append(rec)
    interaction_by_name = {r["name"]: r for r in factorial["interactions"]} if factorial is not None else {}
    interactions = []
    for entry in bootstrap["interactions"]:
        rec = dict(entry)
        f = interaction_by_name.get(entry["name"])
        if f is not None:
            rec.update({
                "fold_level_interaction": f["fold_level_interaction"],
                "repeat_mean_interaction": f["repeat_mean_interaction"],
                "fold_count": int(f["fold_count"]),
                "fold_min": float(f["fold_min"]),
                "fold_max": float(f["fold_max"]),
                "fold_sd_ddof1": float(f["fold_sd_ddof1"]),
                "fold_positive_count": int(f["fold_positive_count"]),
                "fold_negative_count": int(f["fold_negative_count"]),
            })
        interactions.append(rec)
    return {
        **_identity(context, "m23-paired-comparisons-v1", config_sha, fingerprint),
        "status": "PASS",
        "bootstrap_method": bootstrap["method"],
        "resampling_unit": bootstrap["resampling_unit"],
        "stratification": bootstrap["stratification"],
        "resamples": int(bootstrap["bootstrap_replicates"]),
        "seed": int(bootstrap["seed"]),
        "valid_replicates": int(bootstrap["valid_replicates"]),
        "invalid_or_skipped_replicates": int(bootstrap["skipped_degenerate_replicates"]),
        "paired_candidate_comparator_resamples": True,
        "common_weights_across_all_models_and_repeats": True,
        "common_weights_for_factorial_interaction_contrasts": True,
        "within_fold_pair_structure_preserved": True,
        "fixed_oof_resampling_not_refitting_or_selection": True,
        "bootstrap_frequencies_not_posterior_probabilities": True,
        "models": bootstrap["models"],
        "comparisons": comparisons,
        "interaction_contrasts": interactions,
        "disclosures": list(bootstrap["limitations"]) + [
            "V0_N07, V2_N07 and V3_N07 are previously observed diagnostic surrogates, not independent discoveries.",
            "Correlated outer folds and repeated development reuse limit independent interpretation.",
            "No official combined score, trial performance or independent confirmation claim is made.",
        ],
    }


def build_robustness_reports(
    context: Any,
    config: Mapping[str, Any],
    collected: Mapping[str, Any],
    primaries: Mapping[str, Mapping[str, float]],
    clean_agg: Mapping[str, Mapping[str, Any]],
    *,
    config_sha: str,
    fingerprint: str,
) -> tuple[dict[str, Any], dict[str, Any], dict[str, Any], dict[str, Any], dict[str, Any]]:
    groups = {
        "frozen_robustness_13": FROZEN_ROBUSTNESS_SCENARIOS,
        "schedule_7": FROZEN_SCHEDULE_SCENARIOS,
        "m12c_feature_block_6": M12C_FEATURE_BLOCK_SCENARIOS,
        "m21_representation_4": M21_REPRESENTATION_STRESSES,
        "toxicity_specific_6": TOXICITY_SPECIFIC_SCENARIOS,
        "all_36_stresses": ALL_SCENARIOS,
    }
    inv_threshold = 1e-12
    # Actual prediction invariance, tail saturation and component-influence
    # shifts under stress recomputed from clean-fitted states and raw arrays.
    def _shares_from_z(z: Mapping[str, np.ndarray]) -> dict[str, float]:
        s = z["A"] + z["B"] + z["C"]
        var_s = float(np.var(s, ddof=0))
        if var_s <= 1e-18:
            raise M23PerformanceAnalysisError("Degenerate stress ensemble score variance")
        return {
            k: float(np.mean((z[k] - np.mean(z[k])) * (s - np.mean(s))) / var_s)
            for k in ("A", "B", "C")
        }

    def _tail_metrics(st: Any, raws: Mapping[str, np.ndarray], z: Mapping[str, np.ndarray]) -> tuple[float, float]:
        sat = []
        clip = []
        for k in ("A", "B", "C"):
            tr = st.transforms[k]
            kind = type(tr).__name__
            s = 0.0
            c = 0.0
            if kind in ("StepECDF", "ContinuousECDF"):
                s = float(np.mean((z[k] == 0.0) | (z[k] == 1.0)))
            elif kind == "GaussianQuantile":
                u = tr.continuous.transform(raws[k])
                c = float(np.mean((u < tr.epsilon) | (u > 1.0 - tr.epsilon)))
                s = c
            elif kind == "MomentAffine" and getattr(tr, "geometry", None) == "ecdf":
                u = tr.step.transform(raws[k])
                s = float(np.mean((u == 0.0) | (u == 1.0)))
            sat.append(s)
            clip.append(c)
        return float(np.mean(sat)), float(np.mean(clip))

    invariance: dict[str, dict[str, dict[str, float]]] = {}
    stress_geometry: dict[str, Any] = {}
    for cid in ALL_CONFIG_IDS:
        vid, nid, comps = parse_configuration_id(cid)
        ca, cb, cc = comps
        max_diff = {sid: 0.0 for sid in ALL_SCENARIOS}
        tail_scen_by_key: dict[str, list[float]] = {sid: [] for sid in ALL_SCENARIOS}
        clip_scen_by_key: dict[str, list[float]] = {sid: [] for sid in ALL_SCENARIOS}
        share_change_by_key: dict[str, list[float]] = {sid: [] for sid in ALL_SCENARIOS}
        clean_tail_list, clean_clip_list, clean_share_list = [], [], []
        for key in collected["keys"]:
            st = collected["states"][key][cid]
            clean_raw = {
                "A": collected["raw_val"][ca]["clean"][key],
                "B": collected["raw_val"][cb]["clean"][key],
                "C": collected["raw_val"][cc]["clean"][key],
            }
            z_clean, clean_pred = st.transform_with_ensemble(clean_raw)
            clean_tail, clean_clip = _tail_metrics(st, clean_raw, z_clean)
            clean_shares = _shares_from_z(z_clean)
            clean_tail_list.append(clean_tail); clean_clip_list.append(clean_clip)
            clean_share_list.append(clean_shares)
            for sid in ALL_SCENARIOS:
                raw = {
                    "A": collected["raw_val"][ca][sid][key],
                    "B": collected["raw_val"][cb][sid][key],
                    "C": collected["raw_val"][cc][sid][key],
                }
                z_scen, pred = st.transform_with_ensemble(raw)
                d = float(np.max(np.abs(pred - clean_pred))) if len(pred) else 0.0
                max_diff[sid] = max(max_diff[sid], d)
                tail_scen, clip_scen = _tail_metrics(st, raw, z_scen)
                sh_scen = _shares_from_z(z_scen)
                tail_scen_by_key[sid].append(float(abs(tail_scen - clean_tail)))
                clip_scen_by_key[sid].append(float(abs(clip_scen - clean_clip)))
                share_change_by_key[sid].append(float(max(abs(sh_scen[k] - clean_shares[k]) for k in ("A", "B", "C"))))
        invariance[cid] = {sid: float(v) for sid, v in max_diff.items()}
        tail_change = {sid: float(np.mean(values)) for sid, values in tail_scen_by_key.items()}
        clip_change = {sid: float(np.mean(values)) for sid, values in clip_scen_by_key.items()}
        share_change = {sid: float(np.mean(values)) for sid, values in share_change_by_key.items()}
        stress_geometry[cid] = {
            "clean_mean_tail_saturation_fraction": float(np.mean(clean_tail_list)),
            "clean_mean_gaussian_clipping_fraction": float(np.mean(clean_clip_list)),
            "clean_mean_covariance_shares": {
                k: float(np.mean([sh[k] for sh in clean_share_list])) for k in ("A", "B", "C")
            },
            "tail_saturation_definition": "mean over components and folds of fraction of transformed validation scores equal to boundary 0 or 1 (continuous/step ECDF), or Gaussian clipping at epsilon boundaries; 0 for unbounded transforms",
            "mean_abs_tail_saturation_change_by_scenario": tail_change,
            "max_scenario_mean_abs_tail_saturation_change": float(max(tail_change.values())),
            "scenario_with_max_tail_saturation_change": min(tail_change, key=lambda s: (-tail_change[s], s)),
            "mean_abs_gaussian_clipping_change_by_scenario": clip_change,
            "max_scenario_mean_abs_clipping_change": float(max(clip_change.values())),
            "scenario_with_max_clipping_change": min(clip_change, key=lambda s: (-clip_change[s], s)),
            "mean_max_abs_component_influence_share_change_by_scenario": share_change,
            "max_scenario_mean_max_abs_component_influence_share_change": float(max(share_change.values())),
            "scenario_with_max_component_influence_share_change": min(share_change, key=lambda s: (-share_change[s], s)),
        }
    per_model: dict[str, Any] = {}
    for cid in ALL_CONFIG_IDS:
        own = primaries[cid]
        ref = primaries["V0_N00"]
        g_out = {g: group_summary(own, ref, ids) for g, ids in groups.items()}
        inv = [sid for sid in ALL_SCENARIOS if invariance[cid][sid] <= inv_threshold]
        per_model[cid] = {
            "model_id": cid,
            "architecture": parse_configuration_id(cid)[0],
            "normalization": parse_configuration_id(cid)[1],
            "primary_reference": "V0_N00",
            "clean_primary": float(clean_agg[cid]["primary_c_index"]),
            "reference_clean_primary": float(clean_agg["V0_N00"]["primary_c_index"]),
            "clean_delta_vs_V0_N00": float(clean_agg[cid]["primary_c_index"] - clean_agg["V0_N00"]["primary_c_index"]),
            "complete_toxicity_absence_scenario": COMPLETE_TOXICITY_ABSENCE_SCENARIO,
            "complete_toxicity_absence_primary": float(own[COMPLETE_TOXICITY_ABSENCE_SCENARIO]),
            "complete_toxicity_absence_reference_primary": float(ref[COMPLETE_TOXICITY_ABSENCE_SCENARIO]),
            "complete_toxicity_absence_delta_vs_V0_N00": float(own[COMPLETE_TOXICITY_ABSENCE_SCENARIO] - ref[COMPLETE_TOXICITY_ABSENCE_SCENARIO]),
            "complete_detail_absence_scenario": COMPLETE_DETAIL_ABSENCE_SCENARIO,
            "complete_detail_absence_primary": float(own[COMPLETE_DETAIL_ABSENCE_SCENARIO]),
            "complete_detail_absence_reference_primary": float(ref[COMPLETE_DETAIL_ABSENCE_SCENARIO]),
            "complete_detail_absence_delta_vs_V0_N00": float(own[COMPLETE_DETAIL_ABSENCE_SCENARIO] - ref[COMPLETE_DETAIL_ABSENCE_SCENARIO]),
            "scenario_primaries": {sid: float(own[sid]) for sid in ALL_SCENARIOS},
            "groups": g_out,
            "stress_geometry_and_influence": stress_geometry[cid],
            "invariance": {
                "invariant_scenarios_actual_predictions": inv,
                "non_invariant_scenarios": [sid for sid in ALL_SCENARIOS if sid not in inv],
                "max_abs_prediction_deviation_from_clean_any_scenario": float(max(invariance[cid].values())),
                "max_abs_diff_by_scenario": invariance[cid],
                "invariant_scenarios_not_counted_as_independent_robustness_evidence": True,
            },
        }
    robustness = {
        **_identity(context, "m23-robustness-results-v1", config_sha, fingerprint),
        "status": "PASS",
        "scope": {
            "validation_only_perturbations": True,
            "clean_fitted_states_reused_no_retraining": True,
            "outcomes_and_membership_unchanged": True,
            "no_reference_refit_under_stress": True,
            "no_normalization_against_stressed_query": True,
            "worst_score_gate_definition": "candidate minimum scenario score in group minus reference minimum scenario score in same group",
            "minimum_scenario_specific_paired_delta_reported_separately": True,
            "invariance_verified_from_actual_predictions": True,
            "no_invariant_scenarios_counted_as_independent_robustness_evidence": True,
            "hypothetical_representation_perturbations_not_clinical_trials": True,
            "all_25_configurations_evaluated_on_all_36_scenarios": True,
        },
        "groups": {g: list(ids) for g, ids in groups.items()},
        "per_model": per_model,
        "invariance_threshold": inv_threshold,
    }
    schedule_models = {}
    for cid in ALL_CONFIG_IDS:
        rec = per_model[cid]
        schedule_models[cid] = {
            "model_id": cid,
            "reference": "V0_N00",
            "clean_primary": rec["clean_primary"],
            "schedule_7_group": rec["groups"]["schedule_7"],
            "schedule_invariant_scenarios": [s for s in FROZEN_SCHEDULE_SCENARIOS if s in rec["invariance"]["invariant_scenarios_actual_predictions"]],
        }
    schedule = {
        **_identity(context, "m23-schedule-results-v1", config_sha, fingerprint),
        "status": "PASS",
        "schedule_scenarios": list(FROZEN_SCHEDULE_SCENARIOS),
        "per_configuration": schedule_models,
        "worst_and_mean_gate_semantics": "worst schedule score delta uses candidate minimum schedule score minus reference minimum schedule score; mean delta uses mean group score difference",
    }
    tox_models = {}
    for cid in ALL_CONFIG_IDS:
        rec = per_model[cid]
        tox_models[cid] = {
            "model_id": cid,
            "reference": "V0_N00",
            "clean_primary": rec["clean_primary"],
            "toxicity_specific_6_group": rec["groups"]["toxicity_specific_6"],
            "complete_toxicity_absence_primary": rec["complete_toxicity_absence_primary"],
            "complete_toxicity_absence_delta_vs_V0_N00": rec["complete_toxicity_absence_delta_vs_V0_N00"],
            "complete_detail_absence_primary": rec["complete_detail_absence_primary"],
            "complete_detail_absence_delta_vs_V0_N00": rec["complete_detail_absence_delta_vs_V0_N00"],
            "toxicity_specific_invariant_scenarios": [s for s in TOXICITY_SPECIFIC_SCENARIOS if s in rec["invariance"]["invariant_scenarios_actual_predictions"]],
            "toxicity_specific_non_invariant_scenarios": [s for s in TOXICITY_SPECIFIC_SCENARIOS if s not in rec["invariance"]["invariant_scenarios_actual_predictions"]],
        }
    # B2-containing matched architecture comparisons without B2 under identical normalization.
    b2_pairs = []
    for norm in ("N00", "N07", "N08"):
        for with_id, without_id, label in (
            (f"V1_{norm}", f"V0_{norm}", "B2 replacing B0 at original C"),
            (f"V4_{norm}", f"V2_{norm}", "B2 replacing B0 at projected C7"),
            (f"V5_{norm}", f"V3_{norm}", "B2 replacing B0 at clinical C8"),
        ):
            g = group_summary(primaries[with_id], primaries[without_id], TOXICITY_SPECIFIC_SCENARIOS)
            b2_pairs.append({
                "comparison_label": label,
                "normalization": norm,
                "with_B2": with_id,
                "without_B2": without_id,
                "clean_with_B2": float(clean_agg[with_id]["primary_c_index"]),
                "clean_without_B2": float(clean_agg[without_id]["primary_c_index"]),
                "clean_delta_with_minus_without": float(clean_agg[with_id]["primary_c_index"] - clean_agg[without_id]["primary_c_index"]),
                "complete_toxicity_absence_with_B2": float(primaries[with_id][COMPLETE_TOXICITY_ABSENCE_SCENARIO]),
                "complete_toxicity_absence_without_B2": float(primaries[without_id][COMPLETE_TOXICITY_ABSENCE_SCENARIO]),
                "complete_toxicity_absence_delta_with_minus_without": float(primaries[with_id][COMPLETE_TOXICITY_ABSENCE_SCENARIO] - primaries[without_id][COMPLETE_TOXICITY_ABSENCE_SCENARIO]),
                "complete_detail_absence_delta_with_minus_without": float(primaries[with_id][COMPLETE_DETAIL_ABSENCE_SCENARIO] - primaries[without_id][COMPLETE_DETAIL_ABSENCE_SCENARIO]),
                "detail_removal_delta_with_B2": float(primaries[with_id][COMPLETE_TOXICITY_ABSENCE_SCENARIO] - primaries[with_id][COMPLETE_DETAIL_ABSENCE_SCENARIO]),
                "toxicity_specific_group_delta_with_minus_without": g,
            })
    toxicity = {
        **_identity(context, "m23-toxicity-sensitivity-v1", config_sha, fingerprint),
        "status": "PASS",
        "toxicity_specific_scenarios": list(TOXICITY_SPECIFIC_SCENARIOS),
        "complete_toxicity_absence_scenario": COMPLETE_TOXICITY_ABSENCE_SCENARIO,
        "complete_detail_absence_scenario": COMPLETE_DETAIL_ABSENCE_SCENARIO,
        "per_configuration": tox_models,
        "B2_matched_architecture_comparisons": b2_pairs,
        "notes": [
            "B2 uses documented CTCCOUNT and SAECOUNT burden totals only; complete toxicity absence removes totals and details.",
            "T01-T06 modify detail fields while preserving documented totals; B2 predictions and all non-toxicity components are expected identical to clean, verified from actual predictions and not counted as independent evidence.",
            "Complete detail absence does not remove totals; therefore it is invariant for B2 and all components in M23.",
            "No registry pseudo-domain or hidden trial performance is inferred; toxicity stresses are validation-only representation perturbations.",
        ],
    }
    # Also expose actual invariance verification artifact payload reused in toxicity report.
    invariance_payload = {
        **_identity(context, "m23-stress-invariance-v1", config_sha, fingerprint),
        "status": "PASS",
        "threshold": inv_threshold,
        "per_configuration": {cid: invariance[cid] for cid in ALL_CONFIG_IDS},
        "scenario_groups": {g: list(ids) for g, ids in groups.items()},
        "invariant_scenarios_not_counted_as_independent_evidence": True,
    }
    return robustness, schedule, toxicity, invariance_payload, per_model


# ---------------------------------------------------------------------------
# Decision gates and principal status
# ---------------------------------------------------------------------------

def evaluate_pair_gates(
    *,
    pair_rec: Mapping[str, Any],
    scen_primaries: Mapping[str, Mapping[str, float]],
    rules: Mapping[str, Any],
) -> dict[str, Any]:
    """Evaluate explicit threshold gates for a candidate/comparator pair row."""
    cand = pair_rec["candidate"]; ref = pair_rec["comparator"]
    delta = float(pair_rec["observed_clean_primary_delta"])
    nonneg = int(pair_rec["nonnegative_fold_count"])
    pos_rep = int(pair_rec["positive_repeat_delta_count"])
    wf = float(pair_rec["worst_frozen_score_delta"])
    mf = float(pair_rec["mean_frozen_score_delta"])
    ws = float(pair_rec["worst_schedule_score_delta"])
    ms = float(pair_rec["mean_schedule_score_delta"])
    wm = float(pair_rec["worst_m21_stress_score_delta"])
    wt = float(pair_rec["worst_toxicity_specific_stress_score_delta"])
    ctox = float(pair_rec["complete_toxicity_absence_delta_vs_comparator"])
    cdet = float(pair_rec["complete_detail_absence_delta_vs_comparator"])
    out = {}
    # Generic route A.
    ra = {
        "clean_primary_delta_min": delta >= float(rules["ensemble_route_a"]["clean_primary_delta_min"]),
        "minimum_nonnegative_folds": nonneg >= int(rules["ensemble_route_a"]["minimum_nonnegative_folds"]),
        "minimum_positive_repeat_deltas": pos_rep >= int(rules["ensemble_route_a"]["minimum_positive_repeat_deltas"]),
        "worst_frozen_score_delta_min": wf >= float(rules["ensemble_route_a"]["worst_frozen_score_delta_min"]),
        "mean_frozen_score_delta_min": mf >= float(rules["ensemble_route_a"]["mean_frozen_score_delta_min"]),
        "worst_schedule_score_delta_min": ws >= float(rules["ensemble_route_a"]["worst_schedule_score_delta_min"]),
        "mean_schedule_score_delta_min": ms >= float(rules["ensemble_route_a"]["mean_schedule_score_delta_min"]),
        "worst_m21_stress_score_delta_min": wm >= float(rules["ensemble_route_a"]["worst_m21_stress_score_delta_min"]),
        "complete_toxicity_absence_delta_min": ctox >= float(rules["ensemble_route_a"]["complete_toxicity_absence_delta_min"]),
        "worst_toxicity_specific_stress_score_delta_min": wt >= float(rules["ensemble_route_a"]["worst_toxicity_specific_stress_score_delta_min"]),
    }
    out["route_a_gates"] = ra
    out["route_a_pass"] = bool(all(ra.values()))
    # Route B.
    rb = {
        "worst_frozen_score_improvement_min": wf >= float(rules["ensemble_route_b"]["worst_frozen_score_improvement_min"]),
        "clean_primary_delta_min": delta >= float(rules["ensemble_route_b"]["clean_primary_delta_min"]),
        "mean_frozen_score_delta_min": mf >= float(rules["ensemble_route_b"]["mean_frozen_score_delta_min"]),
        "worst_schedule_score_delta_min": ws >= float(rules["ensemble_route_b"]["worst_schedule_score_delta_min"]),
        "mean_schedule_score_delta_min": ms >= float(rules["ensemble_route_b"]["mean_schedule_score_delta_min"]),
        "worst_m21_stress_score_delta_min": wm >= float(rules["ensemble_route_b"]["worst_m21_stress_score_delta_min"]),
        "complete_toxicity_absence_delta_min": ctox >= float(rules["ensemble_route_b"]["complete_toxicity_absence_delta_min"]),
        "worst_toxicity_specific_stress_score_delta_min": wt >= float(rules["ensemble_route_b"]["worst_toxicity_specific_stress_score_delta_min"]),
    }
    out["route_b_gates"] = rb
    out["route_b_pass"] = bool(all(rb.values()))
    out["failed_route_a_gates"] = [k for k, v in ra.items() if not v]
    out["failed_route_b_gates"] = [k for k, v in rb.items() if not v]
    return out

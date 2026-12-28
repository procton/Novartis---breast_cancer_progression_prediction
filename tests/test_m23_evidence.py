"""M23 aggregate evidence consistency, identity, privacy and decision tests."""

from __future__ import annotations

import csv
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd

from novartis_pfs.m23.config import (
    ALL_CONFIG_IDS,
    ALL_SCENARIOS,
    COMPLETE_DETAIL_ABSENCE_SCENARIO,
    COMPLETE_TOXICITY_ABSENCE_SCENARIO,
    M23_CONFIG_PATH,
    M23A_CONFIG_IDS,
    M23B_CONFIG_IDS,
    PRINCIPAL_STATUSES,
    config_fingerprint,
    load_m23_config,
    sha256_file,
)

ROOT = Path(__file__).resolve().parents[1]
REPORTS = ROOT / "reports"


def _load(name: str):
    return json.loads((REPORTS / name).read_text(encoding="utf-8"))


def test_m23_required_deliverables_identity_and_report_hash_manifest() -> None:
    cfg, sha = load_m23_config(ROOT / M23_CONFIG_PATH)
    fp = config_fingerprint(sha, cfg["starting_checkpoint"])
    for rel in cfg["expected_deliverables"]:
        assert (ROOT / rel).is_file(), f"missing deliverable {rel}"
    for rel in ("reports/m23_config_freeze.json", "reports/m23_runtime_resources.json"):
        assert (ROOT / rel).is_file()
    json_reports = [r for r in cfg["expected_deliverables"] if r.startswith("reports/") and r.endswith(".json")]
    assert len(json_reports) == 23
    for rel in json_reports:
        data = _load(Path(rel).name)
        assert data.get("config_sha256") == sha, f"config SHA mismatch in {rel}"
        assert data.get("experiment_fingerprint") == fp, f"fingerprint mismatch in {rel}"
        assert data.get("aggregate_only_no_patient_identifiers") is True, f"aggregate flag missing {rel}"
        assert data.get("milestone") == "M23", f"milestone missing {rel}"
    freeze = _load("m23_config_freeze.json")
    assert freeze["config_sha256"] == sha and freeze["experiment_fingerprint"] == fp
    runtime = _load("m23_runtime_resources.json")
    assert runtime["config_sha256"] == sha and runtime["experiment_fingerprint"] == fp
    assert runtime["implementation_combined_sha256"] == freeze["implementation_combined_sha256"]
    assert runtime["implementation_files_sha256"] == freeze["implementation_files_sha256"]
    for rel, expected in runtime["report_hashes_sha256"].items():
        assert (ROOT / rel).is_file()
        assert sha256_file(ROOT / rel) == expected, f"report hash mismatch {rel}"
    # CSV and Markdown embed/reference identity.
    md = (REPORTS / "M23_score_normalization_and_integration.md").read_text(encoding="utf-8")
    assert sha in md and fp in md
    with (REPORTS / "m23_candidate_comparison.csv").open(encoding="utf-8", newline="") as fh:
        rows = list(csv.DictReader(fh))
    assert len(rows) == 25
    for r in rows:
        assert r["config_sha256"] == sha and r["experiment_fingerprint"] == fp


def test_m23_no_patient_identifiers_or_submission() -> None:
    cfg, _ = load_m23_config(ROOT / M23_CONFIG_PATH)
    ids = set()
    for name in ("train.csv", "test.csv"):
        p = ROOT / "data" / name
        if p.is_file():
            ids.update(str(v) for v in pd.read_csv(p, usecols=["USUBJID"], dtype=str)["USUBJID"])
    assert len(ids) > 1000
    deliverables = list(cfg["expected_deliverables"]) + [
        "reports/m23_config_freeze.json",
        "reports/m23_runtime_resources.json",
    ]
    for rel in deliverables:
        if rel == M23_CONFIG_PATH:
            continue
        p = ROOT / rel
        text = p.read_text(encoding="utf-8", errors="ignore")
        if p.suffix == ".json":
            # Canonical re-serialization catches escaped identifiers too.
            text = json.dumps(json.loads(text), sort_keys=True)
        for pid in ids:
            assert pid not in text, f"patient identifier leaked in {rel}"
    assert not (ROOT / "submission.csv").exists()


def test_m23_reference_crossfit_and_verification_reports() -> None:
    ref = _load("m23_reference_reconstruction.json")
    assert ref["status"] == "PASS" and ref["all_checks_passed"] is True
    assert ref["checks"]["all_reference_targets_within_tolerance"] is True
    assert ref["checks"]["all_B2_model_fingerprints_exact"] is True
    assert ref["checks"]["fold_membership_and_split_fingerprints_verified"] is True
    raw = ref["component_reference_primaries"]["raw"]
    norm = ref["component_reference_primaries"]["step_ecdf_normalized"]
    assert abs(raw["A0"] - 0.6428660292542433) <= 1e-12
    assert abs(norm["A0"] - 0.6428796863725658) <= 1e-12
    assert abs(raw["B0"] - 0.641138171062209) <= 1e-12
    assert abs(norm["B0"] - 0.6411423820917677) <= 1e-12
    assert abs(raw["B2"] - 0.6445278266836715) <= 1e-12
    assert abs(norm["B2"] - 0.6445624799384678) <= 1e-12
    assert abs(raw["C0"] - 0.6298508369705311) <= 1e-12
    assert abs(norm["C0"] - 0.6299027104698656) <= 1e-12
    assert abs(raw["C7"] - 0.637168646237323) <= 1e-12
    assert abs(raw["C8"] - 0.634927207685862) <= 1e-12
    assert abs(ref["configuration_reference_aggregates"]["V0_N00"]["primary_c_index"] - 0.6499275292421289) <= 1e-12
    assert abs(ref["configuration_reference_aggregates"]["V0_N07"]["primary_c_index"] - 0.6512145457912127) <= 1e-12
    for key, target in (
        ("V1_N00", 0.6503941641502174),
        ("V2_N00", 0.6498779949978543),
        ("V3_N00", 0.6497536777440635),
    ):
        check = ref["target_checks"][key]
        assert check["within_tolerance"] is True
        assert abs(check["actual"] - target) <= 1e-12
    assert ref["M21_2_controls_excluded"] is True
    assert len(ref["fold_membership_and_split_fingerprint_audit"]) == 15
    assert all(ref["provenance_coverage"].values())

    cross = _load("m23_crossfit_integrity.json")
    assert cross["status"] == "PASS" and cross["all_checks_passed"] is True
    assert all(cross["checks"].values())
    assert all(v <= 1e-9 for v in cross["max_normalized_abs_diff_vs_accepted_M19_inner_crossfit"].values())
    assert len(cross["per_fold"]) == 15
    for rec in cross["per_fold"].values():
        assert len(rec["inner_fold_summaries"]) == 3
        assert rec["raw_coverage_complete"] is True
        assert rec["raw_coverage_count"] == rec["raw_coverage_unique_count"] == rec["outer_train_n"]

    spec = _load("m23_normalization_specification.json")
    assert spec["status"] == "PASS"
    assert set(spec["normalization_ids"]) == set(f"N{i:02d}" for i in range(10))
    assert len(spec["state_summary"]) == 25
    for cid in ("V0_N08", "V0_N09"):
        mm = spec["state_summary"][cid]["moment_matching_diagnostics_max_errors"]
        assert mm["mean_abs_error_max"] <= 1e-10 and mm["sd_abs_error_max"] <= 1e-10

    mathv = _load("m23_mathematical_verification.json")
    assert mathv["all_checks_passed"] is True and mathv["failed_count"] == 0
    assert mathv["passed_count"] == mathv["check_count"] == 28
    assert all(c["passed"] for c in mathv["checks"])


def test_m23_distribution_audit_and_mismatch_diagnostics() -> None:
    dist = _load("m23_score_distribution_audit.json")
    assert dist["status"] == "PASS"
    assert dist["scope"]["training_only_transformation_parameters"] is True
    assert len(dist["per_fold"]) == 15
    required_stats = {
        "n", "unique_count", "mean", "std_ddof0", "median", "mad", "iqr",
        "min", "max", "skewness", "excess_kurtosis", "quantiles", "raw_tie_count",
    }
    for fk, freq in dist["per_fold"].items():
        assert len(freq["components"]) == 6
        for comp, rec in freq["components"].items():
            tr = rec["training_reference_raw"]
            va = rec["validation_clean_raw"]
            st = rec["step_normalized_validation"]
            assert required_stats.issubset(tr.keys())
            assert required_stats.issubset(va.keys())
            assert set(tr["quantiles"]) == {f"{q:.2f}" for q in (0.01, 0.05, 0.10, 0.25, 0.50, 0.75, 0.90, 0.95, 0.99)}
            assert tr["n"] >= 750 and 180 <= va["n"] <= 200
            bs = rec["boundary_saturation"]
            assert 0.0 <= bs["out_of_range_fraction"] <= 1.0
            assert bs["step_boundary_saturation_fraction"] == bs["step_normalized_exact_zero_fraction"] + bs["step_normalized_exact_one_fraction"]
            assert rec["comparable_pair_margins"]["pair_count"] > 0
            if comp in ("A0", "B0", "C0"):
                assert "crossfit_raw_reference" in rec
                assert "training_vs_crossfit_reference" in rec
        corr = freq["validation_raw_component_correlations"]
        assert len(corr["components"]) == 6 and len(corr["pearson"]) == 6
    mismatch = _load("m23_reference_distribution_mismatch.json")
    assert mismatch["status"] == "PASS"
    assert len(mismatch["per_fold"]) == 15
    for comp in ("A0", "B0", "C0"):
        s = mismatch["summary"][comp]
        assert s["insample_vs_validation"] is not None
        assert s["crossfit_vs_validation"] is not None
        assert s["crossfit_vs_insample"] is not None
        assert all(np.isfinite(v) for v in s["insample_vs_validation"].values())
    assert mismatch["components_with_crossfit_lower_mean_ks_count"] == len(mismatch["components_with_crossfit_lower_mean_ks"])
    assert mismatch["distribution_mismatch_reduction_qualification_met"] == (
        mismatch["components_with_crossfit_lower_mean_ks_count"]
        >= mismatch["required_components_for_distribution_mismatch_qualification"]
    )


def test_m23a_m23b_candidate_csv_and_comparison_consistency() -> None:
    cfg, sha = load_m23_config(ROOT / M23_CONFIG_PATH)
    fp = config_fingerprint(sha, cfg["starting_checkpoint"])
    comp = _load("m23a_normalization_cv_results.json")
    integ = _load("m23b_component_integration_results.json")
    dec = _load("m23_decision_assessment.json")
    matched = _load("m23_matched_comparisons.json")
    cand_csv = {}
    with (REPORTS / "m23_candidate_comparison.csv").open(encoding="utf-8", newline="") as fh:
        for row in csv.DictReader(fh):
            cand_csv[row["candidate_id"]] = row
    assert set(comp["candidates"]) == set(M23A_CONFIG_IDS)
    assert set(integ["candidates"]) == set(M23B_CONFIG_IDS)
    assert set(cand_csv) == set(ALL_CONFIG_IDS)
    assert len(cand_csv) == 25
    assert dec["principal_status"] in PRINCIPAL_STATUSES
    assert dec["execution_status"] == "COMPLETE"
    assert dec["automatic_promotion"] is False and dec["deployment_authorized"] is False
    assert dec["thresholds_frozen_before_survival_evaluation"] is True
    assert dec["thresholds_unchanged_after_results"] is True
    assert dec["integrity_and_numerical_verification_passed"] is True
    assert dec["principal_status"] == "M23_NORMALIZATION_AND_INTEGRATION_PROMISING"
    assert dec["route_passed_candidates"] == []
    assert set(dec["qualified_normalization_mechanisms"]) == {"V0_N07", "V0_N08"}
    assert set(dec["qualified_component_integrations"]) == {"V4_N00", "V4_N07", "V4_N08", "V5_N00"}
    # Every nonreference candidate has bootstrap and matched comparison against V0_N00.
    for cid in ALL_CONFIG_IDS:
        assert abs(float(cand_csv[cid]["clean_primary"]) - float(dec["candidate_clean_primaries"][cid])) <= 1e-12
        assert cand_csv[cid]["principal_status"] == dec["principal_status"]
        if cid != "V0_N00":
            assert f"{cid}__vs__V0_N00" in matched["by_pair_key"]
        else:
            assert abs(float(cand_csv[cid]["clean_delta_vs_V0_N00"])) == 0.0
        # Route gate flags consistent with failed lists.
        if cid != "V0_N00":
            r = dec["ensemble_routes"][cid]
            assert r["route_a_pass"] == (len(r["failed_route_a_gates"]) == 0)
            assert r["route_b_pass"] == (len(r["failed_route_b_gates"]) == 0)
    # Normalization gate threshold consistency.
    for cid, g in dec["normalization_mechanism_qualification"].items():
        assert g["qualified"] == (len(g["failed_gates"]) == 0)
        assert g["qualified"] == all(g["gates"].values())
        assert g["gates"]["clean_primary_delta_min"] == (g["clean_primary_delta"] >= 0.001)
        assert g["gates"]["minimum_nonnegative_folds"] == (g["nonnegative_fold_count"] >= 9)
        assert g["gates"]["minimum_positive_repeat_deltas"] == (g["positive_repeat_delta_count"] >= 2)
    for cid, g in dec["component_integration_qualification"].items():
        assert g["matched_reference"] == f"V0_{cfg['configuration_descriptors'][cid]['normalization']}"
        assert g["qualified"] == (len(g["failed_gates"]) == 0)
        assert g["qualified"] == all(g["gates"].values())
        assert g["gates"]["clean_primary_delta_vs_matched_V0_min"] == (g["clean_primary_delta_vs_matched_V0"] >= 0.001)
    # Every primary contrast present; N07 undivided surrogate included.
    for a, b in cfg["comparison_protocol"]["primary_scientific_contrasts"]:
        assert f"{a}__vs__{b}" in matched["by_pair_key"]
    pd = cfg["comparison_protocol"]["primary_deployment_contrast"]
    sd = cfg["comparison_protocol"]["secondary_deployment_contrast"]
    assert f"{pd[0]}__vs__{pd[1]}" in matched["by_pair_key"]
    assert f"{sd[0]}__vs__{sd[1]}" in matched["by_pair_key"]
    assert "historical_undivided_surrogate" in comp["candidates"]["V0_N07"]
    assert comp["candidates"]["V0_N07"]["historical_undivided_surrogate"]["rankings_identical_to_divided_by_three_verified"] is True


def test_m23_h4_geometry_factorial_and_bootstrap_consistency() -> None:
    dec = _load("m23_decision_assessment.json")
    fact = _load("m23_factorial_interactions.json")
    paired = _load("m23_paired_comparisons.json")
    matched = _load("m23_matched_comparisons.json")
    h4 = dec["H4_original_m19r_assessment"]
    assert h4["interpolation_technical_assessment"]["newly_introduced_ties_reduced"] is True
    assert h4["interpolation_technical_assessment"]["raw_ordering_preserved"] is True
    assert h4["interpolation_technical_assessment"]["technical_qualification"] is True
    assert h4["H4_mechanism_technically_supported"] is True
    assert h4["crossfit_reference_assessment"]["crossfit_reference_qualification"] is False
    assert h4["H4_mechanism_predictively_supported"] is False
    assert h4["crossfit_reference_assessment"]["matched_clean_deltas"]["V0_N02_vs_V0_N00"] < 0
    assert h4["crossfit_reference_assessment"]["matched_clean_deltas"]["V0_N03_vs_V0_N01"] < 0
    # Original H4 2x2 factorial table and interaction.
    assert set(h4["original_H4_four_condition_interpolation_reference_experiment"]["cells"].values()) == {"V0_N00", "V0_N01", "V0_N02", "V0_N03"}
    names = [r["name"] for r in fact["interactions"]]
    assert names.count("I_reference_interpolation") == 1
    assert names.count("I_geometry_scale") == 1
    for norm in ("N00", "N07", "N08"):
        assert f"I_B2_C7_{norm}" in names and f"I_B2_C8_{norm}" in names
    # Geometry 2x2 effects present.
    geom_eff = fact["m23a_geometry_scale_factorial"]["effects"]
    for k in ("N08_minus_N00", "N07_minus_N09", "N09_minus_N00", "N07_minus_N08", "N07_minus_N00", "N08_minus_N09"):
        assert k in geom_eff
    # Every interaction has same-replicate bootstrap summary and fold stats.
    ib = {r["name"]: r for r in paired["interaction_contrasts"]}
    for rec in fact["interactions"]:
        assert rec["name"] in ib
        b = ib[rec["name"]]
        assert b["valid_replicates"] == 2000 and b["invalid_or_skipped_replicates"] == 0
        assert abs(b["observed_primary_interaction"] - rec["observed_primary_interaction"]) <= 1e-12
        assert "fold_level_interaction" in b and len(b["fold_level_interaction"]) == 15
        assert b["fold_positive_count"] + b["fold_negative_count"] <= 15
        assert b["bootstrap_ci_95_low"] <= b["bootstrap_ci_95_high"]
    # Bootstrap main comparisons.
    assert paired["resamples"] == 2000 and paired["seed"] == 3201
    assert paired["valid_replicates"] == 2000 and paired["invalid_or_skipped_replicates"] == 0
    assert paired["common_weights_across_all_models_and_repeats"] is True
    assert paired["common_weights_for_factorial_interaction_contrasts"] is True
    comp_by_key = {(e["candidate"], e["comparator"]): e for e in paired["comparisons"]}
    for key in matched["by_pair_key"]:
        cand, ref = key.split("__vs__")
        assert (cand, ref) in comp_by_key
        e = comp_by_key[(cand, ref)]
        m = matched["by_pair_key"][key]
        assert abs(e["observed_primary_delta"] - m["observed_clean_primary_delta"]) <= 1e-12
        assert e["valid_replicates"] == 2000 and e["invalid_or_skipped_replicates"] == 0
        assert e["fold_wins"] == m["fold_wins"] and e["nonnegative_fold_count"] == m["nonnegative_fold_count"]
        assert "repeat_mean_deltas" in e and len(e["repeat_mean_deltas"]) == 3


def test_m23_pair_ab_margin_influence_and_robustness_consistency() -> None:
    pairs = _load("m23_pair_tie_diagnostics.json")
    margin = _load("m23_ab_margin_decomposition.json")
    comp = _load("m23_complementarity.json")
    targeted = _load("m23_targeted_pair_results.json")
    infl = _load("m23_component_influence.json")
    geom = _load("m23_score_geometry_diagnostics.json")
    rob = _load("m23_robustness_results.json")
    sched = _load("m23_schedule_results.json")
    tox = _load("m23_toxicity_sensitivity.json")
    total_pairs = 183536
    assert pairs["scope"]["total_pair_instances_15fold"] == total_pairs
    assert margin["scope"]["total_pair_instances_15fold"] == total_pairs
    assert len(pairs["per_configuration"]) == 25
    assert len(margin["per_configuration"]) == 25
    assert len(comp["per_configuration"]) == 25
    assert len(targeted["per_configuration"]) == 25
    assert len(infl["per_configuration"]) == 25
    assert len(geom["per_configuration"]) == 25
    assert len(rob["per_model"]) == 25
    assert len(sched["per_configuration"]) == 25
    assert len(tox["per_configuration"]) == 25
    # Interpolation ties removed expected.
    ic = pairs["interpolation_comparison"]
    assert ic["V0_N01_vs_V0_N00"]["continuous_has_fewer_new_ties"] is True
    assert ic["V0_N03_vs_V0_N02"]["continuous_has_fewer_new_ties"] is True
    assert ic["V0_N01_vs_V0_N00"]["new_ties_removed_by_continuous_interpolation"] > 0
    # AB bins sum to total pair instances for every config and stratum.
    for cid in ALL_CONFIG_IDS:
        m = margin["per_configuration"][cid]
        assert m["bin_pair_support_sum"] == total_pairs
        assert sum(b["pair_count"] for b in m["bins"]) == total_pairs
        assert m["stratum_bin_support_sums"]["all"] == total_pairs
        for s, bins in m["by_stratum"].items():
            assert sum(b["pair_count"] for b in bins) == m["stratum_bin_support_sums"][s]
        assert pairs["per_configuration"][cid]["total_comparable_pair_instances"] == total_pairs
        # Covariance shares sum to one within numerical tolerance.
        r = infl["per_configuration"][cid]
        assert abs(r["shares_sum_min"] - 1.0) <= 1e-9 and abs(r["shares_sum_max"] - 1.0) <= 1e-9
        assert len(r["per_fold"]) == 15
        assert set(r["leave_one_component_out_descriptive_primary"]) == {"A", "B", "C"}
        assert "covariance_attribution_not_causal" in infl["scope"]
        # K03 itself has zero difference and net equivalent pair change.
        c = comp["per_configuration"][cid]["versus_K03_V0_N00"]
        assert c["pair_count"] == total_pairs
        assert len(comp["per_configuration"][cid]["by_stratum"]) == 9
    v0_comp = comp["per_configuration"]["V0_N00"]["versus_K03_V0_N00"]
    assert v0_comp["net_equivalent_pair_change"] == 0.0
    assert v0_comp["disagreement_count"] == 0
    assert abs(v0_comp["candidate_concordance"] - v0_comp["reference_concordance"]) <= 1e-15
    assert abs(json.loads((REPORTS / "m23_decision_assessment.json").read_text())["candidate_clean_primaries"]["V0_N00"] - 0.6499275292421289) <= 1e-12
    # Geometry diagnostics contain raw vs transformed correlations and transformed component stats.
    for cid in ALL_CONFIG_IDS:
        g = geom["per_configuration"][cid]
        assert len(g["per_fold"]) == 15
        assert "component_raw_transformed_spearman" in g["per_fold"][0]
        assert "component_transform_stats" in g["per_fold"][0]
    # Robustness all 36, schedule 7, toxicity 6 and Toxicity B2 matched controls.
    for cid in ALL_CONFIG_IDS:
        r = rob["per_model"][cid]
        assert set(r["scenario_primaries"]) == set(ALL_SCENARIOS)
        assert r["groups"]["frozen_robustness_13"]["scenario_count"] == 13
        assert r["groups"]["schedule_7"]["scenario_count"] == 7
        assert r["groups"]["m12c_feature_block_6"]["scenario_count"] == 6
        assert r["groups"]["m21_representation_4"]["scenario_count"] == 4
        assert r["groups"]["toxicity_specific_6"]["scenario_count"] == 6
        assert r["groups"]["all_36_stresses"]["scenario_count"] == 36
        assert r["invariance"]["invariant_scenarios_not_counted_as_independent_robustness_evidence"] is True
        assert "stress_geometry_and_influence" in r
        assert "max_scenario_mean_abs_tail_saturation_change" in r["stress_geometry_and_influence"]
        assert "max_scenario_mean_max_abs_component_influence_share_change" in r["stress_geometry_and_influence"]
        t = tox["per_configuration"][cid]
        assert set(t["toxicity_specific_invariant_scenarios"]) == set(("T01_CTC_DETAIL_ABSENT", "T02_SAE_DETAIL_ABSENT", "T03_SOC_ONLY", "T04_HLG_ONLY", "T05_RARE_DETAIL_PRUNED", "T06_DETERMINISTIC_DETAIL_THINNING"))
        assert abs(t["complete_detail_absence_delta_vs_V0_N00"] - r["complete_detail_absence_delta_vs_V0_N00"]) <= 1e-12
        assert abs(t["complete_toxicity_absence_delta_vs_V0_N00"] - r["complete_toxicity_absence_delta_vs_V0_N00"]) <= 1e-12
    assert len(tox["B2_matched_architecture_comparisons"]) == 9
    for rec in tox["B2_matched_architecture_comparisons"]:
        assert "with_B2" in rec and "without_B2" in rec
        assert abs(rec["clean_delta_with_minus_without"] - (rec["clean_with_B2"] - rec["clean_without_B2"])) <= 1e-12
    # V0_N00 K03 exact reference reproduction on scenario scores.
    assert abs(rob["per_model"]["V0_N00"]["groups"]["frozen_robustness_13"]["worst_candidate_score"] - 0.6422227588859797) <= 1e-12
    assert rob["per_model"]["V0_N00"]["groups"]["frozen_robustness_13"]["worst_candidate_scenario"] == "S05d_longitudinal_absent"
    assert abs(rob["per_model"]["V0_N00"]["groups"]["schedule_7"]["worst_candidate_score"] - 0.6458949201631937) <= 1e-12
    assert rob["per_model"]["V0_N00"]["groups"]["schedule_7"]["worst_candidate_scenario"] == "SCHED_EARLY_FOLLOWUP_RETAINED"
    # Invariant details not double counted.
    assert "M12C_S_TOXICITY_ABSENT" in rob["per_model"]["V0_N00"]["invariance"]["invariant_scenarios_actual_predictions"]
    assert "M12C_S_TOX_DETAIL_UNAVAILABLE" in rob["per_model"]["V0_N00"]["invariance"]["invariant_scenarios_actual_predictions"]

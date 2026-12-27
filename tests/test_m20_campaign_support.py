from __future__ import annotations

import copy
import json
from pathlib import Path

import pandas as pd
import pytest

from novartis_pfs.m20.config import load_m20_config, M20ConfigError
from novartis_pfs.m20.pairs import ALL_PAIR_CATEGORIES, DISJOINT_PARTITIONS


ROOT = Path(__file__).resolve().parents[1]
REPORTS = ROOT / "reports"


def test_config_locked_thresholds_and_no_weakening_rejected(tmp_path: Path) -> None:
    config, sha = load_m20_config(ROOT / "configs/m20_pair_stratified_ranking.json")
    assert config["starting_checkpoint"] == "edad4d52df1689be0277e5468cf3fb03cbb1eb48"
    assert config["scope_and_constraints"]["frozen_development_partition_only"] is True
    assert config["scope_and_constraints"]["kaggle_install_dependencies"] == []
    assert config["decision_rules"]["mechanism_qualification"]["clean_standalone_delta_min"] == 0.001
    assert config["decision_rules"]["ensemble_route_a_clean_improvement"]["clean_primary_delta_min"] == 0.003
    assert config["decision_rules"]["ensemble_route_b_robustness_improvement"]["worst_frozen_delta_min"] == 0.005
    assert len(sha) == 64
    # Weakening a threshold must fail validation.
    bad = copy.deepcopy(config)
    bad["decision_rules"]["mechanism_qualification"]["clean_standalone_delta_min"] = 0.0001
    bad_path = tmp_path / "bad.json"
    bad_path.write_text(json.dumps(bad), encoding="utf-8")
    with pytest.raises(M20ConfigError):
        load_m20_config(bad_path)


def test_objective_panel_exact_six_rankers_and_six_ensembles() -> None:
    config, _ = load_m20_config(ROOT / "configs/m20_pair_stratified_ranking.json")
    panel = config["objective_panel"]
    assert len(panel) == 6
    assert [r["ranker_id"] for r in panel] == [
        "R0_UNIFORM", "R1_SHORT_OBSERVED", "R2_SHORT_EVENT_EVENT",
        "R3_WITHIN_STAGE", "R4_JOINT_OBSERVED", "R5_JOINT_EVENT_EVENT",
    ]
    assert [r["ensemble_id"] for r in panel] == [
        "E0_REF_K03", "E1_K03_SHORT_OBSERVED", "E2_K03_SHORT_EVENT_EVENT",
        "E3_K03_WITHIN_STAGE", "E4_K03_JOINT_OBSERVED", "E5_K03_JOINT_EVENT_EVENT",
    ]


def test_pair_decomposition_reconciliation_and_stage_unclassified() -> None:
    audit = json.loads((REPORTS / "m20_pair_strata_audit.json").read_text(encoding="utf-8"))
    rec = audit["reference_k03_pair_audit"]["reconciliation"]
    assert rec["total_comparable_pair_instances"] == 183536
    assert rec["event_event_pair_instances"] == 78758
    assert rec["event_censor_pair_instances"] == 104778
    assert rec["event_censor_equal_time_pair_instances"] == 70
    assert rec["initial_stage_disjoint_counts"] == {
        "within_initial_stage_iv": 22228,
        "within_initial_stage_below_iv": 67011,
        "cross_initial_stage_supported": 77541,
        "initial_stage_unclassified": 16756,
    }
    assert rec["initial_stage_unclassified_breakdown"] == {
        "one_endpoint_missing_stage": 16385,
        "both_endpoints_missing_stage": 371,
        "sum": 16756,
    }
    assert sum(rec["initial_stage_disjoint_counts"].values()) == 183536
    assert sum(rec["observed_gap_bin_counts"].values()) == 183536
    assert rec["disjoint_units_reconstruct_overall_for_k03"] is True
    assert abs(rec["pair_weighted_concordance_from_units"] - 0.6500632028593846) < 1e-12
    assert rec["prediction_tied_pairs_total"] == 48
    assert rec["half_credit_tied_prediction_equivalent_pairs"] == 24.0
    assert all(rec["count_checks"].values())


def test_targeted_pair_results_reconstruct_and_have_no_overlap_sum_claim() -> None:
    t = json.loads((REPORTS / "m20_targeted_pair_results.json").read_text(encoding="utf-8"))
    assert t["total_pair_instances_15fold"] == 183536
    assert set(t["model_diagnostics"]) == {
        "R0_UNIFORM", "R1_SHORT_OBSERVED", "R2_SHORT_EVENT_EVENT",
        "R3_WITHIN_STAGE", "R4_JOINT_OBSERVED", "R5_JOINT_EVENT_EVENT",
        "E0_REF_K03", "E1_K03_SHORT_OBSERVED", "E2_K03_SHORT_EVENT_EVENT",
        "E3_K03_WITHIN_STAGE", "E4_K03_JOINT_OBSERVED", "E5_K03_JOINT_EVENT_EVENT",
    }
    assert set(DISJOINT_PARTITIONS) == set(t["disjoint_partitions"])
    for mid in t["model_diagnostics"]:
        checks = t["disjoint_partition_reconciliation"]["per_model_all_vs_partition"][mid]
        for partition, item in checks.items():
            assert item["pair_count_reconstructs_all"] is True
            assert item["concordance_reconstructs_all_within_1e-12"] is True
    assert "overlap" in t["definitions"]["overlap_warning"].lower()
    # Disjoint event-status x gap reconstructs overall counts and units.
    cats = t["model_diagnostics"]["E0_REF_K03"]["categories"]
    ee_gap = [c for c in t["disjoint_partitions"]["event_status_x_observed_gap"]]
    assert sum(cats[c]["eligible_pair_count_15fold_instances"] for c in ee_gap) == 183536
    assert t["disjoint_partition_reconciliation"]["per_model_all_vs_partition"]["E0_REF_K03"]["event_status_x_observed_gap"]["units_abs_diff"] < 1e-9


def test_joined_uncertainty_and_effective_weight_diagnostics() -> None:
    paired = json.loads((REPORTS / "m20_paired_comparisons.json").read_text(encoding="utf-8"))
    assert paired["accepted_primary_bootstrap"]["valid_replicates"] == 2000
    assert paired["accepted_primary_bootstrap"]["skipped_degenerate_replicates"] == 0
    comparisons = {f"{c['candidate']}__minus__{c['champion']}": c for c in paired["accepted_primary_bootstrap"]["comparisons"]}
    for key in (
        "R4_JOINT_OBSERVED__minus__R0_UNIFORM",
        "E4_K03_JOINT_OBSERVED__minus__E0_REF_K03",
        "R4_JOINT_OBSERVED__minus__R5_JOINT_EVENT_EVENT",
        "E4_K03_JOINT_OBSERVED__minus__E5_K03_JOINT_EVENT_EVENT",
    ):
        c = comparisons[key]
        assert c["valid_replicates"] == 2000
        assert c["fold_wins"] + c["fold_losses"] + c["fold_ties"] == 15
        assert c["bootstrap_delta_ci_95_low"] <= c["bootstrap_delta_ci_95_high"]
        assert 0.0 <= c["bootstrap_probability_delta_gt_zero"] <= 1.0
    for s, rec in paired["targeted_stratum_bootstrap"]["targeted_strata"].items():
        assert rec["valid_replicates"] == 2000
        assert rec["skipped_degenerate_replicates"] == 0
        for c in rec["comparisons"].values():
            assert c["bootstrap_delta_ci_95_low"] <= c["bootstrap_delta_ci_95_high"]
    eff = json.loads((REPORTS / "m20_effective_weight_diagnostics.json").read_text(encoding="utf-8"))
    for rid in ("R0_UNIFORM", "R1_SHORT_OBSERVED", "R2_SHORT_EVENT_EVENT", "R3_WITHIN_STAGE", "R4_JOINT_OBSERVED", "R5_JOINT_EVENT_EVENT"):
        summary = eff["by_ranker"][rid]["summary"]
        assert summary["locked_component_owned_weight_sums"] == {
            "global": 1.0, "short_observed": 0.0, "short_event_event": 0.0, "within_initial_stage_supported": 0.0
        } or abs(sum(summary["locked_component_owned_weight_sums"].values()) - 1.0) < 1e-12
        assert 0.0 <= summary["effective_pair_sample_size_fraction_mean_min_max"][0] <= 1.0
        assert 0.0 <= summary["patient_influence_gini_mean_max"][0] <= 1.0
        assert all(bool(v["optimizer_success"]) for v in eff["by_ranker"][rid]["optimization_convergence_summary"]["per_fold"].values())
        assert eff["by_ranker"][rid]["optimization_convergence_summary"]["all_folds_convergence_status_converged"] is True


def test_candidate_cv_and_non_overlapping_delta_evidence() -> None:
    ranker = json.loads((REPORTS / "m20_ranker_cv_results.json").read_text(encoding="utf-8"))
    ensemble = json.loads((REPORTS / "m20_ensemble_cv_results.json").read_text(encoding="utf-8"))
    # R0 is the accepted raw linear component-C score; accepted normalized component-C primary is 0.6299027104698656.
    assert ranker["candidates"]["R0_UNIFORM"]["primary_c_index"] == pytest.approx(0.6298508369705311, abs=1e-12)
    assert ensemble["candidates"]["E0_REF_K03"]["primary_c_index"] == pytest.approx(0.6499275292421289, abs=1e-12)
    for cv in (ranker, ensemble):
        for cid, row in cv["candidates"].items():
            assert len(row["fold_scores"]) == 15
            assert row["fold_count"] == 15
            assert row["repeat_means"].keys() == {"2027", "2028", "2029"}
            if cid not in ("R0_UNIFORM", "E0_REF_K03"):
                delta = row["paired_delta_vs_primary_comparator"]
                assert delta["fold_wins"] + delta["fold_losses"] + delta["fold_ties"] == 15
                assert delta["observed_primary_delta"] == pytest.approx(
                    row["primary_c_index"] - cv["candidates"]["R0_UNIFORM" if cid.startswith("R") else "E0_REF_K03"]["primary_c_index"],
                    abs=1e-12,
                )
    comparison = pd.read_csv(REPORTS / "m20_candidate_comparison.csv")
    assert len(comparison) == 12
    assert comparison["candidate_id"].is_unique
    assert set(comparison["panel_type"]) == {"ranker", "ensemble"}


def test_robustness_schedule_and_domain_reports_have_required_sections() -> None:
    rob = json.loads((REPORTS / "m20_robustness_results.json").read_text(encoding="utf-8"))
    sched = json.loads((REPORTS / "m20_schedule_results.json").read_text(encoding="utf-8"))
    dom = json.loads((REPORTS / "m20_domain_diagnostics.json").read_text(encoding="utf-8"))
    assert len(rob["scope"]["all_26_scenarios"]) == 26
    assert len(rob["scope"]["frozen_robustness_13"]) == 13
    assert len(rob["scope"]["extended_robustness_19"]) == 19
    assert len(rob["scope"]["schedule_7"]) == 7
    for mid, rec in rob["by_model"].items():
        assert set(rec["scenario_matched_deltas_vs_reference"]) == set(rob["scope"]["all_26_scenarios"])
        for group in ("frozen_robustness_13", "extended_robustness_19", "schedule_7"):
            g = rec["groups"][group]
            assert "worst_score_delta" in g and "worst_paired_scenario_delta" in g
            assert g["scenario_count"] == {"frozen_robustness_13": 13, "extended_robustness_19": 19, "schedule_7": 7}[group]
        assert len(rec["representation_invariant_scenarios_exact_prediction_equality_to_clean"]) <= 26
    assert len(sched["by_model"]) == 12
    assert len(dom["within_domain_descriptive"]) == 10
    assert len(dom["cross_domain_pair_behavior_descriptive"]) == 5
    assert dom["scope"]["descriptive_only_no_subgroup_optimization_or_selection"] is True


def test_coefficient_stability_and_reference_evidence() -> None:
    coef = json.loads((REPORTS / "m20_coefficient_stability.json").read_text(encoding="utf-8"))
    assert len(coef["fold_coefficient_correlation_against_R0"]) == 6
    assert len(coef["fold_to_fold_stability"]) == 6
    assert coef["common_encoded_features_present_all_15_folds_count"] > 0
    for rid in ("R0_UNIFORM", "R1_SHORT_OBSERVED", "R2_SHORT_EVENT_EVENT", "R3_WITHIN_STAGE", "R4_JOINT_OBSERVED", "R5_JOINT_EVENT_EVENT"):
        assert coef["fold_to_fold_stability"][rid]["fold_count"] == 15
        assert coef["fold_to_fold_stability"][rid]["pairwise_fold_count"] == 105
    ref = json.loads((REPORTS / "m20_reference_reconstruction.json").read_text(encoding="utf-8"))
    assert ref["status"] == "PASS" and all(ref["checks"].values())
    assert ref["reconstructed"]["clean_primary"] == pytest.approx(0.6499275292421289, abs=1e-12)


def test_protected_evidence_audit_and_final_status() -> None:
    prot = json.loads((REPORTS / "m20_protected_evidence_audit.json").read_text(encoding="utf-8"))
    assert prot["status"] == "PASS" and prot["all_checks_passed"] is True
    assert prot["raw_csv_files_verified"] == 19
    assert prot["private_m9_4b_artifacts_verified_hash_only"] == 4
    assert prot["private_artifact_contents_parsed"] is False
    assert prot["explicit_k03_k04_notebook_config_runtime_hashes_verified"] == 7
    assert prot["third_party_notebook_modified"] is False
    assert prot["repository_root_submission_csv_absent"] is True
    dec = json.loads((REPORTS / "m20_decision_assessment.json").read_text(encoding="utf-8"))
    assert dec["principal_status"] == "M20_NEGATIVE_SCREENING_RESULT"
    assert dec["any_ensemble_route_passed"] is False
    assert dec["any_mechanism_promising"] is False
    assert dec["automatic_deployment_authorized"] is False
    # Decision checks are internally consistent with thresholds.
    for mid, rec in dec["mechanisms"].items():
        assert rec["mechanism_promising"] is all(rec["checks"].values())
    for mid, rec in dec["ensembles"].items():
        assert rec["route_a_pass"] is all(rec["route_a_checks"].values())
        assert rec["route_b_pass"] is all(rec["route_b_checks"].values())
        assert rec["ensemble_research_route_pass"] is (rec["route_a_pass"] or rec["route_b_pass"])

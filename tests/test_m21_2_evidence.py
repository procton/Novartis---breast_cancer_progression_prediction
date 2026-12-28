from __future__ import annotations

import csv
import hashlib
import json
from pathlib import Path

import numpy as np
import pytest

from novartis_pfs.m21_2.config import (
    ALL_MODEL_IDS,
    ALL_SCENARIOS,
    ENSEMBLE_IDS,
    RANKER_IDS,
    config_fingerprint,
    load_m21_2_config,
    sha256_file,
)
from novartis_pfs.m21_2.store import compute_implementation_fingerprint

ROOT = Path(__file__).resolve().parents[1]
REPORTS = ROOT / "reports"
CONFIG = ROOT / "configs/m21_2_explicit_complementarity.json"
EXPECTED_CONFIG_SHA = "941f12e833c988e78b2a0cb9f4d75f6cbc3c1a878ef08b9969f315d292927df0"
EXPECTED_FINGERPRINT = "259568497aa48ba92250b298b03517866e137e2ab2e6a8940094bca73eeeeeea"

REQUIRED = [
    "configs/m21_2_explicit_complementarity.json",
    "reports/m21_2_novelty_assessment.json",
    "reports/m21_2_reference_reconstruction.json",
    "reports/m21_2_crossfit_integrity.json",
    "reports/m21_2_pair_support.json",
    "reports/m21_2_objective_verification.json",
    "reports/m21_2_offset_diagnostics.json",
    "reports/m21_2_surrogate_scale_diagnostics.json",
    "reports/m21_2_ranker_cv_results.json",
    "reports/m21_2_ensemble_cv_results.json",
    "reports/m21_2_matched_comparisons.json",
    "reports/m21_2_ab_complementarity.json",
    "reports/m21_2_ab_margin_decomposition.json",
    "reports/m21_2_targeted_pair_results.json",
    "reports/m21_2_paired_comparisons.json",
    "reports/m21_2_robustness_results.json",
    "reports/m21_2_schedule_results.json",
    "reports/m21_2_decision_assessment.json",
    "reports/m21_2_candidate_comparison.csv",
    "reports/m21_2_runtime_resources.json",
    "reports/m21_2_protected_evidence_audit.json",
    "reports/M21_2_explicit_complementarity_survival_ranking.md",
]


def _load(name: str) -> dict:
    return json.loads((REPORTS / name).read_text(encoding="utf-8"))


def _sha(rel: str) -> str:
    return hashlib.sha256((ROOT / rel).read_bytes()).hexdigest()


def test_required_deliverables_and_identity_everywhere() -> None:
    cfg, sha = load_m21_2_config(CONFIG)
    assert sha == EXPECTED_CONFIG_SHA
    assert config_fingerprint(sha) == EXPECTED_FINGERPRINT
    assert cfg["expected_deliverables"] == REQUIRED
    for rel in REQUIRED:
        p = ROOT / rel
        assert p.is_file(), rel
        assert p.stat().st_size > 0, rel
    for rel in sorted(str(p.relative_to(ROOT)) for p in REPORTS.glob("m21_2_*.json")):
        d = json.loads((ROOT / rel).read_text(encoding="utf-8"))
        assert d.get("config_sha256") == sha, rel
        assert d.get("experiment_fingerprint") == EXPECTED_FINGERPRINT, rel
        assert d.get("milestone") == "M21.2", rel
        if "aggregate_only_no_patient_identifiers" in d:
            assert d["aggregate_only_no_patient_identifiers"] is True, rel


def test_run_summary_config_freeze_runtime_and_hashes_consistent() -> None:
    summary = _load("m21_2_run_summary.json")
    freeze = _load("m21_2_config_freeze.json")
    runtime = _load("m21_2_runtime_resources.json")
    assert summary["execution_status"] == "COMPLETE"
    assert summary["principal_status"] == "M21_2_NEGATIVE_SCREENING_RESULT"
    assert summary["config_sha256"] == EXPECTED_CONFIG_SHA
    assert summary["experiment_fingerprint"] == EXPECTED_FINGERPRINT
    assert summary["starting_checkpoint"] == "890adc5bde11cac33d956ec30726cb585d82b95e"
    assert freeze["config_sha256"] == EXPECTED_CONFIG_SHA
    assert freeze["experiment_fingerprint"] == EXPECTED_FINGERPRINT
    assert freeze["frozen_before_survival_campaign"] is True
    assert freeze["synthetic_verification_passed_before_survival"] is True
    assert freeze["novelty_gate_passed_before_survival"] is True
    assert freeze["m21_1a_validation_leakage_detected"] is False
    assert summary["no_automatic_deployment_or_next_milestone"] is True
    assert summary["no_threshold_weakening_after_results"] is True
    for k, h in summary["report_hashes"].items():
        assert _sha("reports/" + k) == h, k
    assert _sha("reports/m21_2_runtime_resources.json") == summary["runtime_report_sha256"]
    assert _sha("reports/m21_2_config_freeze.json") == summary["config_freeze_sha256"]
    assert _sha("reports/m21_2_objective_verification.json") == summary["objective_verification_sha256"]
    assert _sha("reports/m21_2_novelty_assessment.json") == summary["novelty_assessment_sha256"]
    assert _sha("reports/m21_2_protected_evidence_audit.json") == summary["protected_evidence_audit_sha256"]
    # Current implementation matches the frozen historical snapshot, with exact
    # documented M25R.3 migration allowance for migrated verification sources.
    from novartis_pfs.governance.historical_inventory import historical_file_map_for_frozen_snapshot
    from novartis_pfs.m21_2.config import compact_canonical_json, sha256_text
    impl = compute_implementation_fingerprint(ROOT)
    hist_files = historical_file_map_for_frozen_snapshot(ROOT, impl["files"])
    hist_combined = sha256_text(compact_canonical_json(hist_files))
    assert freeze["implementation_combined_sha256"] == hist_combined
    assert freeze["implementation_files_sha256"] == hist_files
    assert summary["implementation_combined_sha256"] == hist_combined
    assert set(impl["files"]) == set(freeze["implementation_files_sha256"])
    # Runtime resource targets.
    assert runtime["execution_status"] == "COMPLETE"
    assert runtime["cpu_only"] is True and runtime["gpu_or_cuda_used"] is False
    assert runtime["torch_or_tensorflow_used"] is False and runtime["new_dependencies_installed"] is False
    assert runtime["environment"]["kaggle_install_dependencies"] == []
    assert runtime["scope"]["confirmation_partition_accessed"] is False
    assert runtime["scope"]["hidden_test_accessed"] is False and runtime["scope"]["full_1146_refit"] is False
    assert runtime["scope"]["notebook_generated"] is False and runtime["scope"]["submission_created"] is False
    assert runtime["budget_seconds"] == 3600
    assert runtime["peak_rss_kib"] < 10 * 1024 * 1024
    assert runtime["first_complete_outer_fold_probe"]["fold_key"] == [2027, 0]
    assert runtime["timing_seconds"]["total_campaign_session_seconds"] > 0
    assert runtime["report_hashes_sha256"] == summary["report_hashes"]


def test_novelty_reference_crossfit_pair_support_and_objective_evidence() -> None:
    nov = _load("m21_2_novelty_assessment.json")
    assert nov["status"] == "PASS" and nov["novelty_gate_passed"] is True
    assert nov["equivalent_historical_experiment_found"] is False
    assert nov["decision"] == "DISTINCT_EXPERIMENT_NOT_MATHEMATICALLY_EQUIVALENT"
    assert set(nov["comparison_matrix"]) == {
        "M6_uniform_pairwise_ranking", "M15_nested_concordance_stacking",
        "M19B_residual_risk_correction", "M20_pair_stratified_survival_ranking",
        "M21_1_generalized_regularization_decomposition",
    }
    obj = _load("m21_2_objective_verification.json")
    assert obj["status"] == "PASS" and obj["all_checks_passed"] is True
    assert obj["check_count"] == len(obj["checks"])
    assert obj["check_count"] >= 24
    for name, rec in obj["checks"].items():
        assert rec["passed"] is True, name
    ref = _load("m21_2_reference_reconstruction.json")
    assert ref["status"] == "PASS" and ref["all_checks_passed"] is True
    assert ref["m21_1_checkpoints_verified_count"] == 15
    assert ref["ab_diagnostic_primary_c_index"] == pytest.approx(0.6448758308908071, abs=1e-12)
    assert ref["m21_1_reference_primaries"]["E00"] == pytest.approx(0.6499275292421289, abs=1e-12)
    assert ref["m21_1_reference_primaries"]["R00_ORIGINAL"] == pytest.approx(0.6298508369705311, abs=1e-12)
    assert ref["m21_1_reference_primaries"]["R07_PROJECTED_GEOMETRY_ONLY"] == pytest.approx(0.637168646237323, abs=1e-12)
    assert ref["m21_1_reference_primaries"]["R08_CLINICAL_BLOCK_RIDGE"] == pytest.approx(0.634927207685862, abs=1e-12)
    assert ref["m21_1_reference_primaries"]["E07"] == pytest.approx(0.6498779949978543, abs=1e-12)
    assert ref["m21_1_reference_primaries"]["E08"] == pytest.approx(0.6497536777440635, abs=1e-12)
    for k, v in ref["reconstructed_reference_deltas_vs_m21_1"].items():
        assert abs(v) <= 1e-12, k
    for fk, rec in ref["fold_records"].items():
        rp = rec["reference_parity"]
        for k, v in rp.items():
            if isinstance(v, dict):
                assert v["all_checks_passed"] is True, (fk, k)
    cf = _load("m21_2_crossfit_integrity.json")
    assert cf["status"] == "PASS" and cf["all_checks_passed"] is True
    assert cf["fold_count"] == 15 and len(cf["per_fold"]) == 15
    for k, v in cf["checks"].items():
        assert v is True, k
    for fk, rec in cf["per_fold"].items():
        assert rec["all_checks_passed"] is True, fk
        assert rec["m19_inner_reference_parity"]["component_c_used_as_offset"] is False
        assert rec["m19_inner_reference_parity"]["component_a_normalized_max_abs_diff_vs_m19"] <= 1e-12
        assert rec["m19_inner_reference_parity"]["component_b_normalized_max_abs_diff_vs_m19"] <= 1e-12
    ps = _load("m21_2_pair_support.json")
    assert ps["status"] == "PASS" and ps["all_checks_passed"] is True
    agg = ps["aggregate"]
    assert agg["full_outer_training_comparable_pairs_total_15fold"] == 2945978
    assert agg["within_inner_group_comparable_pairs_total_15fold"] == 979950
    assert agg["excluded_cross_group_pairs_total_15fold"] == 1966028
    assert agg["overall_retained_pair_fraction"] == pytest.approx(0.33263995861476225, abs=1e-12)
    assert agg["all_folds_same_within_pair_set_across_M_C_P_controls"] is True


def test_candidate_panel_24_rows_and_cv_consistency() -> None:
    with (REPORTS / "m21_2_candidate_comparison.csv").open(newline="", encoding="utf-8") as handle:
        rows = list(csv.DictReader(handle))
    assert len(rows) == 24
    ids = [r["candidate_id"] for r in rows]
    assert ids == list(RANKER_IDS) + list(ENSEMBLE_IDS)
    assert len(set(ids)) == 24
    assert sum(r["panel_type"] == "ranker" for r in rows) == 12
    assert sum(r["panel_type"] == "ensemble" for r in rows) == 12
    by_id = {r["candidate_id"]: r for r in rows}
    ran = _load("m21_2_ranker_cv_results.json")
    ens = _load("m21_2_ensemble_cv_results.json")
    assert len(ran["candidates"]) == 12 and len(ens["candidates"]) == 12
    for rid in RANKER_IDS:
        cv = ran["candidates"][rid]
        assert len(cv["raw_standalone_primary"]["fold_scores"]) == 15
        assert len(cv["normalized_standalone_primary"]["fold_scores"]) == 15
        assert cv["raw_standalone_primary"]["invalid_prediction_count"] == 0
        assert cv["raw_standalone_primary"]["optimization_failure_count"] == 0
        assert float(by_id[rid]["clean_primary_c_index"]) == pytest.approx(
            cv["raw_standalone_primary"]["primary_c_index"], abs=1e-15
        )
        assert float(by_id[rid]["normalized_standalone_clean_primary_c_index"]) == pytest.approx(
            cv["normalized_standalone_primary"]["primary_c_index"], abs=1e-15
        )
    for eid in ENSEMBLE_IDS:
        cv = ens["candidates"][eid]
        assert len(cv["fold_scores"]) == 15
        assert cv["invalid_prediction_count"] == 0
        assert cv["optimization_failure_count"] == 0
        assert float(by_id[eid]["clean_primary_c_index"]) == pytest.approx(cv["primary_c_index"], abs=1e-15)
    # Expected core clean primaries.
    assert float(by_id["F0_FULL_ORIGINAL"]["clean_primary_c_index"]) == pytest.approx(0.6298508369705311, abs=1e-12)
    assert float(by_id["F7_FULL_PROJECTED"]["clean_primary_c_index"]) == pytest.approx(0.637168646237323, abs=1e-12)
    assert float(by_id["F8_FULL_CLINICAL"]["clean_primary_c_index"]) == pytest.approx(0.634927207685862, abs=1e-12)
    assert float(by_id["E_F0"]["clean_primary_c_index"]) == pytest.approx(0.6499275292421289, abs=1e-12)
    assert float(by_id["E_F7"]["clean_primary_c_index"]) == pytest.approx(0.6498779949978543, abs=1e-12)
    assert float(by_id["E_F8"]["clean_primary_c_index"]) == pytest.approx(0.6497536777440635, abs=1e-12)


def test_matched_comparisons_paired_bootstrap_and_ab_complementarity() -> None:
    cfg, _ = load_m21_2_config(CONFIG)
    matched = _load("m21_2_matched_comparisons.json")
    paired = _load("m21_2_paired_comparisons.json")
    ab = _load("m21_2_ab_complementarity.json")
    margins = _load("m21_2_ab_margin_decomposition.json")
    targeted = _load("m21_2_targeted_pair_results.json")
    mandatory_keys = [f"{a}__minus__{b}" for a, b in cfg["panel"]["mandatory_comparisons"]]
    assert set(mandatory_keys) <= set(matched["comparisons"])
    assert len(matched["comparisons"]) == len(mandatory_keys)
    for key in mandatory_keys:
        e = matched["comparisons"][key]
        for field in (
            "clean_observed_delta", "bootstrap_delta_mean", "bootstrap_delta_sd",
            "bootstrap_ci_95_low", "bootstrap_ci_95_high", "bootstrap_probability_delta_gt_zero",
            "valid_replicates", "invalid_or_skipped_replicates", "fold_wins", "fold_losses",
            "fold_ties", "repeat_mean_deltas", "min_fold_delta", "max_fold_delta",
            "worst_frozen_score_delta", "mean_frozen_score_delta", "worst_schedule_score_delta",
            "mean_schedule_score_delta", "worst_m21_stress_score_delta", "net_equivalent_pair_change",
        ):
            assert field in e, (key, field)
        assert e["valid_replicates"] == 2000
        assert e["invalid_or_skipped_replicates"] == 0
        assert e["bootstrap_ci_95_low"] <= e["bootstrap_ci_95_high"]
    # Pair net equivalent change matches targeted pair results.
    for key in mandatory_keys:
        t = targeted["comparison_diagnostics"][key]["all"]
        assert matched["comparisons"][key]["net_equivalent_pair_change"] == pytest.approx(
            t["net_equivalent_pair_change"], abs=1e-12
        )
    assert paired["bootstrap_replicates"] == 2000 and paired["seed"] == 3201
    assert paired["valid_replicates"] == 2000 and paired["skipped_degenerate_replicates"] == 0
    prim_sci = [c for c in paired["comparisons"] if c["is_primary_scientific_contrast"]]
    prim_dep = [c for c in paired["comparisons"] if c["is_primary_deployment_contrast"]]
    assert [(c["candidate"], c["champion"]) for c in prim_sci] == [("E_C7", "E_M7")]
    assert [(c["candidate"], c["champion"]) for c in prim_dep] == [("E_C7", "E_F0")]
    for key in ("E_C7__minus__E_M7", "E_C7__minus__E_P7", "E_C7__minus__E_F7", "E_C7__minus__E_F0"):
        assert key in matched["comparisons"]
    assert matched["comparisons"]["E_C7__minus__E_M7"]["scientific_roles"] == ["true_crossfitted_offset_effect"]
    assert matched["comparisons"]["E_C7__minus__E_F0"]["scientific_roles"] == ["marginal_contribution_vs_K03_E_F0"]
    assert matched["partial_recovery_reports"]["ensemble"]["E_C7"]["partial_recovery"] is False
    # AB reference reproduction.
    assert ab["all_reference_reproduction_checks_passed"] is True
    assert ab["total_pair_instances_15fold"] == 183536
    assert len(ab["models"]) == 24
    assert ab["models"]["E_F0"]["overall"]["candidate_vs_ab_net_equivalent_pair_change"] == pytest.approx(935.5, abs=1e-9)
    assert ab["models"]["E_F7"]["overall"]["candidate_vs_ab_net_equivalent_pair_change"] == pytest.approx(919.5, abs=1e-9)
    assert ab["models"]["E_F8"]["overall"]["candidate_vs_ab_net_equivalent_pair_change"] == pytest.approx(897.5, abs=1e-9)
    assert ab["models"]["E_F7"]["overall"]["candidate_vs_k03_net_equivalent_pair_change"] == pytest.approx(-16.0, abs=1e-9)
    assert ab["models"]["E_F8"]["overall"]["candidate_vs_k03_net_equivalent_pair_change"] == pytest.approx(-38.0, abs=1e-9)
    req_strata = {
        "all", "event_event", "event_censor", "within_initial_stage_iv",
        "within_initial_stage_below_iv", "cross_initial_stage_supported",
        "initial_stage_unclassified", "short_observed_gap_le_365", "long_observed_gap_gt_365",
    }
    for mid in ALL_MODEL_IDS:
        rec = ab["models"][mid]
        assert set(rec["strata"]) == req_strata
        assert rec["strata"]["all"]["pair_count"] == 183536
        assert rec["strata"]["event_event"]["pair_count"] + rec["strata"]["event_censor"]["pair_count"] == 183536
        assert rec["strata"]["short_observed_gap_le_365"]["pair_count"] + rec["strata"]["long_observed_gap_gt_365"]["pair_count"] == 183536
    # Margin bins.
    assert len(margins["by_ensemble"]) == 12
    bin_labels = ["[0,0.025)", "[0.025,0.05)", "[0.05,0.10)", "[0.10,0.20)", "[0.20,1.00]"]
    for eid, rec in margins["by_ensemble"].items():
        assert rec["total_pair_instances"] == 183536
        assert rec["bin_pair_support_sum"] == 183536
        assert [b["bin_label"] for b in rec["bins"]] == bin_labels
        net_sum = sum(b["net_improvement_equivalent_pairs_vs_k03"] for b in rec["bins"])
        assert net_sum == pytest.approx(
            ab["models"][eid]["overall"]["candidate_vs_k03_net_equivalent_pair_change"], abs=1e-9
        )
    assert len(targeted["model_diagnostics"]) == 24
    assert len(targeted["comparison_diagnostics"]) == len(mandatory_keys)


def test_robustness_schedule_surrogate_and_decision_rules() -> None:
    cfg, _ = load_m21_2_config(CONFIG)
    rob = _load("m21_2_robustness_results.json")
    sched = _load("m21_2_schedule_results.json")
    dec = _load("m21_2_decision_assessment.json")
    sur = _load("m21_2_surrogate_scale_diagnostics.json")
    off = _load("m21_2_offset_diagnostics.json")
    assert len(rob["by_model"]) == 24
    expected_inv = set(cfg["scenario_lists"]["frozen_robustness_13"])
    expected_sched = set(cfg["scenario_lists"]["schedule_7"])
    for mid in ALL_MODEL_IDS:
        m = rob["by_model"][mid]
        assert set(m["scenario_primaries"]) == set(ALL_SCENARIOS)
        assert len(m["scenario_primaries"]) == 30
        assert set(m["representation_invariant_scenarios_exact_prediction_equality_to_clean"]) == {
            "S01", "S04", "M12C_S_TOX_DETAIL_UNAVAILABLE", "M12C_S_TOXICITY_ABSENT",
            "M12C_S_MH_DETAIL_ABSENT", "M12C_S_CM_DETAIL_ABSENT",
        }
        assert len(m["scenario_equivalent_pair_changes_vs_reference"]) == 30
        assert set(sched["by_model"][mid]["scenarios"]) == expected_sched
    assert all(v["match"] for v in rob["reference_invariant_classification_verification"].values())
    # Pairwise robustness summaries used by decision rules must equal matched entries.
    matched = _load("m21_2_matched_comparisons.json")
    for key in ("E_C7__minus__E_M7", "E_C7__minus__E_P7", "E_C7__minus__E_F7", "E_C7__minus__E_F0", "E_C8__minus__E_M8"):
        rg = rob["pairwise_group_summaries"][key]["groups"]
        me = matched["comparisons"][key]
        assert me["worst_frozen_score_delta"] == pytest.approx(rg["frozen_robustness_13"]["worst_score_delta"], abs=1e-15)
        assert me["mean_frozen_score_delta"] == pytest.approx(rg["frozen_robustness_13"]["mean_matched_scenario_delta"], abs=1e-15)
        assert me["mean_schedule_score_delta"] == pytest.approx(rg["schedule_7"]["mean_matched_scenario_delta"], abs=1e-15)
    # Decision status and checks reconstructed from canonical evidence.
    assert dec["principal_status"] == "M21_2_NEGATIVE_SCREENING_RESULT"
    assert dec["execution_completeness"]["status"] == "COMPLETE"
    assert dec["automatic_deployment_authorized"] is False
    assert dec["no_threshold_weakening_after_results"] is True
    assert dec["any_ensemble_deployment_route_passed"] is False
    assert dec["any_complementarity_mechanism_qualified"] is False
    assert dec["any_matched_control_recovery_only"] is False
    assert set(dec["deployment_routes"]) == {"E_C0", "E_C7", "E_C8"}
    for eid, rec in dec["mechanism_qualification"].items():
        assert rec["qualifies"] is all(rec["checks"].values())
        assert rec["qualifies"] is False
        assert rec["clean_delta_vs_matched"] < 0
        assert rec["clean_delta_vs_permuted"] < 0
    for eid, rec in dec["deployment_routes"].items():
        assert rec["route_a_pass"] is all(rec["route_a_checks"].values())
        assert rec["route_b_pass"] is all(rec["route_b_checks"].values())
        assert rec["any_deployment_route_pass"] is False
    # Surrogate diagnostics: offset scale dominates raw component margins, explaining degradation.
    rs = sur["summary"]["rankers"]
    assert "C7_COMPLEMENTARY_PROJECTED" in rs and "M7_MATCHED_PROJECTED" in rs
    for mid in ("C0_COMPLEMENTARY_ORIGINAL", "C7_COMPLEMENTARY_PROJECTED", "C8_COMPLEMENTARY_CLINICAL"):
        rec = rs[mid]
        assert rec["raw_component_sd"]["mean"] > 0
        assert rec["normalized_component_sd"]["mean"] > 0
        assert rec["relative_raw_margin_sd_over_ab_offset_margin_sd"]["mean"] > 0
        assert rec["diagnostic_surrogate_c_index"]["mean"] is not None
        assert rec["deployed_ensemble_c_index"]["mean"] is not None
        assert rec["deployed_ensemble_c_index"]["mean"] < rs["M7_MATCHED_PROJECTED"]["deployed_ensemble_c_index"]["mean"]
    assert off["status"] == "PASS" and off["all_checks_passed"] is True
    assert off["summary"]["all_permutation_fingerprints_verified"] is True
    assert off["summary"]["all_range_and_exactness_checks_passed"] is True
    assert 0.98 <= off["summary"]["inner_crossfit_mean_o_across_folds"]["mean"] <= 1.02
    assert len(sur["by_fold"]) == 15
    for fold in sur["by_fold"].values():
        assert set(fold["rankers"]) == set(RANKER_IDS)
        assert set(fold["ensembles"]) == set(ENSEMBLE_IDS)
        for rec in fold["rankers"].values():
            assert "validation_surrogate_vs_deployed" in rec
            assert "training_surrogate_vs_deployed_ordering" in rec
            assert "ecdf_saturation_and_tie_diagnostics" in rec

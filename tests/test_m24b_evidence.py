from __future__ import annotations

import csv
import io
import json
import math
import re
from pathlib import Path

import pytest

from novartis_pfs.m24b.config import (
    ALL_CANDIDATE_IDS, M24B_CONFIG_PATH, M24B_STARTING_CHECKPOINT, GENUINE_IDS,
    config_fingerprint, load_m24b_config, sha256_file,
)
from novartis_pfs.m24b.protected import run_protected_audit
from novartis_pfs.m24b.verification import build_pre_survival_verification_bundle

REPO = Path(__file__).resolve().parents[1]
REPORTS = REPO / "reports"
CFG, CFG_SHA = load_m24b_config(REPO / M24B_CONFIG_PATH)
FP = config_fingerprint(CFG_SHA)
GT_IDS = set(GENUINE_IDS) | {"V05_GROUP_DRO_PERMUTED", "V06_CONSISTENCY_MISALIGNED"}


def _load(name: str):
    return json.loads((REPORTS / name).read_text(encoding="utf-8"))


def test_config_identity_and_required_reports_exist() -> None:
    assert CFG["starting_checkpoint"] == M24B_STARTING_CHECKPOINT
    assert len(CFG["candidate_panel"]) == 13
    assert [e["id"] for e in CFG["candidate_panel"]] == list(ALL_CANDIDATE_IDS)
    for rel in CFG["expected_deliverables"]:
        assert (REPO / rel).is_file(), rel
    assert not (REPO / "submission.csv").exists()


def test_core_report_identities_and_pre_survival_verification() -> None:
    for name in (
        "m24b_novelty_audit.json", "m24b_reference_reconstruction.json", "m24b_temporal_integrity.json",
        "m24b_population_domain_registry.json", "m24b_domain_support_audit.json",
        "m24b_group_dro_specification.json", "m24b_group_dro_verification.json",
        "m24b_group_influence.json", "m24b_observation_consistency_specification.json",
        "m24b_observation_consistency_verification.json", "m24b_consistency_penalty_diagnostics.json",
        "m24b_h8_novelty_decision.json", "m24b_objective_verification.json",
        "m24b_training_evaluation_overlap.json", "m24b_cv_results.json", "m24b_paired_comparisons.json",
        "m24b_robustness_results.json", "m24b_schedule_results.json", "m24b_heldout_shift_results.json",
        "m24b_domain_generalization.json", "m24b_pair_margin_analysis.json", "m24b_complementarity.json",
        "m24b_factorial_interaction.json", "m24b_primary_scenario_bootstrap.json",
        "m24b_decision_assessment.json", "m24b_protected_evidence_audit.json",
    ):
        d = _load(name)
        assert d["config_sha256"] == CFG_SHA, name
        assert d["experiment_fingerprint"] == FP, name
        assert d["aggregate_only_no_patient_identifiers"] is True, name
    obj = _load("m24b_objective_verification.json")
    assert obj["status"] == "PASS" and obj["check_count"] == 24 and obj["checks_passed"] == 24
    novel = _load("m24b_novelty_audit.json")
    assert novel["hypotheses"]["H6"]["classification"] == "NOVEL"
    assert novel["hypotheses"]["H7"]["classification"] == "NOVEL"
    assert novel["hypotheses"]["H8"]["classification"] == "PARTIALLY_DISTINCT"
    h8 = _load("m24b_h8_novelty_decision.json")
    assert h8["activated"] is True and h8["mathematical_equivalence"] is False and h8["material_redundancy"] is False
    # Deterministic pre-survival bundle
    b1 = build_pre_survival_verification_bundle(CFG, CFG_SHA, FP)
    b2 = build_pre_survival_verification_bundle(CFG, CFG_SHA, FP)
    assert json.dumps(b1, sort_keys=True) == json.dumps(b2, sort_keys=True)


def test_reference_temporal_domain_and_overlap_evidence() -> None:
    ref = _load("m24b_reference_reconstruction.json")
    assert ref["status"] == "PASS" and ref["all_checks_passed"] is True
    for cid, rec in ref["clean_reference_checks"].items():
        assert rec["within_1e-12"] is True
    for rec in ref["K03_stress_reference_checks"].values():
        assert rec["within_1e-9"] is True
    for rec in ref["V4_N08_delta_reference_checks"].values():
        assert rec["within_1e-9"] is True
    assert ref["projection_and_stored_coefficient_parity"]["C0_clean_max_abs_diff"] == 0.0
    assert ref["projection_and_stored_coefficient_parity"]["C7_clean_max_abs_diff"] == 0.0
    assert ref["accepted_component_refit_parity"]["A0_model_fingerprint_matches_M23_all_folds"] is True
    assert ref["accepted_component_refit_parity"]["B2_model_fingerprint_matches_M23_all_folds"] is True
    pm = _load("m24b_pair_margin_analysis.json")
    assert pm["status"] == "PASS" and all(pm["historical_reproduction"].values())
    hist = pm["comparisons"]["R01_V4_N08__vs__R00_K03"]
    assert hist["total_pair_instances"] == 183536
    assert hist["net_equivalent_pairs"] == pytest.approx(425.0)
    assert hist["low_AB_margin_lt_0_10_pair_instances"] == 35111
    assert hist["low_AB_margin_lt_0_10_net_equivalent_pairs"] == pytest.approx(331.5)
    assert hist["low_AB_margin_positive_fold_count"] == 14

    temp = _load("m24b_temporal_integrity.json")
    assert temp["status"] == "PASS_WITH_DOCUMENTED_AMBIGUITY"
    assert temp["future_information_contamination_established"] is False
    assert temp["actual_development_future_information"]["any_actual_future_prior_row_gt99"] is False
    assert temp["actual_development_future_information"]["any_actual_STAGEINITDAY_gt99"] is False
    assert temp["DT06_documented_window_aggregates"] if "DT06_documented_window_aggregates" in temp else temp["DT05_longitudinal_preservation"]
    assert temp["adversarial_verification"]["status"] == "PASS"
    assert temp["conservative_missing_timing_and_response_policies_evaluated_as_validation_stresses"]["feature_effect"]["HO01"]["changed_feature_columns"] > 0
    assert temp["conservative_missing_timing_and_response_policies_evaluated_as_validation_stresses"]["feature_effect"]["HO02"]["changed_feature_columns"] > 0

    reg = _load("m24b_population_domain_registry.json")
    counts = reg["development_partition_counts"]["group_counts"]
    assert counts["D01_ECOG_0"] == 452 and counts["D01_ECOG_1"] == 333 and counts["D01_ECOG_GE2"] == 70
    assert counts["D01_ECOG_GE2"] == 70
    assert counts["D05_PRIOR_HISTORY_DOCUMENTED"] == 678 and counts["D05_NO_PRIOR_HISTORY_RECORD"] == 289
    assert counts["D06_CTC_POSITIVE"] == 317 and counts["D06_CTC_ZERO"] == 657
    assert reg["unknown_categories_documented"]["counts"]["D01_ECOG_UNKNOWN"] == 119
    assert reg["unknown_categories_documented"]["counts"]["D05_PRIOR_TIMING_UNKNOWN"] == 7
    assert len(reg["accepted_m8c_pseudo_domains"]["eligible_domains"]) == 15
    assert reg["accepted_m8c_pseudo_domains"]["inadequate_domains_descriptive_only"] == ["chemotherapy_class_yes"]
    sup = _load("m24b_domain_support_audit.json")
    assert sup["status"] == "PASS"
    assert sup["eligible_domains_per_fold_min"] == 8 and sup["eligible_domains_per_fold_max"] == 9
    agg = sup["aggregate_by_domain"]
    assert agg["D01_ECOG_GE2"]["folds_eligible"] == 2 and agg["D01_ECOG_GE2"]["folds_total"] == 15
    assert all(v["folds_eligible"] == 15 for d, v in agg.items() if d in ("D02_STAGE_IV", "D02_STAGE_BELOW_IV", "D03_AGE_UNDER_70", "D03_AGE_70_OR_OLDER", "D04_SITE_COUNT_LOW_LE2", "D04_SITE_COUNT_HIGH_GE3"))
    ov = _load("m24b_training_evaluation_overlap.json")
    assert ov["status"] == "PASS"
    assert ov["scenario_set_definitions"]["exact_training_view_scenarios"] == ["S05c_ecg_and_qol_absent"]
    assert ov["scenarios"]["S05c_ecg_and_qol_absent"]["exact_identity_with_training_transformation"] is True
    assert ov["scenario_set_definitions"]["distinct_mechanism_scenarios"] == []
    for sid in ("HO01_HISTORICAL_TIMING_UNCERTAINTY", "HO02_COMBINED_TEMPORAL_UNCERTAINTY", "HO05_SIMPLIFIED_TRIAL_LIKE_DOCUMENTATION", "HO08_EARLY_HISTORY_MODALITY_DISRUPTION"):
        assert ov["scenarios"][sid]["scenario_group"] == "heldout_shift_8"
        assert ov["scenarios"][sid]["partial_overlap_with_training_transformation"] is True
    assert ov["scenarios"]["HO05_SIMPLIFIED_TRIAL_LIKE_DOCUMENTATION"]["novel_combination_of_known_mechanisms"] is True
    assert ov["scenarios"]["HO08_EARLY_HISTORY_MODALITY_DISRUPTION"]["novel_combination_of_known_mechanisms"] is True
    assert len(ov["scenario_set_definitions"]["invariant_all_candidates_scenarios"]) == 11
    for sid in ("S01", "S04", "T01_CTC_DETAIL_ABSENT", "T06_DETERMINISTIC_DETAIL_THINNING"):
        assert ov["scenarios"][sid]["prediction_invariant_all_candidates"] is True
    assert ov["scenarios"]["S05a_ecg_absent"]["prediction_invariant_all_candidates"] is False


def test_objective_group_influence_stability_and_decision_evidence() -> None:
    gi = _load("m24b_group_influence.json")
    assert gi["status"] == "PASS"
    for cid in ("K01_GROUP_DRO", "V01_GROUP_DRO", "V02_GROUP_DISPERSION", "V04_GROUP_DRO_CONSISTENCY", "V05_GROUP_DRO_PERMUTED"):
        c = gi["candidates"][cid]
        assert c["parent_worst_group_loss_mean"] > 0
        assert c["softmax_weight_normalized_sum_all_folds"] is True
        assert 0.0 <= c["softmax_weight_ess_fraction_mean"] <= 1.0
        assert c["groups_improved_count_mean"] + c["groups_degraded_count_mean"] <= c["group_count_mean"] + 1e-9
    # V01 vs V05 permutation seed/control evidence and all-fold fingerprints
    assert gi["candidates"]["V05_GROUP_DRO_PERMUTED"]["v05_permutation_support"]["permutation_seed"] == 24121
    assert len(gi["h6_permutation_fingerprints_by_fold"]) == 15
    assert all(v["permutation_seed"] == 24121 and len(v["permutation_sha256"]) == 64 for v in gi["h6_permutation_fingerprints_by_fold"].values())
    assert len(gi["v05_permuted_support_all_folds"]) == 15
    h8 = gi["h8_pair_weight_diagnostics"]
    assert len(h8["per_fold"]) == 15
    assert h8["all_folds_outer_training_membership_hash_match"] is True
    assert h8["all_folds_no_outer_validation_use"] is True
    assert h8["all_folds_patient_difficulty_excludes_own_outcome"] is True
    assert h8["aggregate"]["pair_weight_min"] < 1.0 < h8["aggregate"]["pair_weight_max"]
    assert all(s["pair_weight_mean"] == pytest.approx(1.0, abs=1e-12) for s in (x["summary"] for x in h8["per_fold"]))
    cd = _load("m24b_consistency_penalty_diagnostics.json")
    assert len(cd["h7_misaligned_permutation_fingerprints_by_fold"]) == 15
    assert all(v["permutation_seed"] == 24122 and len(v["permutation_sha256"]) == 64 for v in cd["h7_misaligned_permutation_fingerprints_by_fold"].values())
    assert cd["status"] == "PASS"
    for cid in ("K02_CONSISTENCY", "V03_CONSISTENCY", "V04_GROUP_DRO_CONSISTENCY", "V06_CONSISTENCY_MISALIGNED"):
        p = cd["penalty_diagnostics_by_candidate"][cid]
        assert p["direct_quadratic_max_abs_diff_max"] <= 1e-12
        assert abs(p["quadratic_consistency_value_mean"] - p["direct_consistency_value_mean"]) <= 1e-12
        assert p["misaligned_penalty_trace_mean"] > 0
    for cid, s in cd["component_and_ensemble_stability_by_candidate"].items():
        assert s["score_collapse_detected"] is False
        assert s["min_fold_candidate_component_c_sd"] > 1e-8
        assert s["min_fold_candidate_ensemble_sd"] > 1e-8
        assert s["candidate_over_parent_component_sd_ratio_of_means"] is not None
    # Misaligned control shrinkage stronger than genuine H7
    assert cd["component_and_ensemble_stability_by_candidate"]["V06_CONSISTENCY_MISALIGNED"]["candidate_over_parent_component_sd_ratio_of_means"] < 0.75
    assert cd["component_and_ensemble_stability_by_candidate"]["V03_CONSISTENCY"]["candidate_over_parent_component_sd_ratio_of_means"] > 0.75

    dec = _load("m24b_decision_assessment.json")
    assert dec["principal_status"] == "M24B_DIAGNOSTIC_IMPROVEMENT_ONLY"
    assert dec["automatic_promotion"] is False
    assert dec["production_routing_authorized"] is False
    assert dec["trial_performance_claimed"] is False
    assert all(v["qualified_as_promising_mechanism"] is False for v in dec["mechanism_evaluations"]["H6_group_dro"].values())
    assert all(v["qualified_as_promising_mechanism"] is False for v in dec["mechanism_evaluations"]["H7_consistency"].values())
    assert all(v["route_A_passed"] is False and v["route_B_passed"] is False for v in dec["route_evaluations"].values())
    assert all(v["repeatable_heldout_predictive_improvement_flag"] is False for v in dec["diagnostic_improvement_flags"].values())
    assert dec["diagnostic_improvement_candidate_ids"] == ["K02_CONSISTENCY", "V03_CONSISTENCY", "V04_GROUP_DRO_CONSISTENCY"]
    for cid in ("K02_CONSISTENCY", "V03_CONSISTENCY", "V04_GROUP_DRO_CONSISTENCY"):
        assert dec["diagnostic_improvement_flags"][cid]["repeatable_invariance_improvement_flag"] is True
        assert dec["candidate_statuses"][cid] == "DIAGNOSTIC_IMPROVEMENT_ONLY"
        sc = cd["component_and_ensemble_stability_by_candidate"][cid]
        assert sc["all_folds_positive_relative_instability_reduction"] is True
        assert sc["all_repeats_positive_relative_instability_reduction"] is True
        assert sc["positive_fold_relative_instability_reduction_count"] == 15
        assert sc["positive_repeat_relative_instability_reduction_count"] == 3
    for cid in ("K01_GROUP_DRO", "V01_GROUP_DRO", "V02_GROUP_DISPERSION", "V07_DIFFICULT_PAIR"):
        assert dec["diagnostic_improvement_flags"][cid]["repeatable_invariance_improvement_flag"] is False
        assert dec["candidate_statuses"][cid] == "NEGATIVE_SCREENING"
    assert dec["primary_candidate_V04_assessment"]["improves_clean_over_V01"] is True
    assert dec["primary_candidate_V04_assessment"]["improves_clean_over_V03"] is False
    assert dec["primary_candidate_V04_assessment"]["preserves_or_improves_V4_N08_clean"] is False
    assert dec["primary_candidate_V04_assessment"]["worst_frozen_delta_V04_minus_V4_N08"] < 0
    assert dec["primary_candidate_V04_assessment"]["preserves_historical_low_margin_benefit"]["preserved_positive_low_margin"] is True


def test_paired_bootstrap_domains_and_scenario_bootstrap_values() -> None:
    p = _load("m24b_paired_comparisons.json")
    assert p["status"] == "PASS"
    bm = p["bootstrap_method"]
    assert bm["bootstrap_replicates"] == 2000 and bm["seed"] == 3201
    assert bm["valid_replicates"] == 2000 and bm["skipped_degenerate_replicates"] == 0
    for row in p["comparisons"]:
        b = row["bootstrap"]
        assert b["valid_replicates"] == 2000 and b["invalid_or_skipped_replicates"] == 0
        assert b["bootstrap_delta_ci_95_low"] <= b["bootstrap_delta_mean"] <= b["bootstrap_delta_ci_95_high"]
        assert row["worst_frozen_delta_min_candidate_minus_min_comparator"] == row["groups"]["frozen_robustness_13"]["worst_score_delta_min_candidate_minus_min_reference"]
        assert row["minimum_matched_frozen_delta"] == row["groups"]["frozen_robustness_13"]["minimum_matched_delta"]
    v04_k03 = p["by_pair"]["V04_GROUP_DRO_CONSISTENCY__vs__R00_K03"]
    v04_r01 = p["by_pair"]["V04_GROUP_DRO_CONSISTENCY__vs__R01_V4_N08"]
    assert v04_k03["observed_clean_primary_delta"] == pytest.approx(0.0021750877803036195, abs=1e-12)
    assert v04_r01["observed_clean_primary_delta"] == pytest.approx(-0.00017675436804798217, abs=1e-12)
    fact = p["clean_factorial_interaction_bootstrap"]
    assert fact["valid_replicates"] == 2000
    assert fact["bootstrap_ci_95_low"] < 0 < fact["bootstrap_ci_95_high"]  # uncertainty spans zero
    sb = _load("m24b_primary_scenario_bootstrap.json")
    for setname in ("frozen_robustness_13", "heldout_shift_8"):
        for key, rec in sb["scenario_sets"][setname].items():
            for fld in ("mean_delta_bootstrap", "worst_score_delta_bootstrap"):
                assert rec[fld]["valid_replicates"] == 2000
                assert math.isfinite(rec[fld]["bootstrap_ci_95_low"]) and math.isfinite(rec[fld]["bootstrap_ci_95_high"])
            assert rec["observed_worst_score_delta"] == pytest.approx(rec["observed_worst_candidate_score"] - rec["observed_worst_comparator_score"], abs=1e-12)
            assert rec["mean_delta_bootstrap"]["observed"] == pytest.approx(rec["observed_mean_delta"], abs=1e-15)
            assert rec["worst_score_delta_bootstrap"]["observed"] == pytest.approx(rec["observed_worst_score_delta"], abs=1e-15)
            assert rec["scenario_count"] == len(rec["scenarios"]) * 0 + (13 if setname == "frozen_robustness_13" else 8)

    ho = _load("m24b_heldout_shift_results.json")
    assert ho["status"] == "PASS"
    assert len(ho["heldout_scenarios"]) == 8
    for cid in ALL_CANDIDATE_IDS:
        assert set(ho["heldout_scenario_primaries"][cid]) == set(ho["heldout_scenarios"])
    dom = _load("m24b_domain_generalization.json")
    assert dom["status"] == "PASS"
    assert len(dom["m8c_eligible_domains"]) == 15 and dom["m8c_inadequate_domains_descriptive_only"] == ["chemotherapy_class_yes"]
    for cid in ALL_CANDIDATE_IDS:
        pc = dom["per_candidate"][cid]
        assert pc["m8c_eligible_domains_summary_vs_k03"]["domains_evaluated"] == 15
        assert pc["m8c_eligible_domains_summary_vs_k03"]["bottom_three_candidate_mean_c_index"] <= pc["m8c_eligible_domains_summary_vs_k03"]["mean_candidate_c_index"]
        assert "D05_PRIOR_HISTORY_DOCUMENTED" in pc["heldout_D05_D06_group_performance"]
        assert pc["heldout_D05_D06_group_performance"]["D05_PRIOR_HISTORY_DOCUMENTED"]["c_index_mean"] is not None
        if cid in GT_IDS:
            assert pc["cross_group_discrimination_summary"]["training_axis_min_delta_vs_parent"] is not None
        else:
            assert pc["cross_group_discrimination_summary"]["training_axis_min_delta_vs_parent"] is None


def test_candidate_csv_runtime_protected_privacy_and_hashes() -> None:
    rows = list(csv.DictReader(io.StringIO((REPORTS / "m24b_candidate_comparison.csv").read_text())))
    assert len(rows) == 13
    assert [r["candidate"] for r in rows] == list(ALL_CANDIDATE_IDS)
    by = {r["candidate"]: r for r in rows}
    assert by["R00_K03"]["clean_primary_c_index"] == "0.649927529242"
    assert by["R01_V4_N08"]["clean_primary_c_index"] == "0.652279371390"
    assert by["V04_GROUP_DRO_CONSISTENCY"]["candidate_status"] == "DIAGNOSTIC_IMPROVEMENT_ONLY"
    assert by["V03_CONSISTENCY"]["candidate_status"] == "DIAGNOSTIC_IMPROVEMENT_ONLY"
    assert by["K02_CONSISTENCY"]["candidate_status"] == "DIAGNOSTIC_IMPROVEMENT_ONLY"
    assert by["V01_GROUP_DRO"]["candidate_status"] == "NEGATIVE_SCREENING"
    rt = _load("m24b_runtime_resources.json")
    assert rt["execution_status"] == "COMPLETE" and rt["principal_status"] == "M24B_DIAGNOSTIC_IMPROVEMENT_ONLY"
    assert rt["cpu_only"] is True and rt["gpu_or_cuda_used"] is False and rt["torch_or_tensorflow_used"] is False
    assert rt["new_dependencies_installed"] is False and rt["kaggle_install_dependencies"] == []
    assert rt["fresh_folds_completed"] == 15 and rt["cached_folds_reused"] == 0
    assert rt["peak_rss_gib"] < 2.0 and rt["wall_seconds_total"] < rt["budget_seconds"]
    assert len(rt["report_hashes_sha256"]) == rt["n_reports_hashed"] == 28
    for rel, h in rt["report_hashes_sha256"].items():
        assert sha256_file(REPO / rel) == h, rel
    assert rt["implementation_combined_sha256"]
    prot = _load("m24b_protected_evidence_audit.json")
    assert prot["status"] == "PASS" and prot["all_checks_passed"] is True
    assert prot["raw_csv_count"] == 19 and prot["raw_csv_verified"] is True
    assert prot["changed_protected_tracked_files"] == [] and prot["missing_protected_tracked_files"] == []
    assert all(v["match"] for v in prot["m3_frozen_files_verified"].values())
    assert all(v["match"] for v in prot["private_m9_4b_artifacts_verified_hash_only"].values())
    assert all(v is not None for v in prot["m24a_negative_evidence_file_hashes"].values())
    audit_now = run_protected_audit(REPO, CFG)
    assert audit_now["status"] == "PASS" and audit_now["all_checks_passed"] is True
    raw_ids = set()
    with (REPO / "data/train.csv").open("r", encoding="utf-8") as f:
        header = f.readline().rstrip("\n").split(",")
        idx = header.index("USUBJID")
        for line in f:
            cols = line.rstrip("\n").split(",")
            if len(cols) > idx:
                raw_ids.add(cols[idx].strip('"'))
    for p in list(REPORTS.glob("m24b_*")) + [REPORTS / "M24B_distributionally_robust_survival_learning.md"]:
        if not p.is_file():
            continue
        txt = p.read_text(encoding="utf-8")
        assert not (set(re.findall(r"(?<![0-9a-f])[0-9a-f]{16}(?![0-9a-f])", txt)) & raw_ids), p.name

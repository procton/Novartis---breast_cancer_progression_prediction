from __future__ import annotations

import csv
import hashlib
import json
import re
from pathlib import Path

import numpy as np
import pytest

from novartis_pfs.m9_2.config import M92_COMPONENT_KEYS, M92_PANEL_IDS, load_m9_2_config

REPO_ROOT = Path(__file__).resolve().parents[1]
REPORTS = REPO_ROOT / "reports"
CONFIG_PATH = REPO_ROOT / "configs" / "m9_2_variance_reduction.json"
DATA_ROOT = REPO_ROOT / "data"

JSON_REPORTS = (
    "m9_2_component_stability.json",
    "m9_2_cv_results.json",
    "m9_2_paired_comparisons.json",
    "m9_2_robustness_results.json",
    "m9_2_schedule_robustness.json",
    "m9_2_complementarity.json",
    "m9_2_runtime_resources.json",
)
NEW_CANDIDATES = [
    "M9_2_SEED16", "M9_2_RANK16", "M9_2_FULL16",
    "M9_2_SEED16_TABICL", "M9_2_FULL16_TABICL",
]
FROZEN = (
    "S01", "S02_75pct", "S02_50pct", "S04", "S05a_ecg_absent", "S05b_qol_absent",
    "S05c_ecg_and_qol_absent", "S05d_longitudinal_absent", "S05e_prior_history_absent",
    "S03_input_ablation", "K01_S_ECOG_DROPOUT", "K01_S_ECOG_BASELINE_ONLY",
    "K01_S_ECOG_FOLLOWUP_ONLY",
)
SCHED = (
    "SCHED_28D_CADENCE", "SCHED_56D_CADENCE", "SCHED_EARLY_FOLLOWUP_RETAINED",
    "SCHED_LATE_FOLLOWUP_RETAINED", "SCHED_ONE_FOLLOWUP_PER_TABLE_MODALITY",
    "SCHED_MISSING_LATE_FOLLOWUP", "SCHED_COMPLETE_QOL_DROPOUT",
)


def _sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _load(name: str) -> dict:
    return json.loads((REPORTS / name).read_text(encoding="utf-8"))


def test_m9_2_config_deliverables_and_contract_locked() -> None:
    assert CONFIG_PATH.is_file()
    config, config_sha, specs = load_m9_2_config(CONFIG_PATH)
    assert config_sha == _sha(CONFIG_PATH)
    assert config_sha == "844c92ae7aabe599899f6a97e6dedd5979c8eea4eda36593bf4453a5068212dd"
    assert config["starting_checkpoint"] == "fbc9067ff7bfcdbfc6b7605f732bd1aa04b85b88"
    assert config["milestone"] == "M9.2"
    assert tuple(specs) == M92_PANEL_IDS
    assert len(specs) == 7
    for name in (
        "m9_2_component_stability.json", "m9_2_cv_results.json", "m9_2_paired_comparisons.json",
        "m9_2_robustness_results.json", "m9_2_schedule_robustness.json",
        "m9_2_complementarity.json", "m9_2_candidate_comparison.csv",
        "m9_2_runtime_resources.json", "M9_2_variance_reduced_survival_ensemble.md",
    ):
        p = REPORTS / name
        assert p.is_file() and p.stat().st_size > 0
    assert not (REPO_ROOT / "submission.csv").exists()
    assert sorted(p.name for p in (REPO_ROOT / "notebooks" / "research").glob("*.ipynb")) == [
        "m8b_gpu_foundation_screening.ipynb", "m8b_gpu_preflight.ipynb",
        "m8b_gpu_stage_c_validation.ipynb", "m8b_gpu_stage_d_robustness.ipynb",
    ]


def test_component_stability_stage_a_b_c_integrity() -> None:
    stab = _load("m9_2_component_stability.json")
    assert stab["schema_version"] == "m9-2-component-stability-v1"
    assert stab["status"] == "PASS"
    assert stab["milestone"] == "M9.2"
    assert stab["starting_checkpoint"] == "fbc9067ff7bfcdbfc6b7605f732bd1aa04b85b88"
    assert stab["config_sha256"] == "844c92ae7aabe599899f6a97e6dedd5979c8eea4eda36593bf4453a5068212dd"
    assert stab["scope"]["development_partition_size"] == 974
    assert stab["scope"]["confirmation_partition_size"] == 172
    assert stab["scope"]["confirmation_partition_untouched"] is True
    assert stab["scope"]["outer_fold_count"] == 15
    assert stab["scope"]["no_degree_or_hyperparameter_expansion"] is True
    sa = stab["stage_a_reference_verification"]
    assert sa["status"] == "PASS"
    assert sa["clean_primary"]["REF_K03"] == pytest.approx(0.649927529242, abs=1e-12)
    assert sa["clean_primary"]["REF_M9_1_W10"] == pytest.approx(0.651638516494, abs=1e-12)
    assert sa["clean_primary"]["REF_TABICL730_normalized"] == pytest.approx(0.642519950438, abs=1e-12)
    assert sa["frozen_stress"]["REF_K03"]["worst"] == pytest.approx(0.642222758886, abs=1e-12)
    assert sa["frozen_stress"]["REF_K03"]["worst_scenario"] == "S05d_longitudinal_absent"
    assert sa["frozen_stress"]["REF_K03"]["mean"] == pytest.approx(0.647185483631, abs=1e-10)
    assert sa["frozen_stress"]["REF_M9_1_W10"]["worst"] == pytest.approx(0.643065124583, abs=1e-12)
    assert sa["frozen_stress"]["REF_M9_1_W10"]["mean"] == pytest.approx(0.648559823415, abs=1e-10)
    assert sa["frozen_stress"]["REF_TABICL730_normalized"]["worst"] == pytest.approx(0.637987544331, abs=1e-12)
    assert sa["frozen_stress"]["REF_TABICL730_normalized"]["mean"] == pytest.approx(0.640974255805, abs=1e-10)
    vd = sa["verification_diffs"]
    for key in (
        "k03_clean_fold_vs_accepted_registry_max_abs_diff",
        "k03_scenario_fold_vs_accepted_report_max_abs_diff",
        "m91_clean_primary_vs_report_max_abs_diff",
        "m91_scenario_primary_vs_report_max_abs_diff",
        "t730_normalized_clean_vs_m9_1_report_max_abs_diff",
        "t730_normalized_scenario_vs_m9_1_report_max_abs_diff",
    ):
        assert vd[key] == 0.0
    for chk in sa["config_reference_checks"].values():
        assert chk["passed"] is True and chk["abs_diff"] <= 1e-9
    # Stage B A16/C16.
    sb = stab["stage_b_xgboost_multi_seed"]
    assert set(sb) == {"A16", "C16"}
    for label, comp in (("A16", "A"), ("C16", "C")):
        b = sb[label]
        assert b["member_count"] == 240
        assert b["seeds"] == list(range(16))
        assert b["only_changed_parameter"] == "seed"
        assert b["fixed_boosting_rounds"] == 100
        assert b["no_early_stopping"] is True
        assert b["all_members_converged_numerically_valid"] is True
        assert b["convergence_summary"]["converged_member_count"] == 240
        assert b["convergence_summary"]["total_member_count"] == 240
        assert b["convergence_summary"]["total_warning_count"] == 0
        assert b["feature_dimensions"]["encoded_feature_count_min"] >= 20
        assert b["feature_dimensions"]["raw_feature_count_min"] == 30
        assert b["runtime_seconds"]["total_member_fit_runtime_seconds"] > 0.0
        assert b["runtime_seconds"]["max_member_fit_runtime_seconds"] >= b["runtime_seconds"]["min_member_fit_runtime_seconds"]
        st = b["stability"]
        assert st["member_count"] == 16 and st["fold_count"] == 15
        assert len(st["member_ids"]) == 16
        var = st["between_member_prediction_variance_clean"]
        assert var["raw_mean_member_variance_across_folds"] >= 0.0
        assert var["normalized_mean_member_variance_across_folds"] >= 0.0
        assert var["normalized_min_member_variance_across_folds"] <= var["normalized_mean_member_variance_across_folds"] <= var["normalized_max_member_variance_across_folds"]
        rk = st["within_fold_prediction_rank_correlations_clean"]
        assert -1.0 <= rk["raw_min_pairwise_spearman_across_folds"] <= 1.0
        assert -1.0 <= rk["normalized_min_pairwise_spearman_across_folds"] <= 1.0
        assert rk["raw_mean_pairwise_spearman_across_folds"] > 0.5
        assert rk["normalized_mean_pairwise_spearman_across_folds"] > 0.5
        assert rk["pair_count_per_fold"] == 120
        dist = st["individual_member_concordance_distribution"]
        for raw_key in ("normalized_c_index_all_fold_member_values_summary", "raw_c_index_all_fold_member_values_summary"):
            cd = dist[raw_key]
            assert cd["count"] == 240
            assert 0.0 <= cd["min"] <= cd["median"] <= cd["max"] <= 1.0
            assert cd["sd_ddof1"] >= 0.0
        assert len(dist["per_member_across_folds"]) == 16
        assert b["aggregated_component_clean_metrics"]["clean_primary_mean_outer_fold_c_index"] == pytest.approx(
            stab["component_concordance_summary"][label]["clean_primary_mean_outer_fold_c_index"], abs=1e-15
        )
        assert set(b["per_seed_summary"]) == {f"seed_{i:02d}" for i in range(16)}
        assert all(v["all_converged_valid"] for v in b["per_seed_summary"].values())
    # Stage C R16.
    sc = stab["stage_c_linear_ranking_subsampling"]
    assert sc["member_count"] == 240
    assert sc["seeds"] == list(range(16))
    assert sc["subsampling_fraction_target"] == 0.8
    assert sc["feature_space"] == "F_SHARED_TRANSFER_V2"
    assert sc["accepted_model_params"] == {"l2": 1.0, "max_iter": 400}
    assert sc["all_members_converged_numerically_valid"] is True
    assert sc["all_pair_counts_verified_against_subsample_targets"] is True
    assert sc["all_preprocessing_fit_exclusively_on_member_subsample"] is True
    assert sc["all_members_validation_confirmation_excluded_from_fit"] is True
    samp = sc["sampling_summary"]
    assert samp["selected_count_min"] >= 610 and samp["selected_count_max"] <= 635
    assert 0.78 <= samp["realized_fraction_min"] <= samp["realized_fraction_mean"] <= samp["realized_fraction_max"] <= 0.82
    assert samp["all_members_all_strata_represented"] is True
    assert samp["all_members_duplicate_rows_absent"] is True
    assert samp["sampling_without_replacement"] is True
    pairs = sc["comparable_pair_counts"]
    assert pairs["min_pairs_per_member"] > 1000
    assert pairs["all_pairs_within_member_subsample_only"] is True
    assert sc["feature_dimensions"]["encoded_feature_count_min"] >= 100
    assert sc["feature_dimensions"]["encoded_feature_count_max"] <= 151
    assert sc["runtime_seconds"]["total_member_fit_runtime_seconds"] > 0.0
    r_st = sc["stability"]
    assert r_st["member_count"] == 16 and r_st["fold_count"] == 15
    assert r_st["between_member_prediction_variance_clean"]["normalized_mean_member_variance_across_folds"] > 0.0
    assert r_st["within_fold_prediction_rank_correlations_clean"]["normalized_mean_pairwise_spearman_across_folds"] > 0.5
    assert r_st["individual_member_concordance_distribution"]["normalized_c_index_all_fold_member_values_summary"]["count"] == 240
    assert sc["matched_full_training_control_R0"]["clean_primary_mean_outer_fold_c_index"] == pytest.approx(
        stab["component_concordance_summary"]["R0"]["clean_primary_mean_outer_fold_c_index"], abs=1e-15
    )
    # Reference parity, T730 artifact verification and M9.1 stress exactness.
    pp = stab["reference_parity_verification"]
    for label in ("A_seed0", "C_seed0", "R0_full"):
        assert pp[label]["all_folds_parity_passed"] is True
        assert pp[label]["fold_count"] == 15
        assert pp[label]["overall_max_abs_diff"] == 0.0
        assert pp[label]["training_reference_max_abs_diff"] == 0.0
        assert pp[label]["clean_prediction_max_abs_diff"] == 0.0
        assert pp[label]["scenario_prediction_max_abs_diff"] == 0.0
        assert pp[label]["tolerance"] == 1e-12
    t730 = stab["t730_artifact_replication_verification"]
    assert t730["fold_count"] == 15
    assert t730["all_checks_passed"] is True
    assert t730["max_recomputed_clean_normalization_abs_diff"] == 0.0
    assert t730["max_stress_cache_clean_vs_normalization_raw_max_abs_diff"] == 0.0
    assert t730["reference_size_min"] >= 770 and t730["reference_size_max"] <= 790
    assert len(t730["normalization_artifact_sha256_by_fold"]) == 15
    assert all(len(x["sha256"]) == 64 for x in t730["normalization_artifact_sha256_by_fold"])
    rv = stab["m9_1_reference_stress_verification"]
    assert rv["fold_count"] == 15 and rv["all_passed"] is True
    assert rv["clean_m9_1_cv_max_abs_diff"] == 0.0
    assert rv["frozen_robustness_m9_1_report_max_abs_diff"] == 0.0
    assert rv["schedule_m9_1_report_max_abs_diff"] == 0.0
    assert rv["tolerance"] == 1e-12
    assert set(stab["component_concordance_summary"]) == set(M92_COMPONENT_KEYS)
    for comp in M92_COMPONENT_KEYS:
        c = stab["component_concordance_summary"][comp]
        assert 0.0 <= c["worst_frozen_primary_c_index"] <= c["mean_frozen_primary_c_index"] <= c["clean_primary_mean_outer_fold_c_index"]
        assert 0.0 <= c["worst_schedule_primary_c_index"] <= c["mean_schedule_primary_c_index"] <= 1.0
    assert stab["component_concordance_summary"]["T730"]["clean_primary_mean_outer_fold_c_index"] == pytest.approx(0.642519950438, abs=1e-12)
    assert stab["component_concordance_summary"]["R0"]["clean_primary_mean_outer_fold_c_index"] == pytest.approx(0.629902710470, abs=1e-12)


def test_cv_panel_assessment_and_improvement_over_m9_1_w10() -> None:
    cv = _load("m9_2_cv_results.json")
    assert cv["schema_version"] == "m9-2-cv-results-v1"
    assert cv["status"] == "PASS"
    assert cv["config_sha256"] == "844c92ae7aabe599899f6a97e6dedd5979c8eea4eda36593bf4453a5068212dd"
    assert cv["scope"]["development_partition_size"] == 974
    assert cv["scope"]["confirmation_partition_size"] == 172
    assert cv["scope"]["confirmation_partition_untouched"] is True
    assert cv["scope"]["locked_panel_size"] == 7
    assert cv["scope"]["no_adaptive_or_continuous_weight_optimization"] is True
    assert cv["scope"]["no_additional_seeds_or_subsampling_fractions"] is True
    assert cv["scope"]["no_renormalization_of_combined_scores"] is True
    assert cv["methodology"]["pooled_global_oof_c_index_computed"] is False
    assert cv["methodology"]["bootstrap_frequencies_are_not_posterior_probabilities"] is True
    assert "exploratory development" in cv["methodology"]["development_vs_confirmation_distinction"].lower()
    rv = cv["reference_verification"]
    assert rv["all_passed"] is True
    assert rv["REF_K03_clean_primary_observed"] == pytest.approx(0.649927529242, abs=1e-12)
    assert rv["REF_M9_1_W10_clean_primary_observed"] == pytest.approx(0.651638516494, abs=1e-12)
    assert rv["REF_K03_abs_diff"] == 0.0
    assert rv["REF_M9_1_W10_abs_diff"] == 0.0
    assert rv["exact_tolerance"] == 1e-12
    assert set(cv["panel_candidates"]) == set(M92_PANEL_IDS)
    keys_expected = {(s, f) for s in (2027, 2028, 2029) for f in range(15 // 3)}
    fold_maps = {}
    for cid in M92_PANEL_IDS:
        b = cv["panel_candidates"][cid]
        assert b["fold_count"] == 15 and b["repeat_count"] == 3
        assert b["pooled_global_oof_c_index_computed"] is False
        assert abs(sum(b["component_weights"].values()) - 1.0) <= 1e-12
        folds = b["fold_results"]
        assert len(folds) == 15
        keys = {(int(f["repeat_seed"]), int(f["outer_fold"])) for f in folds}
        assert keys == keys_expected
        fold_maps[cid] = {(int(f["repeat_seed"]), int(f["outer_fold"])): f for f in folds}
        primary = float(b["primary_mean_outer_fold_c_index"])
        assert primary == pytest.approx(float(np.mean([float(r["mean_outer_fold_c_index"]) for r in b["repeat_means"]])), abs=1e-12)
        assert 0.0 <= primary <= 1.0
        assert len(b["paired_fold_delta_vs_ref_k03"]["per_fold"]) == 15
        assert len(b["paired_fold_delta_vs_ref_m9_1_w10"]["per_fold"]) == 15
        if cid == "REF_K03":
            assert b["bootstrap_vs_ref_k03"] is None
        else:
            assert b["bootstrap_vs_ref_k03"] is not None
            assert b["bootstrap_vs_ref_k03"]["observed_primary_delta"] == pytest.approx(
                primary - cv["panel_candidates"]["REF_K03"]["primary_mean_outer_fold_c_index"], abs=1e-15
            )
        if cid not in {"REF_K03", "REF_M9_1_W10"}:
            assert b["bootstrap_vs_ref_m9_1_w10"] is not None
        else:
            assert b["bootstrap_vs_ref_m9_1_w10"] is None
    # Same folds/patients/events/comparable pairs aligned across all panel candidates.
    for key in keys_expected:
        ref = fold_maps["REF_K03"][key]
        ref_counts = (ref["n_patients"], ref["events"], ref["censored"], ref["comparable_pairs"])
        for cid in M92_PANEL_IDS:
            f = fold_maps[cid][key]
            assert (f["n_patients"], f["events"], f["censored"], f["comparable_pairs"]) == ref_counts
    assess = cv["candidate_assessment"]
    assert assess["schema_version"] == "m9-2-candidate-assessment-v1"
    assert assess["recommended_candidates_for_architect_review"] == []
    decision = assess["decision"]
    assert decision["status"] == "RETAIN_K03_NO_CANDIDATE_MEETS_PREDECLARED_ROUTE"
    assert decision["retain_k03"] is True
    assert decision["deployment_promotion_authorized"] is False
    assert decision["m9_3_or_further_search_authorized"] is False
    assert decision["m9_1_thresholds_unchanged"] is True
    assert "negative research result" in decision["interpretation"].lower()
    assert set(assess["candidate_assessments"]) == set(M92_PANEL_IDS)
    for cid in NEW_CANDIDATES:
        a = assess["candidate_assessments"][cid]
        assert a["role"] == "candidate" and a["is_new_m9_2_candidate"] is True
        assert a["recommended_for_architect_review"] is False
        assert a["route_assessment_vs_k03"]["route_a_clean_improvement"] is False
        assert a["route_assessment_vs_k03"]["route_b_robustness_improvement"] is False
        assert a["metrics_vs_ref_m9_1_w10"]["clean_delta_vs_ref_m9_1_w10"] < 0.0
        assert a["metrics_vs_ref_m9_1_w10"]["improves_clean_over_m9_1_w10"] is False
        assert a["metrics_vs_ref_m9_1_w10"]["bootstrap_comparison_vs_m9_1_w10"] is not None
    # All new candidates fail Route A/B against K03 in this run; M9.1 thresholds unchanged.
    assert all(not a["route_assessment_vs_k03"]["meets_either_route"] for a in assess["candidate_assessments"].values())


def test_paired_bootstrap_and_complementarity_reports() -> None:
    paired = _load("m9_2_paired_comparisons.json")
    comp = _load("m9_2_complementarity.json")
    cv = _load("m9_2_cv_results.json")
    assert paired["schema_version"] == "m9-2-paired-comparisons-v1"
    assert paired["config_sha256"] == cv["config_sha256"]
    assert paired["primary_reference"] == "REF_K03"
    assert paired["secondary_reference"] == "REF_M9_1_W10"
    bp = paired["bootstrap_protocol"]
    assert bp["bootstrap_replicates"] == 2000
    assert bp["valid_replicates"] == 2000
    assert bp["skipped_degenerate_replicates"] == 0
    assert bp["seed"] == 3201
    assert bp["paired_candidate_champion_resamples"] is True
    assert bp["common_weights_across_models_and_repeats"] is True
    assert bp["within_fold_pair_structure_preserved"] is True
    assert bp["fixed_oof_resampling_not_refitting_or_selection"] is True
    assert len(paired["panel_models_bootstrap_summary"]) == 7
    assert len(paired["component_models_bootstrap_summary"]) == 7
    assert len(paired["all_models_bootstrap_summary"]) == 14
    for cid in M92_PANEL_IDS:
        ms = paired["panel_models_bootstrap_summary"][cid]
        assert ms["observed_primary_mean_outer_fold_c_index"] == pytest.approx(
            cv["panel_candidates"][cid]["primary_mean_outer_fold_c_index"], abs=1e-15
        )
        assert ms["bootstrap_primary_ci_95_low"] <= ms["bootstrap_primary_ci_95_high"]
    cats = paired["comparison_categories"]
    assert len(cats["panel_vs_ref_k03"]) == 6
    assert len(cats["panel_vs_ref_m9_1_w10"]) == 5
    assert len(cats["tabicl_addition_after_variance_reduction"]) == 2
    assert len(cats["matched_component_effect"]) == 3
    assert len(paired["comparisons"]) == 16
    lookup = {(c["candidate"], c["champion"]): c for c in paired["comparisons"]}
    for comp_row in paired["comparisons"]:
        assert comp_row["direction"] == "candidate_minus_champion"
        assert comp_row["bootstrap_delta_ci_95_low"] <= comp_row["bootstrap_delta_ci_95_high"]
        assert 0.0 <= comp_row["bootstrap_probability_delta_gt_zero"] <= 1.0
        assert comp_row["category"] in cats
        if comp_row["candidate"] in M92_PANEL_IDS:
            cid = comp_row["candidate"]
            if comp_row["champion"] == "REF_K03":
                assert comp_row["observed_primary_delta"] == pytest.approx(
                    cv["panel_candidates"][cid]["primary_mean_outer_fold_c_index"] - cv["panel_candidates"]["REF_K03"]["primary_mean_outer_fold_c_index"], abs=1e-15
                )
            if comp_row["champion"] == "REF_M9_1_W10":
                assert comp_row["observed_primary_delta"] == pytest.approx(
                    cv["panel_candidates"][cid]["primary_mean_outer_fold_c_index"] - cv["panel_candidates"]["REF_M9_1_W10"]["primary_mean_outer_fold_c_index"], abs=1e-15
                )
    for pair in (("M9_2_SEED16_TABICL", "M9_2_SEED16"), ("M9_2_FULL16_TABICL", "M9_2_FULL16"), ("A16", "A0"), ("C16", "C0"), ("R16", "R0")):
        assert pair in lookup
    assert "not posterior probabilities" in " ".join(paired["limitations"]).lower()
    assert len(paired["paired_fold_deltas"]) == 16
    for cid in M92_PANEL_IDS:
        d = paired["paired_fold_deltas_panel_vs_ref_k03"][cid]
        assert d["fold_count"] == 15
        assert d["fold_wins"] + d["fold_losses"] + d["fold_ties"] == 15
        assert len(paired["paired_fold_deltas_panel_vs_ref_m9_1_w10"][cid]["per_fold"]) == 15
    assert set(paired["paired_fold_deltas_matched_components"]) == {"A16__vs__A0", "C16__vs__C0", "R16__vs__R0"}

    assert comp["schema_version"] == "m9-2-complementarity-v1"
    assert comp["config_sha256"] == cv["config_sha256"]
    assert comp["scope"]["within_fold_metrics_only"] is True
    assert comp["scope"]["no_pooled_global_oof_c_index"] is True
    assert comp["scope"]["repeated_folds_dependent"] is True
    assert set(comp["by_candidate_vs_ref_k03"]) == set(M92_PANEL_IDS)
    assert set(comp["by_candidate_vs_ref_m9_1_w10"]) == set(M92_PANEL_IDS) - {"REF_M9_1_W10"}
    ref = comp["by_candidate_vs_ref_k03"]["REF_K03"]
    for fd in ref["fold_details"]:
        assert fd["within_fold_spearman_with_reference"] == pytest.approx(1.0, abs=1e-12)
        assert fd["pair_ranking_disagreement_count"] == 0
        assert fd["concordant_pairs_recovered_equivalent"] == 0.0
        assert fd["concordant_pairs_lost_equivalent"] == 0.0
        assert fd["net_concordance_change_equivalent_pairs"] == 0.0
    for mapping in (comp["by_candidate_vs_ref_k03"], comp["by_candidate_vs_ref_m9_1_w10"]):
        for cid, block in mapping.items():
            assert block["fold_count"] == 15
            for fd in block["fold_details"]:
                assert fd["total_comparable_pairs"] > 0
                assert 0.0 <= fd["candidate_c_index_comparable_pairs"] <= 1.0
                assert 0.0 <= fd["pair_ranking_disagreement_fraction"] <= 1.0
                assert fd["net_concordance_change_equivalent_pairs"] == pytest.approx(
                    fd["concordant_pairs_recovered_equivalent"] - fd["concordant_pairs_lost_equivalent"], abs=1e-12
                )
                assert fd["net_concordance_change_equivalent_pairs"] == pytest.approx(
                    fd["total_comparable_pairs"] * (fd["candidate_c_index_comparable_pairs"] - fd["reference_c_index_comparable_pairs"]), abs=1e-9
                )
            tot = block["totals_across_15_fold_evaluations_descriptive"]
            assert tot["net_concordance_change_equivalent_pairs"] == pytest.approx(
                tot["concordant_pairs_recovered_equivalent"] - tot["concordant_pairs_lost_equivalent"], abs=1e-9
            )
    assert set(comp["component_matched_complementarity"]) == {"A16__vs__A0", "C16__vs__C0", "R16__vs__R0"}
    assert "component_vs_ensemble_note" in comp


def test_robustness_and_schedule_reports_guardrails_and_reference_parity() -> None:
    rob = _load("m9_2_robustness_results.json")
    sched = _load("m9_2_schedule_robustness.json")
    cv = _load("m9_2_cv_results.json")
    assert rob["schema_version"] == "m9-2-robustness-results-v1"
    assert sched["schema_version"] == "m9-2-schedule-robustness-v1"
    assert rob["status"] == "PASS" and sched["status"] == "PASS"
    assert rob["config_sha256"] == cv["config_sha256"] == sched["config_sha256"]
    assert rob["scope"]["scenarios"] == list(FROZEN) and rob["scope"]["scenario_count"] == 13
    assert sched["scope"]["scenarios"] == list(SCHED) and sched["scope"]["scenario_count"] == 7
    for rep in (rob, sched):
        sc = rep["scope"]
        assert sc["development_partition_only"] is True
        assert sc["confirmation_partition_untouched"] is True
        assert sc["stress_applied_to_validation_features_only"] is True
        assert sc["outcomes_unchanged"] is True
        assert sc["training_normalization_references_unchanged"] is True
        assert sc["fitted_preprocessing_unchanged"] is True
        assert sc["ensemble_weights_unchanged"] is True
        assert sc["clean_fitted_state_reused_across_all_scenarios"] is True
        assert sc["no_member_retraining_per_stress_scenario"] is True
        assert sc["k03_and_m9_1_w10_stresses_reconstructed_on_identical_folds"] is True
        assert sc["no_historical_stress_comparison_mismatch"] is True
        rv = rep["reference_verification"]
        assert rv["all_passed"] is True
        assert rv["m9_1_fold_report_max_abs_diff"] == 0.0
        assert rv["m9_1_reference_tolerance"] == 1e-12
        assert rep["protocol"]["reference_verification_max_diffs"]["all_passed"] is True
        assert rep["protocol"]["reference_verification_max_diffs"]["m9_1_clean_cv_fold_max_abs_diff"] == 0.0
        assert set(rep["panel_candidates"]) == set(M92_PANEL_IDS)
        for cid in M92_PANEL_IDS:
            b = rep["panel_candidates"][cid]
            assert b["scenario_count"] == len(sc["scenarios"])
            assert set(b["scenarios"]) == set(sc["scenarios"])
            assert b["clean_primary_mean_outer_fold_c_index"] == pytest.approx(
                cv["panel_candidates"][cid]["primary_mean_outer_fold_c_index"], abs=1e-15
            )
            prim = []
            for sid, sdata in b["scenarios"].items():
                assert len(sdata["fold_results"]) == 15
                prim.append(float(sdata["primary_mean_outer_fold_c_index"]))
                assert sdata["delta_vs_ref_k03_same_scenario_primary"] == pytest.approx(
                    sdata["paired_fold_delta_vs_ref_k03"]["primary_paired_delta"], abs=1e-12
                )
                assert sdata["delta_vs_ref_m9_1_w10_same_scenario_primary"] == pytest.approx(
                    sdata["paired_fold_delta_vs_ref_m9_1_w10"]["primary_paired_delta"], abs=1e-12
                )
            assert b["worst_stressed_primary_c_index"] == pytest.approx(min(prim), abs=1e-12)
            assert b["mean_stressed_primary_c_index"] == pytest.approx(float(np.mean(prim)), abs=1e-12)
            assert b["worst_scenario"] == min(b["scenarios"], key=lambda s: (b["scenarios"][s]["primary_mean_outer_fold_c_index"], s))
        for comp_label in ("A16", "C16", "R16"):
            var = rep["component_member_variance_changes"][comp_label]
            assert set(var["scenarios"]) == set(sc["scenarios"])
            assert "normalized_mean_member_variance_across_folds" in var["clean_reference"]
            for sid, v in var["scenarios"].items():
                assert v["raw_mean_member_variance_across_folds"] >= 0.0
                assert v["normalized_mean_member_variance_across_folds"] >= 0.0
                assert v["normalized_variance_delta_vs_clean_mean_fold_paired"] == pytest.approx(
                    v["normalized_mean_member_variance_across_folds"] - var["clean_reference"]["normalized_mean_member_variance_across_folds"], abs=1e-12
                )
        for rep_name in ("compact", "transfer"):
            assert set(rep["stress_metadata_summary"][rep_name]) == set(sc["scenarios"])
            for sid, sm in rep["stress_metadata_summary"][rep_name].items():
                assert sm["fold_count"] == 15
                assert 0 <= sm["folds_raw_features_identical_to_clean"] <= 15
                assert 0 <= sm["folds_invariant_required"] <= 15
    assert rob["reference_verification"]["ref_k03"]["clean_primary"] == pytest.approx(0.649927529242, abs=1e-12)
    assert rob["reference_verification"]["ref_k03"]["worst_primary"] == pytest.approx(0.642222758886, abs=1e-12)
    assert rob["reference_verification"]["ref_k03"]["mean_primary"] == pytest.approx(0.647185483631, abs=1e-10)
    assert rob["reference_verification"]["ref_m9_1_w10"]["clean_primary"] == pytest.approx(0.651638516494, abs=1e-12)
    assert rob["reference_verification"]["ref_m9_1_w10"]["worst_primary"] == pytest.approx(0.643065124583, abs=1e-12)
    assert rob["reference_verification"]["ref_m9_1_w10"]["mean_primary"] == pytest.approx(0.648559823415, abs=1e-10)
    pdom = rob["clinical_pseudo_domain_diagnostics"]
    assert pdom["schema_version"] == "m9-2-pseudo-domain-diagnostics-v1"
    assert len(pdom["domain_support"]) == 16
    assert set(pdom["within_domain_oof"]["model_metrics"]) == set(M92_PANEL_IDS)
    assert set(pdom["mean_eligible_within_domain_c_index"]) == set(M92_PANEL_IDS)
    assert "not actual clinical-trial" in " ".join(pdom["limitations"]).lower()
    assert pdom["delta_mean_eligible_within_domain_vs_k03"]["REF_K03"] == 0.0
    # Schedule metadata row changes present and positive removal for some scenarios.
    removed_sums = [v["schedule_rows_removed_total_sum"] for v in sched["stress_metadata_summary"]["compact"].values()]
    assert any(v > 0 for v in removed_sums)


def test_candidate_csv_cross_report_consistency_privacy_and_canonical_serialization() -> None:
    csv_path = REPORTS / "m9_2_candidate_comparison.csv"
    with csv_path.open("r", encoding="utf-8", newline="") as handle:
        reader = csv.DictReader(handle)
        header = list(reader.fieldnames)
        rows = list(reader)
    assert "USUBJID" not in header
    assert len(rows) == 7
    assert [r["candidate_id"] for r in rows] == list(M92_PANEL_IDS)
    cv = _load("m9_2_cv_results.json")
    assess = cv["candidate_assessment"]["candidate_assessments"]
    rob = _load("m9_2_robustness_results.json")
    sched = _load("m9_2_schedule_robustness.json")
    comp = _load("m9_2_complementarity.json")
    paired = _load("m9_2_paired_comparisons.json")
    lookup = {(c["candidate"], c["champion"]): c for c in paired["comparisons"]}
    for row in rows:
        cid = row["candidate_id"]
        assert float(row["clean_primary_mean_outer_fold_c_index"]) == pytest.approx(
            cv["panel_candidates"][cid]["primary_mean_outer_fold_c_index"], abs=1e-11
        )
        assert float(row["clean_delta_vs_ref_k03"]) == pytest.approx(
            assess[cid]["metrics_vs_ref_k03"]["clean_delta_vs_ref_k03"], abs=1e-11
        )
        assert float(row["clean_delta_vs_ref_m9_1_w10"]) == pytest.approx(
            assess[cid]["metrics_vs_ref_m9_1_w10"]["clean_delta_vs_ref_m9_1_w10"], abs=1e-11
        )
        assert float(row["worst_frozen_stress_primary_c_index"]) == pytest.approx(
            rob["panel_candidates"][cid]["worst_stressed_primary_c_index"], abs=1e-11
        )
        assert float(row["mean_frozen_stress_primary_c_index"]) == pytest.approx(
            rob["panel_candidates"][cid]["mean_stressed_primary_c_index"], abs=1e-11
        )
        assert float(row["mean_schedule_stress_primary_c_index"]) == pytest.approx(
            sched["panel_candidates"][cid]["mean_stressed_primary_c_index"], abs=1e-11
        )
        assert float(row["mean_within_fold_spearman_vs_ref_k03"]) == pytest.approx(
            comp["by_candidate_vs_ref_k03"][cid]["primary_rates"]["mean_within_fold_spearman"], abs=1e-5
        )
        assert row["recommended_for_architect_review"].lower() in {"true", "false"}
        assert row["improves_clean_over_m9_1_w10"].lower() in {"true", "false"}
        assert row["route_a_clean_improvement_pass"].lower() == "false"
        assert row["route_b_robustness_improvement_pass"].lower() == "false"
        boot10 = lookup.get((cid, "REF_M9_1_W10"))
        if boot10:
            assert float(row["bootstrap_delta_mean_vs_ref_m9_1_w10"]) == pytest.approx(boot10["bootstrap_delta_mean"], abs=1e-11)
    decision = cv["candidate_assessment"]["decision"]
    assert decision["recommended_candidates"] == []
    assert decision["deployment_promotion_authorized"] is False
    assert decision["m9_3_or_further_search_authorized"] is False
    # Canonical deterministic serialization for all committed JSON reports.
    for name in JSON_REPORTS:
        path = REPORTS / name
        payload = json.loads(path.read_text(encoding="utf-8"))
        canonical = json.dumps(payload, sort_keys=True, indent=2, allow_nan=False) + "\n"
        assert path.read_text(encoding="utf-8") == canonical
        assert path.read_bytes().endswith(b"\n")
    md_text = (REPORTS / "M9_2_variance_reduced_survival_ensemble.md").read_text(encoding="utf-8")
    assert "# M9.2" in md_text
    assert "COMPLETE locally" in md_text
    assert "RETAIN_K03_NO_CANDIDATE_MEETS_PREDECLARED_ROUTE" in md_text
    # Privacy: no USUBJID-keyed records and no actual training patient IDs in committed reports.
    train_ids: set[str] = set()
    with (DATA_ROOT / "train.csv").open("r", encoding="utf-8", newline="") as handle:
        for row in csv.DictReader(handle):
            train_ids.add(str(row["USUBJID"]))
    assert len(train_ids) == 1146
    report_texts = {name: (REPORTS / name).read_text(encoding="utf-8") for name in JSON_REPORTS + (
        "m9_2_candidate_comparison.csv", "M9_2_variance_reduced_survival_ensemble.md",
    )}
    for name, text in report_texts.items():
        assert not re.search(r'"USUBJID"\s*:', text), f"patient-keyed record leaked into {name}"
        tokens = set(re.findall(r"(?<![0-9a-fA-F])[0-9a-f]{16}(?![0-9a-fA-F])", text))
        leaked = sorted(tokens & train_ids)
        assert leaked == [], f"patient identifier leak in {name}: {leaked[:3]}"


def test_runtime_resources_and_feasibility_measurements() -> None:
    rt = _load("m9_2_runtime_resources.json")
    assert rt["schema_version"] == "m9-2-runtime-resources-v1"
    assert rt["milestone"] == "M9.2"
    assert rt["config_sha256"] == "844c92ae7aabe599899f6a97e6dedd5979c8eea4eda36593bf4453a5068212dd"
    scope = rt["execution_scope"]
    assert scope["local_cpu_only"] is True
    assert scope["gpu_execution"] is False
    assert scope["kaggle_execution"] is False
    assert scope["submission_created"] is False
    assert scope["tabicl_retraining"] is False
    assert scope["max_parallel_workers_allowed"] == 3
    assert scope["xgboost_nthread_fixed"] == 2
    assert scope["max_total_compute_threads"] == 6
    assert scope["process_tree_memory_target_gib"] == 10.0
    feas = rt["feasibility_fold_measurement"]
    assert feas["schema_version"] == "m9-2-feasibility-fold-measurement-v1"
    assert feas["feasibility_fold"] == {"repeat_seed": 2027, "outer_fold": 0}
    assert feas["members_refit"] == 49 and feas["members_from_cache"] == 0
    assert feas["fold_execution_wall_seconds"] > 0.0
    assert feas["process_peak_rss_kb_after_fold"] > 0
    assert feas["worker_peak_rss_kb_recorded"] > 0
    assert feas["member_fit_runtime_seconds_sum_recorded"] > 0.0
    assert feas["member_count"] == 49
    full = rt["full_campaign_session"]
    assert full["folds_freshly_fit_this_run"] + full["folds_reused_from_cache_this_run"] == 15
    assert len(full["fold_runtime_records"]) == 15
    assert full["max_worker_peak_rss_kb"] > 0
    assert full["total_member_fit_runtime_seconds_recorded"] > 0.0
    assert full["total_fold_assembly_wall_seconds_recorded"] > 0.0
    assert all(r["member_fit_runtime_seconds_sum_recorded"] > 0.0 for r in full["fold_runtime_records"])
    assert all(r["fold_assembly_wall_seconds_recorded"] > 0.0 for r in full["fold_runtime_records"])
    fresh = rt["measured_fresh_full_campaign_invocation"]
    assert fresh["wall_seconds"] > 0.0
    assert fresh["user_seconds"] > 0.0
    assert fresh["system_seconds"] >= 0.0
    assert fresh["max_rss_kb"] > 0
    assert fresh["workers_used"] == 3
    assert fresh["folds_freshly_fit"] == 14
    assert fresh["folds_reused_from_feasibility"] == 1
    assert fresh["members_refit"] == 14 * 49
    assert fresh["fold_artifacts_completed"] is True
    assert "report-stage" in fresh["note"].lower()
    assert rt["reference_verification"]["protected_artifacts_verified"] is True
    assert rt["reference_verification"]["protected_artifact_count"] == 26
    assert rt["reference_verification"]["stage_a_reference_status"] == "PASS"
    assert rt["reference_verification"]["m9_1_fold_stress_reference_max_abs_diff"] == 0.0
    assert rt["reference_verification"]["m9_1_fold_schedule_reference_max_abs_diff"] == 0.0
    assert rt["candidate_assessment_decision"]["status"] == "RETAIN_K03_NO_CANDIDATE_MEETS_PREDECLARED_ROUTE"

from __future__ import annotations

import csv
import hashlib
import json
import re
from pathlib import Path

import numpy as np
import pytest

from novartis_pfs.m9.config import (
    EXPECTED_FROZEN_SCENARIOS,
    EXPECTED_PANEL_IDS,
    EXPECTED_SCHEDULE_SCENARIOS,
    load_m9_config,
)

REPO_ROOT = Path(__file__).resolve().parents[1]
REPORTS = REPO_ROOT / "reports"
CONFIG_PATH = REPO_ROOT / "configs" / "m9_ensemble_research.json"
DATA_ROOT = REPO_ROOT / "data"

JSON_REPORTS = (
    "m9_component_registry.json",
    "m9_reference_normalization.json",
    "m9_ensemble_cv_results.json",
    "m9_paired_comparisons.json",
    "m9_robustness_results.json",
    "m9_schedule_robustness.json",
    "m9_complementarity.json",
)


def _sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _load(name: str) -> dict:
    return json.loads((REPORTS / name).read_text(encoding="utf-8"))


def test_m9_config_and_required_deliverables_exist() -> None:
    assert CONFIG_PATH.is_file()
    config, config_sha, specs = load_m9_config(CONFIG_PATH)
    assert config_sha == _sha(CONFIG_PATH)
    assert config_sha == "1c78a554e059989dff8b347e7c3f1f2d4dadef93f2552b11383de70b12ce4de4"
    assert config["starting_checkpoint"] == "c305856b63b42f1f4d2a5a3a86435ebebf26d06a"
    assert config["milestone"] == "M9.1"
    assert tuple(specs) == EXPECTED_PANEL_IDS
    for name in JSON_REPORTS + ("m9_candidate_comparison.csv", "M9_1_robust_ensemble_research.md"):
        path = REPORTS / name
        assert path.is_file() and path.stat().st_size > 0
    assert (REPORTS / "m9_runtime_resources.json").is_file()


def test_component_registry_k03_exact_reconstruction_and_foundation_provenance() -> None:
    reg = _load("m9_component_registry.json")
    assert reg["schema_version"] == "m9-component-registry-v1"
    assert reg["milestone"] == "M9.1"
    assert reg["status"] == "PASS"
    assert reg["starting_checkpoint"] == "c305856b63b42f1f4d2a5a3a86435ebebf26d06a"
    assert reg["config_sha256"] == "1c78a554e059989dff8b347e7c3f1f2d4dadef93f2552b11383de70b12ce4de4"
    assert reg["no_model_or_checkpoint_modified"] is True
    assert reg["no_kaggle_execution_or_submission"] is True
    assert reg["confirmation_partition_untouched"] is True
    prot = reg["protected_artifacts_verification"]
    assert prot["status"] == "PASS"
    assert prot["protected_artifact_count"] == 14
    assert prot["raw_csv_file_count"] == 19
    assert prot["all_protected_hashes_unchanged"] is True
    assert prot["submission_csv_absent"] is True
    assert len(prot["raw_csv_sha256"]) == 19

    k03 = reg["k03_reconstruction"]
    assert k03["component_order"] == [
        "component_a_aft_ecog", "component_b_xgbcox_ecog", "component_c_rank_transfer",
    ]
    assert k03["component_m7_ids"] == {
        "component_a_aft_ecog": "REF_K02_AFT_ECOG_CLEAN",
        "component_b_xgbcox_ecog": "M7_XGBCOX_ECOG_CLEAN",
        "component_c_rank_transfer": "M7_RANK_TRANSFER_CLEAN",
    }
    assert k03["equal_weight_per_component"] == pytest.approx(1.0 / 3.0)
    assert k03["no_second_normalization_of_combined_k03_score"] is True
    assert k03["reconstructed_clean_primary_c_index"] == pytest.approx(0.649927529242, abs=1e-12)
    assert k03["same_fold_2027_c_index"] == pytest.approx(0.6565124612100831, abs=1e-12)
    assert k03["worst_stressed_c_index"] == pytest.approx(0.642222758886, abs=1e-12)
    assert k03["worst_stressed_scenario"] == "S05d_longitudinal_absent"
    assert k03["mean_stressed_c_index"] == pytest.approx(0.647185483631, abs=1e-10)
    assert k03["max_clean_fold_c_index_diff_vs_accepted"] <= 1e-12
    assert k03["max_scenario_fold_c_index_diff_vs_accepted"] <= 1e-12
    assert k03["numerical_parity_tolerance"] == 1e-12
    assert k03["checkpoint_files_verified"] == 45
    for comp in k03["component_order"]:
        entries = k03["checkpoint_sha256_by_component"][comp]
        assert len(entries) == 15
        assert len({(e["repeat_seed"], e["outer_fold"]) for e in entries}) == 15
        assert all(len(e["checkpoint_sha256"]) == 64 for e in entries)
    assert len(k03["fold_clean_results"]) == 15
    assert len(k03["scenario_means"]) == 13

    fc = reg["foundation_components"]
    assert fc["status"] == "PASS"
    assert fc["m8a_config_sha256"] == "e50a33654eaffb5632b1069a7d0ba1372e781f38f0ed5f46fb850b21e3d5b57b"
    assert fc["checkpoint_sha256"] == "0db9cb538f114e79026bf08f45f41ad8dd7ad2de2aaca9a5ca8cd3bd9748ae7a"
    assert fc["checkpoint_filename"] == "tabicl-regressor-v2-20260212.ckpt"
    assert fc["device"] == "cpu"
    assert fc["allow_auto_download"] is False
    assert fc["accepted_m8a_fold_artifacts_modified"] is False
    assert fc["accepted_m8a_config_modified"] is False
    assert fc["rmst_horizon_semantics"]["horizons_days"] == [730, 1095]
    assert "never clipped" in fc["rmst_horizon_semantics"]["pseudo_target"]
    assert "-predicted" in fc["rmst_horizon_semantics"]["risk_score"].lower() and "greater progression risk" in fc["rmst_horizon_semantics"]["risk_score"].lower()
    f730 = fc["rmst730"]
    assert f730["fold_count"] == 15 and f730["reused_accepted_folds"] == 15
    assert f730["verified_clean_primary_c_index"] == pytest.approx(0.642490582652651, abs=1e-12)
    assert len(f730["fold_scores"]) == 15
    assert all(len(v) > 0 for v in f730["pseudo_support_by_fold"])
    assert len(f730["pseudo_summary_by_fold"]) == 15
    assert all(v["clipped"] is False and v["horizon_days"] == 730.0 for v in f730["pseudo_summary_by_fold"])
    f1095 = fc["rmst1095"]
    assert f1095["fold_count"] == 15
    assert f1095["reused_accepted_2027_folds"] == 5
    assert f1095["generated_or_reused_supplemental_folds"] == 10
    assert f1095["verified_repeat2027_mean"] == pytest.approx(0.6443580512692221, abs=1e-12)
    assert len(f1095["fold_scores"]) == 15
    assert len(f1095["supplemental_generation"]) == 10
    assert all(
        row["source"] in {"m9_supplemental_extension_generated", "m9_supplemental_extension_reused_cache"}
        for row in f1095["supplemental_generation"]
    )
    assert {row["repeat_seed"] for row in f1095["supplemental_generation"]} == {2028, 2029}
    assert all(v["clipped"] is False and v["horizon_days"] == 1095.0 for v in f1095["pseudo_summary_by_fold"])
    # New 15-fold supplemental extension is distinct and below accepted 730 clean primary in this run.
    assert f1095["m9_supplemental_repeated_cv_primary_c_index"] < f730["verified_clean_primary_c_index"]
    assert len(f1095["repeat_means"]) == 3
    sched = reg["k03_schedule_refit_clean_reproduction"]
    assert sched["all_folds_passed"] is True
    assert sched["tolerance"] == 1e-12
    assert len(sched["fold_records"]) == 15
    assert all(v <= 1e-12 for v in sched["max_clean_prediction_abs_diff_by_component"].values())
    assert all(v <= 1e-12 for v in sched["max_training_reference_prediction_abs_diff_by_component"].values())
    assert sched["deterministic_clean_pipeline_refits_reusing_clean_fitted_state_for_stress"] is True
    assert sched["preprocessing_refit_on_stress"] is False


def test_reference_normalization_completeness_self_target_and_context_checks() -> None:
    norm = _load("m9_reference_normalization.json")
    assert norm["schema_version"] == "m9-reference-normalization-v1"
    assert norm["config_sha256"] == "1c78a554e059989dff8b347e7c3f1f2d4dadef93f2552b11383de70b12ce4de4"
    assert norm["m8a_config_sha256"] == "e50a33654eaffb5632b1069a7d0ba1372e781f38f0ed5f46fb850b21e3d5b57b"
    assert norm["checkpoint_sha256"] == "0db9cb538f114e79026bf08f45f41ad8dd7ad2de2aaca9a5ca8cd3bd9748ae7a"
    assert norm["method"] == "training_only_cross_fitted_inner_validation_empirical_cdf_midrank"
    assert norm["all_checks_passed"] is True
    assert norm["protocol"]["self_target_exposure_prohibited"] is True
    assert norm["protocol"]["outer_validation_or_test_reference_prohibited"] is True
    assert norm["protocol"]["inner_fold_source"] == "frozen M3 inner_folds within each outer-training partition"
    assert "inner-training" in norm["protocol"]["context_size_sensitivity_note"].lower()
    assert set(norm["horizons"]) == {"730", "1095"}
    for hz, block in norm["horizons"].items():
        assert block["candidate_id"] in {
            "TABICL_V2_PSEUDO_RMST730_COMPACT", "TABICL_V2_PSEUDO_RMST1095_COMPACT",
        }
        assert float(block["horizon_days"]) == float(hz)
        assert block["fold_count"] == 15
        assert block["all_folds_reference_size_complete"] is True
        assert block["all_folds_self_target_exposure_prevented"] is True
        assert block["all_folds_outer_validation_excluded_from_reference"] is True
        assert block["all_folds_confirmation_excluded_from_reference"] is True
        assert block["all_folds_numerical_stability_passed"] is True
        assert len(block["folds"]) == 15
        keys = {(f["repeat_seed"], f["outer_fold"]) for f in block["folds"]}
        assert len(keys) == 15
        assert keys == {(seed, fold) for seed in (2027, 2028, 2029) for fold in range(5)}
        for f in block["folds"]:
            assert f["outer_training_reference_size"] >= 770
            assert f["outer_validation_query_count"] >= 190
            assert f["outer_training_reference_size"] + f["outer_validation_query_count"] == 974
            cov = f["prediction_coverage"]
            assert cov["exactly_once_coverage"] is True
            assert cov["reference_patients_collected"] == cov["expected_outer_training_patients"] == f["outer_training_reference_size"]
            assert cov["no_outer_validation_patients"] is True
            assert cov["no_confirmation_patients"] is True
            assert f["self_target_exposure_prevented"] is True
            fi = f["fold_isolation_verification"]["inner_folds"]
            assert len(fi) == 3
            assert all(
                x["inner_train_inner_val_disjoint"] is True
                and x["outer_validation_excluded_from_fit_and_target"] is True
                and x["confirmation_excluded_from_fit_and_target"] is True
                and x["self_target_exposure_excluded"] is True
                and x["fit_ids_count"] > 0
                and x["protected_ids_count"] > 0
                for x in fi
            )
            rd = f["reference_distribution"]
            assert rd["finite"] is True
            assert 0.0 <= rd["exact_tie_fraction_of_reference_entries"] <= 1.0
            assert rd["quantiles"]["q00"] <= rd["quantiles"]["q25"] <= rd["quantiles"]["q50"] <= rd["quantiles"]["q75"] <= rd["quantiles"]["q100"]
            assert len(rd["quantiles"]) == 9
            app = f["normalization_application"]
            assert app["finite"] is True
            assert app["within_0_1"] is True
            assert app["monotonic_nondecreasing"] is True
            assert app["numerical_stability_passed"] is True
            assert 0.0 <= app["normalized_min"] <= app["normalized_max"] <= 1.0
            assert 0 < app["normalized_validation_score_unique_count"] <= app["query_count"]
            assert app["normalized_validation_score_tie_excess_count"] == (
                app["query_count"] - app["normalized_validation_score_unique_count"]
            )
            assert app["normalized_validation_score_tie_excess_fraction"] == pytest.approx(
                app["normalized_validation_score_tie_excess_count"] / app["query_count"], abs=1e-15
            )
            assert 0.0 <= app["normalized_validation_score_tie_excess_fraction"] < 1.0
            assert len(app["raw_validation_score_quantiles"]) == 9
            assert len(app["normalized_validation_score_quantiles"]) == 9
            assert 0.4 < f["context_size_ratio_inner_train_to_outer_train"] < 1.0
            assert f["reference_scores_saved_only_in_ignored_private_artifacts"] is True
        assert 0.0 <= block["normalized_query_tie_excess_fraction_mean"] < 1.0
        assert block["normalized_query_tie_excess_fraction_max"] >= block["normalized_query_tie_excess_fraction_mean"]
        assert 0.0 <= block["reference_exact_tie_fraction_max"] <= 1.0
        assert "stepwise ecdf" in block["normalized_query_ties_note"].lower()
        # Context-size sensitivity is reported and inner training contexts are smaller than outer training contexts.
        assert all(f["inner_training_count_max"] < f["outer_training_reference_size"] for f in block["folds"])


def test_cv_results_locked_panel_fold_alignment_and_metric_conventions() -> None:
    cv = _load("m9_ensemble_cv_results.json")
    assert cv["schema_version"] == "m9-ensemble-cv-results-v1"
    assert cv["status"] == "PASS"
    assert cv["config_sha256"] == "1c78a554e059989dff8b347e7c3f1f2d4dadef93f2552b11383de70b12ce4de4"
    assert cv["scope"]["development_partition_size"] == 974
    assert cv["scope"]["confirmation_partition_size"] == 172
    assert cv["scope"]["confirmation_partition_untouched"] is True
    assert cv["scope"]["outer_fold_count"] == 15
    assert cv["scope"]["locked_panel_size"] == 8
    assert cv["scope"]["no_adaptive_weight_optimization"] is True
    assert cv["scope"]["no_bayesian_weight_search"] is True
    assert cv["scope"]["no_differential_evolution"] is True
    assert cv["scope"]["no_stacking"] is True
    assert cv["scope"]["no_subgroup_specific_weight_optimization"] is True
    assert cv["scope"]["no_public_leaderboard_tuning"] is True
    assert cv["methodology"]["pooled_global_oof_c_index_computed"] is False
    assert "higher prediction = greater progression risk" in cv["methodology"]["metric"]
    assert cv["methodology"]["bootstrap_frequencies_are_not_posterior_probabilities"] is True
    assert cv["methodology"]["statistical_significance_claim_prohibited_when_ci_includes_zero"] is True
    chk = cv["k03_reference_check"]
    assert chk["observed"] == pytest.approx(0.6499275292421289, abs=1e-12)
    assert chk["expected"] == pytest.approx(0.6499275292421289, abs=1e-12)
    assert chk["passed"] is True
    assert set(cv["panel_candidates"]) == set(EXPECTED_PANEL_IDS)
    expected_keys = {(seed, fold) for seed in (2027, 2028, 2029) for fold in range(5)}
    folds_by_candidate = {}
    for cid, block in cv["panel_candidates"].items():
        assert block["fold_count"] == 15 and block["repeat_count"] == 3
        assert block["pooled_global_oof_c_index_computed"] is False
        w = block["weights"]
        assert set(w) == {"K03", "TABICL730", "TABICL1095"}
        assert sum(w.values()) == pytest.approx(1.0)
        assert min(w.values()) >= 0.0
        folds = block["fold_results"]
        assert len(folds) == 15
        keys = {(int(f["repeat_seed"]), int(f["outer_fold"])) for f in folds}
        assert len(keys) == 15 and keys == expected_keys
        folds_by_candidate[cid] = {(int(f["repeat_seed"]), int(f["outer_fold"])): f for f in folds}
        assert len(block["repeat_means"]) == 3
        primary = float(block["primary_mean_outer_fold_c_index"])
        repeat_mean_values = [float(r["mean_outer_fold_c_index"]) for r in block["repeat_means"]]
        assert primary == pytest.approx(float(np.mean(repeat_mean_values)), abs=1e-12)
        assert 0.0 <= primary <= 1.0
        assert len(block["paired_fold_delta_vs_ref_k03"]["per_fold"]) == 15
        if cid != "REF_K03":
            assert block["bootstrap_vs_ref_k03"] is not None
            assert block["bootstrap_vs_ref_k03"]["direction"] == "candidate_minus_champion"
            assert block["bootstrap_vs_ref_k03"]["observed_primary_delta"] == pytest.approx(
                primary - cv["panel_candidates"]["REF_K03"]["primary_mean_outer_fold_c_index"], abs=1e-15
            )
        else:
            assert block["bootstrap_vs_ref_k03"] is None
        assert "individual" in block["individual_component_vs_ensemble_contribution_note"].lower()
    assert cv["panel_candidates"]["REF_K03"]["primary_mean_outer_fold_c_index"] == pytest.approx(0.6499275292421289, abs=1e-12)
    # REF_TABICL730 uses cross-fitted training-reference ECDF-normalized risk; its concordance may differ
    # slightly from raw unnormalized M8A component evidence due deterministic stepwise ECDF ties.
    reg = _load("m9_component_registry.json")
    raw_730_primary = reg["foundation_components"]["rmst730"]["verified_clean_primary_c_index"]
    norm_730_primary = cv["panel_candidates"]["REF_TABICL730"]["primary_mean_outer_fold_c_index"]
    assert abs(norm_730_primary - raw_730_primary) < 0.005
    assert abs(norm_730_primary - float(np.mean([r["mean_outer_fold_c_index"] for r in cv["panel_candidates"]["REF_TABICL730"]["repeat_means"]]))) <= 1e-12
    # Patient/fold alignment: same fold counts/IDs/events/comparable pairs across candidates for each fold.
    for key in expected_keys:
        ref_counts = (
            folds_by_candidate["REF_K03"][key]["n_patients"],
            folds_by_candidate["REF_K03"][key]["events"],
            folds_by_candidate["REF_K03"][key]["censored"],
            folds_by_candidate["REF_K03"][key]["comparable_pairs"],
        )
        assert ref_counts[0] + 0 == folds_by_candidate["REF_K03"][key]["n_patients"]
        for cid in EXPECTED_PANEL_IDS:
            f = folds_by_candidate[cid][key]
            assert (f["n_patients"], f["events"], f["censored"], f["comparable_pairs"]) == ref_counts
    assert cv["normalization_summary"]["all_checks_passed"] is True


def test_paired_bootstrap_and_complementarity_complete_panel() -> None:
    paired = _load("m9_paired_comparisons.json")
    comp = _load("m9_complementarity.json")
    cv = _load("m9_ensemble_cv_results.json")
    assert paired["schema_version"] == "m9-paired-comparisons-v1"
    assert paired["config_sha256"] == "1c78a554e059989dff8b347e7c3f1f2d4dadef93f2552b11383de70b12ce4de4"
    assert paired["primary_reference"] == "REF_K03"
    assert paired["panel_candidates"] == list(EXPECTED_PANEL_IDS)
    bp = paired["bootstrap_protocol"]
    assert bp["bootstrap_replicates"] == 2000
    assert bp["valid_replicates"] == 2000
    assert bp["skipped_degenerate_replicates"] == 0
    assert bp["seed"] == 3201
    assert bp["paired_candidate_champion_resamples"] is True
    assert bp["common_weights_across_models_and_repeats"] is True
    assert bp["within_fold_pair_structure_preserved"] is True
    assert bp["fixed_oof_resampling_not_refitting_or_selection"] is True
    assert len(paired["models_summary"]) == 8
    for cid in EXPECTED_PANEL_IDS:
        observed = cv["panel_candidates"][cid]["primary_mean_outer_fold_c_index"]
        ms = paired["models_summary"][cid]
        assert ms["observed_primary_mean_outer_fold_c_index"] == pytest.approx(observed, abs=1e-15)
        assert ms["bootstrap_primary_ci_95_low"] <= ms["bootstrap_primary_ci_95_high"]
    expected_primary_pairs = [(cid, "REF_K03") for cid in EXPECTED_PANEL_IDS if cid != "REF_K03"]
    comparisons = {(c["candidate"], c["champion"]): c for c in paired["comparisons"]}
    assert len(paired["comparisons"]) == 8  # 7 vs K03 + 1 supplementary horizon contrast
    for pair in expected_primary_pairs:
        assert pair in comparisons
        c = comparisons[pair]
        assert c["direction"] == "candidate_minus_champion"
        assert c["bootstrap_delta_ci_95_low"] <= c["bootstrap_delta_ci_95_high"]
        assert 0.0 <= c["bootstrap_probability_delta_gt_zero"] <= 1.0
        assert c["observed_primary_delta"] == pytest.approx(
            cv["panel_candidates"][pair[0]]["primary_mean_outer_fold_c_index"] - cv["panel_candidates"]["REF_K03"]["primary_mean_outer_fold_c_index"],
            abs=1e-15,
        )
    assert ("REF_TABICL1095", "REF_TABICL730") in comparisons
    assert "not posterior probabilities" in " ".join(paired["limitations"]).lower()
    assert len(paired["paired_fold_deltas"]) == 8
    for cid in EXPECTED_PANEL_IDS:
        assert cid in paired["paired_fold_deltas_vs_ref_k03"]
        d = paired["paired_fold_deltas_vs_ref_k03"][cid]
        assert d["fold_count"] == 15
        assert d["fold_wins"] + d["fold_losses"] + d["fold_ties"] == 15
    assert "paired_fold_deltas_vs_ref_k03" in paired

    assert comp["schema_version"] == "m9-complementarity-v1"
    assert comp["config_sha256"] == paired["config_sha256"]
    assert comp["primary_reference"] == "REF_K03"
    assert comp["scope"]["within_fold_metrics_only"] is True
    assert comp["scope"]["no_pooled_global_oof_c_index"] is True
    assert comp["scope"]["repeated_folds_dependent"] is True
    assert set(comp["by_candidate"]) == set(EXPECTED_PANEL_IDS)
    ref_block = comp["by_candidate"]["REF_K03"]
    for fd in ref_block["fold_details"]:
        assert fd["within_fold_spearman_with_k03"] == pytest.approx(1.0, abs=1e-12)
        assert fd["pair_ranking_disagreement_count"] == 0
        assert fd["concordant_pairs_recovered_equivalent"] == 0.0
        assert fd["concordant_pairs_lost_equivalent"] == 0.0
        assert fd["net_concordance_change_equivalent_pairs"] == 0.0
        assert fd["candidate_c_index_comparable_pairs"] == pytest.approx(fd["reference_c_index_comparable_pairs"], abs=1e-15)
    for cid in EXPECTED_PANEL_IDS:
        block = comp["by_candidate"][cid]
        assert block["fold_count"] == 15
        assert len(block["fold_details"]) == 15
        for fd in block["fold_details"]:
            assert fd["total_comparable_pairs"] > 0
            assert 0.0 <= fd["candidate_c_index_comparable_pairs"] <= 1.0
            assert 0.0 <= fd["reference_c_index_comparable_pairs"] <= 1.0
            assert 0.0 <= fd["pair_ranking_disagreement_fraction"] <= 1.0
            assert fd["concordant_pairs_recovered_equivalent"] >= 0.0
            assert fd["concordant_pairs_lost_equivalent"] >= 0.0
            assert fd["net_concordance_change_equivalent_pairs"] == pytest.approx(
                fd["concordant_pairs_recovered_equivalent"] - fd["concordant_pairs_lost_equivalent"], abs=1e-12
            )
            assert fd["net_concordance_change_equivalent_pairs"] == pytest.approx(
                fd["candidate_concordant_equivalent_pairs"] - fd["reference_concordant_equivalent_pairs"], abs=1e-12
            )
            assert fd["net_concordance_change_equivalent_pairs"] == pytest.approx(
                fd["total_comparable_pairs"] * (
                    fd["candidate_c_index_comparable_pairs"] - fd["reference_c_index_comparable_pairs"]
                ), abs=1e-9,
            )
            if fd["within_fold_spearman_with_k03"] is not None:
                assert -1.0 <= fd["within_fold_spearman_with_k03"] <= 1.0
        assert abs(block["primary_rates"]["primary_mean_candidate_c_index_comparable_pairs"] - cv["panel_candidates"][cid]["primary_mean_outer_fold_c_index"]) <= 1e-12
        totals = block["totals_across_15_fold_evaluations_descriptive"]
        assert totals["net_concordance_change_equivalent_pairs"] == pytest.approx(
            totals["concordant_pairs_recovered_equivalent"] - totals["concordant_pairs_lost_equivalent"], abs=1e-9
        )
    assert "component_vs_ensemble_note" in comp and "REF_TABICL730" in comp["component_vs_ensemble_note"]
    assert "clinical_pseudo_domain_diagnostics" in comp


def test_robustness_and_schedule_reports_guardrails_and_reference_parity() -> None:
    rob = _load("m9_robustness_results.json")
    sched = _load("m9_schedule_robustness.json")
    cv = _load("m9_ensemble_cv_results.json")
    assert rob["schema_version"] == "m9-robustness-results-v1"
    assert rob["status"] == "PASS"
    assert rob["config_sha256"] == cv["config_sha256"]
    assert rob["scope"]["frozen_scenario_count"] == 13
    assert rob["scope"]["frozen_scenarios"] == list(EXPECTED_FROZEN_SCENARIOS)
    assert rob["scope"]["frozen_fold_evaluations_per_model"] == 195
    assert rob["scope"]["development_partition_only"] is True
    assert rob["scope"]["confirmation_partition_untouched"] is True
    assert rob["scope"]["stress_applied_to_validation_features_only"] is True
    assert rob["scope"]["outcomes_unchanged"] is True
    assert rob["scope"]["training_normalization_references_unchanged"] is True
    assert rob["scope"]["fitted_preprocessing_unchanged"] is True
    assert rob["scope"]["ensemble_weights_unchanged"] is True
    assert rob["scope"]["k03_scenario_predictions_reconstructed_on_identical_folds"] is True
    rv = rob["reference_verification"]
    assert rv["k03_scenario_fold_max_abs_diff_vs_accepted"] <= 1e-12
    assert rv["k03_scenario_primary_max_abs_diff_vs_accepted"] <= 1e-12
    assert rv["k03_scenario_repeat_mean_max_abs_diff_vs_accepted"] <= 1e-12
    assert rv["k03_clean_primary_c_index"] == pytest.approx(0.649927529242, abs=1e-12)
    assert rv["k03_worst_stressed_primary_c_index"] == pytest.approx(0.642222758886, abs=1e-12)
    assert rv["k03_mean_stressed_primary_c_index"] == pytest.approx(0.647185483631, abs=1e-10)
    assert rv["tabicl730_verification_uses_raw_unormalized_risk"] is True
    tol = rv["tabicl730_raw_stress_scalar_reproduction_tolerance"]
    assert 0.0 < tol <= 1e-3
    assert rv["tabicl730_scenario_primary_max_abs_diff_vs_accepted_m8a"] <= tol
    assert rv["tabicl730_scenario_repeat_mean_max_abs_diff_vs_accepted_m8a"] <= tol
    assert rv["tabicl730_raw_stress_scalar_reproduction_passed"] is True
    assert "aggregate metrics only" in rv["tabicl730_raw_stress_scalar_reproduction_note"]
    assert "stepwise ties" in rv["tabicl730_raw_risk_normalization_tie_note"]
    assert rv["tabicl1095_m8a_robustness_available"] is False
    assert rv["all_checks_passed"] is True
    for hz in ("730", "1095"):
        meta = rv["tabicl_stress_metadata_checks"][hz]
        assert meta["fold_count"] == 15
        assert meta["all_passed"] is True
        assert meta["invariant_violations"] == 0
        assert meta["robustness_guardrail_checks"] == 13 * 15
        assert meta["schedule_guardrail_checks"] == 7 * 15
        assert meta["clean_refit_max_abs_diff_max"] <= meta["clean_refit_tolerance"]
    assert set(rob["panel_candidates"]) == set(EXPECTED_PANEL_IDS)
    for cid in EXPECTED_PANEL_IDS:
        block = rob["panel_candidates"][cid]
        assert block["scenario_count"] == 13
        assert set(block["scenarios"]) == set(EXPECTED_FROZEN_SCENARIOS)
        assert block["clean_primary_mean_outer_fold_c_index"] == pytest.approx(
            cv["panel_candidates"][cid]["primary_mean_outer_fold_c_index"], abs=1e-15
        )
        scen_primaries = []
        for sid, sdata in block["scenarios"].items():
            assert sdata["fold_count"] == 15
            assert len(sdata["fold_results"]) == 15
            assert sdata["primary_mean_outer_fold_c_index"] == pytest.approx(
                float(np.mean([float(r["mean_outer_fold_c_index"]) for r in sdata["repeat_means"]])), abs=1e-12
            )
            scen_primaries.append(float(sdata["primary_mean_outer_fold_c_index"]))
            paired = sdata["paired_fold_delta_vs_k03"]
            assert paired["fold_count"] == 15
            assert paired["primary_paired_delta"] == pytest.approx(
                sdata["delta_vs_k03_same_scenario_primary"], abs=1e-12
            )
        assert block["worst_stressed_primary_c_index"] == pytest.approx(min(scen_primaries), abs=1e-12)
        assert block["mean_stressed_primary_c_index"] == pytest.approx(float(np.mean(scen_primaries)), abs=1e-12)
        assert block["worst_stress_scenario"] == min(
            block["scenarios"], key=lambda s: (block["scenarios"][s]["primary_mean_outer_fold_c_index"], s)
        )
        assert block["worst_stressed_delta_vs_k03"] == pytest.approx(
            block["worst_stressed_primary_c_index"] - rob["panel_candidates"]["REF_K03"]["worst_stressed_primary_c_index"], abs=1e-12
        )
        assert block["mean_stressed_delta_vs_k03"] == pytest.approx(
            block["mean_stressed_primary_c_index"] - rob["panel_candidates"]["REF_K03"]["mean_stressed_primary_c_index"], abs=1e-12
        )
    assert rob["panel_candidates"]["REF_K03"]["worst_stressed_primary_c_index"] == pytest.approx(0.642222758886, abs=1e-12)
    assert rob["panel_candidates"]["REF_K03"]["mean_stressed_primary_c_index"] == pytest.approx(0.647185483631, abs=1e-10)
    pdom = rob["clinical_pseudo_domain_diagnostics"]
    assert len(pdom["domain_support"]) == 16
    assert set(pdom["within_domain_oof"]["model_metrics"]) == set(EXPECTED_PANEL_IDS)
    assert set(pdom["mean_eligible_within_domain_c_index"]) == set(EXPECTED_PANEL_IDS)
    assert "not actual clinical-trial" in " ".join(pdom["limitations"]).lower()

    assert sched["schema_version"] == "m9-schedule-robustness-v1"
    assert sched["status"] == "PASS"
    assert sched["config_sha256"] == cv["config_sha256"]
    assert sched["scope"]["schedule_scenario_count"] == 7
    assert sched["scope"]["schedule_scenarios"] == list(EXPECTED_SCHEDULE_SCENARIOS)
    assert sched["scope"]["schedule_version"] == "m8c4-schedule-stress-v1"
    assert sched["scope"]["hypothetical_selection_or_removal_of_existing_observations_only"] is True
    assert sched["scope"]["no_observation_time_shifted"] is True
    assert sched["scope"]["no_measurement_invented"] is True
    assert sched["scope"]["outcomes_unchanged"] is True
    assert sched["scope"]["training_normalization_references_unchanged"] is True
    assert sched["scope"]["fitted_preprocessing_unchanged"] is True
    assert sched["scope"]["ensemble_weights_unchanged"] is True
    assert sched["scope"]["stress_only_validation_features"] is True
    assert sched["scope"]["preprocessing_refit_on_stress"] is False
    cr = sched["clean_pipeline_reproduction"]
    assert cr["verified_before_schedule_stress"] is True
    assert cr["max_abs_panel_clean_prediction_diff_vs_clean_cv"] <= 1e-7
    assert set(cr["per_candidate_max_abs_panel_clean_prediction_diff"]) == set(EXPECTED_PANEL_IDS)
    assert set(sched["transform_metadata_summary"]) == set(EXPECTED_SCHEDULE_SCENARIOS)
    for sid, tm in sched["transform_metadata_summary"].items():
        assert tm["fold_count"] == 15
        assert tm["all_folds_outcomes_unchanged"] is True
        assert tm["all_folds_clean_fitted_pipeline_reused"] is True
        assert tm["all_folds_preprocessing_refit_on_stress"] is False
    assert set(sched["panel_candidates"]) == set(EXPECTED_PANEL_IDS)
    for cid in EXPECTED_PANEL_IDS:
        block = sched["panel_candidates"][cid]
        assert block["scenario_count"] == 7
        assert set(block["scenarios"]) == set(EXPECTED_SCHEDULE_SCENARIOS)
        assert block["clean_primary_mean_outer_fold_c_index"] == pytest.approx(
            cv["panel_candidates"][cid]["primary_mean_outer_fold_c_index"], abs=1e-15
        )
        primaries = []
        for sid, sdata in block["scenarios"].items():
            assert len(sdata["fold_results"]) == 15
            primaries.append(float(sdata["primary_mean_outer_fold_c_index"]))
            assert sdata["delta_vs_k03_same_scenario_primary"] == pytest.approx(
                sdata["paired_fold_delta_vs_k03"]["primary_paired_delta"], abs=1e-12
            )
        assert block["worst_schedule_stressed_primary_c_index"] == pytest.approx(min(primaries), abs=1e-12)
        assert block["mean_schedule_stressed_primary_c_index"] == pytest.approx(float(np.mean(primaries)), abs=1e-12)
        assert block["mean_schedule_delta_vs_k03"] == pytest.approx(
            block["mean_schedule_stressed_primary_c_index"] - sched["panel_candidates"]["REF_K03"]["mean_schedule_stressed_primary_c_index"], abs=1e-12
        )


def test_candidate_csv_cross_report_consistency_and_privacy() -> None:
    csv_path = REPORTS / "m9_candidate_comparison.csv"
    with csv_path.open("r", encoding="utf-8", newline="") as handle:
        rows = list(csv.DictReader(handle))
    assert len(rows) == 8
    assert [r["candidate_id"] for r in rows] == list(EXPECTED_PANEL_IDS)
    cv = _load("m9_ensemble_cv_results.json")
    assess = cv["candidate_assessment"]["candidate_assessments"]
    rob = _load("m9_robustness_results.json")
    sched = _load("m9_schedule_robustness.json")
    comp = _load("m9_complementarity.json")
    for row in rows:
        cid = row["candidate_id"]
        assert float(row["clean_primary_mean_outer_fold_c_index"]) == pytest.approx(
            cv["panel_candidates"][cid]["primary_mean_outer_fold_c_index"], abs=1e-11
        )
        assert float(row["clean_delta_vs_ref_k03"]) == pytest.approx(assess[cid]["metrics"]["clean_delta_vs_k03"], abs=1e-11)
        assert float(row["worst_frozen_stress_primary_c_index"]) == pytest.approx(
            rob["panel_candidates"][cid]["worst_stressed_primary_c_index"], abs=1e-11
        )
        assert float(row["mean_frozen_stress_primary_c_index"]) == pytest.approx(
            rob["panel_candidates"][cid]["mean_stressed_primary_c_index"], abs=1e-11
        )
        assert float(row["mean_schedule_stress_primary_c_index"]) == pytest.approx(
            sched["panel_candidates"][cid]["mean_schedule_stressed_primary_c_index"], abs=1e-11
        )
        assert float(row["mean_within_fold_spearman_vs_ref_k03"]) == pytest.approx(
            comp["by_candidate"][cid]["primary_rates"]["mean_within_fold_spearman"], abs=1e-5
        )
        assert row["recommended_for_architect_review"].lower() in {"true", "false"}
        assert row["route_a_clean_improvement_pass"].lower() in {"true", "false"}
        assert row["route_b_robustness_improvement_pass"].lower() in {"true", "false"}
    decision = cv["candidate_assessment"]["decision"]
    recommended = decision["recommended_candidates"]
    assert all(cid.startswith("M9_") for cid in recommended)
    assert decision["deployment_promotion_authorized"] is False
    assert decision["m9_2_or_further_search_authorized"] is False
    # Deterministic evidence serialization: canonical sorted JSON plus trailing newline.
    for name in JSON_REPORTS:
        path = REPORTS / name
        payload = json.loads(path.read_text(encoding="utf-8"))
        canonical = json.dumps(payload, sort_keys=True, indent=2, allow_nan=False) + "\n"
        assert path.read_text(encoding="utf-8") == canonical
        assert path.read_bytes().endswith(b"\n")
    md_text = (REPORTS / "M9_1_robust_ensemble_research.md").read_text(encoding="utf-8")
    assert "# M9.1" in md_text
    assert "COMPLETE locally" in md_text
    # Privacy: no USUBJID labels or 16-character lowercase hex patient IDs in committed M9 reports.
    report_texts = {name: (REPORTS / name).read_text(encoding="utf-8") for name in JSON_REPORTS + (
        "m9_candidate_comparison.csv", "M9_1_robust_ensemble_research.md", "m9_runtime_resources.json",
    )}
    train_ids: set[str] = set()
    with (DATA_ROOT / "train.csv").open("r", encoding="utf-8", newline="") as handle:
        reader = csv.DictReader(handle)
        for row in reader:
            train_ids.add(str(row["USUBJID"]))
    assert len(train_ids) == 1146
    with csv_path.open("r", encoding="utf-8", newline="") as handle:
        csv_header = next(csv.reader(handle))
    assert "USUBJID" not in csv_header
    for name, text in report_texts.items():
        assert not re.search(r'"USUBJID"\s*:', text), f"patient-keyed record leaked into {name}"
        tokens = set(re.findall(r"(?<![0-9a-fA-F])[0-9a-f]{16}(?![0-9a-fA-F])", text))
        leaked = sorted(tokens & train_ids)
        assert leaked == [], f"patient identifier leak in {name}: {leaked[:3]}"
    assert "no Kaggle" in md_text.lower() or "no kaggle" in md_text.lower()

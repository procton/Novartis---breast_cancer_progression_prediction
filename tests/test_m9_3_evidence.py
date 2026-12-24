from __future__ import annotations

import csv
import hashlib
import json
import re
from pathlib import Path

import numpy as np
import pytest

from novartis_pfs.m9_3.config import M93_CPU_CANDIDATE_IDS, M93_PANEL_IDS, M93_REFERENCE_IDS, load_m9_3_config

REPO_ROOT = Path(__file__).resolve().parents[1]
REPORTS = REPO_ROOT / "reports"
CONFIG_PATH = REPO_ROOT / "configs" / "m9_3_complementary_survival.json"
DATA_ROOT = REPO_ROOT / "data"
JSON_REPORTS = (
    "m9_3_adapter_verification.json",
    "m9_3_cv_results.json",
    "m9_3_paired_comparisons.json",
    "m9_3_complementarity.json",
    "m9_3_robustness_results.json",
    "m9_3_schedule_robustness.json",
    "m9_3_runtime_resources.json",
)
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
ENSEMBLE_IDS = [f"M9_3_A15_{c}" for c in M93_CPU_CANDIDATE_IDS] + [f"M9_3_B15_{c}" for c in M93_CPU_CANDIDATE_IDS]


def _sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _load(name: str) -> dict:
    return json.loads((REPORTS / name).read_text(encoding="utf-8"))


def test_m9_3_config_deliverables_and_contract_locked() -> None:
    assert CONFIG_PATH.is_file()
    config, sha, specs = load_m9_3_config(CONFIG_PATH)
    assert sha == _sha(CONFIG_PATH)
    assert sha == "03f58d538fb8d66907ee5dfcfcb8cd0b132faf4eceb8c79649495acf18958ef0"
    assert config["starting_checkpoint"] == "940694739d7cc495bb5a2366130e4218f4bbe4b3"
    assert config["milestone"] == "M9.3"
    assert tuple(specs) == M93_PANEL_IDS
    assert len(specs) == 26
    for name in (
        "m9_3_adapter_verification.json", "m9_3_cv_results.json", "m9_3_paired_comparisons.json",
        "m9_3_complementarity.json", "m9_3_robustness_results.json",
        "m9_3_schedule_robustness.json", "m9_3_candidate_comparison.csv",
        "m9_3_runtime_resources.json", "M9_3_complementary_survival_models.md",
    ):
        p = REPORTS / name
        assert p.is_file() and p.stat().st_size > 0
    assert not (REPO_ROOT / "submission.csv").exists()
    assert sorted(p.name for p in (REPO_ROOT / "notebooks" / "research").glob("*.ipynb")) == [
        "m8b_gpu_foundation_screening.ipynb", "m8b_gpu_preflight.ipynb",
        "m8b_gpu_stage_c_validation.ipynb", "m8b_gpu_stage_d_robustness.ipynb",
    ]


def test_adapter_environment_smoke_target_semantics_and_reference_verification() -> None:
    av = _load("m9_3_adapter_verification.json")
    assert av["schema_version"] == "m9-3-adapter-verification-v1"
    assert av["status"] == "PASS"
    assert av["config_sha256"] == "03f58d538fb8d66907ee5dfcfcb8cd0b132faf4eceb8c79649495acf18958ef0"
    ref = av["m8b_cpu_reference"]
    assert ref["config_path"] == "configs/m8b_gpu_research.json"
    assert ref["current_m8b_config_sha256"] == _sha(REPO_ROOT / "configs/m8b_gpu_research.json")
    assert ref["accepted_smoke_report_sha256"] == _sha(REPORTS / "m8b_cpu_adapter_smoke.json")
    assert ref["accepted_smoke_report_recorded_config_sha256"] == "c35c425ba8fc22a5b33413b071d41c4c152c2ebe5d0a3611e34dfcfc3193a9ef"
    assert "earlier" in ref["config_hash_provenance_note"].lower()
    assert ref["candidate_entries_exact_match_current_m8b_config"] is True
    assert ref["main_accepted_environment_unchanged"] is True
    env = av["environment"]
    assert env["isolated_python_version"] == "3.12.12"
    assert env["isolated_packages"]["catboost"] == "1.2.10"
    assert env["isolated_packages"]["scikit-learn"] == "1.9.1"
    assert env["isolated_packages"]["scikit-survival"] == "0.28.0"
    assert env["isolated_packages"]["numpy"] == "2.5.5"
    assert env["isolated_packages"]["pandas"] == "2.3.3"
    assert env["isolated_packages"]["scipy"] == "1.18.1"
    assert env["environment_matches_accepted_smoke_provenance"] is True
    assert env["main_environment_modified_by_m9_3"] is False
    smoke = av["fresh_synthetic_smoke"]
    assert smoke["synthetic_only"] is True and smoke["contains_real_patient_data"] is False
    assert smoke["all_candidates_pass"] is True
    assert smoke["event_count"] > 0 and smoke["censored_count"] > 0
    assert smoke["time_min"] > 0.0
    assert smoke["max_abs_correlation_diff_vs_accepted_smoke"] <= 1e-12
    cv = _load("m9_3_cv_results.json")
    cand_ver = av["candidate_verification"]
    assert set(cand_ver) == set(M93_CPU_CANDIDATE_IDS)
    for cid in M93_CPU_CANDIDATE_IDS:
        c = cand_ver[cid]
        assert c["status"] == "PASS"
        assert c["finite"] is True and c["risk_direction_positive"] is True
        assert c["fresh_synthetic_risk_direction_correlation"] > 0.5
        assert c["accepted_smoke_correlation_abs_diff"] <= 1e-12
        assert c["all_target_semantics_checks_passed"] is True
        assert all(bool(v) for v in c["target_semantics_checks"].values())
        meta = c["adapter_metadata"]
        if c["model_kind"] == "catboost_cox":
            assert meta["loss_function"] == "Cox"
            assert meta["label_semantics"] == "positive time for observed event, negative time for right-censored"
            assert "higher = greater risk" in meta["native_output"]
        elif c["model_kind"] == "catboost_survival_aft":
            assert meta["loss_function"].startswith("SurvivalAft:")
            assert "lower=landmark-relative time" in meta["label_semantics"]
            assert "upper=time for observed event and -1 for right-censoring" in meta["label_semantics"]
            assert "negative predicted survival time" in meta["native_output"]
            assert meta["risk_conversion"] == "catboost_survival_aft_negative_predicted_time"
        else:
            assert "structured event/time" in meta["structured_target"]
            assert "higher = greater risk" in meta["native_output"]
            assert meta["risk_conversion"] == "sksurv_native_risk_score_higher_is_higher_risk"
    ts = av["target_semantics_summary"]
    assert ts["all_censored_times_preserved_without_imputation"] is True
    assert ts["all_risk_scores_finite"] is True
    assert ts["all_risk_directions_verified_positive"] is True
    sa = cv["reference_verification"]["stage_a_reference_verification"]
    assert sa["status"] == "PASS"
    assert sa["m9_2_fold_artifacts_verified"] == 15
    assert sa["max_array_reconstruction_diff"] == 0.0
    assert sa["max_fold_score_diff_vs_m9_2_verified_artifacts"] == 0.0
    assert sa["tolerance"] == 1e-12
    assert all(bool(v) for v in sa["expected_value_checks"].values())
    rs = sa["reference_summaries"]
    assert rs["K03"]["clean_primary_mean_outer_fold_c_index"] == pytest.approx(0.649927529242, abs=1e-12)
    assert rs["K03"]["worst_frozen_primary_c_index"] == pytest.approx(0.642222758886, abs=1e-12)
    assert rs["K03"]["worst_frozen_scenario"] == "S05d_longitudinal_absent"
    assert rs["K03"]["mean_frozen_primary_c_index"] == pytest.approx(0.647185483631, abs=1e-10)
    assert rs["M9_1_W10"]["clean_primary_mean_outer_fold_c_index"] == pytest.approx(0.651638516494, abs=1e-12)
    assert rs["M9_1_W10"]["worst_frozen_primary_c_index"] == pytest.approx(0.643065124583, abs=1e-12)
    assert rs["M9_1_W10"]["mean_frozen_primary_c_index"] == pytest.approx(0.648559823415, abs=1e-10)
    assert rs["T730"]["clean_primary_mean_outer_fold_c_index"] == pytest.approx(0.642519950438, abs=1e-12)


def test_cv_26_rows_native_components_ensembles_and_assessment() -> None:
    cv = _load("m9_3_cv_results.json")
    assert cv["schema_version"] == "m9-3-cv-results-v1"
    assert cv["status"] == "PASS"
    assert cv["config_sha256"] == "03f58d538fb8d66907ee5dfcfcb8cd0b132faf4eceb8c79649495acf18958ef0"
    assert cv["scope"]["development_partition_size"] == 974
    assert cv["scope"]["confirmation_partition_size"] == 172
    assert cv["scope"]["confirmation_partition_untouched"] is True
    assert cv["scope"]["outer_fold_count"] == 15
    assert cv["scope"]["locked_panel_size"] == 26
    assert cv["scope"]["standalone_component_rows"] == 8
    assert cv["scope"]["complementary_ensemble_candidate_rows"] == 16
    assert cv["scope"]["reference_rows"] == 2
    assert cv["methodology"]["pooled_global_oof_c_index_computed"] is False
    assert cv["methodology"]["bootstrap_frequencies_are_not_posterior_probabilities"] is True
    assert "accumulated" in cv["methodology"]["repeated_fold_dependence_and_model_selection_uncertainty_note"].lower()
    nv = cv["normalization_and_preprocessing_verification"]
    assert nv["all_candidates_all_checks_passed"] is True
    assert set(nv["candidate_verification"]) == set(M93_CPU_CANDIDATE_IDS)
    for cid in M93_CPU_CANDIDATE_IDS:
        b = nv["candidate_verification"][cid]
        assert b["fold_count"] == 15
        assert b["reference_size_min"] >= 770 and b["reference_size_max"] <= 790
        assert b["reference_size_equals_outer_training_count_all_folds"] is True
        assert b["fitted_exclusively_on_outer_training_partition_predictions_all_folds"] is True
        assert b["frozen_reference_reused_for_clean_and_all_20_stress_scenarios_all_folds"] is True
        assert b["preprocessing_fit_on_complete_authorized_outer_training_partition_all_folds"] is True
        assert b["acquisition_restricted_preprocessing_all_folds"] is True
        assert 0.0 <= b["normalized_min"] <= b["normalized_max"] <= 1.0
        assert b["normalized_values_within_0_1_all_folds"] is True
    assert set(cv["panel_candidates"]) == set(M93_PANEL_IDS)
    keys_expected = {(s, f) for s in (2027, 2028, 2029) for f in range(5)}
    fold_maps = {}
    for cid in M93_PANEL_IDS:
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
    for key in keys_expected:
        ref = fold_maps["REF_K03"][key]
        counts = (ref["n_patients"], ref["events"], ref["censored"], ref["comparable_pairs"])
        for cid in M93_PANEL_IDS:
            f = fold_maps[cid][key]
            assert (f["n_patients"], f["events"], f["censored"], f["comparable_pairs"]) == counts
    assert cv["panel_candidates"]["REF_K03"]["primary_mean_outer_fold_c_index"] == pytest.approx(0.649927529242, abs=1e-12)
    assert cv["panel_candidates"]["REF_M9_1_W10"]["primary_mean_outer_fold_c_index"] == pytest.approx(0.651638516494, abs=1e-12)
    # Standalone native candidates are distinct rows and materially weaker/near K03; ensembles are fixed variants.
    assert cv["panel_candidates"]["CPU_CATBOOST_AFT_COMPACT"]["primary_mean_outer_fold_c_index"] == pytest.approx(0.643687989, abs=1e-9)
    assert cv["panel_candidates"]["M9_3_A15_CPU_CATBOOST_COX_COMPACT"]["primary_mean_outer_fold_c_index"] == pytest.approx(0.651007432, abs=1e-9)
    assert cv["panel_candidates"]["M9_3_B15_CPU_CATBOOST_COX_COMPACT"]["primary_mean_outer_fold_c_index"] == pytest.approx(0.651883333, abs=1e-9)
    assert fold_maps["M9_3_B15_CPU_CATBOOST_COX_COMPACT"][(2027, 0)]["n_patients"] == fold_maps["REF_K03"][(2027, 0)]["n_patients"]
    assess = cv["candidate_assessment"]
    assert assess["schema_version"] == "m9-3-candidate-assessment-v1"
    assert assess["recommended_candidates_for_architect_review"] == []
    decision = assess["decision"]
    assert decision["status"] == "RETAIN_K03_NO_CANDIDATE_MEETS_PREDECLARED_ROUTE"
    assert decision["retain_k03"] is True
    assert decision["deployment_promotion_authorized"] is False
    assert decision["m10_or_confirmation_authorized"] is False
    assert decision["complementary_branch_closed"] is True
    assert decision["m9_1_thresholds_unchanged"] is True
    assert "negative result" in decision["interpretation"].lower()
    assert "full-data refit" in decision["interpretation"].lower()
    assert set(assess["candidate_assessments"]) == set(M93_PANEL_IDS)
    for cid in M93_PANEL_IDS:
        row = assess["candidate_assessments"][cid]
        if cid in M93_REFERENCE_IDS:
            assert row["is_reference"] is True and row["screening_eligible"] is False and row["recommended_for_architect_review"] is False
        else:
            assert row["is_reference"] is False and row["screening_eligible"] is True
            assert row["route_assessment_vs_k03"]["route_a_clean_improvement"] is False
            assert row["route_assessment_vs_k03"]["route_b_robustness_improvement"] is False
            assert row["recommended_for_architect_review"] is False
        if cid.startswith("CPU_"):
            assert row["is_standalone_native_component"] is True
            assert row["is_complementary_ensemble_candidate"] is False
            assert row["matched_ensemble_minus_standalone"] is None
        if cid.startswith("M9_3_A15_") or cid.startswith("M9_3_B15_"):
            assert row["is_complementary_ensemble_candidate"] is True
            assert row["is_standalone_native_component"] is False
            assert row["matched_ensemble_minus_standalone"] is not None
            assert row["standalone_component_id"] in M93_CPU_CANDIDATE_IDS


def test_paired_bootstrap_complementarity_and_scenario_tables() -> None:
    paired = _load("m9_3_paired_comparisons.json")
    comp = _load("m9_3_complementarity.json")
    cv = _load("m9_3_cv_results.json")
    assert paired["schema_version"] == "m9-3-paired-comparisons-v1"
    assert paired["config_sha256"] == cv["config_sha256"]
    bp = paired["bootstrap_protocol"]
    assert bp["bootstrap_replicates"] == 2000 and bp["valid_replicates"] == 2000
    assert bp["skipped_degenerate_replicates"] == 0 and bp["seed"] == 3201
    assert bp["paired_candidate_champion_resamples"] is True
    assert bp["common_weights_across_models_and_repeats"] is True
    assert bp["within_fold_pair_structure_preserved"] is True
    assert bp["fixed_oof_resampling_not_refitting_or_selection"] is True
    assert len(paired["models_summary"]) == 26
    cats = paired["comparison_categories"]
    assert len(cats["panel_vs_ref_k03"]) == 25
    assert len(cats["panel_vs_ref_m9_1_w10"]) == 25
    assert len(cats["ensemble_minus_standalone"]) == 16
    assert len(paired["comparisons"]) == 66
    lookup = {(c["candidate"], c["champion"]): c for c in paired["comparisons"]}
    for c in paired["comparisons"]:
        assert c["bootstrap_delta_ci_95_low"] <= c["bootstrap_delta_ci_95_high"]
        assert 0.0 <= c["bootstrap_probability_delta_gt_zero"] <= 1.0
        assert c["category"] in cats
        cid = c["candidate"]
        if cid in M93_PANEL_IDS:
            if c["champion"] == "REF_K03":
                assert c["observed_primary_delta"] == pytest.approx(
                    cv["panel_candidates"][cid]["primary_mean_outer_fold_c_index"] - cv["panel_candidates"]["REF_K03"]["primary_mean_outer_fold_c_index"], abs=1e-15
                )
            if c["champion"] == "REF_M9_1_W10":
                assert c["observed_primary_delta"] == pytest.approx(
                    cv["panel_candidates"][cid]["primary_mean_outer_fold_c_index"] - cv["panel_candidates"]["REF_M9_1_W10"]["primary_mean_outer_fold_c_index"], abs=1e-15
                )
    for ens, standalone in [tuple(x) for x in cats["ensemble_minus_standalone"]]:
        c = lookup[(ens, standalone)]
        assert c["observed_primary_delta"] == pytest.approx(
            cv["panel_candidates"][ens]["primary_mean_outer_fold_c_index"] - cv["panel_candidates"][standalone]["primary_mean_outer_fold_c_index"], abs=1e-15
        )
    assert len(paired["paired_fold_deltas"]) == 66
    assert len(paired["panel_paired_fold_deltas_vs_ref_k03"]) == 26
    assert len(paired["panel_paired_fold_deltas_vs_ref_m9_1_w10"]) == 26
    assert len(paired["ensemble_minus_standalone_paired_fold_deltas"]) == 16
    for cid in M93_PANEL_IDS:
        d = paired["panel_paired_fold_deltas_vs_ref_k03"][cid]
        assert d["fold_count"] == 15 and d["fold_wins"] + d["fold_losses"] + d["fold_ties"] == 15
    assert "not posterior probabilities" in " ".join(paired["limitations"]).lower()

    assert comp["schema_version"] == "m9-3-complementarity-v1"
    assert comp["config_sha256"] == cv["config_sha256"]
    assert comp["scope"]["within_fold_metrics_only"] is True
    assert comp["scope"]["no_pooled_global_oof_c_index"] is True
    assert set(comp["by_candidate_vs_ref_k03"]) == set(M93_PANEL_IDS)
    assert set(comp["by_candidate_vs_ref_m9_1_w10"]) == set(M93_PANEL_IDS)
    ref = comp["by_candidate_vs_ref_k03"]["REF_K03"]
    for fd in ref["fold_details"]:
        assert fd["within_fold_spearman_with_reference"] == pytest.approx(1.0, abs=1e-12)
        assert fd["pair_ranking_disagreement_count"] == 0
        assert fd["net_concordance_change_equivalent_pairs"] == 0.0
    for key in ("by_candidate_vs_ref_k03", "by_candidate_vs_ref_m9_1_w10"):
        for cid, block in comp[key].items():
            assert block["fold_count"] == 15
            for fd in block["fold_details"]:
                assert fd["total_comparable_pairs"] > 0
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
    assert len(comp["ensemble_vs_standalone_complementarity"]) == 16

    rob = _load("m9_3_robustness_results.json")
    sched = _load("m9_3_schedule_robustness.json")
    assert rob["schema_version"] == "m9-3-robustness-results-v1"
    assert sched["schema_version"] == "m9-3-schedule-robustness-v1"
    assert rob["status"] == "PASS" and sched["status"] == "PASS"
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
        assert sc["fit_once_per_outer_fold_reuse_same_fitted_state_all_scenarios"] is True
        assert sc["no_independent_retraining_per_stress_scenario"] is True
        assert rep["protocol"]["reference_verification"]["all_passed"] is True
        assert rep["protocol"]["reference_verification"]["m9_2_reference_fold_score_max_abs_diff"] == 0.0
        assert rep["protocol"]["reference_verification"]["w10_component_reconstruction_max_abs_diff"] == 0.0
        checks = rep["stress_checks"]
        assert checks["candidate_count"] == 8
        assert checks["scenario_count_per_candidate"] == 20
        assert checks["candidate_retraining_per_scenario"] == 0
        assert checks["invariant_violations"] == 0
        assert checks["clean_fitted_state_reused"] is True
        assert set(rep["panel_candidates"]) == set(M93_PANEL_IDS)
        for cid in M93_PANEL_IDS:
            b = rep["panel_candidates"][cid]
            assert b["scenario_count"] == len(sc["scenarios"])
            assert b["clean_primary_mean_outer_fold_c_index"] == pytest.approx(
                cv["panel_candidates"][cid]["primary_mean_outer_fold_c_index"], abs=1e-15
            )
            prim = []
            for sid, sdata in b["scenarios"].items():
                assert len(sdata["fold_results"]) == 15
                prim.append(float(sdata["primary_mean_outer_fold_c_index"]))
                assert sdata["paired_fold_delta_vs_ref_k03"]["fold_count"] == 15
                assert sdata["paired_fold_delta_vs_ref_m9_1_w10"]["fold_count"] == 15
            assert b["worst_stressed_primary_c_index"] == pytest.approx(min(prim), abs=1e-12)
            assert b["mean_stressed_primary_c_index"] == pytest.approx(float(np.mean(prim)), abs=1e-12)
        expected_sids = FROZEN if rep is rob else SCHED
        for rep_name in ("compact_encoded", "transfer_encoded"):
            assert set(rep["stress_metadata_summary"][rep_name]) == set(expected_sids)
            for sid, block in rep["stress_metadata_summary"][rep_name].items():
                assert block["fold_count"] == 15
                assert block["scenario_type"] == ("frozen_robustness" if rep is rob else "schedule_stress")
                assert block["folds_raw_features_identical_to_clean"] >= 0
    assert rob["reference_verification"]["ref_k03"]["clean_primary"] == pytest.approx(0.649927529242, abs=1e-12)
    assert rob["reference_verification"]["ref_k03"]["worst_primary"] == pytest.approx(0.642222758886, abs=1e-12)
    assert rob["reference_verification"]["ref_m9_1_w10"]["clean_primary"] == pytest.approx(0.651638516494, abs=1e-12)
    pdom = rob["clinical_pseudo_domain_diagnostics"]
    assert pdom["schema_version"] == "m9-3-pseudo-domain-diagnostics-v1"
    assert len(pdom["domain_support"]) == 16
    assert set(pdom["within_domain_oof"]["model_metrics"]) == set(M93_PANEL_IDS)
    assert set(pdom["mean_eligible_within_domain_c_index"]) == set(M93_PANEL_IDS)
    assert pdom["delta_mean_eligible_within_domain_vs_k03"]["REF_K03"] == 0.0
    assert "not actual clinical-trial" in " ".join(pdom["limitations"]).lower()
    assert any(v["schedule_rows_removed_total_sum"] > 0 for v in sched["stress_metadata_summary"]["compact_encoded"].values())


def test_candidate_csv_cross_report_consistency_privacy_and_canonical_serialization() -> None:
    csv_path = REPORTS / "m9_3_candidate_comparison.csv"
    with csv_path.open("r", encoding="utf-8", newline="") as handle:
        reader = csv.DictReader(handle)
        header = list(reader.fieldnames)
        rows = list(reader)
    assert "USUBJID" not in header
    assert len(rows) == 26
    assert [r["candidate_id"] for r in rows] == list(M93_PANEL_IDS)
    cv = _load("m9_3_cv_results.json")
    assess = cv["candidate_assessment"]["candidate_assessments"]
    rob = _load("m9_3_robustness_results.json")
    sched = _load("m9_3_schedule_robustness.json")
    comp = _load("m9_3_complementarity.json")
    paired = _load("m9_3_paired_comparisons.json")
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
        assert row["recommended_for_architect_review"].lower() == "false"
        assert row["route_a_clean_improvement_pass"].lower() == "false"
        assert row["route_b_robustness_improvement_pass"].lower() == "false"
    for name in JSON_REPORTS:
        path = REPORTS / name
        payload = json.loads(path.read_text(encoding="utf-8"))
        canonical = json.dumps(payload, sort_keys=True, indent=2, allow_nan=False) + "\n"
        assert path.read_text(encoding="utf-8") == canonical
    md = (REPORTS / "M9_3_complementary_survival_models.md").read_text(encoding="utf-8")
    assert "# M9.3" in md and "COMPLETE locally" in md
    assert "RETAIN_K03_NO_CANDIDATE_MEETS_PREDECLARED_ROUTE" in md
    train_ids = set()
    with (DATA_ROOT / "train.csv").open("r", encoding="utf-8", newline="") as handle:
        for row in csv.DictReader(handle):
            train_ids.add(str(row["USUBJID"]))
    assert len(train_ids) == 1146
    report_texts = {name: (REPORTS / name).read_text(encoding="utf-8") for name in JSON_REPORTS + (
        "m9_3_candidate_comparison.csv", "M9_3_complementary_survival_models.md",
    )}
    for name, text in report_texts.items():
        assert not re.search(r'"USUBJID"\s*:', text), f"patient-keyed record leaked into {name}"
        tokens = set(re.findall(r"(?<![0-9a-fA-F])[0-9a-f]{16}(?![0-9a-fA-F])", text))
        leaked = sorted(tokens & train_ids)
        assert leaked == [], f"patient identifier leak in {name}: {leaked[:3]}"


def test_runtime_resources_and_feasibility_measurements() -> None:
    rt = _load("m9_3_runtime_resources.json")
    assert rt["schema_version"] == "m9-3-runtime-resources-v1"
    assert rt["milestone"] == "M9.3"
    assert rt["config_sha256"] == "03f58d538fb8d66907ee5dfcfcb8cd0b132faf4eceb8c79649495acf18958ef0"
    scope = rt["execution_scope"]
    assert scope["local_isolated_cpu_only"] is True
    assert scope["gpu_execution"] is False and scope["kaggle_execution"] is False
    assert scope["tabicl_retraining"] is False and scope["submission_created"] is False
    assert scope["workers_used_full_campaign"] == 1
    assert scope["max_parallel_workers_allowed"] == 1
    assert scope["model_thread_count_fixed"] == 4
    assert scope["max_total_compute_threads"] == 6
    assert scope["process_tree_memory_target_gib"] == 10.0
    assert rt["adapter_probe_seconds"] > 0.0
    feas = rt["feasibility_fold_measurement"]
    assert feas["schema_version"] == "m9-3-feasibility-fold-measurement-v1"
    assert feas["feasibility_fold"] == {"repeat_seed": 2027, "outer_fold": 0}
    assert feas["adapter_verification_status"] == "PASS"
    assert feas["stage_a_reference_verification_status"] == "PASS"
    assert feas["fold_execution_wall_seconds"] > 0.0
    assert feas["process_peak_rss_kb_after_fold"] > 0
    assert feas["candidate_count"] == 8 and feas["candidates_refit"] == 8
    assert feas["stress_checks"]["candidate_count"] == 8
    assert feas["stress_checks"]["candidates_retrained_per_stress_scenario"] == 0
    assert feas["fold_result_summary"]["worker_runtime"]["worker_call_wall_seconds"] > 0.0
    full = rt["full_campaign_session"]
    assert full["folds_freshly_fit_this_run"] == 14
    assert full["folds_reused_from_cache_this_run"] == 1
    assert len(full["fold_summaries"]) == 15
    assert full["wall_seconds"] > 0.0 and full["fold_execution_phase_wall_seconds"] > 0.0
    assert full["max_rss_kb_self"] > 0 and full["max_rss_kb_children"] > 0
    assert full["total_candidate_adapter_call_seconds_recorded"] > 0.0
    assert full["max_component_worker_peak_rss_kb"] > 0
    assert full["max_component_worker_peak_rss_kb"] < 10 * 1024 * 1024
    assert len(full["fold_runtime_records"]) == 15
    assert all(len(r["component_adapter_call_seconds"]) == 8 for r in full["fold_runtime_records"])
    rv = rt["reference_verification"]
    assert rv["protected_artifacts_verified"] is True
    assert rv["protected_artifact_count"] == 41
    assert rv["adapter_verification_status"] == "PASS"
    assert rv["stage_a_reference_verification_status"] == "PASS"
    assert rv["m9_2_reference_fold_score_max_abs_diff"] == 0.0
    assert rv["m9_1_w10_reconstruction_max_abs_diff"] == 0.0
    assert rt["candidate_assessment_decision"]["status"] == "RETAIN_K03_NO_CANDIDATE_MEETS_PREDECLARED_ROUTE"

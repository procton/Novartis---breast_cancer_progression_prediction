from __future__ import annotations

import csv
import hashlib
import json
from pathlib import Path

import pytest

from novartis_pfs.modeling.m8c4_runner import load_m8c4_config

REPO_ROOT = Path(__file__).resolve().parents[1]
REPORTS = REPO_ROOT / "reports"
CONFIG_PATH = REPO_ROOT / "configs" / "m8c4_temporal_harmonization.json"
DATA_ROOT = REPO_ROOT / "data"

K01 = "REF_K01_ECOG_FIXED"
K02 = "REF_K02_AFT_XGB_ECOG_FIXED"
K03 = "REF_K03_THREE_FAMILY_ENSEMBLE"
NEW_IDS = {
    f"M8C4_{rid}_{tag}"
    for rid in (
        "A_CLINICAL_BASELINE", "B_LEGACY_ECOG", "C_HARMONIZED_ECOG",
        "D_LEGACY_ECOG_WEIGHT", "E_HARMONIZED_ECOG_WEIGHT",
        "F_LEGACY_ECOG_QOL", "G_HARMONIZED_ECOG_QOL", "H_HARMONIZED_COMBINED",
        "D2_LEGACY_ECOG_WEIGHT_HRBP", "E2_HARMONIZED_ECOG_WEIGHT_HRBP",
    )
    for tag in ("AFT", "XGBCOX")
}
ALL_IDS = NEW_IDS | {K01, K02, K03}


def _sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _load(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))


def test_m8c4_config_locked() -> None:
    assert CONFIG_PATH.is_file()
    config, config_sha, specs = load_m8c4_config(CONFIG_PATH)
    assert config_sha == _sha(CONFIG_PATH)
    assert config_sha == "23d77c605440dc88b5087f71097a66b0ead585102f92525b4cd14735a300e717"
    assert config["starting_checkpoint"] == "1303e5e6f102c6c045d041499a338127dca25e24"
    assert config["schema_version"] == "m8c4-temporal-harmonization-config-v1"
    assert set(specs) == ALL_IDS
    assert len(specs) == 23
    assert len(config["representations"]) == 10
    assert len(config["matched_representation_pairs"]) == 8
    assert len(config["schedule_stress"]["scenarios"]) == 7
    assert config["temporal_harmonization"]["version"] == "m8c4-temporal-harmonization-v1"
    assert config["schedule_stress"]["version"] == "m8c4-schedule-stress-v1"
    assert config["temporal_harmonization"]["weight_rate_minimum_time_separation_days"] == 14.0
    assert config["temporal_harmonization"]["support_rule"]["min_fold_training_nonmissing"] == 100
    assert config["temporal_harmonization"]["support_rule"]["min_unique_values"] == 2
    assert config["stage_b_screening"]["matched_rule"]["min_clean_improvement"] == 0.003
    assert config["stage_b_screening"]["matched_rule"]["min_schedule_stress_mean_improvement"] == 0.005


def test_m8c4_coverage_and_feature_manifest_contracts() -> None:
    cov = _load(REPORTS / "m8c4_temporal_coverage.json")
    man = _load(REPORTS / "m8c4_feature_manifest.json")
    assert cov["schema_version"] == "m8c4-temporal-coverage-v1"
    assert cov["scope"]["development_partition_patients"] == 974
    assert cov["scope"]["development_partition_only"] is True
    assert cov["scope"]["outcome_independent"] is True
    assert cov["scope"]["confirmation_partition_excluded"] is True
    assert cov["scope"]["synthetic_test_placeholders_excluded"] is True
    assert set(cov["measurements"]) == {
        "ECOG.ECOG", "VS.WEIGHT", "VS.HRTRATE", "VS.SYSBP", "VS.DIABP", "VS.HEIGHT",
        "QS1.SCORE1", "QS1.SCORE2", "QS1.SCORE3", "QS2.SCORE4", "QS2.SCORE5",
    }
    assert cov["measurements"]["ECOG.ECOG"]["windows"]["baseline"]["valid_patient_count"] == 855
    assert cov["measurements"]["ECOG.ECOG"]["windows"]["W28"]["valid_patient_count"] == 693
    assert cov["measurements"]["ECOG.ECOG"]["windows"]["W84"]["valid_patient_count"] == 638
    assert cov["measurements"]["VS.WEIGHT"]["windows"]["baseline"]["valid_patient_count"] == 907
    assert cov["measurements"]["VS.WEIGHT"]["windows"]["W84"]["valid_patient_count"] == 651
    assert cov["measurements"]["QS1.SCORE1"]["windows"]["W28"]["valid_patient_count"] == 68
    assert cov["measurements"]["QS1.SCORE1"]["windows"]["W84"]["valid_patient_count"] == 499
    assert cov["measurements"]["ECOG.ECOG"]["paired_baseline_to_window_patient_counts"]["baseline_and_W84"] == 618
    assert cov["measurements"]["ECOG.ECOG"]["consecutive_windows_patient_counts"]["W28_and_W56"] == 578
    assert cov["measurements"]["VS.WEIGHT"]["windows"]["baseline"]["outer_training_partition_patient_support"]["min"] > 0
    assert cov["duplicate_conflict_summary"]["ECOG"]["same_day_conflicting_value_groups"] >= 1
    support = cov["planned_harmonized_feature_support_across_outer_training_partitions"]
    assert len(support) == 48
    assert all(bool(v["passes_support_rule_all_folds"]) for v in support.values())
    min_support = min(int(v["outer_training_nonmissing_min"]) for v in support.values())
    assert min_support == 206
    dims = cov["expected_feature_dimensionality"]
    assert set(dims) == set(man["representations"])
    assert dims["A_CLINICAL_BASELINE"]["expected_raw_feature_count"] == 23
    assert dims["B_LEGACY_ECOG"]["expected_raw_feature_count"] == 30
    assert dims["C_HARMONIZED_ECOG"]["expected_raw_feature_count"] == 35
    assert dims["D_LEGACY_ECOG_WEIGHT"]["expected_raw_feature_count"] == 38
    assert dims["E_HARMONIZED_ECOG_WEIGHT"]["expected_raw_feature_count"] == 47
    assert dims["F_LEGACY_ECOG_QOL"]["expected_raw_feature_count"] == 55
    assert dims["G_HARMONIZED_ECOG_QOL"]["expected_raw_feature_count"] == 50
    assert dims["H_HARMONIZED_COMBINED"]["expected_raw_feature_count"] == 62
    assert dims["D2_LEGACY_ECOG_WEIGHT_HRBP"]["expected_raw_feature_count"] == 50
    assert dims["E2_HARMONIZED_ECOG_WEIGHT_HRBP"]["expected_raw_feature_count"] == 56

    assert man["schema_version"] == "m8c4-feature-manifest-v1"
    assert man["harmonized_feature_count"] == 48
    assert len(man["harmonized_feature_specs"]) == 48
    assert len(man["representations"]) == 10
    assert man["support_rule"]["min_fold_training_nonmissing"] == 100
    assert man["support_rule"]["min_unique_values"] == 2
    for rid, item in man["representations"].items():
        assert item["actual_raw_feature_count"] == item["expected_raw_feature_count"] == dims[rid]["expected_raw_feature_count"]
        assert item["raw_feature_column_count"] == item["expected_raw_feature_count"]
        assert item["acquisition_restricted"] is True
        assert item["acquisition_sensitive_features"] == []
        assert len(item["feature_specs"]) == item["expected_raw_feature_count"]
    for name, spec in man["harmonized_feature_specs"].items():
        assert spec["acquisition_proxy_class"] == "none"
        assert spec["acquisition_sensitive"] is False
        assert "day <=99" in spec["temporal_eligibility"]
        assert spec["source_table"] in {"ECOG.csv", "VS.csv", "QS1.csv", "QS2.csv"}
    suspicious = ("day", "count", "visit", "window", "available", "acq", "missing")
    harm_cols = [
        c for c in man["representations"]["H_HARMONIZED_COMBINED"]["raw_feature_columns"]
        if c.startswith("m8c4_")
    ]
    assert len(harm_cols) == 39
    all_harm_cols = {
        c for item in man["representations"].values()
        for c in item["raw_feature_columns"] if c.startswith("m8c4_")
    }
    assert len(all_harm_cols) == 48
    assert [c for c in harm_cols if any(tok in c.lower() for tok in suspicious)] == []
    assert "imputation patterns may still indirectly reflect assessment availability" in json.dumps(man["residual_acquisition_dependence_notes"]).lower()


def test_m8c4_cv_results_stage_a_b_c_and_negative_evidence() -> None:
    cv = _load(REPORTS / "m8c4_cv_results.json")
    assert cv["schema_version"] == "m8c4-cv-results-v1"
    assert cv["config_sha256"] == _sha(CONFIG_PATH)
    assert cv["starting_checkpoint"] == "1303e5e6f102c6c045d041499a338127dca25e24"
    assert cv["frozen_m3_contract"]["development_partition_patients"] == 974
    assert cv["frozen_m3_contract"]["confirmation_patients_untouched"] == 172
    assert cv["frozen_m3_contract"]["confirmation_partition_accessed"] is False
    assert cv["frozen_m3_contract"]["test_data_accessed"] is False
    assert cv["stage_a_verification"]["status"] == "PASS"
    assert all(v["passed"] for v in cv["stage_a_verification"]["checks"].values())
    assert cv["failed_candidates"] == {}
    assert set(cv["candidate_ids"]) == ALL_IDS
    assert set(cv["complete_candidate_ids"]) == ALL_IDS
    # Exact reference and representation parity.
    ms = cv["model_summaries"]
    assert abs(ms[K01]["summary"]["primary_mean_outer_fold_c_index"] - 0.628566167345) <= 1e-12
    assert abs(ms[K02]["summary"]["primary_mean_outer_fold_c_index"] - 0.642866029254) <= 1e-12
    assert abs(ms[K03]["summary"]["primary_mean_outer_fold_c_index"] - 0.649927529242) <= 1e-12
    assert abs(ms[K03]["same_fold_2027_c_index"] - 0.656512461210) <= 1e-12
    assert abs(ms[K03]["worst_stressed_primary"] - 0.642222758886) <= 1e-12
    assert abs(ms[K03]["mean_stressed_primary"] - 0.647185483631) <= 1e-12
    assert abs(ms["M8C4_B_LEGACY_ECOG_AFT"]["summary"]["primary_mean_outer_fold_c_index"] - 0.642866029254) <= 1e-12
    assert abs(ms["M8C4_B_LEGACY_ECOG_XGBCOX"]["summary"]["primary_mean_outer_fold_c_index"] - 0.641138171062) <= 1e-12
    parity = cv["representation_parity"]
    assert parity["all_passed"] is True
    for cid, block in parity["checks"].items():
        assert block["passed"] is True
        assert block["fold_count"] == 15
        assert block["prediction_max_abs_diff_vs_reference"] <= 1e-12
        assert block["c_index_max_abs_diff_vs_reference"] <= 1e-12
        assert block["prediction_max_abs_diff_vs_reference"] == 0.0
    # Stage B path.
    sb = cv["stage_b_screening"]["payload"]
    assert sb["proceed_to_stage_c"] is True
    assert sb["qualifying_matched_pairs"] == ["M8C4_MATCH_QOL_AFT"]
    qol_b = sb["matched_representation_comparisons"]["M8C4_MATCH_QOL_AFT"]
    assert qol_b["clean_delta_harmonized_minus_legacy"] == pytest.approx(0.004618232071, abs=1e-9)
    assert qol_b["qualifies"] is True
    assert sb["matched_representation_comparisons"]["M8C4_MATCH_ECOG_AFT"]["qualifies"] is False
    assert sb["matched_representation_comparisons"]["M8C4_MATCH_WEIGHT_AFT"]["qualifies"] is False
    # All 23 summaries complete 15 folds, 13 robustness scenarios; new candidates have 7 schedule scenarios.
    for cid in ALL_IDS:
        assert len(ms[cid]["fold_results"]) == 15
        assert ms[cid]["all_folds_complete"] is True
        assert len(ms[cid]["scenario_means"]) == 13
        assert 0.0 <= ms[cid]["summary"]["primary_mean_outer_fold_c_index"] <= 1.0
        if cid in NEW_IDS:
            assert len(ms[cid]["schedule_scenario_means"]) == 7
            assert ms[cid]["support_filtered_raw_feature_count_min"] > 0
            assert ms[cid]["support_filter_dropped_columns_union"] == []
            assert len(ms[cid]["fold_results"][0]["schedule_fold_c_indices"]) == 7
        else:
            assert ms[cid]["schedule_scenario_means"] is None
    # Best new candidate is legacy B (K02 reproduction); all new below K03; harmonized signal mixed/negative.
    assert all(ms[cid]["summary"]["primary_mean_outer_fold_c_index"] < ms[K03]["summary"]["primary_mean_outer_fold_c_index"] for cid in NEW_IDS)
    assert abs(ms["M8C4_B_LEGACY_ECOG_AFT"]["summary"]["primary_mean_outer_fold_c_index"] - ms[K02]["summary"]["primary_mean_outer_fold_c_index"]) <= 1e-12
    assert ms["M8C4_B_LEGACY_ECOG_AFT"]["summary"]["primary_mean_outer_fold_c_index"] > ms["M8C4_G_HARMONIZED_ECOG_QOL_XGBCOX"]["summary"]["primary_mean_outer_fold_c_index"]
    assert ms["M8C4_G_HARMONIZED_ECOG_QOL_XGBCOX"]["summary"]["primary_mean_outer_fold_c_index"] < ms["M8C4_B_LEGACY_ECOG_XGBCOX"]["summary"]["primary_mean_outer_fold_c_index"]
    # Paired bootstrap comparisons include all 8 matched pairs and 2 supplementary pairs.
    paired = cv["paired_comparisons"]
    lookup = {(c["candidate"], c["champion"]): c for c in paired["comparisons"]}
    cfg = _load(CONFIG_PATH)
    for pair in cfg["matched_representation_pairs"]:
        h, l = pair["harmonized_candidate"], pair["legacy_candidate"]
        assert (h, l) in lookup
        b = lookup[(h, l)]["bootstrap"]
        assert -1.0 <= b["observed_primary_delta"] <= 1.0
    for pair in cfg["supplementary_representation_pairs"]:
        assert (pair["left_candidate"], pair["right_candidate"]) in lookup
    qol_xgb = lookup[("M8C4_G_HARMONIZED_ECOG_QOL_XGBCOX", "M8C4_F_LEGACY_ECOG_QOL_XGBCOX")]["bootstrap"]
    assert qol_xgb["observed_primary_delta"] == pytest.approx(0.006230737543, abs=1e-9)
    assert qol_xgb["bootstrap_delta_ci_95_low"] < 0.0 < qol_xgb["bootstrap_delta_ci_95_high"]
    qol_aft = lookup[("M8C4_G_HARMONIZED_ECOG_QOL_AFT", "M8C4_F_LEGACY_ECOG_QOL_AFT")]["bootstrap"]
    assert qol_aft["observed_primary_delta"] == pytest.approx(0.002495690321, abs=1e-9)
    assert paired["bootstrap_protocol"]["valid_replicates"] == 2000
    assert paired["bootstrap_protocol"]["bootstrap_replicates"] == 2000
    # 13 robustness + pseudo-domain + integrity contracts.
    rob = cv["robustness"]
    assert len(rob["scenarios_evaluated"]) == 13
    assert set(rob["stress_by_model"]) == ALL_IDS
    for cid in ALL_IDS:
        assert len(rob["stress_by_model"][cid]["scenarios"]) == 13
    assert len(cv["pseudo_domain_diagnostics"]["domain_support"]) == 16
    assert set(cv["pseudo_domain_diagnostics"]["within_domain_oof"]["model_metrics"]) == ALL_IDS
    integrity = cv["integrity"]
    assert integrity["existing_m5_feature_semantics_preserved"] is True
    assert integrity["protected_artifact_hashes_verified"] is True
    assert integrity["confirmation_partition_accessed"] is False
    assert integrity["hidden_test_accessed"] is False
    assert integrity["synthetic_hidden_trial_patients_generated"] is False
    assert integrity["masked_code_mapping_performed"] is False
    assert integrity["transductive_pseudo_labeling_performed"] is False
    assert integrity["deployment_ensemble_weight_optimization_performed"] is False
    assert integrity["kaggle_notebook_generated"] is False
    assert integrity["gpu_campaign_executed"] is False
    assert integrity["submission_generated"] is False
    assert integrity["m9_advanced"] is False
    assert integrity["no_observation_time_moved_or_measurement_invented_in_stresses"] is True
    assert integrity["patient_level_predictions_present_in_committed_reports"] is False


def test_m8c4_schedule_robustness_and_coverage_contracts() -> None:
    sched = _load(REPORTS / "m8c4_schedule_robustness.json")
    assert sched["schema_version"] == "m8c4-schedule-robustness-v1"
    assert sched["config_sha256"] == _sha(CONFIG_PATH)
    assert sched["scope"]["stresses_selection_or_removal_of_existing_observations_only"] is True
    assert sched["scope"]["no_observation_time_shifted_or_measurement_invented"] is True
    assert sched["scope"]["outcomes_unchanged"] is True
    assert sched["scope"]["clean_fitted_pipeline_reused_validation_only"] is True
    assert len(sched["scenario_definitions"]) == 7
    assert set(sched["candidates"]) == ALL_IDS
    for cid in ALL_IDS:
        item = sched["candidates"][cid]
        if cid in NEW_IDS:
            assert len(item["schedule_scenarios"]) == 7
            assert item["mean_schedule_stress_c_index"] is not None
            for sid, block in item["schedule_scenarios"].items():
                assert 0.0 <= block["primary_mean_outer_fold_c_index"] <= 1.0
                assert block["delta_vs_clean_primary"] == pytest.approx(
                    block["primary_mean_outer_fold_c_index"] - item["clean_primary_c_index"], abs=1e-12
                )
                assert 0.0 <= block["mean_nonmissing_fraction_selected_raw"] <= 1.0
        else:
            assert item["schedule_scenarios"] is None
            assert item["mean_schedule_stress_c_index"] is None
            assert "not refit for fixed references" in item["schedule_evaluation_note"]
    assert len(sched["matched_representation_schedule_comparisons"]) == 8
    assert len(sched["supplementary_representation_schedule_comparisons"]) == 4
    assert sched["schedule_comparisons_vs_k03"] == {}
    qol = sched["matched_representation_schedule_comparisons"]["M8C4_MATCH_QOL_XGBCOX"]
    assert qol["mean_schedule_stress_delta_harmonized_minus_legacy"] == pytest.approx(0.004935520215, abs=1e-9)
    assert qol["mean_schedule_stress_delta_harmonized_minus_legacy"] < 0.005
    cov = sched["coverage_changes_and_feature_availability"]
    assert cov["schema_version"] == "m8c4-schedule-coverage-diagnostics-v1"
    assert set(cov["scenarios"]) == set(sched["scenario_definitions"][i]["scenario_id"] for i in range(7))
    for sid, item in cov["scenarios"].items():
        assert item["total_rows_before"] == 14248
        assert item["total_rows_after"] <= item["total_rows_before"]
        assert len(item["harmonized_feature_availability"]) == 48
        assert set(item["harmonized_group_summary"]) == {"ecog", "weight", "qol", "secondary_vitals"}
        assert set(item["legacy_feature_availability"]) == {"legacy_ecog", "legacy_weight", "legacy_qol", "legacy_secondary_hrbp"}
        if sid == "SCHED_COMPLETE_QOL_DROPOUT":
            assert item["legacy_group_summary"]["legacy_qol"]["features_with_zero_stressed_nonmissing"] == 25
            assert item["total_rows_after"] < item["total_rows_before"]
    assert "do not reproduce hidden clinical-trial assessment schedules" in " ".join(sched["limitations"]).lower()


def test_m8c4_complementarity_csv_markdown_and_privacy() -> None:
    cv = _load(REPORTS / "m8c4_cv_results.json")
    comp = _load(REPORTS / "m8c4_complementarity.json")
    assert comp["schema_version"] == "m8c4-complementarity-v1"
    assert comp["primary_reference"] == K03
    assert set(comp["by_candidate"]) == ALL_IDS
    assert comp["by_candidate"][K03]["mean_within_fold_spearman_vs_reference"] == 1.0
    for cid in ALL_IDS:
        item = comp["by_candidate"][cid]
        assert len(item["fold_details"]) == 15
        if cid != K03:
            assert item["mean_within_fold_spearman_vs_reference"] is not None
            assert item["total_disagreement_pairs"] >= 0
            if cid in NEW_IDS:
                assert item["candidate_concordance_on_reference_disagreement_pairs"] < item["reference_concordance_on_disagreement_pairs"]

    with (REPORTS / "m8c4_candidate_comparison.csv").open(newline="", encoding="utf-8") as handle:
        rows = list(csv.DictReader(handle))
    assert len(rows) == 23
    assert {r["candidate_id"] for r in rows} == ALL_IDS
    fields = set(rows[0].keys())
    for field in (
        "clean_primary_mean_outer_fold_c_index", "same_fold_2027_c_index",
        "delta_vs_k03_clean_primary", "worst_stressed_c_index", "mean_stressed_c_index",
        "mean_schedule_stress_c_index", "matched_legacy_comparator",
        "matched_harmonized_comparator", "matched_legacy_clean_delta",
        "matched_legacy_ci95_low", "matched_legacy_ci95_high",
        "matched_legacy_schedule_mean_delta", "mean_within_fold_spearman_vs_k03",
        "candidate_concordance_on_k03_disagreement_pairs",
        "mean_eligible_within_domain_c_index",
    ):
        assert field in fields, field
    by_id = {r["candidate_id"]: r for r in rows}
    assert float(by_id[K03]["delta_vs_k03_clean_primary"]) == 0.0
    assert by_id[K03]["mean_schedule_stress_c_index"] == ""
    harm_rows = [r for r in rows if r["matched_legacy_comparator"]]
    legacy_rows = [r for r in rows if r["matched_harmonized_comparator"]]
    assert len(harm_rows) == 8
    assert len(legacy_rows) == 8
    for r in harm_rows:
        assert r["matched_legacy_clean_delta"] != ""
        assert r["matched_legacy_schedule_mean_delta"] != ""
    new_rows = [r for r in rows if r["candidate_id"] in NEW_IDS]
    assert len(new_rows) == 20
    for r in new_rows:
        assert r["mean_schedule_stress_c_index"] != ""

    md = (REPORTS / "M8C_4_temporal_harmonization.md").read_text(encoding="utf-8")
    for token in (
        "M8C.4", "Stage A", "Stage B", "Stage C", "Temporal coverage", "0.649927529242",
        "0.656512461210", "matched harmonized-vs-legacy", "Schedule-shift robustness",
        "thirteen frozen robustness", "complementarity", "pseudo-domain", "never move observation",
        "0.006231", "0.002496", "negative", "K03 remains the immutable deployment champion",
        "confirmation", "M9",
    ):
        assert token.lower() in md.lower(), token
    assert "0.642866029254" in md and "0.637848233291" in md and "0.635098" in md

    # Privacy: no real patient identifiers in aggregate reports.
    report_files = [
        REPORTS / "m8c4_temporal_coverage.json",
        REPORTS / "m8c4_feature_manifest.json",
        REPORTS / "m8c4_cv_results.json",
        REPORTS / "m8c4_schedule_robustness.json",
        REPORTS / "m8c4_complementarity.json",
        REPORTS / "m8c4_candidate_comparison.csv",
        REPORTS / "m8c4_stage_b_screening.json",
        REPORTS / "M8C_4_temporal_harmonization.md",
    ]
    texts = {p.name: p.read_text(encoding="utf-8") for p in report_files}
    if (DATA_ROOT / "train.csv").is_file() and (DATA_ROOT / "test.csv").is_file():
        ids: set[str] = set()
        for filename in ("train.csv", "test.csv"):
            with (DATA_ROOT / filename).open(newline="", encoding="utf-8") as handle:
                reader = csv.reader(handle)
                next(reader)
                for row in reader:
                    if row:
                        ids.add(row[0])
        assert ids
        combined = "\n".join(texts.values())
        assert not any(pid in combined for pid in ids)
    assert cv["integrity"]["patient_level_predictions_present_in_committed_reports"] is False


def test_m8c4_preservation_of_accepted_artifacts() -> None:
    expected = {
        "src/novartis_pfs/features/m5_factory.py": "dc5015bd41c02601eb72718e71ae59d38ef5c9acac3f97a93d45cff3e5fd36f1",
        "src/novartis_pfs/features/factory.py": "f45557f16c2a4995cbf76ee021b36a34d48eb2dd9c3c7810563995f3593d6354",
        "reports/m5_feature_space_manifest.json": "92d585ede0f44e662472a0f166cabaa1e673a9b208958940698a2a9c63740fb4",
        "configs/k03_calibration.json": "70aac62b4a7507f532947a57d4e9ef21f437fa6961eee663ba447368ba091ff4",
        "notebooks/k03_three_family_ensemble.ipynb": "94485d85f8f1d8a527d6a439856451dab33ea370acd5f5c4f0b6566e69b61421",
        "configs/m3_validation.json": "7b0e2f79eb3ceeebfeaad227ed06817479c293e5b1e790fb7838584951f40502",
        "reports/m3_fold_manifest.json": "a6828e4b6e7dd459703a67a914c08bbad2db87dccfc9e49697cecbaac672b210",
        "configs/m8b_gpu_research.json": "b9972df0c5302fef407f78f2e5040f9affde0117eb64fb385ff1fba4d9d1eeb8",
        "reports/M8B_1a_scientific_integrity.md": "882cd988b62aebf3b1041a9bb898b28725c154270522126c31f82d3552b93c08",
        "reports/M8B_1b_kaggle_native_runtime_alignment.md": "7ff63c94decdd9fe237b0028161db8f4b2d2219597cc3547e363eaf85f4deef5",
        "reports/M8B_1c_model_asset_resolution.md": "099b99394258c4ceef97b22a94d49796caabe7101ee40b8cc8802f3cc0e566a5",
        "configs/m8c_clinical_domain_generalization.json": "20886b311dfe62b133ba1c9b075977c17364bfdab70ea7235d7e62010ff0c17a",
        "reports/m8c_cv_results.json": "aa43d0c301ff6ac0ad82130b7fe0ff577e9b118d2ab8c8a3aeb3bc4c0238e10a",
        "configs/m8c3_uncertainty_aware_ranking.json": "3d4f29bc1b2fa1489919df2de2bdbb058c31fcc82cec5a39b3454b310932c720",
        "reports/M8C_3_uncertainty_aware_survival_ranking.md": "a52eee257827839d55177af6998219b91f4447cd15780cdb41e81a9dc63a96d7",
        "reports/m8c3_cv_results.json": "3b4f55d7e9f64f38f97a7ddbd61fb1a0ae2a1dbf5618d7df59f02242a20eba43",
    }
    for relpath, sha in expected.items():
        assert _sha(REPO_ROOT / relpath) == sha, relpath
    assert len(list(DATA_ROOT.rglob("*.csv"))) == 19
    assert not (REPO_ROOT / "submission.csv").exists()
    assert sorted(p.name for p in (REPO_ROOT / "notebooks" / "research").glob("*.ipynb")) == [
        "m8b_gpu_foundation_screening.ipynb",
        "m8b_gpu_preflight.ipynb",
        "m8b_gpu_stage_c_validation.ipynb",
        "m8b_gpu_stage_d_robustness.ipynb",
    ]

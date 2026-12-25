from __future__ import annotations

import csv
import hashlib
import json
import re
from pathlib import Path

import pytest

from novartis_pfs.m10.config import (
    M10_COMPONENT_MODEL_FINGERPRINTS,
    M10_COMPONENT_ORDER,
    M10_DEPLOYMENT_PACKAGES,
    M10_EXPECTED_DELIVERABLES,
    M10_EXPECTED_PERMUTATION_SEEDS,
    M10_FEATURE_GROUPS,
    M10_FROZEN_SCENARIOS,
    M10_PRIVATE_ARTIFACT_HASHES,
    M10_SCHEDULE_SCENARIOS,
    load_m10_config,
    sha256_file,
)

REPO_ROOT = Path(__file__).resolve().parents[1]
REPORTS = REPO_ROOT / "reports"
CONFIGS = REPO_ROOT / "configs"
DATA_ROOT = REPO_ROOT / "data"
CONFIG_PATH = CONFIGS / "m10_interpretability_audit.json"
JSON_DELIVERABLES = (
    "reports/m10_feature_interpretation_registry.json",
    "reports/m10_component_importance.json",
    "reports/m10_grouped_permutation_importance.json",
    "reports/m10_robustness_and_failure_modes.json",
    "reports/m10_production_readiness.json",
)
M10_REPORT_PATHS = JSON_DELIVERABLES + (
    "reports/M10_selected_architecture_audit.md",
    "configs/m10_interpretability_audit.json",
)


def _load(name: str) -> dict:
    return json.loads((REPORTS / name).read_text(encoding="utf-8"))


def test_m10_deliverables_config_and_canonical_serialization() -> None:
    config, sha, = load_m10_config(CONFIG_PATH)
    assert sha == sha256_file(CONFIG_PATH)
    assert sha == "0110f064bad317eab5e249127e4d18891e1fbe36ae224448e3f8844dbf3d1852"
    assert config["scope_restrictions"]["no_additional_confirmation_inference_or_scoring"] is True
    for rel in M10_EXPECTED_DELIVERABLES:
        p = REPO_ROOT / rel
        assert p.is_file() and p.stat().st_size > 0, rel
    for rel in JSON_DELIVERABLES:
        p = REPO_ROOT / rel
        payload = json.loads(p.read_text(encoding="utf-8"))
        canonical = json.dumps(payload, indent=2, sort_keys=True, allow_nan=False) + "\n"
        assert p.read_text(encoding="utf-8") == canonical, rel
        assert payload["milestone"] == "M10"
        assert payload["config_sha256"] == sha
    md = (REPORTS / "M10_selected_architecture_audit.md").read_text(encoding="utf-8")
    for section in ("Stage A", "Stage B", "Stage C", "Stage D", "Stage E", "Stop condition"):
        assert section in md
    assert not (REPO_ROOT / "submission.csv").exists()
    assert sorted(p.name for p in (REPO_ROOT / "notebooks" / "research").glob("*.ipynb")) == [
        "m8b_gpu_foundation_screening.ipynb",
        "m8b_gpu_preflight.ipynb",
        "m8b_gpu_stage_c_validation.ipynb",
        "m8b_gpu_stage_d_robustness.ipynb",
    ]
    assert not (REPO_ROOT / "notebooks" / "m10_selected_architecture_audit.ipynb").exists()
    expected_hashes = {
        "reports/m10_feature_interpretation_registry.json": "d4893663260937d56b7668d71311e9e15632d895ef941c651502ba30d955446c",
        "reports/m10_component_importance.json": "8a35a1425da44db445aad8eaa7c698ac8566b612800505c6c6f299c85b7a61db",
        "reports/m10_grouped_permutation_importance.json": "a06518abf6a7d5fed5bdc7c2f4346fa2aced286476cb11d0f771680969109322",
        "reports/m10_robustness_and_failure_modes.json": "ad02216c9827d260e64c63bf8eff88815b6fd9eb85fc09bece89134488e3f2b6",
        "reports/m10_production_readiness.json": "fdefc8ad72bb9cdb3dcf9dd551a9c79483e06eacfd14eb9f9231eaf6639cc68e",
        "reports/M10_selected_architecture_audit.md": "38505a90c00384290b7af34f0872548ace5b0c883f03f3faeb5c5140be499874",
    }
    for rel, expected in expected_hashes.items():
        assert sha256_file(REPO_ROOT / rel) == expected, rel
        if rel.endswith(".json"):
            assert expected in md, rel


def test_m10_reports_and_markdown_contain_no_patient_identifiers() -> None:
    train_ids: set[str] = set()
    with (DATA_ROOT / "train.csv").open("r", encoding="utf-8", newline="") as handle:
        for row in csv.DictReader(handle):
            train_ids.add(str(row["USUBJID"]))
    assert len(train_ids) == 1146
    for rel in M10_REPORT_PATHS:
        text = (REPO_ROOT / rel).read_text(encoding="utf-8")
        assert '"USUBJID":' not in text, rel
        assert '"PROGRESSDAY":' not in text, rel
        tokens = set(re.findall(r"(?<![0-9a-fA-F])[0-9a-f]{16}(?![0-9a-fA-F])", text))
        assert sorted(tokens & train_ids) == [], rel


def test_m10_protected_artifacts_and_m9_4b_private_artifact_hashes() -> None:
    config, _ = load_m10_config(CONFIG_PATH)
    integrity = config["integrity_requirements"]
    assert len(integrity["preserved_tracked_files_sha256"]) == 326
    assert len(integrity["raw_csv_files_sha256"]) == 19
    assert dict(integrity["m9_4b_private_artifacts_sha256"]) == M10_PRIVATE_ARTIFACT_HASHES
    for rel, expected in integrity["preserved_tracked_files_sha256"].items():
        assert sha256_file(REPO_ROOT / rel) == expected, rel
    for rel, expected in integrity["raw_csv_files_sha256"].items():
        assert sha256_file(REPO_ROOT / rel) == expected, rel
    assert sha256_file(REPORTS / "m9_4_confirmation_evaluation.json") == "00a4d63e132cb9a38615c48eb63902726cf6e33d1935b76c92e1f1638ab7a049"
    assert sha256_file(REPORTS / "M9_4B_confirmation_evaluation.md") == "b93556e1b4ef2a1dcae8675d7c527fe77feecabde1f95a2d2c871d67f7413c8e"
    assert sha256_file(CONFIG_PATH) == "0110f064bad317eab5e249127e4d18891e1fbe36ae224448e3f8844dbf3d1852"
    for rel, expected in M10_PRIVATE_ARTIFACT_HASHES.items():
        p = REPO_ROOT / rel
        if p.is_file():
            assert sha256_file(p) == expected, rel
    assert not (REPO_ROOT / "artifacts" / "m9_4" / "confirmation_execution" / "evaluation_execution.lock").exists()


def test_m10_stage_a_reference_and_locked_architecture_evidence() -> None:
    imp = _load("m10_component_importance.json")
    stage_a = imp["stage_a_reference_verification"]
    assert stage_a["status"] == "PASS"
    assert stage_a["all_reference_checks_passed"] is True
    assert stage_a["confirmation_partition_accessed_in_m10"] is False
    assert stage_a["reconstructed_development_clean_primary_c_index"] == pytest.approx(0.649927529242, abs=1e-12)
    assert stage_a["reconstructed_development_worst_frozen_scenario"] == "S05d_longitudinal_absent"
    assert stage_a["reconstructed_development_worst_frozen_c_index"] == pytest.approx(0.642222758886, abs=1e-9)
    assert stage_a["reconstructed_development_mean_frozen_c_index"] == pytest.approx(0.647185483631, abs=1e-9)
    assert stage_a["previously_recorded_confirmation_k03_c_index"] == pytest.approx(0.6056842105263158, abs=1e-15)
    assert stage_a["owner_reported_public_leaderboard"]["score"] == 0.70
    assert stage_a["owner_reported_public_leaderboard"]["rank"] == 2068
    assert len(stage_a["comparison_limitations"]) >= 4
    assert stage_a["m9_2_stage_a_verification_diffs"]["all_passed"] is True
    assert stage_a["m9_2_stage_a_verification_diffs"]["k03_clean_fold_vs_accepted_registry_max_abs_diff"] == 0.0
    assert imp["component_order"] == list(M10_COMPONENT_ORDER)
    assert imp["fold_reproduction_checks"]["all_reproduced_within_tolerance"] is True
    assert imp["fold_reproduction_checks"]["component_clean_prediction_max_abs_diff_vs_accepted_m7"] == 0.0
    assert imp["fold_reproduction_checks"]["component_train_reference_max_abs_diff_vs_accepted_m7"] == 0.0
    assert imp["fold_reproduction_checks"]["ensemble_clean_c_index_max_abs_diff_vs_accepted_registry"] == 0.0
    reg = _load("m10_feature_interpretation_registry.json")
    arch = reg["selected_architecture"]
    assert arch["candidate_id"] == "ENS_K02_XGBCOX_RANK"
    assert arch["component_order"] == list(M10_COMPONENT_ORDER)
    assert arch["equal_weight_rule"] == "equal_one_third_each_component"
    assert arch["normalization"]["no_second_normalization_of_combined_score"] is True
    assert arch["normalization"]["fit_on_validation_or_test_data"] is False
    assert reg["components"]["component_a_aft_ecog"]["component_metadata"]["model_fingerprint"] == M10_COMPONENT_MODEL_FINGERPRINTS["component_a_aft_ecog"]
    assert reg["components"]["component_b_xgbcox_ecog"]["component_metadata"]["model_fingerprint"] == M10_COMPONENT_MODEL_FINGERPRINTS["component_b_xgbcox_ecog"]
    assert reg["components"]["component_c_rank_transfer"]["component_metadata"]["model_fingerprint"] == M10_COMPONENT_MODEL_FINGERPRINTS["component_c_rank_transfer"]


def test_m10_feature_registry_provenance_lineage_and_classification() -> None:
    reg = _load("m10_feature_interpretation_registry.json")
    expected = {
        "component_a_aft_ecog": (30, 39, 39),
        "component_b_xgbcox_ecog": (30, 39, 39),
        "component_c_rank_transfer": (146, 151, 152),
    }
    assert [g["group_id"] for g in reg["feature_group_contract"]] == list(M10_FEATURE_GROUPS)
    for cid, (n_raw, n_enc, n_union) in expected.items():
        comp = reg["components"][cid]
        meta = comp["component_metadata"]
        assert meta["raw_feature_count"] == n_raw
        assert meta["encoded_feature_count"] == n_enc
        assert comp["fold_encoded_feature_union_count"] == n_union
        assert len(comp["raw_features"]) == n_raw
        assert len(comp["encoded_lineage"]) == n_union
        assert sum(comp["clinical_value_vs_acquisition_classification_counts_raw_features"].values()) == n_raw
        for raw, rec in comp["raw_features"].items():
            assert rec["raw_feature"] == raw
            assert rec["source_table"] in {
                "train.csv", "ECOG.csv", "VS.csv", "QS1.csv", "QS2.csv", "ECG.csv",
                "PriorMED.csv", "PriorRAD.csv", "PriorSUR.csv",
            }
            assert rec["source_columns"] and all(isinstance(x, str) and x for x in rec["source_columns"])
            assert rec["units_semantics"] and rec["construction"] and rec["temporal_eligibility"]
            assert rec["missingness_handling"] and rec["support_requirements"]
            assert rec["feature_group"] in M10_FEATURE_GROUPS
            assert rec["masked_field_identity_inferred"] is False
            assert rec["acquisition_sensitive"] is False
            assert rec["clinical_value_vs_acquisition_sensitive_classification"] in {
                "clinical_value_or_documented_clinical_derived_no_explicit_acquisition_proxy",
                "prior_history_partial_record_dependent_restricted_transfer_space",
            }
            assert rec["folds_with_any_retained_encoded_feature"] <= 15
            for enc, count in rec["encoded_features_with_fold_availability"].items():
                assert 0 <= int(count) <= 15
        for enc in comp["encoded_lineage"]:
            assert enc["raw_feature"] in comp["raw_features"]
            assert enc["feature_group"] in M10_FEATURE_GROUPS
            assert enc["acquisition_sensitive"] is False
            assert 0 <= int(enc["fold_availability_count"]) <= 15
            assert enc["encoded_kind"] in {"numeric", "dummy", "indicator"}
    cmeta = reg["components"]["component_c_rank_transfer"]["clinical_value_vs_acquisition_classification_counts_raw_features"]
    assert cmeta["prior_history_partial_record_dependent_restricted_transfer_space"] == 40
    assert cmeta["clinical_value_or_documented_clinical_derived_no_explicit_acquisition_proxy"] == 106
    assert reg["components"]["component_c_rank_transfer"]["fold_only_encoded_features"]
    assert "priormed_class_6" in reg["components"]["component_c_rank_transfer"]["production_dropped_raw_features"]
    assert "priorrad_location_5" in reg["components"]["component_c_rank_transfer"]["production_dropped_raw_features"]


def test_m10_component_importance_measures_direction_and_coefficient_stability() -> None:
    imp = _load("m10_component_importance.json")
    cautions = imp["interpretation_principles"]
    assert cautions["no_causal_claims"] is True
    assert cautions["no_masked_field_identity_inference"] is True
    assert "magnitude" in cautions["importance_vs_direction"].lower()
    for cid in ("component_a_aft_ecog", "component_b_xgbcox_ecog"):
        comp = imp["components"][cid]
        assert comp["score_kind"] == "xgboost_native_tree_importance_magnitude_only"
        caution = comp["importance_direction_caution"].lower()
        assert "magnitude" in caution and "direction" in caution and "not" in caution
        assert comp["fold_count"] == 15
        assert set(comp["by_group"]) == {"clinical_baseline", "ecog"}
        assert len(comp["by_encoded_feature"]) == 39
        assert len(comp["by_raw_feature"]) == 30
        for group, rec in comp["by_group"].items():
            assert rec["fold_availability_count"] == 15
            assert set(rec["measures"]) == {"weight", "gain", "cover", "total_gain", "total_cover"}
            for measure in rec["measures"].values():
                assert measure["production_raw_value"] >= 0.0
                assert 0.0 <= measure["production_share"] <= 1.0
                assert measure["fold_raw_summary"]["count"] >= 1
        for enc, rec in comp["by_encoded_feature"].items():
            assert 1 <= rec["fold_availability_count"] <= 15
            assert rec["feature_group"] in {"clinical_baseline", "ecog"}
            for measure in rec["measures"].values():
                assert measure["production_raw_value"] is not None
                assert measure["fold_raw_summary"]["mean"] >= 0.0
        measure_share_sums = {
            m: sum(r["measures"][m]["production_share"] for r in comp["by_encoded_feature"].values())
            for m in ("weight", "gain", "cover", "total_gain", "total_cover")
        }
        assert all(abs(v - 1.0) < 1e-9 or v == 0.0 for v in measure_share_sums.values())
    cc = imp["components"]["component_c_rank_transfer"]
    assert cc["score_kind"] == "signed_standardized_linear_coefficients"
    assert "causal" in cc["coefficient_interpretation_caution"].lower()
    assert len(cc["production_coefficients_by_encoded_feature"]) == 151
    assert len(cc["fold_stability_by_encoded_feature"]) == 152
    assert set(cc["by_group"]) == set(M10_FEATURE_GROUPS)
    for enc, rec in cc["fold_stability_by_encoded_feature"].items():
        assert 1 <= rec["fold_availability_count"] <= 15
        if rec["production_standardized_coefficient"] is not None:
            assert abs(rec["production_standardized_coefficient"]) < 10.0
        if rec["fold_mean"] is not None:
            assert rec["fold_sd_ddof1"] >= 0.0
            assert 0.0 <= rec["sign_agreement_with_fold_mean_fraction"] <= 1.0
        assert rec["same_nonzero_sign_across_available_folds"] in {True, False}
    for gid, group in cc["by_group"].items():
        assert group["encoded_feature_count"] > 0
        assert group["production_sum_abs_coefficient"] > 0.0
        assert group["fold_sum_abs_coefficient_summary"]["count"] == 15
    top_enc = cc["fold_stability_by_encoded_feature"]["metastatic_location_slot_4"]
    assert top_enc["production_standardized_coefficient"] > 0.0
    assert top_enc["sign_agreement_with_fold_mean_fraction"] == 1.0
    assert top_enc["same_nonzero_sign_across_available_folds"] is True
    assert cc["fold_stability_by_encoded_feature"]["age_group"]["production_standardized_coefficient"] < 0.0


def test_m10_grouped_permutation_design_arithmetic_and_frozen_seeds() -> None:
    perm = _load("m10_grouped_permutation_importance.json")
    design = perm["design"]
    assert design["frozen_development_outer_fold_count"] == 15
    assert design["replicates_per_eligible_group_per_fold"] == 10
    assert design["same_patient_permutation_across_affected_components"] is True
    assert design["apply_to_raw_engineered_features_before_preprocessing"] is True
    assert design["no_refit_preprocessing_model_or_normalizer_on_permuted_data"] is True
    assert design["no_feature_removal_or_model_modification"] is True
    assert perm["group_order"] == list(M10_FEATURE_GROUPS)
    assert set(perm["groups"]) == set(M10_FEATURE_GROUPS)
    for gid in M10_FEATURE_GROUPS:
        assert design["seeds_by_group"][gid] == M10_EXPECTED_PERMUTATION_SEEDS[gid]
        group = perm["groups"][gid]
        assert group["group_id"] == gid
        assert group["eligible_fold_count"] == 15
        assert group["ineligible_fold_count"] == 0
        assert group["total_permutation_replicates_evaluated"] == 150
        assert len(group["per_fold"]) == 15
        expected_affected = (
            list(M10_COMPONENT_ORDER)
            if gid in {"clinical_baseline", "ecog"}
            else ["component_c_rank_transfer"]
        )
        assert group["affected_components_union"] == expected_affected
        fold_means = []
        for fold in group["per_fold"]:
            assert fold["eligible"] is True
            assert len(fold["permuted_c_index_summary"]) == 8
            assert fold["mean_delta_vs_clean"] == pytest.approx(
                fold["mean_permuted_c_index"] - fold["clean_c_index"], abs=1e-15
            )
            assert fold["mean_importance_drop"] == pytest.approx(
                -fold["mean_delta_vs_clean"], abs=1e-15
            )
            assert fold["positive_drop_replicate_count"] + fold["negative_drop_replicate_count"] <= 10
            fold_means.append(fold["mean_importance_drop"])
        assert group["mean_importance_drop_clean_minus_permuted"] == pytest.approx(
            sum(fold_means) / len(fold_means), abs=1e-15
        )
        assert group["mean_delta_c_index_permuted_minus_clean"] == pytest.approx(
            -group["mean_importance_drop_clean_minus_permuted"], abs=1e-15
        )
        assert group["permutation_replicate_importance_drop_summary"]["count"] == 150
        assert group["fold_mean_importance_drop_summary"]["count"] == 15
        assert 0 <= group["fold_positive_mean_drop_count"] <= 15
        # Generic schema keys for per-fold records (seed lists are checked from design).
        assert all(f["repeat_seed"] in {2027, 2028, 2029} for f in group["per_fold"])
        assert all(0 <= f["outer_fold"] <= 4 for f in group["per_fold"])
    ranking = perm["group_rank_by_mean_importance_drop"]
    assert [r["group_id"] for r in ranking] == sorted(
        M10_FEATURE_GROUPS,
        key=lambda g: (-perm["groups"][g]["mean_importance_drop_clean_minus_permuted"], g),
    )
    assert ranking[0]["group_id"] == "clinical_baseline"
    assert perm["groups"]["clinical_baseline"]["mean_importance_drop_clean_minus_permuted"] > 0.05
    assert perm["groups"]["prior_surgery"]["mean_importance_drop_clean_minus_permuted"] < 0.05
    ver = perm["verification"]
    assert ver["frozen_fold_count"] == 15
    assert ver["all_groups_seed_lists_match_locked_config"] is True
    assert ver["all_clean_fold_predictions_reproduced_within_tolerance"] is True
    assert ver["component_clean_prediction_max_abs_diff_vs_accepted_m7"] == 0.0
    assert ver["component_train_reference_max_abs_diff_vs_accepted_m7"] == 0.0
    assert ver["ensemble_clean_c_index_max_abs_diff_vs_accepted_registry"] == 0.0
    assert ver["all_permuted_predictions_finite_and_in_unit_interval"] is True
    assert ver["preprocessing_models_normalizers_refit_on_permuted_data"] is False
    assert ver["validation_outcomes_unchanged"] is True
    assert ver["confirmation_partition_accessed_in_permutation_stage"] is False
    assert "not causal" in " ".join(perm["interpretation_limits"]).lower()
    assert "no feature removal" in " ".join(perm["interpretation_limits"]).lower()


def test_m10_robustness_audit_matches_accepted_aggregate_sources() -> None:
    rob = _load("m10_robustness_and_failure_modes.json")
    dev_rob = _load("m9_3_robustness_results.json")
    dev_sched = _load("m9_3_schedule_robustness.json")
    conf = _load("m9_4_confirmation_evaluation.json")
    ref = dev_rob["panel_candidates"]["REF_K03"]
    clean = float(ref["clean_primary_mean_outer_fold_c_index"])
    assert rob["development_clean_primary_c_index"] == pytest.approx(clean, abs=1e-12)
    frozen = rob["development_frozen_stress"]
    assert frozen["scenario_count"] == 13
    assert set(frozen["scenarios"]) == set(M10_FROZEN_SCENARIOS)
    for sid in M10_FROZEN_SCENARIOS:
        expected = float(ref["scenarios"][sid]["primary_mean_outer_fold_c_index"])
        row = frozen["scenarios"][sid]
        assert row["c_index"] == pytest.approx(expected, abs=1e-12)
        assert row["delta_vs_clean"] == pytest.approx(expected - clean, abs=1e-15)
    assert frozen["worst_scenario"] == "S05d_longitudinal_absent"
    assert frozen["worst_c_index"] == pytest.approx(0.642222758886, abs=1e-9)
    assert frozen["mean_c_index"] == pytest.approx(0.6471854836313846, abs=1e-12)
    assert frozen["cross_check_original_k03_report_max_abs_diff"] < 1e-9
    assert [r["scenario_id"] for r in rob["most_consequential_missing_modalities"]][0] == "S05d_longitudinal_absent"
    ecog = rob["ecog_availability_sensitivity"]
    assert ecog["worst_scenario"] == "K01_S_ECOG_BASELINE_ONLY"
    assert len(ecog["scenarios"]) == 3
    prior = rob["prior_history_availability_sensitivity"]
    assert prior["scenario_id"] == "S05e_prior_history_absent"
    assert prior["c_index"] == pytest.approx(0.646890940681, abs=1e-9)
    sched_ref = dev_sched["panel_candidates"]["REF_K03"]
    sched = rob["schedule_sensitivity"]
    assert sched["scenario_count"] == 7
    assert set(sched["scenarios"]) == set(M10_SCHEDULE_SCENARIOS)
    for sid in M10_SCHEDULE_SCENARIOS:
        expected = float(sched_ref["scenarios"][sid]["primary_mean_outer_fold_c_index"])
        assert sched["scenarios"][sid]["c_index"] == pytest.approx(expected, abs=1e-12)
    assert sched["worst_scenario"] == "SCHED_EARLY_FOLLOWUP_RETAINED"
    assert sched["mean_c_index"] == pytest.approx(0.6481294850005713, abs=1e-12)
    elig = rob["eligible_clinical_subgroup_pseudo_domain_performance"]
    assert elig["eligible_domain_count"] == 15
    assert len(elig["domains"]) == 15
    assert len(elig["insufficient_domains"]) == 1
    assert elig["insufficient_domains"][0]["domain"] == "chemotherapy_class_yes"
    assert elig["mean_eligible_c_index"] == pytest.approx(0.6485545324686898, abs=1e-12)
    assert all(d["definition_uses_outcome"] is False for d in elig["domains"])
    assert all(d["promotion_or_trial_claim"] is False for d in elig["domains"])
    assert len(rob["structural_study_shift_risks"]) >= 9
    assert "not_empirically_testable_locally" in json.dumps(rob["structural_study_shift_risks"])
    cc = rob["committed_confirmation_aggregate_context"]
    assert cc["source"] == "reports/m9_4_confirmation_evaluation.json"
    assert cc["primary_confirmation_c_index"] == pytest.approx(
        conf["primary_endpoint"]["models"]["CTRL_K03"]["c_index"], abs=1e-15
    )
    assert cc["frozen_worst_scenario"] == conf["frozen_robustness_summary"]["k03_worst"]["scenario_id"]
    assert cc["frozen_worst_c_index"] == pytest.approx(
        conf["frozen_robustness_summary"]["k03_worst"]["c_index"], abs=1e-15
    )
    assert cc["schedule_worst_scenario"] == conf["schedule_stress_summary"]["k03_worst"]["scenario_id"]
    assert cc["all_subgroups_inadequate_descriptive_only"] is True
    assert cc["confirmation_patients"] == 172 and cc["confirmation_events"] == 91 and cc["confirmation_censored"] == 81
    boundaries = rob["empirical_vs_unsupported_claim_boundaries"]
    assert any("C_trial" in x for x in boundaries["not_supported"])
    assert any("Causal" in x for x in boundaries["not_supported"])
    assert any("Treatment" in x or "treatment" in x for x in boundaries["not_supported"])


def test_m10_production_readiness_k04_contract_resources_and_integrity() -> None:
    rd = _load("m10_production_readiness.json")
    assert rd["readiness_status"] == "READY_FOR_SEPARATE_K04_FULL_DATA_REFIT_AUTHORIZATION_WITH_DOCUMENTED_LIMITATIONS"
    assert rd["full_data_refit_executed_in_m10"] is False
    assert rd["kaggle_notebook_generated_in_m10"] is False
    assert rd["submission_created_in_m10"] is False
    assert all(rd["readiness_checks"].values())
    pc = rd["planned_k04_training_contract"]
    counts = pc["verified_counts"]
    assert counts["total_labeled_patients"] == 1146
    assert counts["observed_events"] == 606
    assert counts["right_censored_observations"] == 540
    assert counts["registry_study_type_only"] is True
    assert counts["accepted_development_partition_counts"] == {"n_patients": 974, "events": 515, "censored": 459}
    assert counts["accepted_confirmation_partition_counts_from_committed_aggregate"] == {
        "n_patients": 172, "events": 91, "censored": 81
    }
    assert all(counts["consistency_sums"].values())
    assert pc["current_locked_k03_fit_partition_patients"] == 974
    assert pc["confirmation_partition_patients_becoming_training_members"] == 172
    assert pc["only_training_population_and_learned_parameters_change"] is True
    assert pc["confirmation_patients_become_non_independent_after_refit"] is True
    assert pc["previously_recorded_confirmation_estimate_remains_independent_for_refit_model"] is False
    assert pc["requires_separate_milestone_owner_authorization"] is True
    allowed = " ".join(pc["allowed_changes_after_full_data_refit"]).lower()
    forbidden = " ".join(pc["forbidden_changes"]).lower()
    assert "training population" in allowed and "normalization" in allowed
    assert "hyperparameters" in forbidden and "weights" in forbidden and "tuning" in forbidden
    note = pc["confirmation_non_independence_note"].lower()
    assert "no longer" in note and "independent holdout" in note
    env = rd["deployment_dependencies"]
    assert env["installed_packages"] == M10_DEPLOYMENT_PACKAGES
    assert env["required_packages_pinned"] == M10_DEPLOYMENT_PACKAGES
    assert env["all_pinned_dependencies_match"] is True
    assert env["xgboost_cpu_backend_used"] is True
    assert env["lifelines_required_for_deployment"] is False
    assert env["torch_or_scikit_survival_required"] is False
    assert env["expected_runtime_environment"]["cpu_only"] is True
    assert env["expected_runtime_environment"]["gpu_required"] is False
    res = rd["measured_local_resource_assessment"]
    assert res["production_fit_full_974_development"]["wall_seconds"] > 0.0
    assert res["fold_audit"]["fold_count"] == 15
    assert res["fold_audit"]["component_refit_seconds_count_fresh"] == 45
    assert res["fold_audit"]["component_refit_seconds_sum_fresh"] > 0.0
    assert res["fold_audit"]["component_refit_seconds_max_fresh"] > 0.0
    assert res["fold_audit"]["fold_execution_wall_seconds_sum_fresh"] > 0.0
    assert res["cpu_only"] is True and res["gpu_used"] is False
    assert res["process_peak_rss_kb"] > 0
    assert rd["stage_a_and_integrity_verification"]["all_reference_checks_passed"] is True
    prot = rd["protected_evidence_verification"]
    assert prot["status"] == "PASS"
    assert prot["protected_tracked_file_count"] == 326
    assert prot["raw_csv_file_count"] == 19
    assert prot["submission_csv_absent"] is True
    assert prot["protected_tracked_files_all_unchanged"] is True
    assert prot["m9_4b_private_artifacts"]["all_present_local_artifacts_unchanged"] is True
    assert len(rd["required_future_authorization_and_prerequisites"]) >= 4
    assert any("no longer an independent holdout" in x for x in rd["required_future_authorization_and_prerequisites"])


def test_m10_markdown_summary_claims_and_cautions() -> None:
    md = (REPORTS / "M10_selected_architecture_audit.md").read_text(encoding="utf-8")
    assert "ENS_K02_XGBCOX_RANK" in md
    assert "REF_K02_AFT_ECOG_CLEAN" in md and "M7_XGBCOX_ECOG_CLEAN" in md and "M7_RANK_TRANSFER_CLEAN" in md
    assert "0.649927529242" in md and "0.642222758886" in md and "0.647185483631" in md
    assert "0.605684210526" in md and "0.70" in md
    assert "Clinical baseline" in md and "ECOG" in md and "Quality of life" in md
    assert "magnitude" in md.lower() and "no effect direction" in md.lower()
    assert "signed standardized linear-ranking coefficients" in md.lower()
    md_low = md.lower()
    assert "not causal" in md_low and "significance" in md_low and "posterior" in md_low
    assert "1146 labeled registry patients" in md
    assert "606 observed events" in md and "540 right-censored" in md
    assert "no longer independent" in md
    assert "no Kaggle notebook is generated" in md or "no new notebook" in md
    assert "Stop condition" in md and "M10 ends here" in md
    assert "C_trial" in md and "unmeasured" in md
    assert "treatment recommendations are unsupported" in md.lower()

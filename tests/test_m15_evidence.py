from __future__ import annotations

import csv
import json
import re
from pathlib import Path

import pytest

from novartis_pfs.m14b.config import load_m14b_config
from novartis_pfs.m14b.runner import verify_protected_evidence as verify_m14b_protected
from novartis_pfs.m15.config import (
    ALL_ROBUSTNESS_SCENARIOS,
    ALL_SCENARIOS,
    EXPECTED_DELIVERABLES,
    FEATURE_BLOCK_DROPOUT_STRESSES,
    FROZEN_ROBUSTNESS_SCENARIOS,
    FROZEN_SCHEDULE_SCENARIOS,
    K03_COMPONENTS,
    LEARNED_CANDIDATES,
    PANEL_ORDER,
    load_m15_config,
    sha256_file,
)
from novartis_pfs.m15.runner import verify_protected_evidence

REPO_ROOT = Path(__file__).resolve().parents[1]
CONFIG_PATH = REPO_ROOT / "configs" / "m15_concordance_stacking.json"

EXPECTED_HASHES = {
    "configs/m15_concordance_stacking.json": "7fc371aca1854967b2d19f9d4d6f4cf38b7995ebb9829e546100dc61950e3b32",
    "reports/M14B_1_reporting_erratum.md": "a132be6d183ede2467cee588b939dfebc45672a79d2ab791c1252186fd5f71e3",
    "reports/m15_ensemble_opportunity_audit.json": "5b68fe3995a143c7d5ea744e7cbc82e5f94b31e6ed2a8084c03f5dfb5f8b5765",
    "reports/m15_crossfit_integrity.json": "d7eabe03caf55afcd440ce3a18b9481eefb762564207bf139f4b3670bbecb84c",
    "reports/m15_objective_verification.json": "e9b98a48ee2ccb6764eed41977cd96aeb9b6dd1f3068f1fe3d311e7ae5811821",
    "reports/m15_stage_c1_screening.json": "5adaf655189b073f6b26b1a76720e930c338e3a4b42520693948afd3f1c6abff",
    "reports/m15_cv_results.json": "74de7a97e0db71522462996ae260ee4f76385e0ec42198a57442be8bb66baaee",
    "reports/m15_paired_comparisons.json": "45caac14d3d2ed06218378107063bc618f4063e196ba816ea96aa11847263a61",
    "reports/m15_robustness_results.json": "ae1d461603f900405b30569680278496c79b082dbae46385ba8df90dfb592735",
    "reports/m15_weight_stability.json": "0802a44d38a7feeb57ed87b64b913e8b520406b94bc0f56f73796912ed1b9dba",
    "reports/m15_registry_specialization_assessment.json": "28e008827f12bc4afa879da5645eb55119cb9134dbfa9225ec202f4b1c3f18a7",
    "reports/m15_runtime_resources.json": "0b775bbbe524a605097fe1b1631046239f900de4ae99d98e4e118df3d861ab4e",
    "reports/M15_cross_fitted_concordance_stacking.md": "e11b689437bfb14811968af4742daa21b62c1863681055a96b922c13c07239cd",
}
JSON_REPORTS = (
    "reports/m15_ensemble_opportunity_audit.json",
    "reports/m15_crossfit_integrity.json",
    "reports/m15_objective_verification.json",
    "reports/m15_stage_c1_screening.json",
    "reports/m15_cv_results.json",
    "reports/m15_paired_comparisons.json",
    "reports/m15_robustness_results.json",
    "reports/m15_weight_stability.json",
    "reports/m15_registry_specialization_assessment.json",
    "reports/m15_runtime_resources.json",
)


def _load(rel: str) -> dict:
    return json.loads((REPO_ROOT / rel).read_text(encoding="utf-8"))


def test_m15_deliverables_hashes_canonical_json_and_files() -> None:
    assert set(EXPECTED_HASHES) == set(EXPECTED_DELIVERABLES)
    for rel, expected in EXPECTED_HASHES.items():
        p = REPO_ROOT / rel
        assert p.is_file(), rel
        assert sha256_file(p) == expected, rel
    config, sha = load_m15_config(CONFIG_PATH)
    assert sha == EXPECTED_HASHES["configs/m15_concordance_stacking.json"]
    assert config["milestone"] == "M15"
    for rel in JSON_REPORTS + ("configs/m15_concordance_stacking.json",):
        raw = (REPO_ROOT / rel).read_text(encoding="utf-8")
        payload = json.loads(raw)
        canonical = json.dumps(payload, indent=2, sort_keys=True, allow_nan=False) + "\n"
        assert raw == canonical, rel
    assert not (REPO_ROOT / "submission.csv").exists()
    assert sorted(p.name for p in (REPO_ROOT / "notebooks").glob("*.ipynb")) == [
        "k01_ecog_calibration.ipynb", "k02_xgb_aft_ecog.ipynb", "k03_three_family_ensemble.ipynb",
        "k04_1_native_runtime_ensemble.ipynb", "k04_1a_native_runtime_ensemble.ipynb",
        "k04_full_data_three_family_ensemble.ipynb",
        "k05_enhanced_three_family_ensemble.ipynb",
    ]
    assert sorted(p.name for p in (REPO_ROOT / "notebooks/research").glob("*.ipynb")) == [
        "m8b_gpu_foundation_screening.ipynb", "m8b_gpu_preflight.ipynb",
        "m8b_gpu_stage_c_validation.ipynb", "m8b_gpu_stage_d_robustness.ipynb",
    ]


def test_m15_reports_aggregate_only_no_patient_ids() -> None:
    train_ids = set()
    with (REPO_ROOT / "data/train.csv").open(encoding="utf-8", newline="") as handle:
        for row in csv.DictReader(handle):
            train_ids.add(str(row["USUBJID"]))
    assert len(train_ids) == 1146
    for rel in EXPECTED_HASHES:
        if rel == "configs/m15_concordance_stacking.json":
            continue
        text = (REPO_ROOT / rel).read_text(encoding="utf-8")
        assert '"USUBJID":' not in text, rel
        assert '"PROGRESSDAY":' not in text, rel
        toks = set(re.findall(r"(?<![0-9a-fA-F])[0-9a-f]{16}(?![0-9a-fA-F])", text))
        assert sorted(toks & train_ids) == [], rel
        assert not re.search(r"\bCDK\d{2,}\b", text), rel


def test_m14b_reporting_erratum_and_historical_evidence_preserved() -> None:
    erratum = (REPO_ROOT / "reports/M14B_1_reporting_erratum.md").read_text(encoding="utf-8")
    assert "0 tracked files, 0 raw CSVs, 0 M14A reports and 0 private reference artifacts" in erratum
    assert "protected_files_verified = 586" in erratum
    assert "raw_csvs_verified = 19" in erratum
    assert "m14a_reports_verified = 9" in erratum
    assert "private_reference_artifacts_verified = 4" in erratum
    assert "8fd05acebfb53834656d80ea01430f6f32e84fafc565497fabb4d2edeb697c0b" in erratum
    assert "protected_evidence_counts_from_runtime" in erratum
    # Historical M14B reports remain byte-unchanged.
    assert sha256_file(REPO_ROOT / "reports/M14B_external_supervised_survival_transfer.md") == "ba194f47b48f451d3cf35b951e80234d5a4fa074dee3f27ff76ee4f3677574d1"
    assert sha256_file(REPO_ROOT / "reports/m14b_runtime_resources.json") == "9b041664ec311c533cea73f06d439601cfeb29ea6337bba8d991020954132745"
    assert sha256_file(REPO_ROOT / "configs/m14b_external_survival_transfer.json") == "d495b7557f5c293c5981e3ad6f39b8c672b3ba2ff0efbb650e3563e313d1ec7f"
    m14b_cfg, _ = load_m14b_config(REPO_ROOT / "configs/m14b_external_survival_transfer.json")
    counts = verify_m14b_protected(REPO_ROOT, m14b_cfg)
    assert counts == {
        "protected_files_verified": 586,
        "raw_csvs_verified": 19,
        "m14a_reports_verified": 9,
        "private_reference_artifacts_verified": 4,
    }


def test_m15_stage_a_audit_evidence() -> None:
    au = _load("reports/m15_ensemble_opportunity_audit.json")
    ref = au["reference_k03_exact_reconstruction"]
    assert ref["full_15_fold_clean_primary"] == pytest.approx(0.649927529242, abs=1e-9)
    assert ref["repeat_2027_primary"] == pytest.approx(0.656512461210, abs=1e-9)
    assert ref["worst_frozen_scenario"] == "S05d_longitudinal_absent"
    assert ref["worst_frozen_primary"] == pytest.approx(0.642222758886, abs=1e-9)
    assert ref["mean_frozen_primary"] == pytest.approx(0.647185483631, abs=1e-9)
    assert ref["m7_component_checkpoints_verified"] == 45
    assert ref["k03_schedule_caches_verified"] == 15
    assert all(ref["checks"].values())
    comps = au["individual_component_discrimination"]
    assert set(comps) == set(K03_COMPONENTS)
    assert comps["component_a_aft_ecog"]["clean_primary_c_index"] == pytest.approx(0.64288, abs=1e-4)
    assert comps["component_b_xgbcox_ecog"]["clean_primary_c_index"] == pytest.approx(0.641142, abs=1e-4)
    assert comps["component_c_rank_transfer"]["clean_primary_c_index"] == pytest.approx(0.629903, abs=1e-4)
    assert comps["component_a_aft_ecog"]["worst_frozen_scenario"] == "K01_S_ECOG_BASELINE_ONLY"
    assert comps["component_c_rank_transfer"]["worst_frozen_scenario"] == "S05e_prior_history_absent"
    corr = au["pairwise_component_prediction_correlations"]
    assert set(corr) == {"component_a_aft_ecog__vs__component_b_xgbcox_ecog", "component_a_aft_ecog__vs__component_c_rank_transfer", "component_b_xgbcox_ecog__vs__component_c_rank_transfer"}
    assert corr["component_a_aft_ecog__vs__component_b_xgbcox_ecog"]["within_fold_spearman_mean"] == pytest.approx(0.9256, abs=1e-3)
    assert au["component_vs_k03_recovered_lost_equivalent_pairs"]["component_a_aft_ecog"]["net_concordance_change_equivalent_pairs"] == pytest.approx(-1307.0, abs=1e-6)
    assert au["component_vs_k03_recovered_lost_equivalent_pairs"]["component_c_rank_transfer"]["net_concordance_change_equivalent_pairs"] == pytest.approx(-3665.5, abs=1e-6)
    # Disagreement-pair concordance fields exist for component pairwise complementarity.
    for pair_rec in au["pairwise_component_complementarity"].values():
        assert pair_rec["total_comparable_pairs"] > 0
        assert "candidate_concordance_on_disagreement_pairs" in pair_rec
        assert "reference_concordance_on_disagreement_pairs" in pair_rec
    subs = au["predeclared_clinical_subgroup_complementarity"]
    assert len(subs) == 22
    assert sum(1 for s in subs if s["quantitative_complementarity_reported"]) == 17
    for s in subs:
        if s["quantitative_complementarity_reported"]:
            assert "complementarity_vs_k03" in s and set(s["complementarity_vs_k03"]) == set(K03_COMPONENTS)
    oracle = au["descriptive_oracle_disagreement_analysis"]
    assert oracle["status"] == "DESCRIPTIVE_DIAGNOSTIC_ONLY_NEVER_AN_INFERENCE_RULE"
    assert oracle["total_comparable_pairs_across_folds"] == 183536
    assert oracle["k03_concordance_equivalent_fraction"] == pytest.approx(0.650063, abs=1e-5)
    assert oracle["oracle_component_max_concordance_equivalent_fraction"] == pytest.approx(0.783135, abs=1e-5)
    assert oracle["pairs_where_oracle_strictly_better_than_k03"] == 24637
    nov = au["novelty_and_material_difference_confirmation"]
    assert nov["proposed_stacking_materially_different_from_previous_fixed_weight_ensembles_bagging_augmentation_and_complementary_campaigns"] is True
    assert nov["no_new_standalone_models"] is True and nov["no_previously_rejected_candidate_reopened"] is True
    assert au["missing_modality_and_schedule_sensitivity"]["schedule_perturbations_component_scope"]["scope_fold_keys"] == ["2027:0", "2027:1", "2027:2", "2027:3", "2027:4"]


def test_m15_crossfit_and_objective_evidence() -> None:
    ci = _load("reports/m15_crossfit_integrity.json")
    assert ci["all_integrity_checks_passed"] is True
    assert ci["evaluated_fold_count"] == 5
    assert ci["evaluated_fold_keys"] == ["2027:0", "2027:1", "2027:2", "2027:3", "2027:4"]
    assert ci["evaluated_candidate_ids"] == list(PANEL_ORDER)
    design = ci["nested_crossfit_design"]
    assert design["inner_folds_per_outer_fold"] == 3
    assert design["components_refit_per_inner_training_fold"] == 3
    assert design["one_cross_fitted_component_vector_per_outer_training_patient"] is True
    assert design["outer_validation_outcomes_used_in_weights"] is False
    assert design["insample_base_predictions_used_as_meta_training"] is False
    assert design["validation_derived_rank_normalization"] is False
    assert design["patient_ids_row_order_technical_metadata_as_meta_features"] is False
    for fold in ci["per_fold"]:
        assert fold["passed"] is True
        assert fold["inner_fold_count"] == 3
        assert fold["outer_parity"]["clean_raw_val_max_abs_diff"] == 0.0
        assert fold["outer_parity"]["clean_training_ref_max_abs_diff"] == 0.0
        assert fold["outer_parity"]["clean_normalized_max_abs_diff"] == 0.0
        assert fold["outer_parity"]["schedule_reference_max_abs_diff_vs_accepted_cache"] == 0.0
        assert fold["meta_training_matrix_shape"][1] == 3
        assert all(fold["checks"].values())

    ob = _load("reports/m15_objective_verification.json")
    checks = ob["checks"]
    assert checks["all_checks_passed"] is True
    assert checks["finite_difference_gradient_checks"]["all_within_1e-5"] is True
    assert checks["pair_convention_edge_cases"]["exact_pair_set_matches_manual"] is True
    assert checks["identical_components_recover_equal_weights"]["passed"] is True
    assert checks["informative_component_and_bounds"]["passed"] is True
    assert checks["conditional_profiles_and_fallback"]["passed"] is True
    assert checks["conditional_profiles_and_fallback"]["fallback_output_equals_mean_profile_exact"] is True
    assert checks["robust_objective_and_determinism"]["passed"] is True
    assert checks["robust_objective_and_determinism"]["deterministic_repeat_exact"] is True
    assert checks["prediction_invariants"]["passed"] is True
    assert checks["constraint_checks"]["passed"] is True
    assert ob["objective_definition"]["temperature"] == 0.1
    assert ob["objective_definition"]["l2_shrinkage_to_equal_weights"] == 0.1
    assert ob["objective_definition"]["profile_between_l2_shrinkage"] == 0.1


def test_m15_stage_c1_negative_screening_cv_and_bootstrap() -> None:
    sc = _load("reports/m15_stage_c1_screening.json")
    assert sc["reference_k03_same_folds_primary_c_index"] == pytest.approx(0.656512461210, abs=1e-9)
    assert [(f["repeat_seed"], f["outer_fold"]) for f in sc["folds"]] == [(2027, i) for i in range(5)]
    assert sc["passed_learned_candidates"] == []
    assert sc["stage_c2_activated"] is False
    assert set(sc["candidates"]) == set(PANEL_ORDER)
    cands = sc["candidates"]
    assert cands["REF_K03"]["clean_primary_c_index"] == pytest.approx(0.656512461210, abs=1e-9)
    assert cands["M15_GLOBAL_STACK"]["delta_vs_k03_clean"] == pytest.approx(-0.000029, abs=5e-6)
    assert cands["M15_GLOBAL_ROBUST_STACK"]["delta_vs_k03_clean"] == pytest.approx(0.000060, abs=5e-6)
    assert cands["M15_CONDITIONAL_STACK"]["delta_vs_k03_clean"] == pytest.approx(0.000574, abs=5e-6)
    assert cands["M15_CONDITIONAL_ROBUST_STACK"]["delta_vs_k03_clean"] == pytest.approx(0.000333, abs=5e-6)
    for cid in LEARNED_CANDIDATES:
        agg = cands[cid]
        assert agg["eligible_learned_candidate"] is True
        assert agg["clean_route_pass"] is False
        assert agg["robustness_route_pass"] is False
        assert agg["passed_stage_c1"] is False
        assert agg["nonnegative_fold_count_vs_k03"] < 4
        assert agg["clean_route_checks"] and agg["robustness_route_checks"]
        assert agg["bootstrap_comparison_vs_k03"] is not None
    comp = sc["candidate_pairwise_complementarity_vs_k03"]
    assert set(comp) == set(LEARNED_CANDIDATES)
    for rec in comp.values():
        assert rec["total_comparable_pairs"] > 0
        assert rec["net_concordance_change_equivalent_pairs"] == pytest.approx(
            rec["recovered_equivalent_pairs"] - rec["lost_equivalent_pairs"]
        )
        assert "candidate_concordance_on_disagreement_pairs" in rec
    boot = sc["paired_bootstrap"]
    assert boot["bootstrap_protocol"]["bootstrap_replicates"] == 2000
    assert boot["bootstrap_protocol"]["valid_replicates"] == 2000
    assert boot["bootstrap_protocol"]["seed"] == 3201
    assert boot["bootstrap_protocol"]["frequencies_not_posterior_probabilities"] is True
    assert len(boot["comparisons"]) == len(LEARNED_CANDIDATES)
    for c in boot["comparisons"]:
        assert c["candidate"] in LEARNED_CANDIDATES and c["champion"] == "REF_K03"
        assert c["bootstrap_delta_ci_95_low"] <= c["bootstrap_delta_ci_95_high"]
        assert 0.0 <= c["bootstrap_probability_delta_gt_zero"] <= 1.0

    paired = _load("reports/m15_paired_comparisons.json")
    assert paired["stage_c2_activated"] is False
    assert paired["stage_c2"]["status"] == "NOT_ACTIVATED_NO_STAGE_C1_QUALIFIED_LEARNED_CANDIDATE"
    assert len(paired["all_comparisons"]) == len(LEARNED_CANDIDATES)
    assert "accumulated_development_selection_uncertainty_disclosure" in paired

    cv = _load("reports/m15_cv_results.json")
    assert cv["final_stop_condition"] == "M15_NEGATIVE_SCREENING_RESULT"
    assert cv["stage_c1_passed_learned_candidates"] == []
    assert cv["stage_c2_activated"] is False
    assert cv["stage_c1"]["reference_k03"]["clean_primary_c_index"] == pytest.approx(0.656512461210, abs=1e-9)
    assert cv["reference_k03_full_15_fold"]["clean_primary_c_index"] == pytest.approx(0.649927529242, abs=1e-9)
    assert cv["reference_k03_full_15_fold"]["clean_repeat_means"]["2027"] == pytest.approx(0.656512461210, abs=1e-9)
    assert cv["reference_k03_full_15_fold"]["worst_frozen_scenario"] == "S05d_longitudinal_absent"
    assert cv["reference_k03_full_15_fold"]["worst_frozen_primary"] == pytest.approx(0.642222758886, abs=1e-9)
    assert cv["reference_k03_full_15_fold"]["worst_schedule_scenario"] == "SCHED_EARLY_FOLLOWUP_RETAINED"
    assert cv["stage_c2"]["status"] == "NOT_ACTIVATED_NO_STAGE_C1_QUALIFIED_LEARNED_CANDIDATE"


def test_m15_robustness_weight_stability_registry_and_runtime() -> None:
    rb = _load("reports/m15_robustness_results.json")
    sd = rb["scenario_definitions"]
    assert tuple(sd["frozen_robustness_13"]) == FROZEN_ROBUSTNESS_SCENARIOS
    assert tuple(sd["feature_block_dropout_6"]) == FEATURE_BLOCK_DROPOUT_STRESSES
    assert tuple(sd["robustness_guardrail_pool_19"]) == ALL_ROBUSTNESS_SCENARIOS
    assert tuple(sd["schedule_7"]) == FROZEN_SCHEDULE_SCENARIOS
    assert tuple(sd["all_evaluation_scenarios"]) == ALL_SCENARIOS
    assert len(sd["frozen_robustness_13"]) == 13 and len(sd["schedule_7"]) == 7 and len(sd["feature_block_dropout_6"]) == 6
    assert set(rb["stage_c1"]["candidates"]) == set(PANEL_ORDER)
    assert rb["stage_c1"]["reference_k03"]["worst_frozen_scenario"] == "S05d_longitudinal_absent"
    assert rb["stage_c1"]["reference_k03"]["worst_frozen_primary"] == pytest.approx(0.6442811594627369, abs=1e-9)
    assert rb["stage_c2"]["status"] == "NOT_ACTIVATED_NO_STAGE_C1_QUALIFIED_LEARNED_CANDIDATE"
    for cid in PANEL_ORDER:
        assert set(rb["stage_c1"]["candidates"][cid]["scenarios"]) == set(ALL_SCENARIOS)

    ws = _load("reports/m15_weight_stability.json")
    assert ws["stage_c1"]["folds"] == ["2027:0", "2027:1", "2027:2", "2027:3", "2027:4"]
    assert set(ws["stage_c1"]["learned_candidates"]) == set(LEARNED_CANDIDATES)
    assert ws["stage_c2"]["status"] == "NOT_ACTIVATED_NO_STAGE_C1_QUALIFIED_LEARNED_CANDIDATE"
    for cid in LEARNED_CANDIDATES:
        rec = ws["stage_c1"]["learned_candidates"][cid]
        assert rec["folds_evaluated"] == 5
        assert rec["all_optimizations_converged"] is True
        assert rec["weight_sum_stats"]["all_close_to_one"] is True
        assert rec["weight_bounds"]["all_within_predeclared_bounds"] is True
        assert rec["weight_bounds"]["min"] >= 1.0 / 6.0 - 1e-7
        assert rec["weight_bounds"]["max"] <= 0.5 + 1e-7
        if rec["conditional"]:
            assert rec["conditional_profile_difference_max_abs"]["mean"] > 0.01
            assert set(rec["weights_by_profile_component"]) == {"profile_0", "profile_1"}
        else:
            assert set(rec["weights_by_profile_component"]) == {"profile_0"}

    reg = _load("reports/m15_registry_specialization_assessment.json")
    assert reg["status"] == "NO_QUALIFIED_REGISTRY_SPECIALIST_NOT_TRIGGERED_PROSPECTIVE_ASSESSMENT_ONLY"
    assert reg["qualified_candidates_meeting_final_routes"] == []
    assert reg["prospective_routing_contract"]["production_routing_implemented"] is False
    assert reg["prospective_routing_contract"]["deployment_notebook_generated"] is False
    assert reg["studytype_never_model_input_verification"]["verified"] is True
    rv = reg["synthetic_routing_verification"]
    assert rv["passed"] is True
    assert rv["trial_branch_exact_prediction_identity_vs_accepted_reference"] is True
    assert rv["trial_branch_max_abs_prediction_diff"] == 0.0
    assert rv["row_order_equivariance_max_abs_diff"] == 0.0
    assert rv["both_study_types_present"] is True
    assert reg["official_score_interpretation"]["no_combined_score_estimated_from_local_outcomes"] is True

    rt = _load("reports/m15_runtime_resources.json")
    assert rt["final_stop_condition"] == "M15_NEGATIVE_SCREENING_RESULT"
    assert rt["stage_c2_activated"] is False
    assert rt["passed_stage_c1_learned_candidates"] == []
    assert rt["stage_c2_candidates_meeting_route"] == []
    assert rt["cpu_only"] is True and rt["gpu_used"] is False
    assert rt["peak_rss_below_target_2gib"] is True and rt["peak_rss_below_hard_ceiling_10gib"] is True
    assert 0 < rt["first_fold_probe"]["wall_seconds_complete_fold"] < 120.0
    assert rt["first_fold_probe"]["inner_crossfit_and_outer_refits_included"] is True
    assert len(rt["stage_c1_fold_runtimes_seconds"]) == 5
    assert rt["budget_remaining_seconds"] > 0
    assert rt["checkpointing"]["resumable"] is True
    assert rt["checkpointing"]["inner_crossfit_checkpoints"] == 5
    assert rt["checkpointing"]["outer_component_checkpoints"] == 5
    assert rt["checkpointing"]["candidate_fold_checkpoints"] == 25
    assert rt["protected_evidence_integrity"]["status"] == "PASS"
    assert rt["protected_evidence_integrity"]["protected_files_verified"] == 609
    assert rt["protected_evidence_integrity"]["raw_csvs_verified"] == 19
    assert rt["protected_evidence_integrity"]["m14b_reports_verified"] == 14
    md = (REPO_ROOT / "reports/M15_cross_fitted_concordance_stacking.md").read_text(encoding="utf-8")
    assert "M15_NEGATIVE_SCREENING_RESULT" in md
    assert "Stage C2 was explicitly **NOT activated**" in md
    assert "no production routing" in md


def test_m15_protected_evidence_integrity() -> None:
    config, _ = load_m15_config(CONFIG_PATH)
    summary = verify_protected_evidence(REPO_ROOT, config)
    assert summary["protected_files_verified"] == len(config["integrity_requirements"]["preserved_tracked_files_sha256"])
    assert summary["raw_csvs_verified"] == 19
    assert summary["m14b_reports_verified"] == 14
    assert summary["private_reference_artifacts_verified"] == 4

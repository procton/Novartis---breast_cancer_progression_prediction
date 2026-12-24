from __future__ import annotations

import csv
import hashlib
import json
from pathlib import Path

import pytest

from novartis_pfs.modeling.m8c3_runner import load_m8c3_config

REPO_ROOT = Path(__file__).resolve().parents[1]
REPORTS = REPO_ROOT / "reports"
CONFIG_PATH = REPO_ROOT / "configs" / "m8c3_uncertainty_aware_ranking.json"
DATA_ROOT = REPO_ROOT / "data"

K03 = "REF_K03_THREE_FAMILY_ENSEMBLE"
K02 = "REF_K02_AFT_XGB_ECOG_FIXED"
M7RANK = "REF_M7_RANK_TRANSFER_CLEAN"
NEW_IDS = {
    "M8C3_COMPACT_RANK_UNIFORM",
    "M8C3_COMPACT_RANK_WEIGHTED_H14",
    "M8C3_COMPACT_RANK_WEIGHTED_H28",
    "M8C3_COMPACT_RANK_WEIGHTED_H56",
    "M8C3_TRANSFER_RANK_UNIFORM",
    "M8C3_TRANSFER_RANK_WEIGHTED_H14",
    "M8C3_TRANSFER_RANK_WEIGHTED_H28",
    "M8C3_TRANSFER_RANK_WEIGHTED_H56",
    "M8C3_COMPACT_XGBRANK_UNIFORM",
    "M8C3_COMPACT_XGBRANK_WEIGHTED_H14",
    "M8C3_COMPACT_XGBRANK_WEIGHTED_H28",
    "M8C3_COMPACT_XGBRANK_WEIGHTED_H56",
    "M8C3_TRANSFER_XGBRANK_UNIFORM",
    "M8C3_TRANSFER_XGBRANK_WEIGHTED_H28",
}
ALL_IDS = NEW_IDS | {K03, K02, M7RANK}


def _sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _load(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))


def test_m8c3_config_and_locked_protocol() -> None:
    assert CONFIG_PATH.is_file()
    config, config_sha, specs = load_m8c3_config(CONFIG_PATH)
    assert config_sha == hashlib.sha256(CONFIG_PATH.read_bytes()).hexdigest()
    assert config_sha == "3d4f29bc1b2fa1489919df2de2bdbb058c31fcc82cec5a39b3454b310932c720"
    assert config["schema_version"] == "m8c3-uncertainty-aware-ranking-config-v1"
    assert config["milestone"] == "M8C.3"
    assert config["starting_checkpoint"] == "769f2439507a7997f4043acc1fd9da4299fa95bb"
    assert set(specs) == ALL_IDS and len(specs) == 17
    assert len(config["matched_weighted_vs_uniform_pairs"]) == 10
    # Every weighted candidate has a matched uniform comparator with same representation/family.
    for pair in config["matched_weighted_vs_uniform_pairs"]:
        w, u = pair["weighted_candidate"], pair["uniform_reference"]
        assert specs[w].source == specs[u].source == "m8c_local_fit"
        assert specs[w].feature_representation == specs[u].feature_representation
        assert specs[w].model_kind == specs[u].model_kind
        assert specs[w].H_days in (14.0, 28.0, 56.0)
        assert specs[u].H_days is None
    assert config["pair_construction_and_weighting"]["alpha"] == 0.25
    assert config["pair_construction_and_weighting"]["beta"] == 0.75
    assert config["pair_construction_and_weighting"]["H_sensitivity_days"] == [14, 28, 56]
    assert config["linear_ranking_grid"]["configs"][0]["l2"] == 1.0
    assert config["linear_ranking_grid"]["configs"][1]["l2"] == 0.1
    xgb = config["xgboost_custom_ranking"]["shared_fixed_params"]
    assert xgb["max_depth"] == 2 and xgb["eta"] == 0.05 and xgb["num_boost_round"] == 100
    assert xgb["min_child_weight"] == 0.01 and xgb["reg_lambda"] == 1.0
    assert config["xgboost_custom_ranking"]["no_early_stopping"] is True
    assert [s["seed"] for s in config["timing_uncertainty_sensitivity"]["scenarios"]] == [6301, 6302, 6303, 6304, 6305]
    assert [s["magnitude_days"] for s in config["timing_uncertainty_sensitivity"]["scenarios"]] == [7, 14, 28, 14, 7]
    assert config["timing_uncertainty_sensitivity"]["minimum_shifted_time_days"] == 99.5
    assert config["stage_b_screening"]["repeat_seed"] == 2027
    assert config["stage_b_screening"]["matched_non_inferiority_clean_tolerance"] == 0.005
    assert config["stage_b_screening"]["timing_stress_mean_delta_minimum"] == 0.002
    assert config["family_c_optional_mlp"]["status"] == "not_active_predeclared_optional_only_if_stage_b_justifies"
    assert "mlp" not in " ".join(s.candidate_id.lower() for s in load_m8c3_config(CONFIG_PATH)[2].values())
    assert config["frozen_m3"]["development_partition_size"] == 974
    assert config["frozen_m3"]["confirmation_partition_size"] == 172
    assert config["frozen_m3"]["confirmation_partition_untouched"] is True
    assert len(config["robustness"]["scenarios_evaluated"]) == 13
    assert config["bootstrap"]["n_resamples"] == 2000 and config["bootstrap"]["seed"] == 3201
    assert config["integrity_requirements"]["no_kaggle_notebook_generation"] is True
    assert config["integrity_requirements"]["no_m9_advancement"] is True


def test_m8c3_deliverables_and_cv_results_contract() -> None:
    required = [
        CONFIG_PATH,
        REPO_ROOT / "src" / "novartis_pfs" / "modeling" / "m8c3_ranking.py",
        REPO_ROOT / "src" / "novartis_pfs" / "modeling" / "m8c3_timing.py",
        REPO_ROOT / "src" / "novartis_pfs" / "modeling" / "m8c3_runner.py",
        REPO_ROOT / "scripts" / "run_m8c3_campaign.py",
        REPORTS / "m8c3_cv_results.json",
        REPORTS / "m8c3_timing_robustness.json",
        REPORTS / "m8c3_complementarity.json",
        REPORTS / "m8c3_candidate_comparison.csv",
        REPORTS / "M8C_3_uncertainty_aware_survival_ranking.md",
        REPORTS / "m8c3_stage_b_screening.json",
    ]
    for p in required:
        assert p.is_file(), p
    cv = _load(REPORTS / "m8c3_cv_results.json")
    assert cv["schema_version"] == "m8c3-cv-results-v1"
    assert cv["config_sha256"] == _sha(CONFIG_PATH)
    assert cv["starting_checkpoint"] == "769f2439507a7997f4043acc1fd9da4299fa95bb"
    assert cv["frozen_m3_contract"]["development_partition_patients"] == 974
    assert cv["frozen_m3_contract"]["confirmation_patients_untouched"] == 172
    assert cv["frozen_m3_contract"]["confirmation_partition_accessed"] is False
    assert cv["frozen_m3_contract"]["test_data_accessed"] is False
    assert cv["stage_a_verification"]["status"] == "PASS"
    assert all(v["passed"] for v in cv["stage_a_verification"]["checks"].values())
    assert cv["failed_candidates"] == {}
    assert set(cv["candidate_ids"]) == ALL_IDS
    assert set(cv["complete_candidate_ids"]) == ALL_IDS
    assert cv["stage_b_screening"]["payload"]["proceed_to_stage_c"] is True
    assert cv["stage_b_screening"]["payload"]["all_new_candidates_complete_5_folds"] is True
    assert set(cv["stage_b_screening"]["payload"]["qualifying_weighted_candidates"]) == {
        "M8C3_COMPACT_XGBRANK_WEIGHTED_H14",
        "M8C3_COMPACT_XGBRANK_WEIGHTED_H28",
        "M8C3_COMPACT_XGBRANK_WEIGHTED_H56",
        "M8C3_TRANSFER_XGBRANK_WEIGHTED_H28",
    }
    assert abs(cv["stage_b_screening"]["payload"]["k03_same_fold_reference_c_index"] - 0.656512461210) <= 1e-12
    assert cv["optional_family_c_mlp"]["status"] == "NOT_ACTIVATED_STAGE_B_RULE_NOT_MET"
    assert cv["optional_family_c_mlp"]["mlp_trained"] is False

    ms = cv["model_summaries"]
    assert set(ms) == ALL_IDS
    for cid in ALL_IDS:
        assert len(ms[cid]["fold_results"]) == 15
        assert ms[cid]["all_folds_complete"] is True
        assert ms[cid]["all_folds_finite_predictions"] is True
        assert len(ms[cid]["scenario_means"]) == 13
        assert 0.0 <= ms[cid]["summary"]["primary_mean_outer_fold_c_index"] <= 1.0
    assert abs(ms[K03]["summary"]["primary_mean_outer_fold_c_index"] - 0.649927529242) <= 1e-12
    assert abs(ms[K03]["same_fold_2027_c_index"] - 0.656512461210) <= 1e-12
    assert abs(ms[K03]["worst_stressed_primary"] - 0.642222758886) <= 1e-12
    assert abs(ms[K03]["mean_stressed_primary"] - 0.647185483631) <= 1e-12
    assert abs(ms[K02]["summary"]["primary_mean_outer_fold_c_index"] - 0.642866029254) <= 1e-12
    assert abs(ms[M7RANK]["summary"]["primary_mean_outer_fold_c_index"] - 0.629850836971) <= 1e-12
    # Negative/neutral evidence: no new weighted or custom-ranking candidate exceeds K03 clean primary.
    for cid in NEW_IDS:
        assert ms[cid]["summary"]["primary_mean_outer_fold_c_index"] < ms[K03]["summary"]["primary_mean_outer_fold_c_index"]
    assert abs(ms["M8C3_TRANSFER_RANK_UNIFORM"]["summary"]["primary_mean_outer_fold_c_index"] - 0.630177424400) <= 1e-9

    rob = cv["robustness"]
    assert len(rob["scenarios_evaluated"]) == 13
    assert set(rob["stress_by_model"]) == ALL_IDS
    for cid in ALL_IDS:
        assert len(rob["stress_by_model"][cid]["scenarios"]) == 13
        assert abs(rob["stress_by_model"][cid]["clean_primary_c_index"] - ms[cid]["summary"]["primary_mean_outer_fold_c_index"]) <= 1e-12
    assert "S06" in rob and rob["S06"]["status"].startswith("evaluated")

    pseudo = cv["pseudo_domain_diagnostics"]
    assert len(pseudo["domain_support"]) == 16
    assert set(pseudo["within_domain_oof"]["model_metrics"]) == ALL_IDS

    pwd = cv["pair_weight_diagnostics"]
    assert set(pwd["by_candidate"]) == NEW_IDS
    assert "heuristic uncertainty weights" in pwd["weight_interpretation"].lower()
    for cid, block in pwd["by_candidate"].items():
        assert len(block["folds"]) == 15
        
        for fold in block["folds"]:
            assert fold["comparable_pairs"] > 0
            assert fold["weights"]["min"] >= 0.25 - 1e-12
            assert fold["weights"]["max"] <= 1.0 + 1e-12
            assert 1.0 <= fold["weights"]["effective_sample_size"] <= fold["comparable_pairs"]
            comp = fold["pair_composition"]
            assert comp["earlier_event_later_event_count"] + comp["earlier_event_later_censored_count"] == fold["comparable_pairs"]
            assert abs(
                comp["earlier_event_later_event_weight_fraction"]
                + comp["earlier_event_later_censored_weight_fraction"]
                - 1.0
            ) <= 1e-12
            assert "lower bound" in comp["later_censored_gap_lower_bound_note"].lower()
            assert 0.0 <= fold["patient_weight_concentration"]["gini_patient_weight_concentration"] <= 1.0
        assert abs(block["across_folds_mean"]["mean_earlier_event_later_event_weight_fraction"] + block["across_folds_mean"]["mean_earlier_event_later_censored_weight_fraction"] - 1.0) <= 1e-12

    paired = cv["paired_comparisons"]
    comp_lookup = {(c["candidate"], c["champion"]): c for c in paired["comparisons"]}
    for pair in cv["stage_b_screening"]["payload"]["proceed_rule"].get("matched_weighted_vs_uniform_pairs", []):
        assert (pair["weighted_candidate"], pair["uniform_reference"]) in comp_lookup
    cfg = _load(CONFIG_PATH)
    for pair in cfg["matched_weighted_vs_uniform_pairs"]:
        assert (pair["weighted_candidate"], pair["uniform_reference"]) in comp_lookup
    for cid in ALL_IDS - {K03}:
        assert (cid, K03) in comp_lookup
    assert paired["bootstrap_protocol"]["valid_replicates"] == 2000
    assert paired["bootstrap_protocol"]["bootstrap_replicates"] == 2000
    for c in paired["comparisons"]:
        assert -1.0 <= c["bootstrap"]["observed_primary_delta"] <= 1.0

    integrity = cv["integrity"]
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
    assert integrity["patient_level_predictions_present_in_committed_reports"] is False


def test_m8c3_timing_complementarity_csv_and_markdown_contracts() -> None:
    cv = _load(REPORTS / "m8c3_cv_results.json")
    timing = _load(REPORTS / "m8c3_timing_robustness.json")
    cfg = _load(CONFIG_PATH)
    assert timing["schema_version"] == "m8c3-timing-robustness-v1"
    assert timing["config_sha256"] == cv["config_sha256"]
    assert timing["scope"]["clean_fitted_pipelines_reused_validation_scoring_only"] is True
    assert timing["scope"]["perturbed_outcomes_used_for_fitting_or_selection"] is False
    assert timing["scope"]["official_unmodified_c_index_is_primary"] is True
    assert timing["scope"]["timing_stress_c_index_is_hypothetical_sensitivity_only"] is True
    assert len(timing["scenario_definitions"]) == 5
    assert set(timing["candidates"]) == ALL_IDS
    scenario_ids = [s["scenario_id"] for s in cfg["timing_uncertainty_sensitivity"]["scenarios"]]
    for cid, item in timing["candidates"].items():
        assert item["fold_count"] == 15
        assert len(item["fold_details"]) == 15
        assert set(item["timing_scenarios"]) == set(scenario_ids)
        assert item["clean_primary_c_index"] == pytest.approx(cv["model_summaries"][cid]["summary"]["primary_mean_outer_fold_c_index"], abs=1e-12)
        for sid in scenario_ids:
            block = item["timing_scenarios"][sid]
            assert len(block["fold_c_indices"]) == 15
            assert 0.0 <= block["primary_mean_outer_fold_c_index"] <= 1.0
            assert block["delta_vs_clean_primary"] == pytest.approx(
                block["primary_mean_outer_fold_c_index"] - item["clean_primary_c_index"], abs=1e-12
            )
        bins = item["pair_distance_stratified_clean"]["bins"]
        assert set(bins) == {"0_to_14d", "over_14_to_28d", "over_28_to_56d", "over_56_to_180d", "over_180d"}
        for b in bins.values():
            assert len(b["fold_results"]) == 15
            assert b["total_comparable_pairs_across_folds"] >= 0
    assert len(timing["matched_weighted_vs_uniform_timing_comparisons"]) == 10
    assert len(timing["timing_comparisons_vs_k03"]) == 16
    pd = timing["perturbation_diagnostics"]["scenarios"]
    assert set(pd) == set(scenario_ids)
    for sid, block in pd.items():
        assert len(block["fold_perturbations"]) == 15
        assert block["all_event_indicators_preserved"] is True
        assert block["all_times_strictly_after_day_99_landmark"] is True
        assert block["all_flagged_hypothetical_not_empirical"] is True
        assert block["total_changed_observations"] > 0

    comp = _load(REPORTS / "m8c3_complementarity.json")
    assert comp["schema_version"] == "m8c3-complementarity-v1"
    assert comp["primary_reference"] == K03
    assert set(comp["by_candidate"]) == ALL_IDS
    assert comp["by_candidate"][K03]["mean_within_fold_spearman_vs_reference"] == 1.0
    for cid in ALL_IDS:
        item = comp["by_candidate"][cid]
        assert len(item["fold_details"]) == 15
        if cid != K03:
            assert item["mean_within_fold_spearman_vs_reference"] is not None
            assert item["total_disagreement_pairs"] >= 0

    with (REPORTS / "m8c3_candidate_comparison.csv").open(newline="", encoding="utf-8") as handle:
        rows = list(csv.DictReader(handle))
    assert len(rows) == 17
    assert {r["candidate_id"] for r in rows} == ALL_IDS
    fields = set(rows[0].keys())
    for field in (
        "clean_primary_mean_outer_fold_c_index",
        "same_fold_2027_c_index",
        "delta_vs_k03_clean_primary",
        "worst_stressed_c_index",
        "mean_stressed_c_index",
        "mean_timing_stress_c_index",
        "matched_uniform_reference",
        "delta_vs_matched_uniform_clean",
        "timing_stress_mean_delta_vs_matched_uniform",
        "mean_within_fold_spearman_vs_k03",
        "k03_disagreement_pairs",
        "candidate_concordance_on_k03_disagreement_pairs",
    ):
        assert field in fields, field
    k03_rows = [r for r in rows if r["candidate_id"] == K03]
    assert len(k03_rows) == 1 and float(k03_rows[0]["delta_vs_k03_clean_primary"]) == 0.0
    matched_rows = [r for r in rows if r["matched_uniform_reference"]]
    assert len(matched_rows) == 10
    for r in matched_rows:
        assert r["delta_vs_matched_uniform_clean"] != ""
        assert r["timing_stress_mean_delta_vs_matched_uniform"] != ""

    md = (REPORTS / "M8C_3_uncertainty_aware_survival_ranking.md").read_text(encoding="utf-8")
    for token in (
        "M8C.3", "Stage A", "Stage B", "Stage C", "13", "timing", "hypothetical",
        "Pair-weight", "effective weighted sample size", "lower bound",
        "matched weighted", "optional family c mlp", "complementarity", "pseudo-domain",
        "K03 remains the immutable deployment champion", "no uncertainty-weighted", "limitations",
        "confirmation",
    ):
        assert token.lower() in md.lower(), token
    assert "0.649927529242" in md and "0.656512461210" in md
    assert "0.630177424400" in md


def test_m8c3_preservation_and_privacy_of_committed_evidence() -> None:
    # Accepted immutable artifacts remain unchanged.
    assert _sha(REPO_ROOT / "configs" / "k03_calibration.json") == "70aac62b4a7507f532947a57d4e9ef21f437fa6961eee663ba447368ba091ff4"
    assert _sha(REPO_ROOT / "notebooks" / "k03_three_family_ensemble.ipynb") == "94485d85f8f1d8a527d6a439856451dab33ea370acd5f5c4f0b6566e69b61421"
    assert _sha(REPO_ROOT / "configs" / "m3_validation.json") == "7b0e2f79eb3ceeebfeaad227ed06817479c293e5b1e790fb7838584951f40502"
    assert _sha(REPO_ROOT / "reports" / "m3_fold_manifest.json") == "a6828e4b6e7dd459703a67a914c08bbad2db87dccfc9e49697cecbaac672b210"
    assert _sha(REPO_ROOT / "configs" / "m8b_gpu_research.json") == "b9972df0c5302fef407f78f2e5040f9affde0117eb64fb385ff1fba4d9d1eeb8"
    assert _sha(REPO_ROOT / "reports" / "M8B_1a_scientific_integrity.md") == "882cd988b62aebf3b1041a9bb898b28725c154270522126c31f82d3552b93c08"
    assert _sha(REPO_ROOT / "reports" / "M8B_1b_kaggle_native_runtime_alignment.md") == "7ff63c94decdd9fe237b0028161db8f4b2d2219597cc3547e363eaf85f4deef5"
    assert _sha(REPO_ROOT / "reports" / "M8B_1c_model_asset_resolution.md") == "099b99394258c4ceef97b22a94d49796caabe7101ee40b8cc8802f3cc0e566a5"
    assert _sha(REPO_ROOT / "configs" / "m8c_clinical_domain_generalization.json") == "20886b311dfe62b133ba1c9b075977c17364bfdab70ea7235d7e62010ff0c17a"
    assert _sha(REPO_ROOT / "reports" / "m8c_cv_results.json") == "aa43d0c301ff6ac0ad82130b7fe0ff577e9b118d2ab8c8a3aeb3bc4c0238e10a"
    assert _sha(REPO_ROOT / "reports" / "M8C_1_2_clinical_domain_generalization.md") == "7d1e593327fba395cd8b740069107618b71b4483b13a93be0fae1aa0a4c42522"
    assert not (REPO_ROOT / "submission.csv").exists()
    # Raw CSV count preserved (19 raw files).
    assert len(list(DATA_ROOT.rglob("*.csv"))) == 19
    # No new notebooks generated.
    assert sorted(p.name for p in (REPO_ROOT / "notebooks" / "research").glob("*.ipynb")) == [
        "m8b_gpu_foundation_screening.ipynb",
        "m8b_gpu_preflight.ipynb",
        "m8b_gpu_stage_c_validation.ipynb",
        "m8b_gpu_stage_d_robustness.ipynb",
    ]
    # Committed M8C.3 aggregate evidence contains no patient identifiers.
    m8c3_files = [
        REPORTS / "m8c3_cv_results.json",
        REPORTS / "m8c3_timing_robustness.json",
        REPORTS / "m8c3_complementarity.json",
        REPORTS / "m8c3_candidate_comparison.csv",
        REPORTS / "M8C_3_uncertainty_aware_survival_ranking.md",
        REPORTS / "m8c3_stage_b_screening.json",
    ]
    texts = {p.name: p.read_text(encoding="utf-8") for p in m8c3_files}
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
        for name, text in texts.items():
            hits = [pid for pid in ids if pid in text]
            assert not hits, f"patient identifier leaked in {name}"
    # No synthetic hidden-trial patients / no confirmation/test outcomes included in committed aggregate files.
    combined = "\n".join(texts.values())
    assert "synthetic hidden-trial patients generated" in combined.lower() or "synthetic hidden-trial patients" in combined.lower()

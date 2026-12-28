from __future__ import annotations

import csv
import hashlib
import json
from pathlib import Path

import numpy as np
import pytest

from novartis_pfs.deployment.k02_pipeline import load_k02_config
from novartis_pfs.modeling.contracts import verify_frozen_m3_framework
from novartis_pfs.modeling.m7_runner import load_m7_config

REPO_ROOT = Path(__file__).resolve().parents[1]
DATA_ROOT = REPO_ROOT / "data"
REPORTS = REPO_ROOT / "reports"
CONFIG_PATH = REPO_ROOT / "configs" / "m7_domain_generalization.json"
M7_FILES = (
    "M7_domain_generalization.md",
    "m7_domain_shift_audit.json",
    "m7_feature_audit.csv",
    "m7_cv_results.json",
    "m7_paired_comparisons.json",
    "m7_robustness_results.json",
    "m7_complementarity.json",
    "m7_pseudo_domain_results.json",
    "m7_ensemble_pilot.json",
    "m7_recommended_shortlist.json",
    "m7_candidate_comparison.csv",
    "m7_experiment_registry.json",
)


def _sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _load(name: str) -> dict:
    return json.loads((REPORTS / name).read_text(encoding="utf-8"))


def test_m7_evidence_files_exist_and_preserve_frozen_integrity() -> None:
    if not (DATA_ROOT / "train.csv").is_file():
        pytest.skip("local authorized competition data not present")
    cfg, cfg_sha, specs = load_m7_config(CONFIG_PATH)
    for name in M7_FILES:
        p = REPORTS / name
        assert p.is_file(), name
        assert p.stat().st_size > 0, name
    assert len(specs) == 17
    contract, _bundle = verify_frozen_m3_framework(
        DATA_ROOT, REPO_ROOT / "configs" / "m3_validation.json", REPORTS / "m3_fold_manifest.json"
    )
    assert contract.m3_manifest_sha256 == "a6828e4b6e7dd459703a67a914c08bbad2db87dccfc9e49697cecbaac672b210"
    assert contract.configuration_file_sha256 == "7b0e2f79eb3ceeebfeaad227ed06817479c293e5b1e790fb7838584951f40502"
    # K01, K02 and M6 accepted artifacts and configs unchanged.
    assert _sha(REPO_ROOT / "configs" / "k01_calibration.json") == (
        "3c86388f0f9255187c39737cbbe47a77556acb8638ccf935d02916dc6ab5b950"
    )
    assert _sha(REPO_ROOT / "notebooks" / "k01_ecog_calibration.ipynb") == (
        "7c64c497271d9f5069148ff85de5375b0e73bd85b48f90a8aabf408d9016f82f"
    )
    assert _sha(REPO_ROOT / "configs" / "k02_calibration.json") == (
        "abd2974e01620c549d9ef536d6a8b607a7936a4ee72af597749ae7be6ccc650d"
    )
    assert _sha(REPO_ROOT / "notebooks" / "k02_xgb_aft_ecog.ipynb") == (
        "589375af9602de014bd8bad66b64fe6989c0cf55200630e818924a38f46184ef"
    )
    assert _sha(REPO_ROOT / "configs" / "m6_advanced_survival_modeling.json") == (
        "69b7df8bd98a82866846ae664f9ea5c03ced05565bfd209f985f1f39529bf3bb"
    )
    # M7 generated no notebook; K01/K02 remain present and unchanged, and the
    # separately authorized K03 notebook is the only additional campaign notebook.
    notebooks = sorted(p.name for p in (REPO_ROOT / "notebooks").glob("*.ipynb"))
    assert notebooks == [
        "k01_ecog_calibration.ipynb",
        "k02_xgb_aft_ecog.ipynb",
        "k03_three_family_ensemble.ipynb",
        "k04_1_native_runtime_ensemble.ipynb",
        "k04_1a_native_runtime_ensemble.ipynb",
        "k04_full_data_three_family_ensemble.ipynb",
        "k05_enhanced_three_family_ensemble.ipynb",
    ]
    assert not (REPO_ROOT / "submission.csv").exists()
    cfg_loaded, cfg_loaded_sha = load_k02_config(REPO_ROOT / "configs" / "k02_calibration.json")
    assert cfg_loaded["candidate_id"] == "C1_AFT_XGB_ECOG"
    # No patient identifiers in any committed M7 aggregate artifact or report.
    ids: set[str] = set()
    for filename in ("train.csv", "test.csv"):
        with (DATA_ROOT / filename).open(newline="", encoding="utf-8") as handle:
            reader = csv.reader(handle)
            next(reader)
            for row in reader:
                ids.add(row[0])
    assert len(ids) == 1152
    for name in M7_FILES:
        text = (REPORTS / name).read_text(encoding="utf-8")
        assert not any(pid in text for pid in ids), name
    assert cfg_sha in _load("m7_cv_results.json")["config_sha256"]


def test_m7_audit_domains_and_external_evidence_registry() -> None:
    cfg, _cfg_sha, specs = load_m7_config(CONFIG_PATH)
    audit = _load("m7_domain_shift_audit.json")
    assert audit["schema_version"] == "m7-domain-shift-audit-v1"
    assert len(audit["feature_space_audit"]) == 7
    assert set(audit["candidate_audit"]) == set(specs)
    assert set(audit["m6_shortlist_audit"]) == {
        "K01_ECOG_FIXED", "C1_AFT_XGB_ECOG", "D_XGB_COX_ECOG_STRONG",
        "B_RANK_LINEAR_TRANSFER", "A_ECOG_PRIORMED",
    }
    ecog = audit["ecog_availability_audit"]
    assert ecog["total_rows"] > 0
    assert ecog["patients_without_ecog_rows"] > 0
    assert ecog["patients_baseline_only"] > 0
    assert ecog["patients_with_both_baseline_and_followup"] > 0
    assert "no outcomes used" in ecog["basis"].lower()
    # Registry external evidence recorded as supplementary; no tuning claim.
    registry = _load("m7_experiment_registry.json")
    assert registry["owner_reported_external_evaluation"]["K01"]["public_score"] == 0.66
    assert registry["owner_reported_external_evaluation"]["K02"]["public_score"] == 0.66
    assert registry["public_leaderboard_used_for_tuning"] is False
    assert registry["notebook_generated"] is False
    assert registry["submission_generated"] is False
    assert registry["confirmation_partition_accessed"] is False
    # Pseudo-domain support and adequacy are explicit and separate from primary CV.
    pseudo = _load("m7_pseudo_domain_results.json")
    definitions = pseudo["definitions"]
    assert definitions
    support = pseudo["within_domain_oof"]["domain_support"]
    domains = {r["domain"] for r in support}
    assert {
        "longitudinal_high", "longitudinal_low", "ecog_baseline_only",
        "ecog_followup_available", "ecog_no_record", "prior_history_record_present",
        "prior_history_record_absent", "initial_stage_IV", "initial_stage_below_IV",
    }.issubset(domains)
    for rec in support:
        assert rec["n_patients"] > 0
        adequate = (
            rec["n_patients"] >= pseudo["within_domain_oof"]["adequacy_rule"]["n_patients_min"]
            and rec["events"] >= pseudo["within_domain_oof"]["adequacy_rule"]["events_min"]
            and rec["censored"] >= pseudo["within_domain_oof"]["adequacy_rule"]["censored_min"]
            and rec["comparable_pairs"] >= pseudo["within_domain_oof"]["adequacy_rule"]["comparable_pairs_min"]
        )
        assert (rec["adequacy_status"] == "eligible_for_pseudo_domain_diagnostic") is adequate
    transfer = pseudo["transfer_experiments"]
    assert set(transfer["models"]) == set(cfg["pseudo_domains"]["transfer_models"])
    for model_id, pairs in transfer["models"].items():
        assert set(pairs) == {str(p["pair_id"]) for p in cfg["pseudo_domains"]["transfer_ordered_pairs"]}
        for item in pairs.values():
            assert item["source_domain"] != item["target_domain"]
            assert len(item["folds"]) + len(item["skipped_folds"]) <= 15
            assert item["skipped_fold_count"] == len(item["skipped_folds"])
            if item["folds"]:
                assert all(np.isfinite(f["c_index"]) for f in item["folds"])
                assert item["mean_eligible_target_c_index"] == pytest.approx(
                    np.mean([f["c_index"] for f in item["folds"]]), abs=1e-12
                )


def test_m7_primary_cv_and_paired_bootstrap_evidence() -> None:
    if not (DATA_ROOT / "train.csv").is_file():
        pytest.skip("local authorized competition data not present")
    cfg, _cfg_sha, specs = load_m7_config(CONFIG_PATH)
    cv = _load("m7_cv_results.json")
    assert cv["schema_version"] == "m7-cv-results-v1"
    assert cv["starting_checkpoint"] == "d8ed4d57c1fc77e34542edf9cc8ea5bb0f1c79d7"
    assert len(cv["model_summaries"]) == 17
    assert cv["complete_candidate_ids"] == cv["candidate_ids"]
    assert cv["failed_candidates"] == {}
    contract, _bundle = verify_frozen_m3_framework(
        DATA_ROOT, REPO_ROOT / "configs" / "m3_validation.json", REPORTS / "m3_fold_manifest.json"
    )
    expected_keys = set(contract.expected_folds)
    for cid in cv["complete_candidate_ids"]:
        summary = cv["model_summaries"][cid]
        assert len(summary["fold_results"]) == 15
        assert summary["summary"]["fold_count"] == 15
        assert summary["all_folds_complete"] is True
        keys = set()
        fold_c = []
        for fold in summary["fold_results"]:
            key = (int(fold["repeat_seed"]), int(fold["outer_fold"]))
            keys.add(key)
            assert int(fold["n_patients"]) == int(contract.expected_folds[key]["n_patients"])
            assert int(fold["events"]) == int(contract.expected_folds[key]["events"])
            assert int(fold["censored"]) == int(contract.expected_folds[key]["censored"])
            assert int(fold["comparable_pairs"]) == int(contract.expected_folds[key]["comparable_pairs"])
            assert fold["split_fingerprint"] == contract.expected_folds[key]["fingerprint"]
            assert fold["prediction_finite"] is True
            assert np.isfinite(fold["c_index"])
            fold_c.append(float(fold["c_index"]))
        assert keys == expected_keys
        assert summary["summary"]["primary_mean_outer_fold_c_index"] == pytest.approx(
            float(np.mean(fold_c)), abs=1e-12
        )
        assert 0.5 < summary["summary"]["primary_mean_outer_fold_c_index"] < 0.75
        assert summary["family"] in {"ridge_cox", "xgboost_aft", "xgboost_cox", "pairwise_ranking"}
        if cid == "REF_K01_ECOG_CLEAN":
            assert summary["summary"]["primary_mean_outer_fold_c_index"] == pytest.approx(
                0.6285661673447844, abs=1e-9
            )
        if cid == "REF_K02_AFT_ECOG_CLEAN":
            assert summary["summary"]["primary_mean_outer_fold_c_index"] == pytest.approx(
                0.642866029254, abs=1e-9
            )
    # Paired comparison/bootstrap evidence covers every candidate against K01 and K02.
    paired = _load("m7_paired_comparisons.json")
    assert paired["schema_version"] == "m7-paired-comparisons-v1"
    assert paired["bootstrap_protocol"]["bootstrap_replicates"] == 2000
    assert paired["bootstrap_protocol"]["valid_replicates"] == 2000
    assert paired["bootstrap_protocol"]["seed"] == 3201
    assert paired["bootstrap_protocol"]["common_weights_across_models_and_repeats"] is True
    pairs = {(c["candidate"], c["champion"]) for c in paired["comparisons"]}
    for cid in cv["complete_candidate_ids"]:
        if cid not in {"REF_K01_ECOG_CLEAN", "REF_K02_AFT_ECOG_CLEAN"}:
            assert (cid, "REF_K01_ECOG_CLEAN") in pairs
            assert (cid, "REF_K02_AFT_ECOG_CLEAN") in pairs
    assert ("REF_K02_AFT_ECOG_CLEAN", "REF_K01_ECOG_CLEAN") in pairs
    for comp in paired["comparisons"]:
        b = comp["bootstrap"]
        assert b["bootstrap_delta_ci_95_low"] <= b["observed_primary_delta"] <= b["bootstrap_delta_ci_95_high"]
        assert comp["paired_fold_deltas"]["fold_count"] == 15
        assert np.isfinite(b["observed_primary_delta"])
    ref_comp = next(
        c for c in paired["comparisons"]
        if c["candidate"] == "REF_K02_AFT_ECOG_CLEAN" and c["champion"] == "REF_K01_ECOG_CLEAN"
    )
    assert ref_comp["bootstrap"]["observed_primary_delta"] == pytest.approx(
        0.014299861909, abs=1e-8
    )
    # Required local reference values remain consistent.
    assert cfg["local_references"]["K01_fixed_primary_c_index"] == pytest.approx(
        0.628566167345, abs=1e-12
    )
    assert cfg["local_references"]["K02_fixed_primary_c_index"] == pytest.approx(
        0.642866029254, abs=1e-12
    )


def test_m7_robustness_and_subgroup_evidence() -> None:
    cv = _load("m7_cv_results.json")
    rob = _load("m7_robustness_results.json")
    assert rob["schema_version"] == "m7-robustness-results-v1"
    scenarios = rob["scenarios_evaluated"]
    assert len(scenarios) == 13
    assert set(rob["stress_by_model"]) == set(cv["complete_candidate_ids"])
    for cid in cv["complete_candidate_ids"]:
        block = rob["stress_by_model"][cid]
        assert len(block["scenarios"]) == 13
        worst = min(
            scenarios,
            key=lambda sid: (block["scenarios"][sid]["stressed_primary_c_index"], sid),
        )
        assert block["worst_stress_scenario"] == worst
        assert block["worst_stress_primary"] == pytest.approx(
            block["scenarios"][worst]["stressed_primary_c_index"], abs=1e-12
        )
        for sid in scenarios:
            sc = block["scenarios"][sid]
            assert sc["fold_count"] == 15
            assert len(sc["folds"]) == 15
            assert sc["outcomes_unchanged"] is True
            assert sc["preprocessing_refit_on_stress"] is False
            assert sc["clean_fitted_pipeline_reused"] is True
            assert 0.5 < sc["stressed_primary_c_index"] < 0.75
            if sc["invariant_required"]:
                assert sc["all_folds_predictions_identical_to_clean"] is True
        assert block["mean_stressed_primary"] == pytest.approx(
            np.mean([block["scenarios"][sid]["stressed_primary_c_index"] for sid in scenarios]),
            abs=1e-12,
        )
    # Recomputed fixed reference robustness must match accepted M6/K02 references.
    k01 = rob["stress_by_model"]["REF_K01_ECOG_CLEAN"]
    k02 = rob["stress_by_model"]["REF_K02_AFT_ECOG_CLEAN"]
    assert k01["clean_primary_c_index"] == pytest.approx(0.6285661673447844, abs=1e-9)
    assert k02["clean_primary_c_index"] == pytest.approx(0.642866029254, abs=1e-9)
    assert k01["worst_stress_primary"] == pytest.approx(0.6209325704686913, abs=1e-9)
    assert k02["worst_stress_primary"] == pytest.approx(0.6382273329686489, abs=1e-9)
    # S06 subgroup diagnostics included for all complete candidates.
    s06 = rob["S06"]
    assert s06["eligible_count"] == 17 and s06["descriptive_only_count"] == 5
    assert set(s06["model_metrics"]) == set(cv["complete_candidate_ids"])
    for cid in cv["complete_candidate_ids"]:
        assert len(s06["model_metrics"][cid]) >= 17
    # S03 values present and invariant when required.
    for cid in cv["complete_candidate_ids"]:
        s03 = rob["S03"][cid]
        assert s03["paired_delta_stressed_minus_clean"] == pytest.approx(
            rob["stress_by_model"][cid]["scenarios"]["S03_input_ablation"]["paired_delta_stressed_minus_clean"],
            abs=1e-12,
        )
        if not s03["input_ablation_target_column_counts"]:
            assert s03["all_folds_predictions_identical_to_clean"] is True
    # Paired scenario comparisons against references exist for all non-reference candidates.
    for cid in cv["complete_candidate_ids"]:
        if cid in {"REF_K01_ECOG_CLEAN", "REF_K02_AFT_ECOG_CLEAN"}:
            continue
        assert "REF_K01_ECOG_CLEAN" in rob["paired_scenario_deltas_vs_references"][cid]
        assert "REF_K02_AFT_ECOG_CLEAN" in rob["paired_scenario_deltas_vs_references"][cid]
        assert set(rob["paired_scenario_deltas_vs_references"][cid]["REF_K01_ECOG_CLEAN"]) == set(scenarios)


def test_m7_ensemble_pilot_and_shortlist_evidence() -> None:
    cfg, _cfg_sha, specs = load_m7_config(CONFIG_PATH)
    ens = _load("m7_ensemble_pilot.json")
    assert ens["schema_version"] == "m7-ensemble-pilot-v1"
    assert ens["scope"]["separate_from_M9_full_ensemble_research"] is True
    assert ens["scope"]["outer_validation_weights_tuned"] is False
    assert ens["scope"]["normalization_fitted_on_training_only"] is True
    assert set(ens["ensembles"]) == {str(e["ensemble_id"]) for e in cfg["ensemble_pilot"]["ensembles"]}
    for eid, block in ens["ensembles"].items():
        assert block["weights"] == "equal"
        assert len(block["clean_fold_results"]) == 15
        assert block["summary"]["fold_count"] == 15
        assert len(block["scenarios"]) == 13
        assert 0.5 < block["summary"]["primary_mean_outer_fold_c_index"] < 0.75
        assert 0.5 < block["worst_stress_primary"] < 0.75
        for comp in block["clean_fold_results"]:
            assert comp["repeat_seed"] in {2027, 2028, 2029}
            assert 0 <= comp["outer_fold"] <= 4
    assert ens["bootstrap_protocol"]["bootstrap_replicates"] == 2000
    assert ens["paired_comparisons"]
    shortlist = _load("m7_recommended_shortlist.json")
    assert shortlist["schema_version"] == "m7-recommended-shortlist-v1"
    assert shortlist["no_automatic_promotion"] is True
    assert shortlist["verified_deployment_champion_remains"].startswith("K01")
    assert shortlist["k01_public_score_owner_reported"] == 0.66
    assert shortlist["k02_public_score_owner_reported"] == 0.66
    assert shortlist["kaggle_campaign_assessment"]["new_kaggle_notebook_or_submission_authorized"] is False
    assert shortlist["kaggle_campaign_assessment"]["public_leaderboard_used_for_tuning"] is False
    assert shortlist["recommended_shortlist_for_M8_M9"]
    assert "REF_K01_ECOG_CLEAN" in shortlist["recommended_shortlist_for_M8_M9"]
    assert "REF_K02_AFT_ECOG_CLEAN" in shortlist["recommended_shortlist_for_M8_M9"]
    comp = _load("m7_complementarity.json")
    assert comp["schema_version"] == "m7-complementarity-v1"
    assert "REF_K01_ECOG_CLEAN" in comp["leading_models"]
    assert "REF_K02_AFT_ECOG_CLEAN" in comp["leading_models"]
    assert comp["pairwise_within_fold_rank_correlations"]
    assert comp["scope"]["within_fold_only"] is True
    assert comp["scope"]["no_cross_fold_pooling_of_raw_risk_scores"] is True
    report = (REPORTS / "M7_domain_generalization.md").read_text(encoding="utf-8")
    assert "Owner-reported Kaggle public results" in report
    assert "K01 remains the verified deployment champion" in report
    assert "Stage A" in report and "Stage B" in report and "Stage C" in report
    assert "Stage D" in report and "Stage E" in report
    assert "No new Kaggle notebook/execution/submission" in report

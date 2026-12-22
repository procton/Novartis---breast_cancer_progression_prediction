from __future__ import annotations

import csv
import json
from pathlib import Path

import pytest

from novartis_pfs.modeling.contracts import verify_frozen_m3_framework
from novartis_pfs.modeling.m6_runner import load_m6_config
from novartis_pfs.deployment.k01_pipeline import sha256_file

REPO_ROOT = Path(__file__).resolve().parents[1]
DATA_ROOT = REPO_ROOT / "data"
REPORTS = REPO_ROOT / "reports"
CONFIG_PATH = REPO_ROOT / "configs" / "m6_advanced_survival_modeling.json"
M6_FILES = (
    "M6_advanced_survival_modeling.md",
    "m6_cv_results.json",
    "m6_paired_comparisons.json",
    "m6_robustness_results.json",
    "m6_complementarity.json",
    "m6_recommended_shortlist.json",
    "m6_candidate_comparison.csv",
    "m6_dependency_report.json",
    "m6_experiment_registry.json",
)


def _load_json(name: str) -> dict:
    return json.loads((REPORTS / name).read_text(encoding="utf-8"))


def test_m6_evidence_completeness_integrity_and_no_patient_ids() -> None:
    if not (DATA_ROOT / "train.csv").is_file():
        pytest.skip("local authorized data not present")
    config, config_sha, specs = load_m6_config(CONFIG_PATH)
    for name in M6_FILES:
        p = REPORTS / name
        assert p.is_file(), name
        assert p.stat().st_size > 0, name
    cv = _load_json("m6_cv_results.json")
    paired = _load_json("m6_paired_comparisons.json")
    rob = _load_json("m6_robustness_results.json")
    comp = _load_json("m6_complementarity.json")
    rec = _load_json("m6_recommended_shortlist.json")
    dep = _load_json("m6_dependency_report.json")
    reg = _load_json("m6_experiment_registry.json")

    assert cv["schema_version"] == "m6-cv-results-v1"
    assert cv["starting_checkpoint"] == config["starting_checkpoint"] == (
        "da841f99e2139490eba547947e251fe305567180"
    )
    assert cv["config_sha256"] == config_sha
    assert len(cv["experiment_fingerprint"]) == 64
    assert cv["complete_candidate_ids"] == cv["candidate_ids"]
    assert set(cv["complete_candidate_ids"]) == set(specs)
    assert len(cv["candidate_ids"]) == 19
    assert cv["failed_candidates"] == {}
    assert cv["owner_reported_external_evaluation"]["public_score"] == 0.66
    assert cv["owner_reported_external_evaluation"]["public_leaderboard_rank"] == 2926
    assert cv["owner_reported_external_evaluation"]["best_observed_public_score"] == 0.72
    assert cv["owner_reported_external_evaluation"]["gap_to_observed_leader"] == 0.06
    assert reg["owner_reported_external_evaluation"] == cv["owner_reported_external_evaluation"]
    assert reg["public_leaderboard_used_for_tuning"] is False
    assert reg["notebook_generated"] is False and reg["submission_generated"] is False
    assert cv["k01_benchmark_reproduction"]["status"] == "PASS"
    assert cv["k01_benchmark_reproduction"]["reproduced_primary"] == pytest.approx(
        0.628566167345, abs=1e-12
    )
    # Frozen framework and K01 reproducibility chain unchanged.
    contract, _bundle = verify_frozen_m3_framework(
        DATA_ROOT, REPO_ROOT / "configs" / "m3_validation.json", REPORTS / "m3_fold_manifest.json"
    )
    assert contract.m3_manifest_sha256 == (
        "a6828e4b6e7dd459703a67a914c08bbad2db87dccfc9e49697cecbaac672b210"
    )
    assert contract.configuration_file_sha256 == (
        "7b0e2f79eb3ceeebfeaad227ed06817479c293e5b1e790fb7838584951f40502"
    )
    assert sha256_file(REPO_ROOT / "notebooks" / "k01_ecog_calibration.ipynb") == (
        "7c64c497271d9f5069148ff85de5375b0e73bd85b48f90a8aabf408d9016f82f"
    )
    assert sha256_file(REPO_ROOT / "configs" / "k01_calibration.json") == (
        "3c86388f0f9255187c39737cbbe47a77556acb8638ccf935d02916dc6ab5b950"
    )
    for cid in cv["complete_candidate_ids"]:
        summary = cv["model_summaries"][cid]
        assert len(summary["fold_results"]) == 15
        assert summary["summary"]["fold_count"] == 15
        assert summary["all_fits_converged_or_completed"] is True
        # All 15 frozen outer folds valid with exact expected split fingerprints.
        from novartis_pfs.modeling.contracts import validate_experiment_results

        validate_experiment_results(
            summary["fold_results"], contract.expected_folds, model_id=cid
        )

    assert paired["schema_version"] == "m6-paired-comparisons-v1"
    assert paired["bootstrap_protocol"]["bootstrap_replicates"] == 2000
    assert paired["bootstrap_protocol"]["seed"] == 3201
    assert paired["bootstrap_protocol"]["common_weights_across_models_and_repeats"] is True
    pairs = {(c["candidate"], c["champion"]) for c in paired["comparisons"]}
    for champion in ("K01_ECOG_FIXED", "REF_B01", "REF_B02", "C_SHARED_TRANSFER_V2"):
        assert any(ch == champion for _cand, ch in pairs)
        for cid in cv["complete_candidate_ids"]:
            if cid != champion:
                assert (cid, champion) in pairs

    assert rob["schema_version"] == "m6-robustness-results-v1"
    assert "K01_ECOG_FIXED" in rob["shortlist"]
    for cid in rob["shortlist"]:
        assert cid in cv["complete_candidate_ids"]
        block = rob["stress"][cid]
        assert len(block["scenarios"]) == len(rob["scenarios_evaluated"])
        for scenario_id, scenario in block["scenarios"].items():
            assert scenario["fold_count"] == 15
            assert scenario["outcomes_unchanged"] is True
            assert scenario["preprocessing_refit_on_stress"] is False
            if scenario["invariant_required"]:
                assert scenario["all_folds_predictions_identical_to_clean"] is True
    for required_scenario in (
        "S01",
        "S02_75pct",
        "S02_50pct",
        "S04",
        "S05d_longitudinal_absent",
        "S05e_prior_history_absent",
        "S03_input_ablation",
        "K01_S_ECOG_DROPOUT",
        "K01_S_ECOG_BASELINE_ONLY",
        "K01_S_ECOG_FOLLOWUP_ONLY",
    ):
        assert required_scenario in rob["scenarios_evaluated"]
    s06 = rob["S06"]
    assert s06["eligible_count"] == 17 and s06["descriptive_only_count"] == 5
    assert set(s06["model_metrics"]) == set(cv["complete_candidate_ids"])

    assert comp["schema_version"] == "m6-complementarity-v1"
    assert "K01_ECOG_FIXED" in comp["leading_models"]
    assert comp["scope"]["within_fold_only"] is True
    assert comp["scope"]["no_cross_fold_pooling_of_raw_risk_scores"] is True
    assert len(comp["pairwise_within_fold_rank_correlations"]) > 0
    assert rec["schema_version"] == "m6-recommended-shortlist-v1"
    assert rec["no_automatic_promotion"] is True
    assert rec["deployment_champion_pending_review"] == "K01_ECOG_FIXED"
    assert rec["best_overall_candidate"] is not None
    assert rec["best_alternative_objective_candidate"] is not None
    assert rec["most_robust_candidate"] is not None
    assert rec["k02_campaign_assessment"]["status"] in {
        "recommend_exploratory_K02_pending_Architect_review",
        "cautious_exploratory_signal_only",
        "not_yet_supported",
        "not_recommended_due_to_robustness_or_uncertainty",
    }
    assert dep["c3_survival_forest"]["status"] == "blocked_dependency_unavailable"
    assert dep["c3_survival_forest"]["evaluated"] is False
    assert dep["new_dependencies_installed_for_m6"] is False

    # No patient IDs from train/test may appear in committed M6 artifacts.
    ids: set[str] = set()
    for filename in ("train.csv", "test.csv"):
        with (DATA_ROOT / filename).open(newline="", encoding="utf-8") as handle:
            reader = csv.reader(handle)
            next(reader)
            for row in reader:
                ids.add(row[0])
    assert len(ids) == 1152
    for name in M6_FILES:
        text = (REPORTS / name).read_text(encoding="utf-8")
        assert not any(pid in text for pid in ids), name

    report = (REPORTS / "M6_advanced_survival_modeling.md").read_text(encoding="utf-8")
    assert "Owner-reported" in report
    assert "0.66" in report and "2926" in report and "0.72" in report
    assert "blocked" in report.lower() and "survival random forest" in report.lower()
    assert "No patient identifiers" in report
    assert "K01 remains the deployment champion pending Architect review" in report

from __future__ import annotations

import json
from pathlib import Path

import pandas as pd
import pytest


ROOT = Path(__file__).resolve().parents[1]
REPORT = ROOT / "reports/m19r_development_diagnostic_results.json"
COVERAGE = ROOT / "reports/m19r_development_feature_coverage.csv"
FREEZE = ROOT / "reports/m19r_pass1_freeze.json"
PASS1 = ROOT / "reports/m19r_first_principles_assessment.md"


def test_pass1_freeze_is_verified() -> None:
    import hashlib

    payload = json.loads(FREEZE.read_text(encoding="utf-8"))
    assert payload["frozen_before_systematic_pass2"] is True
    assert payload["pass1_sha256"] == hashlib.sha256(PASS1.read_bytes()).hexdigest()
    assert payload["review_checkpoint"] == "420dc358df2f39eedf933748a308c570778efd76"


def test_diagnostic_scope_metric_and_k03_reproduction() -> None:
    report = json.loads(REPORT.read_text(encoding="utf-8"))
    assert report["scope"] == {
        "development_patients": 974,
        "frozen_folds": 15,
        "confirmation_access": False,
        "hidden_test_access": False,
        "new_model_training": False,
        "new_survival_optimization": False,
        "new_candidate_selection": False,
        "aggregate_only_no_patient_identifiers": True,
    }
    assert report["metric_verification"]["absolute_vs_landmark_relative_first_fold_max_abs_c_index_diff"] == 0.0
    ensemble = report["k03_pair_decomposition"]["components"]["ensemble"]
    assert ensemble["primary_mean_of_fold_c_index"] == pytest.approx(0.6499275292421289, abs=1e-12)
    assert ensemble["categories"]["all"]["pairs_15_fold_total"] == 183536
    assert ensemble["categories"]["event_event"]["pairs_15_fold_total"] == 78758
    assert ensemble["categories"]["event_censor"]["pairs_15_fold_total"] == 104778


def test_pair_decomposition_completeness_and_quantified_ecdf_ties() -> None:
    report = json.loads(REPORT.read_text(encoding="utf-8"))
    for component in report["k03_pair_decomposition"]["components"].values():
        categories = component["categories"]
        assert categories["event_event"]["pairs_15_fold_total"] + categories["event_censor"]["pairs_15_fold_total"] == categories["all"]["pairs_15_fold_total"]
        for axis in ("initial_stage_iv", "age_70_or_older", "baseline_ecog_ge_1"):
            assert categories[f"{axis}__same_group"]["pairs_15_fold_total"] + categories[f"{axis}__cross_group"]["pairs_15_fold_total"] == categories["all"]["pairs_15_fold_total"]
    ecdf = report["ecdf_summary"]["components"]
    ranking = ecdf["component_c_rank_transfer"]
    assert ranking["validation_raw_tie_excess_total"] == 0
    assert ranking["validation_normalized_tie_excess_total"] == 584
    assert ranking["validation_normalized_tie_excess_fraction"]["mean"] == pytest.approx(0.19977428583117093, abs=1e-12)


def test_coverage_and_reports_are_aggregate_only() -> None:
    coverage = pd.read_csv(COVERAGE)
    assert len(coverage) == 291
    assert "USUBJID" not in set(coverage["feature"])
    assert "PROGRESS" not in set(coverage["feature"])
    assert "PROGRESSDAY" not in set(coverage["feature"])
    for path in (REPORT, COVERAGE):
        text = path.read_text(encoding="utf-8")
        assert "USUBJID" not in text
        assert "clean_predictions" not in text
        assert "training_reference_scores" not in text
    protected = json.loads(REPORT.read_text(encoding="utf-8"))["protected_artifact_verification"]
    assert protected["all_checks_passed"] is True
    assert protected["raw_csv_files_verified"] == 19
    assert protected["private_m9_4b_artifacts_hash_only_verified"] == 4
    assert protected["private_contents_parsed"] is False
    assert protected["submission_csv_absent"] is True


def test_determinism_verification_record() -> None:
    payload = json.loads((ROOT / "reports/m19r_determinism_verification.json").read_text(encoding="utf-8"))
    assert payload["core_diagnostic_payload_equal"] is True
    assert payload["coverage_csv_equal"] is True
    assert len(payload["core_diagnostic_payload_sha256"]) == 64

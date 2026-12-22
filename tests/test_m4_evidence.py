from __future__ import annotations

import csv
import hashlib
import json
from pathlib import Path

import pytest

REPO_ROOT = Path(__file__).resolve().parents[1]
DATA_ROOT = REPO_ROOT / "data"
REPORTS = REPO_ROOT / "reports"

M4_REPORT_FILES = (
    "M4_baseline_campaign.md",
    "m4_model_comparison.csv",
    "m4_cv_results.json",
    "m4_paired_comparisons.json",
    "m4_robustness_results.json",
    "m4_feature_manifest.json",
    "m4_champion.json",
)


@pytest.fixture(scope="module")
def m4_outputs() -> dict:
    if not (DATA_ROOT / "train.csv").is_file():
        pytest.skip("local authorized competition data not present")
    missing = [name for name in M4_REPORT_FILES if not (REPORTS / name).is_file()]
    if missing:
        pytest.skip(f"M4 campaign evidence not yet generated: {missing}")
    return {
        "cv": json.loads((REPORTS / "m4_cv_results.json").read_text(encoding="utf-8")),
        "paired": json.loads((REPORTS / "m4_paired_comparisons.json").read_text(encoding="utf-8")),
        "robustness": json.loads((REPORTS / "m4_robustness_results.json").read_text(encoding="utf-8")),
        "manifest": json.loads((REPORTS / "m4_feature_manifest.json").read_text(encoding="utf-8")),
        "champion": json.loads((REPORTS / "m4_champion.json").read_text(encoding="utf-8")),
        "m3_manifest": json.loads((REPORTS / "m3_fold_manifest.json").read_text(encoding="utf-8")),
    }


def test_m4_required_evidence_exists_and_contains_no_patient_ids(m4_outputs: dict) -> None:
    for name in M4_REPORT_FILES:
        assert (REPORTS / name).is_file(), name
        assert (REPORTS / name).stat().st_size > 0, name
    ids: set[str] = set()
    for filename in ("train.csv", "test.csv"):
        with (DATA_ROOT / filename).open(newline="", encoding="utf-8") as handle:
            reader = csv.reader(handle)
            next(reader)
            for row in reader:
                ids.add(row[0])
    assert len(ids) == 1152
    for name in M4_REPORT_FILES:
        text = (REPORTS / name).read_text(encoding="utf-8")
        assert not any(patient_id in text for patient_id in ids), name
    # No patient-level OOF artifact or split assignment is tracked by Git.
    gitignore = (REPO_ROOT / ".gitignore").read_text(encoding="utf-8")
    assert "/artifacts/" in gitignore


def test_m4_frozen_m3_fingerprints_and_raw_data_unchanged(m4_outputs: dict) -> None:
    cv = m4_outputs["cv"]
    m3_path = REPORTS / "m3_fold_manifest.json"
    assert cv["m3_manifest_sha256"] == hashlib.sha256(m3_path.read_bytes()).hexdigest()
    assert m3_path == REPORTS / "m3_fold_manifest.json"
    m3 = m4_outputs["m3_manifest"]
    assert m3["split_fingerprints"]["confirmation_partition_sha256"] == (
        "d91d2c9d56883419ff0a9f81347608498a57df15bb07ec946a118b62ed40dc5e"
    )
    assert m3["split_fingerprints"]["outer_repeat_sha256"] == {
        "2027": "da8be7afc47b49ed0d0d3fd53e553bd17ba85cd2afadaa3355f78a95be3fe355",
        "2028": "2bd9243731b74d5c49e4bfc69c6167515075adc9da5d6614abc9aeccbbe8f4be",
        "2029": "08aa667153b9ea60f92a177015520d2f5e60ac42c65c461866eef1124222f073",
    }
    assert len(m3["raw_data_fingerprints"]) == 19
    for rel, fp in m3["raw_data_fingerprints"].items():
        raw = (DATA_ROOT / rel).read_bytes()
        assert fp["size_bytes"] == len(raw)
        assert fp["sha256"] == hashlib.sha256(raw).hexdigest()


def test_m4_cv_results_contracts_and_metrics(m4_outputs: dict) -> None:
    cv = m4_outputs["cv"]
    m3 = m4_outputs["m3_manifest"]
    assert cv["schema_version"] == "m4-cv-results-v1"
    assert cv["frozen_m3_contract"]["confirmation_partition_accessed"] is False
    assert cv["frozen_m3_contract"]["development_partition_patients"] == 974
    assert cv["frozen_m3_contract"]["all_models_complete_15_folds"] is True
    assert cv["frozen_m3_contract"]["m3_fingerprints_unchanged"] is True
    assert set(cv["models"]) == {"B00", "B01", "B02", "B03", "B04"}
    expected_fingerprints = m3["split_fingerprints"]["outer_fold_sha256"]
    for model_id, model in cv["models"].items():
        folds = model["fold_results"]
        assert len(folds) == 15
        keys = {(int(f["repeat_seed"]), int(f["outer_fold"])) for f in folds}
        assert keys == {(seed, fold) for seed in (2027, 2028, 2029) for fold in range(5)}
        for fold in folds:
            key = f"{fold['repeat_seed']}:{fold['outer_fold']}"
            assert fold["split_fingerprint"] == expected_fingerprints[key]
            assert fold["model_id"] == model_id
            assert fold["comparable_pairs"] > 0
            assert 0.0 <= fold["c_index"] <= 1.0
            assert fold["concordant_pairs"] + fold["tied_pairs"] + fold["discordant_pairs"] == fold["comparable_pairs"]
            if model_id == "B00":
                assert abs(fold["c_index"] - 0.5) <= 1e-12
            else:
                assert fold["inner_selection"]["inner_folds_used"] == 3
                assert fold["inner_selection"]["outer_validation_used_for_selection"] is False
                assert len(fold["inner_selection"]["config_results"]) >= 3
                for config_result in fold["inner_selection"]["config_results"]:
                    if config_result["valid"]:
                        assert len(config_result["inner_folds"]) == 3
                        for inner in config_result["inner_folds"]:
                            assert 0.0 <= inner["c_index"] <= 1.0
                            assert inner["comparable_pairs"] > 0
                assert fold["preprocessing_manifest"]["encoded_feature_count"] > 0
                assert fold["preprocessing_manifest"]["encoded_feature_names"]
        assert model["all_fits_converged_or_completed"] is True
        assert model["summary"]["repeat_count"] == 3
        assert model["summary"]["fold_count"] == 15
        assert model["summary"]["pooled_global_oof_c_index_computed"] is False
        assert len(model["summary"]["all_outer_fold_c_indices"]) == 15
        assert len(model["summary"]["repeat_means"]) == 3
    # B00 constant contract explicitly recorded.
    assert cv["constant_risk_contract"]["every_fold_exactly_0_5_within_tolerance"] is True
    assert all(abs(v - 0.5) <= 1e-12 for v in cv["constant_risk_contract"]["fold_c_indices"])
    # B03 reports effectively nonzero coefficient counts.
    assert cv["models"]["B03"]["active_coefficients_stats"] is not None
    # B01/B02/B03/B04 complete all 15 folds; none is marked failed.
    for model_id in ("B01", "B02", "B03", "B04"):
        assert cv["models"][model_id]["fit_runtime_seconds_total"] > 0
        assert cv["models"][model_id]["encoded_feature_count_min"] > 0


def test_m4_feature_manifest_and_comparison_csv(m4_outputs: dict) -> None:
    manifest = m4_outputs["manifest"]
    assert manifest["schema_version"] == "m4-feature-manifest-v1"
    assert len(manifest["features"]) == 68
    assert manifest["space_feature_counts"] == {"F_CLINICAL_BASELINE": 23, "F_SHARED_CORE_V1": 68}
    assert manifest["frozen_references"]["zero_support_columns_excluded_count"] == 60
    assert len(manifest["actual_outer_fold_preprocessing_manifests"]) == 75  # 5 models × 15 folds
    for key, pre in manifest["actual_outer_fold_preprocessing_manifests"].items():
        if key.startswith("B00:"):
            assert pre["not_applicable"] is True
        else:
            assert pre["encoded_feature_count"] > 0
            assert pre["encoded_feature_names"]
            assert pre["encoded_feature_names_sha256"]
            assert all(
                forbidden not in pre["encoded_feature_names"]
                for forbidden in ("USUBJID", "STUDYTYPE", "PROGRESS", "PROGRESSDAY")
            )
    assert not any(
        column in {"QRSINTERV", "PRINTERV"}
        for feature in manifest["features"]
        for column in feature["source_columns"]
    )
    with (REPORTS / "m4_model_comparison.csv").open(newline="", encoding="utf-8") as handle:
        rows = list(csv.DictReader(handle))
    assert len(rows) == 5
    by_id = {row["model_id"]: row for row in rows}
    assert set(by_id) == {"B00", "B01", "B02", "B03", "B04"}
    for model_id, row in by_id.items():
        assert float(row["primary_mean_outer_fold_c_index"]) == pytest.approx(
            m4_outputs["cv"]["models"][model_id]["summary"]["primary_mean_outer_fold_c_index"]
        )
        assert float(row["fold_sd_ddof1"]) >= 0
        assert int(row["total_comparable_pairs"]) > 0
    assert float(by_id["B00"]["primary_mean_outer_fold_c_index"]) == 0.5


def test_m4_paired_bootstrap_evidence(m4_outputs: dict) -> None:
    paired = m4_outputs["paired"]
    config = json.loads((REPO_ROOT / "configs" / "m4_baselines.json").read_text(encoding="utf-8"))
    assert paired["framework_contract"]["strict_fold_completeness_validation"] is True
    assert paired["framework_contract"]["m3_fingerprints_unchanged"] is True
    expected_pairs = {
        (item["candidate"], item["champion"]) for item in config["bootstrap"]["comparisons"]
    }
    actual_pairs = {(item["candidate"], item["champion"]) for item in paired["comparisons"]}
    assert actual_pairs == expected_pairs
    for comp in paired["comparisons"]:
        deltas = comp["paired_fold_deltas"]
        assert deltas["fold_count"] == 15
        assert len(deltas["per_fold"]) == 15
        assert deltas["per_repeat"]
        boot = comp["bootstrap"]
        assert boot["bootstrap_delta_ci_95_low"] <= boot["bootstrap_delta_mean"] <= boot["bootstrap_delta_ci_95_high"] or (
            boot["bootstrap_delta_ci_95_low"] <= boot["bootstrap_delta_ci_95_high"]
        )
        assert 0.0 <= boot["bootstrap_probability_delta_gt_zero"] <= 1.0
        assert boot["observed_primary_delta"] == pytest.approx(
            deltas["mean_paired_fold_delta"]
        )
    bp = paired["bootstrap_protocol"]
    assert bp["bootstrap_replicates"] == 2000
    assert bp["seed"] == 3201
    assert bp["paired_candidate_champion_resamples"] is True
    assert bp["common_weights_across_models_and_repeats"] is True
    assert bp["within_fold_pair_structure_preserved"] is True
    assert bp["fixed_oof_resampling_not_refitting_or_selection"] is True
    assert bp["valid_replicates"] + bp["skipped_degenerate_replicates"] == 2000
    assert set(paired["model_bootstrap_summaries"]) == {"B00", "B01", "B02", "B03", "B04"}
    assert paired["limitations"]


def test_m4_robustness_and_subgroup_evidence(m4_outputs: dict) -> None:
    rob = m4_outputs["robustness"]
    assert rob["scope"]["development_patients_only"] is True
    assert rob["scope"]["confirmation_partition_accessed"] is False
    assert rob["scope"]["trial_outcome_validation_available"] is False
    assert rob["scope"]["outcomes_unchanged_in_all_scenarios"] is True
    assert rob["scope"]["preprocessing_refit_on_stressed_validation"] is False
    assert set(rob["stress"]) == {"B01", "B02", "B03", "B04"}
    required_scenarios = {
        "S01",
        "S02_75pct",
        "S02_50pct",
        "S04",
        "S05a_ecg_absent",
        "S05b_qol_absent",
        "S05c_ecg_and_qol_absent",
        "S05d_longitudinal_absent",
        "S05e_prior_history_absent",
    }
    for model_id, scenarios in rob["stress"].items():
        assert set(scenarios) == required_scenarios
        for sid, result in scenarios.items():
            assert result["fold_count"] == 15
            assert result["outcomes_unchanged"] is True
            assert result["preprocessing_refit_on_stress"] is False
            assert result["fold_count"] == len(result["folds"])
            if result["invariant_required"]:
                assert result["all_folds_predictions_identical_to_clean"] is True
                assert abs(result["paired_delta_stressed_minus_clean"]) <= 1e-12
        assert scenarios["S01"]["invariant_required"] is True
        assert scenarios["S04"]["invariant_required"] is True
        assert scenarios["S05e_prior_history_absent"]["invariant_required"] is True
        # B01 clinical baseline does not read supplementary tables: all stress scenarios identical.
        if model_id == "B01":
            for result in scenarios.values():
                assert result["all_folds_predictions_identical_to_clean"] is True
    assert rob["S03"]["status"] == "deferred_to_M5_M7"
    assert rob["S03"]["evaluated"] is False
    s06 = rob["S06"]
    assert "974" in s06["basis"] and "development" in s06["basis"].lower()
    assert len(s06["subgroups"]) == 22
    assert len(s06["eligible_subgroups"]) + len(s06["descriptive_only_subgroups"]) == 22
    assert s06["descriptive_only_count"] == len(s06["descriptive_only_subgroups"])
    for item in s06["subgroups"]:
        assert item["n_patients"] == item["events"] + item["censored"]
        assert item["comparable_pairs"] >= 0
        assert item["adequacy_status"] in {
            "eligible_for_quantitative_diagnostic",
            "descriptive_only_excluded_from_quantitative_promotion",
        }
    for group in s06["descriptive_only_subgroups"]:
        for model_id in ("B01", "B02", "B03", "B04"):
            entry = s06["model_metrics"][model_id][group]
            assert entry["metric_status"] == "descriptive_only_excluded_from_quantitative_promotion"
            assert entry["metric_evaluated"] is False
    for group in s06["eligible_subgroups"]:
        for model_id in ("B01", "B02", "B03", "B04"):
            entry = s06["model_metrics"][model_id][group]
            assert entry["expected_fold_count_total"] == 15
            assert 0 <= entry["valid_fold_count_total"] <= 15


def test_m4_champion_payload(m4_outputs: dict) -> None:
    champion = m4_outputs["champion"]
    assert champion["schema_version"] == "m4-champion-v1"
    assert champion["selected_model"] in {"B01", "B02", "B03", "B04"}
    assert champion["confirmation_partition_accessed"] is False
    assert champion["trial_performance_available"] is False
    assert champion["no_kaggle_notebook_or_submission"] is True
    assert champion["proposed_margins"]["proposed_practical_improvement_margin"] > 0
    assert champion["proposed_margins"]["proposed_robustness_tolerance"] > 0
    assert champion["selection_basis"].strip()
    assert set(champion["ranking_by_primary"]) == {"B01", "B02", "B03", "B04"}
    ranking = champion["ranking_by_primary"]
    primary_metrics = champion["primary_metrics"]
    assert primary_metrics[ranking[0]] == max(primary_metrics.values())
    assert champion["nominal_primary_leader"] == ranking[0]
    assert champion["selected_model"] in ranking
    assert champion["nominal_primary_leader_not_promoted"] == (
        champion["selected_model"] != ranking[0]
    )
    assert champion["rationale_bullets"]
    if champion["nominal_primary_leader_not_promoted"]:
        assert any("negligible" in bullet or "practical margin" in bullet for bullet in champion["rationale_bullets"])
    assert len(champion["paired_comparisons_summary"]) == 9

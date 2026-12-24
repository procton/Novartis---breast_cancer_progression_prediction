from __future__ import annotations

import csv
import hashlib
import json
import re
from pathlib import Path

from novartis_pfs.modeling.m8c_clinical import (
    build_clinical_evidence_registry,
    build_clinical_feature_audit,
    build_pseudo_domain_protocol,
)

REPO_ROOT = Path(__file__).resolve().parents[1]
REPORTS = REPO_ROOT / "reports"
CONFIG_PATH = REPO_ROOT / "configs" / "m8c_clinical_domain_generalization.json"
DATA_ROOT = REPO_ROOT / "data"


def _sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _load(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))


def test_m8c_required_deliverables_schemas_and_results_present() -> None:
    required = [
        CONFIG_PATH,
        REPORTS / "m8c_clinical_evidence_registry.json",
        REPORTS / "m8c_clinical_feature_audit.json",
        REPORTS / "m8c_pseudo_domain_protocol.json",
        REPORTS / "m8c_cv_results.json",
        REPORTS / "m8c_transfer_results.json",
        REPORTS / "m8c_robustness_results.json",
        REPORTS / "m8c_complementarity.json",
        REPORTS / "m8c_candidate_comparison.csv",
        REPORTS / "M8C_1_2_clinical_domain_generalization.md",
        REPORTS / "m8c_stage_b_screening.json",
    ]
    for path in required:
        assert path.is_file(), path
    config_sha = _sha(CONFIG_PATH)
    assert _load(REPORTS / "m8c_clinical_evidence_registry.json") == build_clinical_evidence_registry()
    assert _load(REPORTS / "m8c_clinical_feature_audit.json") == build_clinical_feature_audit()
    assert _load(REPORTS / "m8c_pseudo_domain_protocol.json") == build_pseudo_domain_protocol()

    cv = _load(REPORTS / "m8c_cv_results.json")
    assert cv["schema_version"] == "m8c-cv-results-v1"
    assert cv["config_sha256"] == config_sha
    assert cv["frozen_m3_contract"]["development_partition_patients"] == 974
    assert cv["frozen_m3_contract"]["confirmation_patients_untouched"] == 172
    assert cv["frozen_m3_contract"]["confirmation_partition_accessed"] is False
    assert cv["frozen_m3_contract"]["test_data_accessed"] is False
    assert cv["stage_a_verification"]["all_stage_a_checks_passed"] is True
    assert cv["stage_a_verification"]["solver_zero_prior_parity"]["status"] == "PASS"
    expected_ids = {
        "REF_K01_ECOG_FIXED",
        "REF_K02_AFT_XGB_ECOG_FIXED",
        "REF_K03_THREE_FAMILY_ENSEMBLE",
        "M8C_COMPACT_RIDGE_NO_PRIOR",
        "M8C_COMPACT_RIDGE_LITERATURE_PRIOR",
        "M8C_EXTENDED_RIDGE_NO_PRIOR",
        "M8C_EXTENDED_RIDGE_LITERATURE_PRIOR",
        "M8C_EXTENDED_SOFT_DIRECTION_COX",
        "M8C_XGBCOX_EXTENDED_STRONG",
    }
    assert set(cv["candidate_ids"]) == expected_ids
    assert set(cv["complete_candidate_ids"]) == expected_ids
    assert cv["failed_candidates"] == {}
    assert cv["stage_b_screening"]["payload"]["proceed_to_stage_c"] is True
    ms = cv["model_summaries"]
    assert set(ms) == expected_ids
    for cid in expected_ids:
        assert len(ms[cid]["fold_results"]) == 15
        assert ms[cid]["all_folds_complete"] is True
        assert ms[cid]["all_folds_finite_predictions"] is True
        assert len(ms[cid]["scenario_means"]) == 13
        assert 0.0 <= ms[cid]["summary"]["primary_mean_outer_fold_c_index"] <= 1.0
        assert 0.0 <= ms[cid]["worst_stressed_primary"] <= 1.0
    # Accepted references are exact.
    assert abs(ms["REF_K01_ECOG_FIXED"]["summary"]["primary_mean_outer_fold_c_index"] - 0.628566167345) <= 1e-12
    assert abs(ms["REF_K02_AFT_XGB_ECOG_FIXED"]["summary"]["primary_mean_outer_fold_c_index"] - 0.642866029254) <= 1e-12
    assert abs(ms["REF_K03_THREE_FAMILY_ENSEMBLE"]["summary"]["primary_mean_outer_fold_c_index"] - 0.649927529242) <= 1e-12
    assert abs(ms["REF_K03_THREE_FAMILY_ENSEMBLE"]["same_fold_2027_c_index"] - 0.656512461210) <= 1e-12
    assert abs(ms["REF_K03_THREE_FAMILY_ENSEMBLE"]["worst_stressed_primary"] - 0.642222758886) <= 1e-12
    assert abs(ms["REF_K03_THREE_FAMILY_ENSEMBLE"]["mean_stressed_primary"] - 0.647185483631) <= 1e-12
    assert cv["integrity"]["confirmation_partition_accessed"] is False
    assert cv["integrity"]["hidden_test_accessed"] is False
    assert cv["integrity"]["masked_code_mapping_performed"] is False
    assert cv["integrity"]["kaggle_notebook_generated"] is False
    assert cv["integrity"]["gpu_campaign_executed"] is False
    assert cv["integrity"]["submission_generated"] is False
    assert cv["integrity"]["m9_advanced"] is False
    # Paired comparisons include core references and matched prior/no-prior pairs.
    comparisons = {(c["candidate"], c["champion"]): c for c in cv["paired_comparisons"]["comparisons"]}
    assert ("REF_K02_AFT_XGB_ECOG_FIXED", "REF_K01_ECOG_FIXED") in comparisons
    assert ("REF_K03_THREE_FAMILY_ENSEMBLE", "REF_K02_AFT_XGB_ECOG_FIXED") in comparisons
    for pair in cv["paired_comparisons"]["matched_no_prior_pairs"]:
        assert tuple(pair) in comparisons
    assert cv["paired_comparisons"]["bootstrap_protocol"]["valid_replicates"] == 2000
    assert cv["paired_comparisons"]["bootstrap_protocol"]["bootstrap_replicates"] == 2000
    for c in comparisons.values():
        assert -1.0 <= c["bootstrap"]["observed_primary_delta"] <= 1.0


def test_m8c_transfer_robustness_complementarity_and_csv_contracts() -> None:
    cv = _load(REPORTS / "m8c_cv_results.json")
    complete_ids = set(cv["complete_candidate_ids"])
    tr = _load(REPORTS / "m8c_transfer_results.json")
    assert tr["schema_version"] == "m8c-transfer-results-v1"
    assert len(tr["domain_support"]) == 16
    assert tr["sample_size_matched_control_protocol"]["fit_preprocessing_on_control_only"] is True
    assert tr["sample_size_matched_control_protocol"]["evaluate_same_target_validation_subset"] is True
    assert tr["within_domain_oof"]["model_metrics"].keys() == complete_ids
    exp = tr["transfer_experiments"]
    assert "stage_b_screening_repeat_2027" in exp and "stage_c_repeated_validation_all_15_folds" in exp
    stage_c = exp["stage_c_repeated_validation_all_15_folds"]
    assert len(stage_c["models"]) == 7
    all_pairs = 0
    evaluated_pairs = 0
    for mid, pairs in stage_c["models"].items():
        assert len(pairs) == 16
        for pid, item in pairs.items():
            all_pairs += 1
            if item["status"] == "skipped_insufficient_domain_support":
                assert item["eligible_fold_count"] == 0
                assert item["skipped_fold_count"] >= 0
                continue
            evaluated_pairs += 1
            assert item["status"] == "evaluated_on_eligible_folds"
            assert item["eligible_fold_count"] > 0
            for fold in item["folds"]:
                assert fold["source_train_n"] == fold["control_train_n"]
                assert fold["source_train_n"] >= 30
                assert fold["target_validation_n"] > 0
                assert fold["target_comparable_pairs"] >= 50
                assert fold["source_model_target_c_index"] is not None
                assert fold["sample_size_matched_control_target_c_index"] is not None
                assert abs(fold["delta_source_minus_control"] - (fold["source_model_target_c_index"] - fold["sample_size_matched_control_target_c_index"])) <= 1e-12
                assert 0.0 <= fold["control_overlap_fraction_with_source"] <= 1.0
            # Skipped/failed folds explicit; pairs should cover all available folds.
            assert item["eligible_fold_count"] + item["skipped_fold_count"] <= 15
    assert all_pairs == 7 * 16
    assert evaluated_pairs >= 7 * 14
    # Chemotherapy yes domain explicitly inadequate and skipped; not defaulted as healthy/absent.
    support = {r["domain"]: r for r in tr["domain_support"]}
    assert support["chemotherapy_class_yes"]["adequacy_status"] == "inadequate_descriptive_only_skipped_for_transfer"
    assert support["chemotherapy_class_yes"]["definition_uses_outcome"] is False
    assert "missing_exclusions" in tr["missing_exclusion_and_availability_notes"]
    # All definitions outcome-independent.
    for rec in tr["domain_support"]:
        assert rec["definition_uses_outcome"] is False
    # Stage B transfer subset exists and has repeat-2027 only.
    stage_b = exp["stage_b_screening_repeat_2027"]
    assert stage_b["scope"]["repeat_seeds"] == [2027]

    rob = _load(REPORTS / "m8c_robustness_results.json")
    assert rob["schema_version"] == "m8c-robustness-results-v1"
    assert len(rob["scenarios_evaluated"]) == 13
    assert set(rob["stress_by_model"]) == complete_ids
    for cid in complete_ids:
        assert len(rob["stress_by_model"][cid]["scenarios"]) == 13
        assert abs(rob["stress_by_model"][cid]["clean_primary_c_index"] - rob["stress_by_model"][cid]["scenarios"]["S01"]["clean_primary_c_index"]) <= 1e-12
    # Restricted clinical M8C/K01/K02 spaces are S03-invariant; accepted K03 includes a different M7 component behavior and is preserved unchanged.
    assert all(
        v["all_folds_predictions_identical_to_clean"]
        for cid, v in rob["S03"].items()
        if cid != "REF_K03_THREE_FAMILY_ENSEMBLE"
    )
    assert "REF_K03_THREE_FAMILY_ENSEMBLE" in rob["S03"]
    assert rob["S06"]["status"].startswith("evaluated")

    comp = _load(REPORTS / "m8c_complementarity.json")
    assert comp["schema_version"] == "m8c-complementarity-v1"
    assert comp["primary_reference"] == "REF_K03_THREE_FAMILY_ENSEMBLE"
    assert set(comp["by_candidate"]) == complete_ids
    assert comp["by_candidate"]["REF_K03_THREE_FAMILY_ENSEMBLE"]["mean_within_fold_spearman_vs_reference"] == 1.0
    for cid in complete_ids:
        item = comp["by_candidate"][cid]
        assert len(item["fold_details"]) == 15
        assert item["total_disagreement_pairs"] >= 0
        if cid != "REF_K03_THREE_FAMILY_ENSEMBLE":
            assert item["mean_within_fold_spearman_vs_reference"] is not None
            assert item["mean_rank_disagreement_vs_reference"] is not None
            assert item["candidate_concordance_on_reference_disagreement_pairs"] is not None

    with (REPORTS / "m8c_candidate_comparison.csv").open(newline="", encoding="utf-8") as handle:
        rows = list(csv.DictReader(handle))
    assert len(rows) == len(complete_ids)
    assert {r["candidate_id"] for r in rows} == complete_ids
    fields = set(rows[0].keys())
    for field in (
        "clean_primary_mean_outer_fold_c_index",
        "same_fold_2027_c_index",
        "delta_vs_k03_clean_primary",
        "worst_stressed_c_index",
        "mean_stressed_c_index",
        "mean_within_fold_spearman_vs_k03",
        "k03_disagreement_pairs",
        "candidate_concordance_on_k03_disagreement_pairs",
    ):
        assert field in fields
    k03_rows = [r for r in rows if r["candidate_id"] == "REF_K03_THREE_FAMILY_ENSEMBLE"]
    assert len(k03_rows) == 1 and float(k03_rows[0]["delta_vs_k03_clean_primary"]) == 0.0

    md = (REPORTS / "M8C_1_2_clinical_domain_generalization.md").read_text(encoding="utf-8")
    for token in (
        "M8C.1-M8C.2", "clinical evidence registry", "Weak priors", "Efron",
        "Stage A", "Stage B", "Stage C", "13 frozen scenarios",
        "sample-size-matched", "within-domain", "Complementarity with K03",
        "Failed/neutral", "confirmation", "no M9", "K03 remains", "limitations",
    ):
        assert token.lower() in md.lower(), token
    assert "numpy-scipy-efron-prior-cox-v1" in md
    assert "0.649927529242" in md and "0.656512461210" in md


def test_m8c_preservation_and_privacy_of_committed_evidence() -> None:
    # Accepted immutable artifacts remain unchanged.
    assert _sha(REPO_ROOT / "configs" / "k03_calibration.json") == "70aac62b4a7507f532947a57d4e9ef21f437fa6961eee663ba447368ba091ff4"
    assert _sha(REPO_ROOT / "notebooks" / "k03_three_family_ensemble.ipynb") == "94485d85f8f1d8a527d6a439856451dab33ea370acd5f5c4f0b6566e69b61421"
    assert _sha(REPO_ROOT / "configs" / "m3_validation.json") == "7b0e2f79eb3ceeebfeaad227ed06817479c293e5b1e790fb7838584951f40502"
    assert _sha(REPO_ROOT / "reports" / "m3_fold_manifest.json") == "a6828e4b6e7dd459703a67a914c08bbad2db87dccfc9e49697cecbaac672b210"
    assert _sha(REPO_ROOT / "configs" / "m8b_gpu_research.json") == "b9972df0c5302fef407f78f2e5040f9affde0117eb64fb385ff1fba4d9d1eeb8"
    assert _sha(REPO_ROOT / "reports" / "M8B_1a_scientific_integrity.md") == "882cd988b62aebf3b1041a9bb898b28725c154270522126c31f82d3552b93c08"
    assert _sha(REPO_ROOT / "reports" / "M8B_1b_kaggle_native_runtime_alignment.md") == "7ff63c94decdd9fe237b0028161db8f4b2d2219597cc3547e363eaf85f4deef5"
    assert _sha(REPO_ROOT / "reports" / "M8B_1c_model_asset_resolution.md") == "099b99394258c4ceef97b22a94d49796caabe7101ee40b8cc8802f3cc0e566a5"
    assert not (REPO_ROOT / "submission.csv").exists()
    # No new research notebook generation from M8C.
    assert sorted(p.name for p in (REPO_ROOT / "notebooks" / "research").glob("*.ipynb")) == [
        "m8b_gpu_foundation_screening.ipynb",
        "m8b_gpu_preflight.ipynb",
        "m8b_gpu_stage_c_validation.ipynb",
        "m8b_gpu_stage_d_robustness.ipynb",
    ]
    # Committed M8C evidence contains no real patient identifiers.
    m8c_files = [
        REPORTS / "m8c_clinical_evidence_registry.json",
        REPORTS / "m8c_clinical_feature_audit.json",
        REPORTS / "m8c_pseudo_domain_protocol.json",
        REPORTS / "m8c_cv_results.json",
        REPORTS / "m8c_transfer_results.json",
        REPORTS / "m8c_robustness_results.json",
        REPORTS / "m8c_complementarity.json",
        REPORTS / "m8c_candidate_comparison.csv",
        REPORTS / "M8C_1_2_clinical_domain_generalization.md",
        REPORTS / "m8c_stage_b_screening.json",
    ]
    cfg = _load(CONFIG_PATH)
    assert cfg["integrity_requirements"]["preserve_19_raw_csv_files"] is True
    assert cfg["integrity_requirements"]["do_not_access_confirmation_outcomes_or_hidden_test_data"] is True
    if (DATA_ROOT / "train.csv").is_file() and (DATA_ROOT / "test.csv").is_file():
        ids = set()
        for filename in ("train.csv", "test.csv"):
            with (DATA_ROOT / filename).open(newline="", encoding="utf-8") as handle:
                reader = csv.reader(handle)
                next(reader)
                for row in reader:
                    ids.add(row[0])
        for path in m8c_files:
            text = path.read_text(encoding="utf-8")
            tokens = set(re.findall(r"\b[0-9a-f]{16}\b", text))
            assert not (tokens & ids), path.name

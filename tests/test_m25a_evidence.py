from __future__ import annotations

import csv
import hashlib
import json
import re
import subprocess
from pathlib import Path

from novartis_pfs.deployment.k03_pipeline import sha256_file

REPO_ROOT = Path(__file__).resolve().parents[1]
REPORTS = REPO_ROOT / "reports"
STARTING = "a78784740e5b55786fe879f0346c4324b0296b56"


def _load(name: str) -> dict:
    return json.loads((REPORTS / name).read_text(encoding="utf-8"))


def test_m24b_1_erratum_reconstructs_duplicates_and_preserves_historical_evidence() -> None:
    audit = _load("m24b_1_scenario_duplication_audit.json")
    assert audit["status"] == "PASS"
    finding = audit["reconstructed_finding"]
    assert finding["total_declared_scenarios"] == 44
    assert finding["globally_invariant_scenarios"] == 11
    assert finding["noninvariant_scenario_labels"] == 33
    assert finding["unique_noninvariant_metric_profiles"] == 31
    assert finding["unique_fold_score_profiles_all_44_scenarios"] == 32
    assert finding["duplicate_metric_profile_groups"]
    pairs = {tuple(sorted(p["scenarios"])) for p in finding["duplicate_metric_pairs"]}
    assert pairs == {
        tuple(sorted(("M12C_S_PRIOR_MODALITIES_UNAVAILABLE", "S05e_prior_history_absent"))),
        tuple(sorted(("S05b_qol_absent", "SCHED_COMPLETE_QOL_DROPOUT"))),
    }
    means = audit["corrected_descriptive_means"]
    assert abs(means["R03_V4_N07"]["mean_delta_vs_k03_over_31_unique_noninvariant_profiles"] - 0.002717581721671104) < 1e-15
    assert abs(means["R01_V4_N08"]["mean_delta_vs_k03_over_31_unique_noninvariant_profiles"] - 0.0025152991885094103) < 1e-15
    assert abs(means["V03_CONSISTENCY"]["mean_delta_vs_k03_over_31_unique_noninvariant_profiles"] - 0.0025472288823056837) < 1e-15
    assert abs(means["V04_GROUP_DRO_CONSISTENCY"]["mean_delta_vs_k03_over_31_unique_noninvariant_profiles"] - 0.0023671111854553202) < 1e-15
    assert all(audit["expected_prompt_approximate_comparisons"].values())
    assert audit["prediction_level_equality_evidence"]["pair1"]["m23_all_component_arrays_exact_zero_diff"] is True
    assert audit["prediction_level_equality_evidence"]["pair2"]["m23_all_component_arrays_exact_zero_diff"] is True
    assert audit["scientific_decision_unchanged"] is True
    assert audit["principal_status_after_correction"] == "M24B_DIAGNOSTIC_IMPROVEMENT_ONLY"
    md = (REPORTS / "M24B_1_scenario_duplication_erratum.md").read_text(encoding="utf-8")
    assert "44" in md and "31" in md and "S05b_qol_absent" in md and "M12C_S_PRIOR_MODALITIES_UNAVAILABLE" in md
    # Historical M24B files remain byte-identical to starting checkpoint.
    for rel in ("reports/m24b_robustness_results.json", "reports/m24b_decision_assessment.json", "configs/m24b_distributionally_robust_survival.json"):
        old = subprocess.run(["git", "-C", str(REPO_ROOT), "show", f"{STARTING}:{rel}"], capture_output=True, check=True).stdout
        assert sha256_file(REPO_ROOT / rel) == hashlib.sha256(old).hexdigest(), rel


def test_m25a_reconstruction_temporal_geometry_and_contract_reports_pass() -> None:
    cfg = json.loads((REPO_ROOT / "configs/k05_experimental_calibration.json").read_text(encoding="utf-8"))
    assert sha256_file(REPO_ROOT / "configs/k05_experimental_calibration.json") == "6f1fa38e37175896203fdaad7980d7af8c6eabb3fda83bfd8068131f6ffb6d75"
    sci = "81d670299a717daa9fa0ee981b3d018d46d9b77eccef60d5576f7fb31c936541"
    assert cfg["scientific_definition_sha256"] == sci
    rec = _load("k05_development_reference_reconstruction.json")
    assert rec["status"] == "PASS" and rec["all_checks_passed"] is True
    assert rec["config_sha256"] == "6f1fa38e37175896203fdaad7980d7af8c6eabb3fda83bfd8068131f6ffb6d75"
    assert rec["scientific_definition_sha256"] == sci
    assert rec["fold_count"] == 15
    assert rec["aggregate_clean"]["primary_c_index"] == 0.6524739556571552
    assert rec["reconstructed_primary_abs_diff_vs_accepted"] <= 1e-12
    assert rec["delta_abs_diff"] <= 1e-12
    assert all(v <= 1e-12 for v in rec["repeat_mean_abs_diffs_vs_accepted"].values())
    assert rec["accepted_m24b_stress_reference_values_verified_unchanged"]["worst_frozen_delta_vs_k03"] > 0.0
    eq = _load("k05_component_equivalence.json")
    assert eq["status"] == "PASS"
    assert eq["components"]["A0"]["max_validation_raw_abs_diff_vs_m23"] == 0.0
    assert eq["components"]["A0"]["max_training_raw_abs_diff_vs_m23"] == 0.0
    assert eq["components"]["A0"]["model_fingerprint_exact_matches_count_of_15"] == 14
    assert eq["components"]["A0"]["pass"] is True and "predictions" in eq["components"]["A0"]["model_fingerprint_note"]
    assert eq["components"]["B2"]["max_validation_raw_abs_diff_vs_m23"] == 0.0
    assert eq["components"]["B2"]["model_fingerprint_exact_matches_count_of_15"] == 15
    c7 = eq["components"]["C7"]
    assert c7["pass"] is True and c7["max_validation_raw_abs_diff_vs_m23"] <= 1e-9
    assert c7["max_coefficient_abs_diff_vs_m21_1"] <= 1e-9
    assert c7["max_projection_B_entry_diff_vs_m21_1"] <= 1e-9
    assert eq["final_n07_ensemble"]["max_abs_prediction_diff_vs_m23_all_15_folds"] <= 1e-9
    assert eq["final_n07_ensemble"]["max_fold_c_index_abs_diff_vs_m23"] <= 1e-12
    assert eq["final_n07_ensemble"]["all_ranks_identical"] is True
    temp = _load("k05_temporal_integrity.json")
    assert temp["status"] == "PASS" and temp["all_adversarial_tests_passed"] is True
    cases = {c["case"] for c in temp["synthetic_adversarial_fixture_tests"]}
    assert len(cases) >= 15
    for required in (
        "valid_sparse_fixture", "day_99_longitudinal_included", "day_100_longitudinal_rejected",
        "blank_required_longitudinal_day_rejected", "stageinitday_gt99_rejected",
        "stageinitday_negative_history_preserved", "future_PriorMED_PTMEDSTARTDAY_gt99_rejected_before_aggregation",
        "future_PriorRAD_RADIOSTARTDAY_gt99_rejected_before_aggregation",
        "future_PriorSUR_SURGERYDAY_gt99_rejected_before_aggregation",
        "toxicity_missing_zero_positive_duplicate_ecg_ecog_finite",
        "reordered_patients_and_supplementary_rows_temporal_pass",
    ):
        assert required in cases, required
    assert temp["actual_development_training_counts"]["stageinitday_gt99_count"] == 0
    fc = _load("k05_feature_contract.json")
    assert fc["status"] == "PASS"
    assert fc["components"]["component_a_aft_ecog"]["raw_feature_count"] == 30
    assert fc["components"]["component_b_xgbcox_burden_ecog"]["raw_feature_count"] == 38
    assert len(fc["components"]["component_b_xgbcox_burden_ecog"]["toxicity_burden_columns"]) == 8
    assert fc["components"]["component_c_projected_pairwise_rank"]["raw_feature_count"] == 146
    geom = _load("k05_score_geometry.json")
    assert geom["status"] == "PASS" and geom["n07_arithmetic_verified"] is True
    assert geom["component_c_not_normalized"] is True and geom["no_clipping"] is True
    assert abs(sum(geom["component_effective_covariance_shares"]["n07_mean_across_folds"].values()) - 1.0) < 1e-12
    assert geom["empty_or_sparse_supplementary_sensitivity"]["empty_vs_absent_max_abs_diff"] == 0.0
    pooled = geom["pooled_validation_geometry_descriptive"]["final_n07"]
    assert pooled["negative_fraction"] > 0.0 and pooled["greater_than_one_fraction"] > 0.0
    nr = _load("k05_numerical_readiness.json")
    assert nr["status"] == "PASS" and nr["all_m25a_numerical_gates_passed"] is True
    assert all(nr["readiness_gates"].values())
    assert nr["submission_contract"]["negative_and_gt_one_scores_permitted"] is True
    sc = _load("k05_scientific_contract.json")
    assert sc["status"] == "FROZEN" and sc["m25a_gate_passed"] is True
    assert sc["config_sha256"] == "6f1fa38e37175896203fdaad7980d7af8c6eabb3fda83bfd8068131f6ffb6d75"
    assert sc["scientific_definition_sha256"] == sci
    md = (REPORTS / "M25A_experimental_calibration_readiness.md").read_text(encoding="utf-8")
    assert "Status: **PASS**" in md and "6f1fa38e" in md
    assert "V4_N07" in md and "M25A" in md


def test_m25a_m25b_deliverables_exist_aggregate_only_and_no_patient_ids() -> None:
    deliverables = [
        "configs/k05_experimental_calibration.json",
        "reports/M24B_1_scenario_duplication_erratum.md",
        "reports/m24b_1_scenario_duplication_audit.json",
        "reports/k05_development_reference_reconstruction.json",
        "reports/k05_component_equivalence.json",
        "reports/k05_temporal_integrity.json",
        "reports/k05_feature_contract.json",
        "reports/k05_score_geometry.json",
        "reports/k05_numerical_readiness.json",
        "reports/k05_scientific_contract.json",
        "reports/M25A_experimental_calibration_readiness.md",
        "reports/k05_training_manifest.json",
        "reports/k05_full_data_refit.json",
        "reports/k05_deterministic_reproduction.json",
        "reports/k05_native_runtime_profile.json",
        "reports/k05_cross_environment_parity.json",
        "reports/K05_offline_dependency_report.md",
        "reports/k05_notebook_provenance.json",
        "reports/k05_local_notebook_parity.json",
        "reports/k05_dynamic_inference_validation.json",
        "reports/k05_runtime_resources.json",
        "reports/k05_protected_evidence_audit.json",
        "reports/K05_experimental_calibration_readiness.md",
        "reports/M25B_full_data_experimental_release.md",
        "notebooks/releases/k05_enhanced_three_family_ensemble.ipynb",
        "configs/release_notebook_inventory.json",
        "reports/k05_release_inventory_audit.json",
        "reports/M25B_1_release_inventory_integrity.md",
    ]
    for rel in deliverables:
        p = REPO_ROOT / rel
        assert p.is_file() and p.stat().st_size > 0, rel
    ids = set()
    for name in ("data/train.csv", "data/test.csv"):
        with (REPO_ROOT / name).open(encoding="utf-8", newline="") as fh:
            for row in csv.DictReader(fh):
                ids.add(str(row["USUBJID"]))
    assert len(ids) == 1152
    not_patient_related = [rel for rel in deliverables if rel != "configs/k05_experimental_calibration.json" or True]
    for rel in not_patient_related:
        text = (REPO_ROOT / rel).read_text(encoding="utf-8")
        tokens = set(re.findall(r"(?<![0-9a-fA-F])[0-9a-f]{16}(?![0-9a-fA-F])", text))
        assert sorted(tokens & ids) == [], rel
        assert "/home/paogia" not in text, rel
        if rel.endswith(".json"):
            assert '"USUBJID":' not in text, rel
            payload = json.loads(text)
            if rel != "reports/k05_notebook_provenance.json":
                canonical = json.dumps(payload, indent=2, sort_keys=True, allow_nan=False) + "\n"
                assert text == canonical, rel
    assert not (REPO_ROOT / "submission.csv").exists()

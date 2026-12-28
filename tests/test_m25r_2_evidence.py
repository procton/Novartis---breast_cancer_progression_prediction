from __future__ import annotations

import csv
import hashlib
import json
import re
from pathlib import Path

import numpy as np

from novartis_pfs.m25r_2.config import (
    ARM_IDS,
    EXPECTED_DELIVERABLES,
    PRACTICAL_CLEAN_RISK_BUDGET_DELTA_C,
    compute_implementation_fingerprint,
    load_m25r2_config,
    sha256_file,
)
from novartis_pfs.m25r_2.protection import verify_protected_evidence

REPO_ROOT = Path(__file__).resolve().parents[1]
REPORTS = REPO_ROOT / "reports"
CONFIG_PATH = REPO_ROOT / "configs/m25r_2_temporal_integrity.json"
REPORT_FILES = [
    "m25r_2_temporal_dependency_audit.json",
    "m25r_2_temporal_contract.json",
    "m25r_2_development_support.json",
    "m25r_2_synthetic_verification.json",
    "m25r_2_feature_differences.json",
    "m25r_2_cv_results.json",
    "m25r_2_paired_comparisons.json",
    "m25r_2_robustness_results.json",
    "m25r_2_noninferiority_assessment.json",
    "m25r_2_runtime_resources.json",
    "m25r_2_protected_evidence.json",
    "m25r_2_candidate_comparison.csv",
    "M25R_2_K05_temporal_integrity.md",
]


def _load(name: str) -> dict:
    return json.loads((REPORTS / name).read_text(encoding="utf-8"))


def test_all_deliverables_exist_and_are_aggregate_only() -> None:
    for rel in EXPECTED_DELIVERABLES:
        assert (REPO_ROOT / rel).is_file(), rel
    for name in REPORT_FILES:
        assert (REPORTS / name).is_file(), name
    # No 16-character hex patient identifiers in committed aggregate reports.
    patient_id_pattern = re.compile(r"(?<![0-9a-f.])[0-9a-f]{16}(?![0-9a-f])")
    for name in REPORT_FILES:
        text = (REPORTS / name).read_text(encoding="utf-8")
        assert patient_id_pattern.search(text) is None, name


def test_report_identity_matches_config_and_implementation() -> None:
    cfg, cfg_sha = load_m25r2_config(CONFIG_PATH)
    from novartis_pfs.governance.historical_inventory import historical_file_map_for_frozen_snapshot
    from novartis_pfs.m25r_2.config import sha256_text as m25r2_sha256_text
    impl_now = compute_implementation_fingerprint(REPO_ROOT)
    hist_files = historical_file_map_for_frozen_snapshot(REPO_ROOT, impl_now["files_sha256"])
    impl = m25r2_sha256_text("\n".join(f"{k}:{v}" for k, v in sorted(hist_files.items())))
    for name in (
        "m25r_2_development_support.json", "m25r_2_feature_differences.json",
        "m25r_2_cv_results.json", "m25r_2_paired_comparisons.json",
        "m25r_2_robustness_results.json", "m25r_2_noninferiority_assessment.json",
        "m25r_2_temporal_contract.json", "m25r_2_runtime_resources.json",
    ):
        d = _load(name)
        assert d["config_sha256"] == cfg_sha, name
        assert d["implementation_combined_sha256"] == impl, name
    assert _load("m25r_2_runtime_resources.json")["config_sha256"] == cfg_sha
    assert sha256_file(CONFIG_PATH) == cfg_sha


def test_stage_a_audit_and_stage_c_synthetic_evidence() -> None:
    cfg, cfg_sha = load_m25r2_config(CONFIG_PATH)
    audit = _load("m25r_2_temporal_dependency_audit.json")
    assert sha256_file(REPORTS / "m25r_2_temporal_dependency_audit.json") == cfg["audit_reference"]["sha256"]
    assert audit["status"] == "PASS"
    counts = audit["prior_med_development_audit"]["counts"]
    assert counts["future_end_rows"] == 0
    assert counts["unknown_end_with_response_rows"] == 7
    assert counts["unknown_end_with_reason_rows"] == 13
    assert counts["unknown_start_with_response_or_reason_rows"] == 9
    assert audit["synthetic_exposure_reproduction"]["historical_weakness_reproduced"] is True
    assert audit["affected_features"]["P1_vs_P0_transfer_raw_diff"]["changed_feature_count"] == 0
    assert audit["affected_features"]["P2_vs_P0_transfer_raw_diff"]["changed_feature_count"] == 4
    assert audit["affected_features"]["P3_vs_P0_transfer_raw_diff"]["changed_feature_count"] == 4
    assert audit["prior_med_development_audit"]["affected_patients"]["P2_linked_nonblank_patients_masked"] == 20
    assert audit["prior_med_development_audit"]["affected_patients"]["P3_linked_nonblank_patients_masked"] == 434
    syn = _load("m25r_2_synthetic_verification.json")
    assert syn["status"] == "PASS" and syn["all_checks_passed"] is True
    assert syn["day_99_boundary_validation"]["all_boundary_checks_passed"] is True
    assert syn["metamorphic_properties"]["all_metamorphic_checks_passed"] is True
    assert syn["absent_vs_present_empty_supplementary_diagnostics"]["passed"] is True
    assert syn["isolated_source_export_execution"]["passed"] is True
    assert syn["cross_runtime_synthetic_parity"]["status"] == "PASS"
    cr = syn["cross_runtime_synthetic_parity"]
    assert cr["final_normalized_ensemble_max_abs_diff"] <= 0.002
    assert cr["final_normalized_ensemble_spearman"] >= 0.999
    assert syn["no_clipping_extreme_c7"]["passed"] is True


def test_cv_paired_bootstrap_and_noninferiority_evidence() -> None:
    cfg, cfg_sha = load_m25r2_config(CONFIG_PATH)
    cv = _load("m25r_2_cv_results.json")
    assert cv["status"] == "PASS"
    assert cv["scope"]["outer_folds"] == 15 and cv["scope"]["all_15_folds_complete_for_all_arms"] is True
    assert set(cv["clean_aggregates"]) == set(ARM_IDS)
    for arm in ARM_IDS:
        assert len(cv["clean_fold_scores"][arm]) == 15
    assert cv["P0_reference_verification"]["primary_abs_diff"] <= 1e-12
    assert cv["P0_reference_verification"]["verified_within_1e-12"] is True
    assert abs(cv["P0_reference_verification"]["reconstructed_primary"] - 0.6524739556571552) <= 1e-12
    assert cv["P1_preservation_verification"]["primary_abs_diff"] <= 1e-12
    assert cv["historical_context_references"]["K03_verified_within_1e-12"] is True
    assert cv["historical_context_references"]["N08_verified_within_1e-12"] is True
    assert abs(cv["historical_context_references"]["K03_clean_primary_reference"] - 0.6499275292421289) <= 1e-12
    assert abs(cv["historical_context_references"]["N08_context_clean_primary"] - 0.6522793713904805) <= 1e-12
    paired = _load("m25r_2_paired_comparisons.json")
    bm = paired["bootstrap_method"]
    assert bm["replicates"] == 2000 and bm["seed"] == 3201 and bm["valid_replicates"] == 2000
    assert bm["fixed_oof_no_refitting"] is True and bm["common_weights_across_policies_and_repeats"] is True
    expected_pairs = {
        "P1_EXPLICIT_FUTURE_GUARD__vs__P0_HISTORICAL",
        "P2_CONSERVATIVE_PROVENANCE__vs__P0_HISTORICAL",
        "P3_COMPLETE_LINKED_EXCLUSION__vs__P0_HISTORICAL",
        "P2_CONSERVATIVE_PROVENANCE__vs__P1_EXPLICIT_FUTURE_GUARD",
        "P3_COMPLETE_LINKED_EXCLUSION__vs__P1_EXPLICIT_FUTURE_GUARD",
        "P2_CONSERVATIVE_PROVENANCE__vs__P3_COMPLETE_LINKED_EXCLUSION",
    }
    assert set(paired["by_pair"]) == expected_pairs
    p1p0 = paired["by_pair"]["P1_EXPLICIT_FUTURE_GUARD__vs__P0_HISTORICAL"]
    assert p1p0["observed_primary_delta"] == 0.0
    assert p1p0["bootstrap"]["bootstrap_two_sided_95ci_low"] == 0.0
    assert p1p0["bootstrap"]["bootstrap_two_sided_95ci_high"] == 0.0
    assert p1p0["max_abs_prediction_difference_clean"] == 0.0
    for key, pm in paired["by_pair"].items():
        b = pm["bootstrap"]
        assert b["valid_replicates"] == 2000
        assert b["bootstrap_two_sided_95ci_low"] <= b["bootstrap_one_sided_95_lower_bound"] <= b["bootstrap_two_sided_95ci_high"]
        assert "recovered_equivalent_pairs" in pm and "lost_equivalent_pairs" in pm
        assert pm["comparable_pair_instances_total"] > 0
    noninf = _load("m25r_2_noninferiority_assessment.json")
    assert noninf["practical_clean_risk_budget_delta_c"] == PRACTICAL_CLEAN_RISK_BUDGET_DELTA_C
    assert set(noninf["policy_classifications"]) == {"P2", "P3"}
    for pol in ("P2", "P3"):
        det = noninf["classification_details"][pol]
        cls = det["classification"]
        assert cls in ("CONDITIONAL_NONINFERIOR", "INCONCLUSIVE", "MATERIAL_DEGRADATION_SUPPORTED")
        if det["one_sided_95_lower_bound"] > -0.003:
            assert cls == "CONDITIONAL_NONINFERIOR"
        elif det["two_sided_95ci"][1] < -0.003:
            assert cls == "MATERIAL_DEGRADATION_SUPPORTED"
        else:
            assert cls == "INCONCLUSIVE"
    assert noninf["conditional_non_inferiority_never_authorizes_retaining_temporally_prohibited_information"] is True
    rec = noninf["recommended_future_release_policy"]
    assert rec["minimum_mandatory_guard"] == "P1_EXPLICIT_FUTURE_GUARD"
    assert "P2_CONSERVATIVE_PROVENANCE" in rec["preferred_conservative_release_policy"]
    assert rec["automatic_production_implementation"] is False


def test_robustness_feature_diff_and_development_support_evidence() -> None:
    rob = _load("m25r_2_robustness_results.json")
    assert rob["status"] == "PASS"
    assert rob["declared_scenario_count"] == 24
    assert rob["unique_effective_scenario_count"] == len(rob["non_invariant_unique_scenarios"])
    assert "S01" in rob["invariant_scenarios_all_arms"]
    assert "S04" in rob["invariant_scenarios_all_arms"]
    assert any(set(c["members"]) == {"S05b_qol_absent", "SCHED_COMPLETE_QOL_DROPOUT"} for c in rob["duplicate_scenario_classes"])
    for arm in ARM_IDS:
        assert arm in rob["arms"]
        for g in ("frozen_robustness_13", "schedule_7", "dedicated_temporal_4"):
            ug = rob["arms"][arm]["unique_effective_groups"][g]
            assert ug["scenario_count"] > 0
            assert isinstance(ug["worst_score"], float) and np.isfinite(ug["worst_score"])
            assert isinstance(ug["mean_score"], float) and np.isfinite(ug["mean_score"])
    fd = _load("m25r_2_feature_differences.json")
    assert fd["status"] == "PASS"
    assert fd["P1_exact_preservation_all_folds"]["all_checks_passed"] is True
    assert fd["P1_exact_preservation_all_folds"]["max_final_clean_abs_diff"] <= 1e-12
    assert fd["P1_exact_preservation_all_folds"]["all_final_clean_ranks_identical"] is True
    assert len(fd["per_fold_records"]) == 15
    removed_p3 = set(fd["summary_by_arm"]["P3_COMPLETE_LINKED_EXCLUSION"]["encoded_columns_removed_vs_P0_union"])
    assert removed_p3 == {
        "priormed_reason_progression_induced", "priormed_response_favorable",
        "priormed_response_progression", "priormed_response_stable",
    }
    assert fd["summary_by_arm"]["P2_CONSERVATIVE_PROVENANCE"]["encoded_columns_added_vs_P0_union"] == []
    sup = _load("m25r_2_development_support.json")
    assert sup["status"] == "PASS"
    assert sup["development_partition"]["patients"] == 974
    assert sup["development_partition"]["events"] == 515
    assert sup["development_partition"]["censored"] == 459
    assert len(sup["per_fold_eligibility_support"]) == 15
    assert sup["prior_med_affected_features"]["P2_vs_P0_raw_diff"]["changed_feature_count"] == 4
    assert sup["prior_med_affected_features"]["P3_vs_P0_raw_diff"]["changed_feature_count"] == 4


def test_runtime_candidate_csv_protected_evidence_and_markdown() -> None:
    cfg, cfg_sha = load_m25r2_config(CONFIG_PATH)
    runtime = _load("m25r_2_runtime_resources.json")
    assert runtime["cpu_only"] is True and runtime["gpu_used"] is False
    assert runtime["campaign_wall_seconds_before_reports"] <= 2400.0
    assert runtime["campaign_total_seconds"] <= 2400.0
    assert runtime["peak_rss_kib"] <= 2 * 1024 * 1024
    assert runtime["fresh_folds_computed"] == 15 and runtime["cached_folds_reused"] == 0
    assert runtime["report_build_seconds"] > 0.0
    with (REPORTS / "m25r_2_candidate_comparison.csv").open(newline="", encoding="utf-8") as fh:
        rows = list(csv.DictReader(fh))
    assert len(rows) == 4
    assert [r["arm_id"] for r in rows] == list(ARM_IDS)
    assert rows[0]["policy_classification_vs_P0"] == ""
    for row in rows:
        assert np.isfinite(float(row["clean_primary"]))
    protected = _load("m25r_2_protected_evidence.json")
    assert protected["status"] == "PASS"
    assert protected["raw_csv_files_verified"] == 19
    assert protected["m25r_phase1_matches_required_hash"] is True
    assert protected["m25r_artifacts_changed"] == []
    assert protected["unauthorized_tracked_changes"] == []
    assert protected["no_root_submission_csv"] is True
    assert protected["private_m9_4b_artifacts_verified_hash_only"] == 4
    current = verify_protected_evidence(REPO_ROOT, include_new_deliverables=True)
    assert current["status"] == "PASS"
    assert current["raw_csv_files_verified"] == 19
    assert current["m25r_phase1_matches_required_hash"] is True
    contract = _load("m25r_2_temporal_contract.json")
    assert contract["status"] == "PASS"
    assert contract["principal_status"] == "M25R_2_TEMPORAL_CONTRACT_VERIFIED"
    assert contract["P0_reference_verified"] is True
    assert contract["P1_preservation_verified"] is True
    assert contract["P1_recommended_minimum_mandatory_guard"] is True
    assert contract["provenance_status"]["observed_development_exposure"].startswith("NO_EXPLICIT_FUTURE")
    md = (REPORTS / "M25R_2_K05_temporal_integrity.md").read_text(encoding="utf-8")
    assert "M25R_2_TEMPORAL_CONTRACT_VERIFIED" in md
    assert "Stage A independent temporal dependency audit" in md
    assert "Stage C synthetic and adversarial verification" in md
    assert "Paired comparisons" in md
    assert "Robustness and schedule results" in md
    assert "P1 as minimum mandatory" in md
    assert "STOP after M25R.2" in md

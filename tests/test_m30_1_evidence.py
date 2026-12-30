from __future__ import annotations

import copy
import hashlib
import json
import re
from pathlib import Path

import pytest

from novartis_pfs.m30_1.config import (
    M30_1_CONFIG_FILE_SHA256,
    M30_FROZEN_EVIDENCE,
    PANEL_IDS,
    REFERENCE_IDS,
    REPORT_PATHS,
    STATUS_UNCHANGED,
    TRANSFER_PROXY_8,
)
from novartis_pfs.m30_1.consistency import verify_cross_report_consistency

ROOT = Path(__file__).resolve().parents[1]
REPORTS = ROOT / "reports"


def _load(name: str):
    return json.loads((REPORTS / name).read_text(encoding="utf-8"))


def test_m30_1_reports_status_defect_oracle_consistency_and_decision():
    assert hashlib.sha256((ROOT / "configs/m30_1_bootstrap_reporting_correction.json").read_bytes()).hexdigest() == M30_1_CONFIG_FILE_SHA256
    decision = _load("m30_1_decision.json")
    assert decision["final_correction_status"] == STATUS_UNCHANGED
    assert decision["final_scientific_status"] == "M30_NO_COMPETITIVE_CANDIDATE_IDENTIFIED"
    assert decision["m30_scientific_decision_unchanged"] is True
    assert decision["thresholds_unchanged"] is True
    assert decision["qualified_candidates_any_route"] == []
    assert decision["automatic_promotion"] is False
    assert decision["corrected_bootstrap_observed_record_count"] == 32
    defect = _load("m30_1_defect_inventory.json")
    assert defect["affected_record_count"] == 32
    assert defect["expected_affected_record_count"] == 32
    assert defect["affected_record_types"] == {
        "transfer_proxy_mean_absolute_observed": 12,
        "transfer_proxy_mean_delta_vs_REF_K05_P3_observed": 10,
        "transfer_proxy_mean_delta_vs_REF_K06_observed": 10,
    }
    assert defect["bootstrap_distribution_fields_unchanged"] is True
    assert abs(defect["bootstrap_distribution_fields_max_abs_diff_vs_m30"]) <= 1e-10
    examples = defect["affected_examples"]
    assert abs(examples["ENS_K06_RMST_COMPACT"]["correct_observed"] - 0.00048278915035039616) <= 1e-10
    assert abs(examples["ENS_K06_RMST_COMPACT"]["m30_reported_observed"] - (-0.0006093179980587449)) <= 1e-10
    assert abs(examples["ENS_K06_RMST_PUBLIC"]["correct_observed"] - 0.00016630506079634566) <= 1e-10
    assert abs(examples["ENS_K06_RMST_PUBLIC"]["m30_reported_observed"] - (-0.0006780071278219557)) <= 1e-10
    oracle = _load("m30_1_independent_oracle.json")
    assert oracle["status"] == "PASS" and oracle["all_checks_passed"] is True
    assert oracle["failed_checks"] == []
    assert all(c["passed"] is True for c in oracle["checks"])
    assert oracle["scenario_integrity"]["status"] == "PASS"
    consistency = _load("m30_1_cross_report_consistency.json")
    assert consistency["status"] == "PASS" and consistency["all_checks_passed"] is True
    assert consistency["failures"] == []
    assert "bootstrap_observed_equals_independent_scenario_statistic" in consistency["checks_registered"]
    assert "decision_route_conditions_match_frozen_thresholds" in consistency["checks_registered"]
    assert "markdown_matches_machine_reports_presentation_precision" in consistency["checks_registered"]
    hist = _load("m30_1_historical_reporting_audit.json")
    assert hist["status"] == "PASS"
    assert len(hist["confirmed_defects"]) == 1
    assert hist["confirmed_defects"][0]["finding_id"] == "HIST-M30-DEFECT-001"
    assert hist["suspected_historical_issues"] == []
    assert hist["historical_reports_rewritten"] is False
    rt = _load("m30_1_runtime_resources.json")
    assert rt["status"] == "PASS"
    assert rt["campaign_wall_seconds"] <= 3600.0
    assert rt["peak_rss_gib"] < 2.0
    assert rt["environment"]["no_retraining"] is True
    # Direct independent verification against committed reports.
    paired = _load("m30_1_corrected_paired_comparisons.json")
    cv = _load("m30_cv_results.json")
    robust = _load("m30_robustness_results.json")
    markdown = (REPORTS / "M30_1_bootstrap_reporting_correction.md").read_text(encoding="utf-8")
    csv_text = (REPORTS / "m30_1_corrected_candidate_comparison.csv").read_text(encoding="utf-8")
    fresh = verify_cross_report_consistency(
        paired=paired, cv=cv, robustness=robust, decision=decision,
        oracle=oracle, markdown_text=markdown, csv_text=csv_text,
    )
    assert fresh["status"] == "PASS", fresh["failures"]


def test_m30_1_protected_evidence_and_privacy():
    protected = _load("m30_1_protected_evidence.json")
    assert protected["status"] == "PASS" and protected["all_checks_passed"] is True
    assert protected["raw_csv_files_present"] == 19
    assert protected["raw_csv_files_verified_unchanged_vs_starting_checkpoint"] == 19
    assert protected["m30_frozen_reports_byte_identical"] is True
    assert protected["m30_config_unchanged"] is True
    assert protected["private_m9_4b_artifacts_verified_hash_only"] == 4
    assert protected["private_m9_4b_contents_parsed"] is False
    assert protected["third_party_notebooks_unchanged"] is True
    assert protected["third_party_notebooks_executed_or_committed"] is False
    assert protected["root_submission_csv_absent"] is True
    assert protected["privacy_scan_standalone_16hex_clean"] is True
    assert protected["privacy_hits"] == [] and protected["protected_marker_hits"] == []
    for rel, expected in M30_FROZEN_EVIDENCE.items():
        assert hashlib.sha256((ROOT / rel).read_bytes()).hexdigest() == expected
    assert not (ROOT / "submission.csv").exists()
    # No standalone 16-hex patient-ID-like tokens in any M30.1 report.
    pat = re.compile(r"(?<![0-9A-Za-z._-])[0-9a-f]{16}(?![0-9A-Za-z._-])")
    for rel in REPORT_PATHS:
        p = ROOT / rel
        assert p.is_file() and p.stat().st_size > 0, rel
        text = p.read_text(encoding="utf-8")
        assert pat.search(text) is None, rel
        assert '"USUBJID"' not in text


def test_m30_1_mutation_tests_reintroduce_original_defect_and_catch_inconsistencies():
    paired = _load("m30_1_corrected_paired_comparisons.json")
    cv = _load("m30_cv_results.json")
    robust = _load("m30_robustness_results.json")
    decision = _load("m30_1_decision.json")
    oracle = _load("m30_1_independent_oracle.json")
    markdown = (REPORTS / "M30_1_bootstrap_reporting_correction.md").read_text(encoding="utf-8")
    csv_text = (REPORTS / "m30_1_corrected_candidate_comparison.csv").read_text(encoding="utf-8")

    # Deliberately reintroduce the original M30 defect in all 32 observed records.
    bad = copy.deepcopy(paired)
    for it in bad["bootstrap"]["intervals"]:
        if it["comparison_type"] == "transfer_proxy_mean_absolute":
            it["observed"] = float(
                robust["scenario_primaries_by_row"][it["candidate"]]["clean"]
            )
        elif it["comparison_type"].startswith("transfer_proxy_mean_delta_vs_"):
            ref = it["comparator"]
            it["observed"] = float(
                robust["scenario_primaries_by_row"][it["candidate"]]["clean"]
                - robust["scenario_primaries_by_row"][ref]["clean"]
            )
    res = verify_cross_report_consistency(
        paired=bad, cv=cv, robustness=robust, decision=decision, oracle=oracle,
    )
    assert res["status"] == "FAIL"
    assert any("transfer_absolute_observed_point" in f for f in res["failures"])
    assert any("transfer_delta_observed_point" in f for f in res["failures"])

    # Delta identity mutation in paired comparison.
    bad2 = copy.deepcopy(paired)
    bad2["comparisons"][0]["observed_primary_delta"] += 0.01
    res2 = verify_cross_report_consistency(paired=bad2, cv=cv, robustness=robust, decision=decision)
    assert res2["status"] == "FAIL"
    assert any("paired_clean_delta_identity" in f for f in res2["failures"])

    # Fold wins/losses/ties mutation.
    bad3 = copy.deepcopy(paired)
    bad3["comparisons"][0]["fold_wins"] += 1
    res3 = verify_cross_report_consistency(paired=bad3, cv=cv, robustness=robust, decision=decision)
    assert res3["status"] == "FAIL"
    assert any("paired_fold_wlt_count" in f for f in res3["failures"])

    # Threshold decision mutation.
    bad4 = copy.deepcopy(decision)
    cand = next(k for k in bad4["route_results"] if k not in REFERENCE_IDS)
    bad4["route_results"][cand]["vs_REF_K06"]["route_a"]["conditions"]["clean_delta_vs_ref_min"]["passed"] = True
    res4 = verify_cross_report_consistency(paired=paired, cv=cv, robustness=robust, decision=bad4)
    assert res4["status"] == "FAIL"
    assert any("condition_threshold_logic" in f for f in res4["failures"])

    # Markdown presentation mutation.
    bad_md = markdown.replace("0.653093006369", "0.653093006370", 1)
    res5 = verify_cross_report_consistency(
        paired=paired, cv=cv, robustness=robust, decision=decision,
        oracle=oracle, markdown_text=bad_md, csv_text=csv_text,
    )
    assert res5["status"] == "FAIL"
    assert any("markdown" in f for f in res5["failures"])

    # CSV presentation mutation.
    bad_csv = csv_text.replace("0.653093006369", "0.653093006370", 1)
    res6 = verify_cross_report_consistency(
        paired=paired, cv=cv, robustness=robust, decision=decision,
        oracle=oracle, markdown_text=markdown, csv_text=bad_csv,
    )
    assert res6["status"] == "FAIL"
    assert any("csv_value" in f for f in res6["failures"])


def test_m30_1_scenario_swap_original_defect_mutation_and_independent_rounding_tolerance():
    # Swapping a transfer scenario's observed value for another scenario must be detected
    # even when the value is numerically plausible.
    paired = _load("m30_1_corrected_paired_comparisons.json")
    robust = _load("m30_robustness_results.json")
    bad = copy.deepcopy(paired)
    rid = "ENS_K06_RMST_COMPACT"
    scen_a, scen_b = TRANSFER_PROXY_8[0], TRANSFER_PROXY_8[1]
    # Change transfer absolute observed to a different scenario's primary.
    for it in bad["bootstrap"]["intervals"]:
        if it["comparison_type"] == "transfer_proxy_mean_absolute" and it["candidate"] == rid:
            it["observed"] = float(robust["scenario_primaries_by_row"][rid][scen_b])
    cv = _load("m30_cv_results.json")
    decision = _load("m30_1_decision.json")
    oracle = _load("m30_1_independent_oracle.json")
    res = verify_cross_report_consistency(paired=bad, cv=cv, robustness=robust, decision=decision, oracle=oracle)
    assert res["status"] == "FAIL"
    assert any("transfer_absolute_observed_point" in f for f in res["failures"])
    # Ensure numerical tolerance is not overly loose: 1e-9 perturbation must be rejected
    # for deterministic aggregate checks.
    paired2 = _load("m30_1_corrected_paired_comparisons.json")
    paired2["comparisons"][0]["observed_primary_delta"] += 1e-9
    res2 = verify_cross_report_consistency(paired=paired2, cv=cv, robustness=robust, decision=decision)
    assert res2["status"] == "FAIL"

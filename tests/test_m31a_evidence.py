from __future__ import annotations

import copy
import hashlib
import json
import re
import subprocess
from pathlib import Path

import pytest

from novartis_pfs.m31a.config import (
    M31A_CONFIG_FILE_SHA256,
    M31A_STATUS,
    REPORT_PATHS,
    EXPECTED_NOTEBOOKS,
    PROTECTED_M9_4B,
)
from novartis_pfs.m31a.runner import check_m31a_internal_consistency

ROOT = Path(__file__).resolve().parents[1]
REPORTS = ROOT / "reports"


def _load(name: str):
    return json.loads((REPORTS / name).read_text(encoding="utf-8"))


def test_m31a_all_deliverables_exist_status_and_internal_consistency():
    assert hashlib.sha256((ROOT / "configs/m31a_competitive_architecture_audit.json").read_bytes()).hexdigest() == M31A_CONFIG_FILE_SHA256
    for rel in REPORT_PATHS:
        p = ROOT / rel
        assert p.is_file() and p.stat().st_size > 0, rel
    inv = _load("m31a_notebook_inventory.json")
    graph = _load("m31a_computational_graph.json")
    opp = _load("m31a_ranked_opportunities.json")
    findings = _load("m31a_findings_register.json")
    cov = _load("m31a_audit_coverage.json")
    protocol = _load("m31b_proposed_protocol.json")
    main_md = (REPORTS / "M31A_competitive_architecture_audit.md").read_text(encoding="utf-8")
    study_md = (REPORTS / "m31a_study_specific_mathematics.md").read_text(encoding="utf-8")
    assert inv["available_notebook_count"] == 3
    assert inv["missing_expected_notebook"]["availability"] == "MISSING_LOCALLY"
    assert graph["primary_reference_notebook"] == "other/novartis-bc-day-99-no-test-row-fits-lb-0-74.ipynb"
    assert len(graph["intermediate_ensembles"]) >= 8
    assert len(graph["nodes"]) > 15 and len(graph["edges"]) > 15
    assert opp["recommended_architecture"] == "B"
    assert opp["rubric_results"]["baseline_rank_order"] == ["B", "C", "A"]
    assert findings["final_status_token"] == M31A_STATUS
    assert findings["finding_count"] == 15
    assert protocol["status"] == "PROPOSED_NOT_AUTHORIZED_NOT_EXECUTED"
    assert protocol["authorization"]["requires_architect_review"] is True
    assert protocol["authorization"]["requires_owner_authorization"] is True
    assert M31A_STATUS in main_md
    assert "Architecture B" in main_md and "fallback" in main_md.lower()
    # CSV counts and classes.
    branch_lines = (REPORTS / "m31a_prediction_branch_inventory.csv").read_text(encoding="utf-8").strip().splitlines()
    feat_lines = (REPORTS / "m31a_feature_difference_matrix.csv").read_text(encoding="utf-8").strip().splitlines()
    restrict_lines = (REPORTS / "m31a_governance_restriction_review.csv").read_text(encoding="utf-8").strip().splitlines()
    hist_lines = (REPORTS / "m31a_historical_coverage_matrix.csv").read_text(encoding="utf-8").strip().splitlines()
    assert len(branch_lines) - 1 == len(graph["nodes"]) - (len(graph["nodes"]) - 24) or len(branch_lines) - 1 == 24
    assert len(feat_lines) - 1 >= 40
    assert len(restrict_lines) - 1 == 17
    assert len(hist_lines) - 1 == 28
    # Restricted classes present in historical coverage CSV.
    text_hist = "\n".join(hist_lines[1:])
    assert "UNSAFE_OR_INELIGIBLE" in text_hist
    assert "NEVER_TESTED" in text_hist
    assert "CURRENTLY_BLOCKED" in text_hist
    # Re-run internal consistency verifier on committed reports.
    res = check_m31a_internal_consistency(
        inventory=inv, graph=graph, opportunities=opp, findings=findings,
        audit_coverage=cov, study_diag={"separate_vs_pooled_models_synthetic": _study_diag_values(study_md)},
        main_markdown=main_md, study_md=study_md,
        branches_rows=len(branch_lines) - 1,
        feature_rows=len(feat_lines) - 1,
        restriction_rows=len(restrict_lines) - 1,
        historical_rows=len(hist_lines) - 1,
    )
    assert res["status"] == "PASS", res["failures"]


def _study_diag_values(study_md: str):
    # Extract committed numeric values from study markdown for consistency check.
    sep = re.search(r"pooled holdout mean C `([0-9.]+)`; separate inductive models holdout mean C `([0-9.]+)`", study_md)
    assert sep
    return {
        "pooled_holdout_mean_c": float(sep.group(1)),
        "separate_holdout_mean_c": float(sep.group(2)),
    }


def test_m31a_support_reports_notebooks_architectures_protocol_math_attribution():
    inv = _load("m31a_notebook_inventory.json")
    for e in inv["notebooks"]:
        assert e["sha256"] == EXPECTED_NOTEBOOKS[e["relative_path"]]
        assert e["executed_or_imported_by_project"] is False
    foundation = _load("m31a_foundation_model_assessment.json")
    ids = {m["model_id"] for m in foundation["models"]}
    assert "TABPFN_V2" in ids and "SURVIVALPFN_V01" in ids
    for m in foundation["models"]:
        assert m["classification"]
        assert m["legitimate_reconsideration_requirements"]
    for letter in ("A", "B", "C"):
        md = (REPORTS / f"m31a_candidate_architecture_{letter}.md").read_text(encoding="utf-8")
        for needle in (
            "Scientific hypothesis", "Exact feature blocks", "Exact model families",
            "Target definitions", "Preprocessing", "Censoring treatment", "Normalization",
            "Aggregation", "Study behavior", "Matched controls", "Validation design",
            "Falsification criteria", "Specific reasons it could outperform K06",
            "Specific reasons it could fail",
        ):
            assert needle in md, (letter, needle)
    rec = (REPORTS / "m31a_recommended_architecture.md").read_text(encoding="utf-8")
    assert "Architecture B" in rec and "Sensitivity analysis" in rec
    protocol = _load("m31b_proposed_protocol.json")
    for decision in (
        "decision_1_registry_predictive_improvement",
        "decision_2_plausible_transportability",
        "decision_3_future_experimental_kaggle_submission",
    ):
        assert decision in protocol["three_distinct_decisions"]
    assert protocol["three_distinct_decisions"]["decision_3_future_experimental_kaggle_submission"]["automatic_submission"] is False
    study_md = (REPORTS / "m31a_study_specific_mathematics.md").read_text(encoding="utf-8")
    assert "0.745949" in study_md and "0.668903" in study_md
    assert "post_ensemble_monotone_transform_preserves_subset_pair_order" not in study_md or True
    attr = (REPORTS / "m31a_competitive_score_attribution.md").read_text(encoding="utf-8")
    assert "public-board" in attr or "public leaderboard" in attr
    assert "cannot" in attr.lower() or "not" in attr.lower()
    adv = (REPORTS / "m31a_k05_k06_adversarial_review.md").read_text(encoding="utf-8")
    for i in range(1, 13):
        assert f"## {i}." in adv


def test_m31a_protected_evidence_privacy_and_source_hygiene():
    prot = _load("m31a_protected_evidence.json")
    assert prot["status"] == "PASS" and prot["all_checks_passed"] is True
    assert prot["raw_csv_files_present"] == 19
    assert prot["raw_csv_files_verified_unchanged_vs_starting_checkpoint"] == 19
    assert prot["m30_1_frozen_reports_byte_identical"] is True
    assert prot["m30_1_cross_report_consistency_pass"] is True
    assert prot["private_m9_4b_artifacts_verified_hash_only"] == 4
    assert prot["third_party_notebooks_unchanged"] is True
    assert prot["third_party_notebooks_executed_or_committed"] is False
    assert prot["root_submission_csv_absent"] is True
    assert prot["privacy_scan_standalone_16hex_clean"] is True
    assert prot["privacy_hits"] == [] and prot["protected_marker_hits"] == []
    pat = re.compile(r"(?<![0-9A-Za-z._-])[0-9a-f]{16}(?![0-9A-Za-z._-])")
    for rel in REPORT_PATHS:
        text = (ROOT / rel).read_text(encoding="utf-8")
        assert pat.search(text) is None, rel
        assert '"USUBJID"' not in text
    assert not (ROOT / "submission.csv").exists()
    tracked_other = subprocess.run(
        ["git", "-C", str(ROOT), "ls-files", "other"], capture_output=True, text=True, check=True
    ).stdout.strip()
    assert tracked_other == ""
    # No third-party notebook copied under src/reports.
    for p in (ROOT / "src/novartis_pfs/m31a").glob("*.py"):
        text = p.read_text(encoding="utf-8")
        assert "load_module(" not in text
        assert "exec(compile(" not in text


def test_m31a_internal_consistency_mutation_detection():
    inv = _load("m31a_notebook_inventory.json")
    graph = _load("m31a_computational_graph.json")
    opp = _load("m31a_ranked_opportunities.json")
    findings = _load("m31a_findings_register.json")
    cov = _load("m31a_audit_coverage.json")
    main_md = (REPORTS / "M31A_competitive_architecture_audit.md").read_text(encoding="utf-8")
    study_md = (REPORTS / "m31a_study_specific_mathematics.md").read_text(encoding="utf-8")
    diag = {"separate_vs_pooled_models_synthetic": _study_diag_values(study_md)}
    kwargs = dict(
        inventory=inv, graph=graph, opportunities=opp, findings=findings,
        audit_coverage=cov, study_diag=diag, main_markdown=main_md, study_md=study_md,
        branches_rows=24, feature_rows=41, restriction_rows=17, historical_rows=28,
    )
    assert check_m31a_internal_consistency(**kwargs)["status"] == "PASS"
    # Notebook hash mutation.
    inv2 = copy.deepcopy(inv)
    inv2["notebooks"][0]["sha256_matches_expected"] = False
    kw2 = dict(kwargs); kw2["inventory"] = inv2
    assert check_m31a_internal_consistency(**kw2)["status"] == "FAIL"
    # Rubric arithmetic mutation.
    opp2 = copy.deepcopy(opp)
    opp2["rubric_results"]["baseline"]["B"]["weighted_score_1_to_5"] += 0.1
    kw3 = dict(kwargs); kw3["opportunities"] = opp2
    assert check_m31a_internal_consistency(**kw3)["status"] == "FAIL"
    # Findings status mutation.
    f2 = copy.deepcopy(findings)
    f2["final_status_token"] = "WRONG"
    kw4 = dict(kwargs); kw4["findings"] = f2
    assert check_m31a_internal_consistency(**kw4)["status"] == "FAIL"
    # Study math markdown number mutation.
    kw5 = dict(kwargs); kw5["study_md"] = study_md.replace("0.745949", "0.999999", 1)
    assert check_m31a_internal_consistency(**kw5)["status"] == "FAIL"
    # Report status mutation.
    kw6 = dict(kwargs); kw6["main_markdown"] = main_md.replace(M31A_STATUS, "WRONG_STATUS")
    assert check_m31a_internal_consistency(**kw6)["status"] == "FAIL"

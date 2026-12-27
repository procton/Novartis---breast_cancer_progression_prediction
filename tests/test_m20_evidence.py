from __future__ import annotations

import hashlib
import json
import re
from pathlib import Path

import pandas as pd


ROOT = Path(__file__).resolve().parents[1]
REPORTS = ROOT / "reports"

REQUIRED_DELIVERABLES = [
    "configs/m20_pair_stratified_ranking.json",
    "reports/M18_1_comparison_matrix_erratum.md",
    "reports/m18_1_corrected_comparison_matrix.csv",
    "reports/m18_1_comparison_integrity.json",
    "reports/m20_reference_reconstruction.json",
    "reports/m20_pair_strata_audit.json",
    "reports/m20_objective_verification.json",
    "reports/m20_effective_weight_diagnostics.json",
    "reports/m20_ranker_cv_results.json",
    "reports/m20_ensemble_cv_results.json",
    "reports/m20_targeted_pair_results.json",
    "reports/m20_paired_comparisons.json",
    "reports/m20_robustness_results.json",
    "reports/m20_schedule_results.json",
    "reports/m20_coefficient_stability.json",
    "reports/m20_candidate_comparison.csv",
    "reports/m20_runtime_resources.json",
    "reports/M20_pair_stratified_survival_ranking.md",
]


def test_required_m20_deliverables_exist_and_are_nonempty() -> None:
    for rel in REQUIRED_DELIVERABLES:
        p = ROOT / rel
        assert p.is_file(), rel
        assert p.stat().st_size > 0, rel


def test_config_freeze_and_run_summary_hashes_consistent() -> None:
    cfg_path = ROOT / "configs/m20_pair_stratified_ranking.json"
    cfg_sha = hashlib.sha256(cfg_path.read_bytes()).hexdigest()
    freeze = json.loads((REPORTS / "m20_config_freeze.json").read_text(encoding="utf-8"))
    run = json.loads((REPORTS / "m20_run_summary.json").read_text(encoding="utf-8"))
    assert freeze["config_sha256"] == cfg_sha
    assert run["config_sha256"] == cfg_sha
    assert freeze["frozen_before_survival_campaign"] is True
    assert freeze["decision_rules_frozen"] is True
    assert run["principal_status"] == "M20_NEGATIVE_SCREENING_RESULT"
    assert run["no_automatic_deployment_or_next_milestone"] is True
    assert hashlib.sha256((REPORTS / "m20_reference_reconstruction.json").read_bytes()).hexdigest() == run["reference_report_sha256"]
    assert hashlib.sha256((REPORTS / "m20_objective_verification.json").read_bytes()).hexdigest() == run["objective_verification_sha256"]
    assert hashlib.sha256((REPORTS / "m20_protected_evidence_audit.json").read_bytes()).hexdigest() == run["protected_evidence_audit_sha256"]


def test_runtime_resources_scope_and_cpu_only() -> None:
    rt = json.loads((REPORTS / "m20_runtime_resources.json").read_text(encoding="utf-8"))
    assert rt["cpu_only"] is True
    assert rt["gpu_or_cuda_used"] is False
    assert rt["new_dependencies_installed"] is False
    assert rt["scope"]["development_patients"] == 974
    assert rt["scope"]["frozen_outer_folds"] == 15
    assert rt["scope"]["confirmation_partition_accessed"] is False
    assert rt["scope"]["hidden_test_accessed"] is False
    assert rt["scope"]["full_1146_refit"] is False
    assert rt["scope"]["notebook_generated"] is False
    assert rt["scope"]["submission_created"] is False
    assert rt["timing_seconds"]["total_campaign_session_seconds"] > 0
    assert rt["peak_rss_kib"] > 0
    assert rt["budget_seconds"] == 3600
    assert rt["environment"]["kaggle_install_dependencies"] == []


def test_no_patient_identifiers_in_committed_m20_artifacts() -> None:
    ids = set(pd.read_csv(ROOT / "data/train.csv", usecols=["USUBJID"], dtype=str)["USUBJID"].tolist())
    # Scan all committed new M20/M18.1 report/config/code/test paths except irrelevant 64-hex hashes are not parsed as IDs.
    texts = {}
    for p in list(REPORTS.glob("m20*")) + list(REPORTS.glob("M20*")) + list(REPORTS.glob("m18_1*")) + list(REPORTS.glob("M18_1*")):
        if p.is_file():
            texts[str(p.relative_to(ROOT))] = p.read_text(encoding="utf-8")
    texts["configs/m20_pair_stratified_ranking.json"] = (ROOT / "configs/m20_pair_stratified_ranking.json").read_text(encoding="utf-8")
    hits = []
    token_pattern = re.compile(r"[0-9a-f]{16}")
    for rel, text in texts.items():
        for token in set(token_pattern.findall(text)):
            if token in ids:
                hits.append((rel, "patient_id_token"))
    assert hits == [], f"Patient identifier tokens found in committed artifacts: {hits[:5]}"


def test_m20_markdown_reports_status_and_limitations() -> None:
    md = (REPORTS / "M20_pair_stratified_survival_ranking.md").read_text(encoding="utf-8")
    assert "M20_NEGATIVE_SCREENING_RESULT" in md
    assert "K03/K04.1a remain unchanged" in md
    assert "not posterior probabilities" in md
    assert "missing" in md.lower() and "unclassified" in md.lower()
    assert "R5_JOINT_EVENT_EVENT" in md
    assert "E5_K03_JOINT_EVENT_EVENT" in md
    assert "no automatic" in md.lower() or "no status authorizes deployment" in md.lower()

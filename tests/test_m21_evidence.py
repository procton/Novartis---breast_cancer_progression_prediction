from __future__ import annotations

import hashlib
import json
import re
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
REPORTS = ROOT / "reports"

REQUIRED = [
    "configs/m21_anonymous_phenotype_learning.json",
    "reports/M20_1_reporting_erratum.md",
    "reports/m21_reference_reconstruction.json",
    "reports/m21_categorical_information_audit.json",
    "reports/m21_feature_manifest.json",
    "reports/m21_joint_pattern_support.json",
    "reports/m21_representation_specification.json",
    "reports/m21_representation_verification.json",
    "reports/m21_mca_diagnostics.json",
    "reports/m21_nmf_diagnostics.json",
    "reports/m21_lca_diagnostics.json",
    "reports/m21_masked_reconstruction.json",
    "reports/m21_ranker_cv_results.json",
    "reports/m21_ensemble_cv_results.json",
    "reports/m21_tree_control_results.json",
    "reports/m21_matched_control_comparisons.json",
    "reports/m21_targeted_pair_results.json",
    "reports/m21_clinical_domain_diagnostics.json",
    "reports/m21_complementarity.json",
    "reports/m21_paired_comparisons.json",
    "reports/m21_robustness_results.json",
    "reports/m21_schedule_results.json",
    "reports/m21_representation_stability.json",
    "reports/m21_decision_assessment.json",
    "reports/m21_candidate_comparison.csv",
    "reports/m21_runtime_resources.json",
    "reports/m21_protected_evidence_audit.json",
    "reports/M21_anonymous_clinical_phenotype_learning.md",
]


def test_required_m21_deliverables_exist_nonempty() -> None:
    for rel in REQUIRED:
        p = ROOT / rel
        assert p.is_file(), rel
        assert p.stat().st_size > 0, rel


def test_config_freeze_run_summary_and_runtime_hashes_consistent() -> None:
    cfg_sha = hashlib.sha256((ROOT / "configs/m21_anonymous_phenotype_learning.json").read_bytes()).hexdigest()
    freeze = json.loads((REPORTS / "m21_config_freeze.json").read_text(encoding="utf-8"))
    run = json.loads((REPORTS / "m21_run_summary.json").read_text(encoding="utf-8"))
    assert freeze["config_sha256"] == cfg_sha == run["config_sha256"]
    assert freeze["frozen_before_survival_campaign"] is True
    assert freeze["representation_verification_passed_before_survival"] is True
    assert run["principal_status"] == "M21_NEGATIVE_SCREENING_RESULT"
    assert run["no_automatic_deployment_or_next_milestone"] is True
    for k, h in run["report_hashes"].items():
        assert hashlib.sha256((REPORTS / k).read_bytes()).hexdigest() == h, k
    for key, rel in (
        ("runtime_report_sha256", "m21_runtime_resources.json"),
        ("reference_report_sha256", "m21_reference_reconstruction.json"),
        ("categorical_audit_sha256", "m21_categorical_information_audit.json"),
        ("feature_manifest_sha256", "m21_feature_manifest.json"),
        ("joint_pattern_support_sha256", "m21_joint_pattern_support.json"),
        ("representation_specification_sha256", "m21_representation_specification.json"),
        ("representation_verification_sha256", "m21_representation_verification.json"),
        ("decision_assessment_sha256", "m21_decision_assessment.json"),
        ("protected_evidence_audit_sha256", "m21_protected_evidence_audit.json"),
        ("config_freeze_sha256", "m21_config_freeze.json"),
        ("m20_erratum_markdown_sha256", "M20_1_reporting_erratum.md"),
    ):
        assert hashlib.sha256((REPORTS / rel).read_bytes()).hexdigest() == run[key], key
    # Config freeze reference hash equals frozen Stage-A reference report.
    ref = json.loads((REPORTS / "m21_reference_reconstruction.json").read_text(encoding="utf-8"))
    assert freeze["reference_report_sha256"] == run["reference_report_sha256"]
    assert ref["status"] == "PASS"


def test_runtime_scope_cpu_only_no_gpu_no_deps() -> None:
    rt = json.loads((REPORTS / "m21_runtime_resources.json").read_text(encoding="utf-8"))
    assert rt["cpu_only"] is True
    assert rt["gpu_or_cuda_used"] is False
    assert rt["torch_or_tensorflow_used"] is False
    assert rt["new_dependencies_installed"] is False
    assert rt["environment"]["kaggle_install_dependencies"] == []
    assert rt["scope"]["development_patients"] == 974
    assert rt["scope"]["frozen_outer_folds"] == 15
    assert rt["scope"]["confirmation_partition_accessed"] is False
    assert rt["scope"]["hidden_test_accessed"] is False
    assert rt["scope"]["full_1146_refit"] is False
    assert rt["scope"]["notebook_generated"] is False
    assert rt["scope"]["submission_created"] is False
    assert rt["budget_seconds"] == 3600
    assert rt["peak_rss_kib"] < 10 * 1024 * 1024
    assert rt["timing_seconds"]["total_campaign_session_seconds"] > 0
    assert rt["first_complete_outer_fold_probe"]["fold_key"] == [2027, 0]


def test_no_patient_identifiers_in_committed_m21_artifacts() -> None:
    ids = set(pd.read_csv(ROOT / "data/train.csv", usecols=["USUBJID"], dtype=str)["USUBJID"].tolist())
    paths = list(REPORTS.glob("m21*")) + list(REPORTS.glob("M21*")) + [ROOT / "configs/m21_anonymous_phenotype_learning.json"]
    hit = []
    for p in paths:
        if not p.is_file():
            continue
        text = p.read_text(encoding="utf-8", errors="ignore")
        for token in set(re.findall(r"[0-9a-f]{16}", text)):
            if token in ids:
                hit.append((p.name, "patient_id_token"))
    assert hit == []


def test_robustness_scenario_classification_and_main_report() -> None:
    rob = json.loads((REPORTS / "m21_robustness_results.json").read_text(encoding="utf-8"))
    assert len(rob["by_model"]) == 25
    expected_e0 = {
        "S01", "S04", "M12C_S_TOX_DETAIL_UNAVAILABLE", "M12C_S_TOXICITY_ABSENT",
        "M12C_S_MH_DETAIL_ABSENT", "M12C_S_CM_DETAIL_ABSENT",
    }
    assert set(rob["by_model"]["ENS_00"]["representation_invariant_scenarios_exact_prediction_equality_to_clean"]) == expected_e0
    assert "M12C_S_PRIOR_SEQUENCE_DEGRADED" not in rob["by_model"]["ENS_00"]["representation_invariant_scenarios_exact_prediction_equality_to_clean"]
    assert "m21_representation_stress_reference_k03" in rob
    for mid, rec in rob["by_model"].items():
        assert len(rec["representation_invariant_scenarios_exact_prediction_equality_to_clean"]) <= 30
        assert set(rec["scenario_primaries"]) == set(rob["scope"]["groups"]["all_30"])
    md = (REPORTS / "M21_anonymous_clinical_phenotype_learning.md").read_text(encoding="utf-8")
    assert "M21_NEGATIVE_SCREENING_RESULT" in md
    assert "25 evaluation rows" in md
    assert "no automatic" in md.lower() or "no status authorizes automatic" in md.lower()
    assert "C04_JOINT_REPLACE" in md and "ENS_04" in md
    # Canonical report reflects all 25 candidate ids.
    for cid in (
        "C00_CTRL_ORIGINAL", "C04_JOINT_REPLACE", "C07_MCA4_APPEND", "C08_NMF4_APPEND",
        "C09_LCA4_APPEND", "C10_MASKED4_APPEND", "TREE0_ORIGINAL", "TREE1_JOINT_APPEND",
        "ENS_00", "ENS_04", "ENS_07", "ENS_TREE1",
    ):
        assert cid in md

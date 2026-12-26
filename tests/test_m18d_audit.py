from __future__ import annotations

import hashlib
import json
import re
import shutil
import subprocess
import tempfile
from pathlib import Path

import pytest

from novartis_pfs.m18d.audit import (
    NotebookHashDiscrepancyError,
    NotebookStaticAuditError,
    build_static_audit,
    load_audit_config,
    load_and_verify_notebook,
    render_markdown_report,
    sha256_file,
)

ROOT = Path(__file__).resolve().parents[1]
CONFIG_PATH = ROOT / "configs/m18d_public_notebook_static_audit.json"
AUDIT_PATH = ROOT / "reports/m18d_static_methodology_audit.json"
MARKDOWN_PATH = ROOT / "reports/M18D_public_notebook_static_methodology_audit.md"
RUNTIME_PATH = ROOT / "reports/m18d_runtime_resources.json"
NOTEBOOK_REL = Path("other/day-99-a-second-opinion-beyond-0-73.ipynb")
NOTEBOOK_PATH = ROOT / NOTEBOOK_REL
EXPECTED_HASH = "6c4853ff2fc67a0dcab6cc63366caf7c18c8ae9fc8f1029c7b06d02c4a2ec076"


def _load_json(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))


def test_config_and_committed_audit_identity() -> None:
    config = _load_json(CONFIG_PATH)
    audit = _load_json(AUDIT_PATH)
    assert config["schema_version"] == "m18d-public-notebook-static-audit-config-v1"
    assert config["milestone"] == "M18D"
    assert config["third_party_notebook"]["previously_recorded_sha256"] == EXPECTED_HASH
    assert audit["schema_version"] == "m18d-public-notebook-static-methodology-audit-v1"
    assert audit["milestone"] == "M18D"
    assert audit["config_sha256"] == sha256_file(CONFIG_PATH)
    src = audit["source_integrity"]
    assert src["sha256"] == EXPECTED_HASH
    assert src["matches_previously_recorded_hash"] is True
    assert src["hash_discrepancy_reported"] is False
    assert src["size_bytes"] == 171873
    assert src["local_file_unmodified_by_executor"] is True
    assert src["notebook_executed_by_executor"] is False
    assert src["excluded_from_commit"] is True
    meta = audit["notebook_metadata"]
    assert (meta["cells_total"], meta["markdown_cells"], meta["code_cells"]) == (42, 17, 25)
    assert meta["executed_code_cells"] == 25
    assert meta["saved_execution_metadata"]["papermill"]["duration_seconds"] == pytest.approx(
        2605.482491
    )
    decision = audit["decision"]
    assert decision["audit_status"] == "COMPLETE_LOCAL_STATIC_AUDIT_ONLY"
    assert decision["stop_condition"] == "M18D_STATIC_AUDIT_COMPLETE_REFERENCE_ONLY"
    assert decision["notebook_executed"] is False
    assert decision["notebook_modified"] is False
    assert decision["notebook_committed"] is False
    assert decision["adoption_verdict"] == "REFERENCE_ONLY_REJECTED_FOR_DIRECT_ADOPTION"
    assert decision["reference_deployment_solutions_unchanged"] == ["K03", "K04.1a"]


def test_local_notebook_hash_and_exclusion_if_present() -> None:
    # Repository .gitignore stays byte-unchanged (protected historical evidence).
    assert sha256_file(ROOT / ".gitignore") == (
        "ec86260c826a35ae4e65b90b85d60f6cf44b5251548fd290b40989e323165e86"
    )
    if not NOTEBOOK_PATH.is_file():
        # The audited third-party file is deliberately excluded from Git and may
        # be absent in a clean checkout; the committed hash evidence still holds.
        return
    assert sha256_file(NOTEBOOK_PATH) == EXPECTED_HASH
    assert NOTEBOOK_PATH.stat().st_size == 171873
    tracked = subprocess.run(
        ["git", "ls-files", "--error-unmatch", str(NOTEBOOK_REL)],
        cwd=ROOT,
        capture_output=True,
        text=True,
        check=False,
    )
    assert tracked.returncode != 0


def test_hash_discrepancy_reported_before_audit(tmp_path: Path) -> None:
    config = _load_json(CONFIG_PATH)
    bad_config = json.loads(json.dumps(config))
    bad_config["third_party_notebook"]["previously_recorded_sha256"] = "0" * 64
    config_path = tmp_path / "bad_config.json"
    config_path.write_text(json.dumps(bad_config), encoding="utf-8")
    notebook_path = tmp_path / "local.ipynb"
    shutil.copyfile(NOTEBOOK_PATH, notebook_path)
    before = hashlib.sha256(notebook_path.read_bytes()).hexdigest()
    with pytest.raises(NotebookHashDiscrepancyError) as excinfo:
        load_and_verify_notebook(notebook_path, load_audit_config(config_path))
    message = str(excinfo.value)
    assert "SHA-256 discrepancy" in message
    assert "Report discrepancy before proceeding" in message
    assert hashlib.sha256(notebook_path.read_bytes()).hexdigest() == before


def test_static_audit_findings_are_complete_and_within_governance() -> None:
    audit = _load_json(AUDIT_PATH)
    findings = {f["finding_id"]: f for f in audit["competition_integrity_findings"]}
    assert set(findings) == set(f"F{i:02d}" for i in range(1, 14))
    assert findings["F01"]["verdict"] == "PASS"
    assert findings["F03"]["verdict"] == "PASS_STATIC"
    assert findings["F05"]["verdict"] == "PASS_WITH_RELIANCE_NOTE"
    assert findings["F06"]["verdict"] == "FAIL_PROJECT_INTEGRITY"
    assert findings["F07"]["verdict"] == "FAIL_PROJECT_GOVERNANCE"
    assert findings["F08"]["verdict"] == "FAIL_PROJECT_GOVERNANCE"
    assert findings["F09"]["verdict"] == "BLOCKED_PENDING_APPROVAL"
    assert findings["F10"]["verdict"] == "FAIL_POLICY"
    assert findings["F11"]["verdict"] == "FAIL_ENGINEERING_PRINCIPLE"
    assert findings["F12"]["verdict"] == "PASS_STATIC"

    env = audit["environment_runtime_audit"]
    assert env["runtime_package_installation_present"] is True
    assert env["network_calls_detected_in_code"] is False
    assert env["tabpfn_v2_usage_present"] is True
    assert env["survivalpfn_usage_present"] is True
    assert env["native_kaggle_runtime_first_policy_compatible"] is False
    assert "catboost" in env["third_party_imported_modules"]
    assert "tabpfn" in env["third_party_imported_modules"]
    assert "survivalpfn" in env["third_party_imported_modules"]

    feats = audit["feature_engineering_audit"]
    assert feats["masked_variable_handling"]["inferred_masked_identities_detected"] is True
    assert len(feats["masked_variable_handling"]["inferred_mappings_observed_in_code"]) == 4
    assert len(feats["training_only_preprocessing_violations"]) >= 3

    val = audit["validation_and_transduction_audit"]
    assert val["frozen_development_partition_used"] is False
    assert val["confirmation_partition_separated"] is False
    assert val["local_validation_metrics_used_for_model_or_weight_selection"] is False
    assert val["test_cohort_transductive_transformations"]
    assert val["test_labels_used"] is False

    lb = audit["ensemble_weights_and_public_leaderboard_audit"]
    assert lb["weights_solved_offline_from_public_scores"] is True
    assert lb["embedded_historical_public_score_observations_count"] == 15
    assert lb["additional_public_score_constraints_at_0_72_count"] == 7
    assert lb["embedded_board_order_constraints_count"] == 5
    assert lb["embedded_sent_weight_vectors_count"] == 2
    assert lb["score_driven_weight_optimization_present"] is True
    assert lb["does_not_call_leaderboard_api_or_read_hidden_labels_static"] is True

    sub = audit["submission_contract_and_runtime_failure_audit"]
    assert sub["output_contract_verdict_static"].startswith("PASS_STATIC")
    assert sub["failure_handling_and_fallback"]["fail_closed"] is False

    data = audit["input_data_access_and_boundary_audit"]
    raw = data["raw_aggregate_day_boundary_check"]
    assert raw["all_feature_day_values_le_99"] is True
    assert raw["splits"]["train"]["patient_rows"] == 1146
    assert raw["splits"]["test"]["patient_rows"] == 6
    assert raw["splits"]["test"]["study_type_row_counts"] == {"1": 3, "2": 3}
    assert set(raw["splits"]["test"]["tables"]["VS.VSTESTDAY"]) >= {
        "present",
        "rows",
        "maximum",
        "values_gt_99",
    }

    outputs = audit["saved_execution_evidence"]
    assert outputs["contains_16_hex_identifier_like_token"] is False
    assert outputs["contains_usubjid_token"] is False
    assert len(audit["evidence_citations"]) == 27
    for cites in audit["evidence_citations"].values():
        assert cites
        for cite in cites:
            assert 0 <= cite["cell_index"] < 42
            assert cite["cell_id"]
            assert cite["line"] >= 1
            assert cite["excerpt"]

    assert audit["method_hypothesis_register"]
    for item in audit["method_hypothesis_register"]:
        assert item["hypothesis"]
        assert item["prior_project_evidence"]
        assert item["status"]
        assert "NOT_AUTHORIZED" in item["status"] or "NEGATIVE" in item["status"] or "BLOCKED" in item["status"]


def test_reports_are_aggregate_only_without_patient_identifiers() -> None:
    audit_text = AUDIT_PATH.read_text(encoding="utf-8")
    markdown_text = MARKDOWN_PATH.read_text(encoding="utf-8")
    for text in (audit_text, markdown_text):
        assert not re.findall(r"\b[0-9a-f]{16}\b", text)
        assert "USUBJID=\"[0-9a-f]" not in text
        assert "USUBJID: [0-9a-f]" not in text
    assert "## 13. Decision" in markdown_text
    assert "REFERENCE_ONLY_REJECTED_FOR_DIRECT_ADOPTION" in markdown_text
    assert "HASH DISCREPANCY" not in markdown_text


def test_audit_rebuild_is_deterministic_and_does_not_modify_notebook() -> None:
    if not NOTEBOOK_PATH.is_file():
        # Committed evidence is validated elsewhere; reproduction requires the
        # Owner-supplied local third-party file.
        return
    before = sha256_file(NOTEBOOK_PATH)
    built = build_static_audit(NOTEBOOK_PATH, CONFIG_PATH, data_root=ROOT / "data")
    after = sha256_file(NOTEBOOK_PATH)
    assert before == after == EXPECTED_HASH
    committed = _load_json(AUDIT_PATH)
    assert built == committed
    assert render_markdown_report(built) == MARKDOWN_PATH.read_text(encoding="utf-8")


def test_invalid_notebook_structure_fails_loudly(tmp_path: Path) -> None:
    config = _load_json(CONFIG_PATH)
    config["third_party_notebook"]["previously_recorded_sha256"] = None  # replaced below
    notebook = {"cells": [], "nbformat": 4, "nbformat_minor": 5}
    path = tmp_path / "tiny.ipynb"
    path.write_text(json.dumps(notebook), encoding="utf-8")
    digest = hashlib.sha256(path.read_bytes()).hexdigest()
    config["third_party_notebook"]["previously_recorded_sha256"] = digest
    config["third_party_notebook"]["expected_size_bytes"] = path.stat().st_size
    config_path = tmp_path / "config.json"
    config_path.write_text(json.dumps(config), encoding="utf-8")
    with pytest.raises(NotebookStaticAuditError):
        load_and_verify_notebook(path, load_audit_config(config_path))

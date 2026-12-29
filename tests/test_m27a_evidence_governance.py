from __future__ import annotations

import json
import os
import re
import shutil
import subprocess
from pathlib import Path

import pytest

from novartis_pfs.governance.historical_inventory import verify_migration_registry
from novartis_pfs.governance.m26x_artifacts import (
    M26X_AUTHORIZED_MANIFEST_PATH,
    verify_m26x_artifacts,
)
from novartis_pfs.governance.m27a_artifacts import (
    M27A_ALLOWED_NEW_CSV,
    M27A_AUTHORIZED_EXACT,
    M27A_AUTHORIZED_REPORT_PATHS,
    authorize_new_path,
    verify_m27a_deliverables,
)
from novartis_pfs.governance.release_registry import verify_release_registry
from novartis_pfs.m25r_2.protection import verify_protected_evidence
from novartis_pfs.m27a.config import (
    M27A_CONFIG_CANONICAL_SHA256,
    M27A_CONFIG_FILE_SHA256,
    M27A_EXPECTED_M26_RECOMMENDED_SHA256,
    M27A_REPORT_FILES,
    experiment_fingerprint,
    implementation_fingerprint,
    load_m27a_config,
)

ROOT = Path(__file__).resolve().parents[1]
REPORTS = ROOT / "reports"
PATIENT_ID_PATTERN = re.compile(r"(?<![0-9A-Za-z._-])[0-9a-f]{16}(?![0-9A-Za-z._-])")


def _json(name: str) -> dict:
    return json.loads((REPORTS / name).read_text(encoding="utf-8"))


def test_required_m27a_deliverables_exist_and_identities_match() -> None:
    cfg, cfg_sha = load_m27a_config(ROOT / "configs/m27a_birs_statistical_engine.json")
    assert cfg_sha == M27A_CONFIG_FILE_SHA256
    assert M27A_CONFIG_CANONICAL_SHA256 == "611d59330c9ef80b068d9a5d409498100618e3386d710ac623229e9a053d2e58"
    impl = implementation_fingerprint()
    for rel in M27A_AUTHORIZED_EXACT:
        p = ROOT / rel
        assert p.is_file(), rel
        assert p.stat().st_size > 0, rel
    for rel in M27A_AUTHORIZED_REPORT_PATHS:
        assert (ROOT / rel).is_file(), rel
        assert rel in M27A_REPORT_FILES
    for rel in M27A_ALLOWED_NEW_CSV:
        assert (ROOT / rel).is_file()
    # JSON reports parse and carry matching deterministic identity.
    for name in (
        "m27a_numerical_verification.json",
        "m27a_simulation_registry.json",
        "m27a_null_calibration.json",
        "m27a_crossfit_calibration.json",
        "m27a_permutation_diagnostics.json",
        "m27a_power_analysis.json",
        "m27a_multiple_testing.json",
        "m27a_equivalence_assessment.json",
        "m27a_likelihood_vs_concordance.json",
        "m27a_runtime_resources.json",
        "m27a_protected_evidence.json",
    ):
        payload = _json(name)
        assert isinstance(payload, dict)
        if name != "m27a_protected_evidence.json":
            assert payload.get("config_file_sha256") == M27A_CONFIG_FILE_SHA256
            assert payload.get("config_canonical_sha256") == M27A_CONFIG_CANONICAL_SHA256
            assert payload.get("experiment_fingerprint") == experiment_fingerprint()
            assert payload.get("implementation_combined_sha256") == impl["combined_sha256"]
            assert payload.get("aggregate_only_no_patient_identifiers") is True
    num = _json("m27a_numerical_verification.json")
    assert num["status"] == "PASS" and num["all_checks_passed"] is True and num["failed_checks"] == []
    report = _json("m27a_null_calibration.json")
    assert report["nominal_alpha"] == 0.05
    assert "N0_oracle_gaussian" in report["scenarios"]
    assert "N3_estimated_crossfitted_baseline" in report["scenarios"]
    assert set(report["scenarios"]["N3_estimated_crossfitted_baseline"]["methods"]) == {"A", "B", "D"}
    cf = _json("m27a_crossfit_calibration.json")
    assert cf["method_c"]["replicates_completed"] >= 200
    assert cf["method_c"]["all_replicates_complete"] is True
    assert cf["method_c"]["no_naive_chi_square_on_held_out_ll"] is True
    assert "D_predeclared_sample_split_lrt" == cf["preferred_method_status"]["candidate_id"]
    perm = _json("m27a_permutation_diagnostics.json")
    for scenario in perm["scenarios"].values():
        for method in scenario["methods"].values():
            assert method["p_never_zero"] is True
            assert method["finite_p_count"] == scenario["replicates"]
    power = _json("m27a_power_analysis.json")
    assert power["hr_113_not_universal_threshold"] is True
    assert len(power["oracle_grid_method_A"]) == 24
    mult = _json("m27a_multiple_testing.json")
    assert mult["invalid_marginal_p_values_not_repaired_by_bh"] is True
    assert len(mult["scenarios"]) == 5
    eq = _json("m27a_equivalence_assessment.json")
    assert eq["no_forced_absence_classification"] is True
    assert "p>0.05" in eq["absence_never_inferred_from"]
    lc = _json("m27a_likelihood_vs_concordance.json")
    assert lc["independent_code_no_import_of_claude_diagnostic_script"] is True
    assert lc["simplified_reproduction"]["setting"] == "simplified_reproduction"
    assert lc["realistic_censoring"]["setting"] == "realistic_censoring"
    # Required Markdown files nonempty; aggregate-only privacy scan.
    for name in (
        "m27a_statistical_specification.md",
        "m27a_claude_proposal_reassessment.md",
        "m27a_proposed_m27b_protocol.md",
        "M27A_statistical_engine_and_calibration.md",
    ):
        text = (REPORTS / name).read_text(encoding="utf-8")
        assert len(text) > 1000
    for rel in M27A_AUTHORIZED_REPORT_PATHS:
        text = (ROOT / rel).read_text(encoding="utf-8")
        assert PATIENT_ID_PATTERN.search(text) is None, rel
    # Corrected future protocol contains required safety/status terms.
    proto = (REPORTS / "m27a_proposed_m27b_protocol.md").read_text(encoding="utf-8")
    for token in (
        "REF_K05_P3", "0.6521840059161509", "INFORMATION_DETECTED",
        "INFORMATION_UNRESOLVED", "NO_MATERIAL_INFORMATION_SUPPORTED",
        "COMPETITIVE_GAIN_SUPPORTED", "COMPETITIVE_GAIN_UNRESOLVED",
        "COMPETITIVE_GAIN_NOT_SUPPORTED", "P1", "P2", "P3",
        "No arbitrary", "fold-local", "not authorized", "Z1", "Z8",
        "ECOG", "acquisition", "LOCF", "row order", "0.002",
    ):
        assert token.lower() in proto.lower(), token


def test_m26x_and_historical_protected_evidence_remain_intact() -> None:
    m26x = verify_m26x_artifacts(ROOT)
    assert m26x["status"] == "PASS" and m26x["all_checks_passed"] is True
    assert m26x["verified_count"] == m26x["registered_count"] == 37
    assert m26x["recommended_next_experiment_sha256"] == M27A_EXPECTED_M26_RECOMMENDED_SHA256
    assert m26x["manifest_sha256"] == "6fa6b505889d59c0b64b5c01d340196b7c796f3b36bbb7605585bb6bb4a29f88"
    assert (ROOT / M26X_AUTHORIZED_MANIFEST_PATH).is_file()
    release = verify_release_registry(ROOT)
    assert release["status"] == "PASS" and release["k05_identity_verified"] is True
    migration = verify_migration_registry(ROOT)
    assert migration["status"] == "PASS" and migration["entry_count"] == 24
    protected = verify_protected_evidence(ROOT, include_new_deliverables=True)
    assert protected["status"] == "PASS" and protected["all_checks_passed"] is True
    assert protected["raw_csv_files_verified"] == 19
    assert protected["m3_frozen_files_verified"] == 3
    assert protected["private_m9_4b_artifacts_verified_hash_only"] == 4
    assert protected["private_m9_4b_contents_parsed"] is False
    assert protected["third_party_notebook_unchanged"] is True
    assert protected["no_root_submission_csv"] is True
    assert protected["m26x_authorized_artifacts_status"] == "PASS"
    assert protected["m27a_deliverables_status"] == "PASS"
    assert protected["m27a_exact_paths_only_no_arbitrary_future_report_directory"] is True
    assert not (ROOT / "submission.csv").exists()


def test_m27a_governance_verifier_and_scoped_path_authorization() -> None:
    result = verify_m27a_deliverables(ROOT, require_complete=True)
    assert result["status"] == "PASS" and result["all_checks_passed"] is True
    assert result["failures"] == []
    assert result["verified_report_count"] == len(M27A_AUTHORIZED_REPORT_PATHS)
    assert result["privacy_scan_standalone_16hex_clean"] is True
    assert authorize_new_path("reports/m27a_method_comparison.csv") is True
    assert authorize_new_path("src/novartis_pfs/m27a/cox.py") is True
    assert authorize_new_path("tests/test_m27a_inference.py") is True
    for bad in (
        "reports/m27a_unknown.md",
        "reports/m27a_future/result.json",
        "reports/M27A_future.md",
        "reports/m28a_future.md",
        "notebooks/releases/k06.ipynb",
        "data/train.csv",
        "artifacts/m27a/checkpoint.json",
        "reports/m27a_evil.ipynb",
        "reports/m27a_evil.bin",
        "../m27a_evil.md",
        "/tmp/m27a_evil.md",
        "reports/m27a_extra.csv",
    ):
        assert authorize_new_path(bad) is False, bad
    proc = subprocess.run(
        [str(ROOT / ".venv/bin/python"), str(ROOT / "scripts/verify_project_governance.py"), "--json"],
        cwd=ROOT, capture_output=True, text=True, check=False,
    )
    assert proc.returncode == 0, proc.stderr[-1500:] + proc.stdout[-1500:]
    payload = json.loads(proc.stdout)
    assert payload["status"] == "PASS" and payload["all_checks_passed"] is True
    assert payload["summary"]["m27a_deliverables_status"] == "PASS"
    assert payload["summary"]["m27a_verified_report_count"] == len(M27A_AUTHORIZED_REPORT_PATHS)
    assert payload["summary"]["m26x_authorized_artifacts_status"] == "PASS"


def test_m27a_governance_temp_fixture_tamper_missing_unknown_symlink_rejected(tmp_path: Path) -> None:
    fixture = tmp_path / "repo"
    fixture.mkdir()
    # Copy all exact M27A deliverables into an isolated fixture.
    for rel in M27A_AUTHORIZED_EXACT:
        src = ROOT / rel
        dst = fixture / rel
        dst.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(src, dst)
    assert verify_m27a_deliverables(fixture, require_complete=True)["status"] == "PASS"
    # Unknown report in m27a namespace rejected.
    extra = fixture / "reports/m27a_unknown.md"
    extra.write_text("unknown\n", encoding="utf-8")
    r_extra = verify_m27a_deliverables(fixture)
    assert r_extra["status"] == "FAIL"
    assert "unexpected_m27a_report_path:reports/m27a_unknown.md" in r_extra["failures"]
    extra.unlink()
    # Unknown CSV rejected.
    extra_csv = fixture / "reports/m27a_extra.csv"
    extra_csv.write_text("a,b\n1,2\n", encoding="utf-8")
    r_csv = verify_m27a_deliverables(fixture)
    assert r_csv["status"] == "FAIL"
    assert "unexpected_m27a_report_path:reports/m27a_extra.csv" in r_csv["failures"]
    extra_csv.unlink()
    # Missing required report rejected.
    target = fixture / "reports/m27a_null_calibration.json"
    backup = target.read_bytes()
    target.unlink()
    r_missing = verify_m27a_deliverables(fixture)
    assert r_missing["status"] == "FAIL"
    assert "missing_m27a_deliverable:reports/m27a_null_calibration.json" in r_missing["failures"]
    target.write_bytes(backup)
    # Binary/notebook rejected.
    for rel in ("reports/m27a_evil.ipynb", "reports/m27a_evil.bin"):
        p = fixture / rel
        p.write_bytes(b"PK\x03\x04not allowed")
        r_bad = verify_m27a_deliverables(fixture)
        assert r_bad["status"] == "FAIL"
        p.unlink()
    # Symlink replacement rejected.
    sym_target = fixture / "reports/_symlink_target.md"
    sym_target.write_text("synthetic\n", encoding="utf-8")
    victim = fixture / "reports/m27a_claude_proposal_reassessment.md"
    victim.unlink()
    os.symlink(sym_target.name, victim)
    r_link = verify_m27a_deliverables(fixture)
    assert r_link["status"] == "FAIL"
    assert "symlink_rejected:reports/m27a_claude_proposal_reassessment.md" in r_link["failures"]
    victim.unlink()
    victim.write_text("# restored\ntext\n", encoding="utf-8")
    sym_target.unlink()
    # Privacy pattern (standalone 16-hex identifier) rejected in a report.
    privacy_target = fixture / "reports/m27a_runtime_resources.json"
    dummy_id = "01234567" + "89abcdef"
    privacy_target.write_text('{"id":"' + dummy_id + '"}\n', encoding="utf-8")
    r_privacy = verify_m27a_deliverables(fixture)
    assert r_privacy["status"] == "FAIL"
    assert "patient_identifier_pattern_in_m27a_report:reports/m27a_runtime_resources.json" in r_privacy["failures"]

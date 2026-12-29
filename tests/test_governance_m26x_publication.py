from __future__ import annotations

import copy
import hashlib
import json
import os
import shutil
from pathlib import Path

import pytest

from novartis_pfs.governance.m26x_artifacts import (
    M26X_AGGREGATE_CSV_PATHS,
    M26X_AUTHORIZED_MANIFEST_PATH,
    M26X_EXPECTED_ARTIFACT_COUNT,
    M26X_FROZEN_PHASE1_PATH,
    M26X_FROZEN_PHASE1_SHA256,
    M26X_MANIFEST_SCHEMA,
    M26X_PRINCIPAL_REPORT_PATH,
    M26X_PRINCIPAL_REPORT_SHA256,
    M26X_RECOMMENDED_EXPERIMENT_PATH,
    M26X_RECOMMENDED_EXPERIMENT_SHA256,
    M26X_STARTING_GIT_SHA,
    M26XAuthorizationError,
    load_m26x_manifest,
    validate_m26x_manifest,
    verify_m26x_artifacts,
)
from novartis_pfs.m25r_2.protection import verify_protected_evidence

ROOT = Path(__file__).resolve().parents[1]


def _copy_m26x_fixture(tmp_path: Path) -> Path:
    manifest = load_m26x_manifest(ROOT)
    manifest_src = ROOT / M26X_AUTHORIZED_MANIFEST_PATH
    dst_manifest = tmp_path / M26X_AUTHORIZED_MANIFEST_PATH
    dst_manifest.parent.mkdir(parents=True, exist_ok=True)
    shutil.copy2(manifest_src, dst_manifest)
    for art in manifest["artifacts"]:
        rel = art["relative_path"]
        src = ROOT / rel
        dst = tmp_path / rel
        dst.parent.mkdir(parents=True, exist_ok=True)
        dst.write_bytes(src.read_bytes())
    return tmp_path


def test_m26x_manifest_exact_37_and_hashes_verified() -> None:
    manifest = load_m26x_manifest(ROOT)
    assert manifest["schema_version"] == M26X_MANIFEST_SCHEMA
    assert manifest["audit_identifier"] == "M26X"
    assert manifest["starting_git_sha"] == M26X_STARTING_GIT_SHA == "1e619bcdaa8fe322e160eb54a17885f44cfcbf02"
    assert manifest["expected_artifact_count"] == M26X_EXPECTED_ARTIFACT_COUNT == 37
    assert manifest["frozen_phase1"] == {"path": M26X_FROZEN_PHASE1_PATH, "sha256": M26X_FROZEN_PHASE1_SHA256}
    assert manifest["principal_report"] == {"path": M26X_PRINCIPAL_REPORT_PATH, "sha256": M26X_PRINCIPAL_REPORT_SHA256}
    assert manifest["recommended_next_experiment"] == {
        "path": M26X_RECOMMENDED_EXPERIMENT_PATH,
        "sha256": M26X_RECOMMENDED_EXPERIMENT_SHA256,
    }
    assert len(manifest["artifacts"]) == 37
    paths = [a["relative_path"] for a in manifest["artifacts"]]
    assert len(set(paths)) == 37
    assert M26X_PRINCIPAL_REPORT_PATH in paths
    assert all(p == M26X_PRINCIPAL_REPORT_PATH or p.startswith("reports/m26x/") for p in paths)
    csv_paths = tuple(a["relative_path"] for a in manifest["artifacts"] if a["category"] == "aggregate_csv")
    assert csv_paths == M26X_AGGREGATE_CSV_PATHS == ("reports/m26x/03_historical_experiment_reassessment.csv",)
    assert len(manifest["owner_authorization_scope"]) > 80
    result = verify_m26x_artifacts(ROOT)
    assert result["status"] == "PASS" and result["all_checks_passed"] is True
    assert result["verified_count"] == 37 and result["registered_count"] == 37
    assert result["failures"] == [] and result["unexpected_paths"] == []
    assert result["frozen_phase1_sha256"] == M26X_FROZEN_PHASE1_SHA256
    assert result["principal_report_sha256"] == M26X_PRINCIPAL_REPORT_SHA256
    assert result["recommended_next_experiment_sha256"] == M26X_RECOMMENDED_EXPERIMENT_SHA256
    assert result["total_bytes_verified"] == 456537
    for art in manifest["artifacts"]:
        p = ROOT / art["relative_path"]
        assert p.is_file() and not p.is_symlink()
        assert p.stat().st_size == art["size_bytes"]
        assert hashlib.sha256(p.read_bytes()).hexdigest() == art["sha256"]
    # Frozen checksum sidecar must match the frozen Phase I hash and path.
    sidecar = (ROOT / "reports/m26x/01_independent_first_principles.sha256").read_text(encoding="utf-8").strip()
    assert sidecar == f"{M26X_FROZEN_PHASE1_SHA256}  {M26X_FROZEN_PHASE1_PATH}"
    # No M26X engineering artifact was added inside Claude's original audit directory.
    assert sorted(p.relative_to(ROOT).as_posix() for p in (ROOT / "reports/m26x").rglob("*") if p.is_file()) == sorted(
        a["relative_path"] for a in manifest["artifacts"] if a["relative_path"].startswith("reports/m26x/")
    )


def test_manifest_rejects_tampered_schema_counts_paths_categories_and_hashes() -> None:
    base = load_m26x_manifest(ROOT)
    mutations = []
    m = copy.deepcopy(base); m["schema_version"] = "wrong"; mutations.append(m)
    m = copy.deepcopy(base); m["expected_artifact_count"] = 36; mutations.append(m)
    m = copy.deepcopy(base); m["starting_git_sha"] = "0" * 40; mutations.append(m)
    m = copy.deepcopy(base); m["artifacts"] = m["artifacts"][:-1]; mutations.append(m)
    m = copy.deepcopy(base); m["artifacts"].append(copy.deepcopy(m["artifacts"][0])); mutations.append(m)
    m = copy.deepcopy(base); m["frozen_phase1"]["sha256"] = "0" * 64; mutations.append(m)
    m = copy.deepcopy(base); m["principal_report"]["sha256"] = "0" * 64; mutations.append(m)
    m = copy.deepcopy(base); m["artifacts"][0]["relative_path"] = "reports/m26x/../secret.md"; mutations.append(m)
    m = copy.deepcopy(base); m["artifacts"][0]["relative_path"] = "/tmp/evil.md"; mutations.append(m)
    m = copy.deepcopy(base); m["artifacts"][0]["relative_path"] = "data/train.csv"; mutations.append(m)
    m = copy.deepcopy(base); m["artifacts"][0]["relative_path"] = "reports/m26x/extra.ipynb"; mutations.append(m)
    m = copy.deepcopy(base); m["artifacts"][0]["relative_path"] = "reports/m26x/extra.bin"; mutations.append(m)
    m = copy.deepcopy(base); m["artifacts"][0]["relative_path"] = "reports/m26x/extra.csv"; mutations.append(m)
    m = copy.deepcopy(base); m["artifacts"][0]["category"] = "aggregate_csv"; mutations.append(m)
    m = copy.deepcopy(base); m["artifacts"][0]["size_bytes"] = 0; mutations.append(m)
    m = copy.deepcopy(base); m["artifacts"][0]["sha256"] = "not-a-sha"; mutations.append(m)
    m = copy.deepcopy(base); m["unknown_extra_field"] = "x"; mutations.append(m)
    for mutated in mutations:
        with pytest.raises(M26XAuthorizationError):
            validate_m26x_manifest(mutated)


def test_tamper_missing_unknown_extra_symlink_and_type_rejections_in_temp_fixture(tmp_path: Path) -> None:
    fixture = _copy_m26x_fixture(tmp_path)
    assert verify_m26x_artifacts(fixture)["status"] == "PASS"
    manifest = load_m26x_manifest(fixture)
    principal = fixture / M26X_PRINCIPAL_REPORT_PATH
    original_principal = principal.read_bytes()
    # Modification of a registered file is detected.
    principal.write_bytes(original_principal + b"\n")
    r_mod = verify_m26x_artifacts(fixture)
    assert r_mod["status"] == "FAIL"
    assert any(x.startswith("sha256_mismatch:reports/M26X_independent") for x in r_mod["failures"])
    principal.write_bytes(original_principal)
    # Missing registered artifact is detected.
    first_diag = next(a["relative_path"] for a in manifest["artifacts"] if a["category"] == "diagnostic_source_code")
    diag_path = fixture / first_diag
    original_diag = diag_path.read_bytes()
    diag_path.unlink()
    r_missing = verify_m26x_artifacts(fixture)
    assert r_missing["status"] == "FAIL"
    assert f"missing_artifact:{first_diag}" in r_missing["failures"]
    diag_path.write_bytes(original_diag)
    # Unknown additional M26X file rejected.
    extra_md = fixture / "reports/m26x/99_unknown_audit.md"
    extra_md.write_text("unknown\n", encoding="utf-8")
    r_extra = verify_m26x_artifacts(fixture)
    assert r_extra["status"] == "FAIL"
    assert "unexpected_artifact_path:reports/m26x/99_unknown_audit.md" in r_extra["failures"]
    extra_md.unlink()
    # Unknown M26X CSV rejected.
    extra_csv = fixture / "reports/m26x/99_unknown.csv"
    extra_csv.write_text("a,b\n1,2\n", encoding="utf-8")
    r_csv = verify_m26x_artifacts(fixture)
    assert r_csv["status"] == "FAIL"
    assert "unexpected_artifact_path:reports/m26x/99_unknown.csv" in r_csv["failures"]
    extra_csv.unlink()
    # Unknown binary and notebook files remain rejected.
    for rel in ("reports/m26x/evil.bin", "reports/m26x/evil.ipynb", "reports/M26X_extra_notebook.ipynb"):
        p = fixture / rel
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_bytes(b"PK\x03\x04binary-or-notebook")
        r_bad = verify_m26x_artifacts(fixture)
        assert r_bad["status"] == "FAIL"
        assert f"unexpected_artifact_path:{rel}" in r_bad["failures"]
        p.unlink()
    # Symlink replacement of a registered file is rejected without reading through it.
    target = fixture / "reports/m26x/_symlink_target.md"
    target.write_bytes(original_diag)
    diag_path.unlink()
    os.symlink(target.name, diag_path)
    r_link = verify_m26x_artifacts(fixture)
    assert r_link["status"] == "FAIL"
    assert f"symlink_rejected:{first_diag}" in r_link["failures"]
    diag_path.unlink()
    diag_path.write_bytes(original_diag)
    target.unlink()
    # Restored fixture verifies exactly again.
    assert verify_m26x_artifacts(fixture)["status"] == "PASS"


def test_live_repository_protected_evidence_and_governance_accept_m26x_exactly() -> None:
    result = verify_m26x_artifacts(ROOT)
    assert result["status"] == "PASS"
    assert result["registered_count"] == result["verified_count"] == 37
    protection = verify_protected_evidence(ROOT, include_new_deliverables=True)
    assert protection["status"] == "PASS" and protection["all_checks_passed"] is True
    assert protection["m26x_authorized_artifacts_status"] == "PASS"
    assert protection["m26x_authorized_artifacts_verified_count"] == 37
    assert protection["m26x_authorized_artifacts_registered_count"] == 37
    assert protection["m26x_authorized_artifacts_exact_paths_only"] is True
    assert protection["prohibited_untracked_files"] == []
    # No root submission, no new notebook and raw CSV hashes remain protected.
    assert not (ROOT / "submission.csv").exists()
    assert not list((ROOT / "reports/m26x").rglob("*.ipynb"))
    assert not list((ROOT / "notebooks").rglob("*M26X*"))
    # History protections still active.
    assert protection["raw_csv_files_verified"] == 19
    assert protection["m25r_phase1_matches_required_hash"] is True
    assert protection["private_m9_4b_artifacts_verified_hash_only"] == 4
    assert protection["third_party_notebook_unchanged"] is True

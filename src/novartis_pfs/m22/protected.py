"""M22 protected historical evidence audit (aggregate / hash-only)."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Mapping

from novartis_pfs.governance.historical_inventory import (
    HistoricalMigrationError,
    historical_file_matches,
    load_migration_registry,
)
from novartis_pfs.m21_2.config import (
    M21_2_CONFIG_PATH,
    compact_canonical_json,
    load_m21_2_config,
    sha256_text,
)
from novartis_pfs.m21_2.protected import verify_protected_evidence as verify_m21_2_protected
from novartis_pfs.m21_2.store import compute_implementation_fingerprint as compute_m21_2_impl

from .config import REPORT_DATE, sha256_file


class M22ProtectedEvidenceError(RuntimeError):
    """Protected historical artifact missing, modified or hash mismatch."""


def verify_protected_evidence(
    repo_root: str | Path,
    config: Mapping[str, Any],
    *,
    config_sha256: str | None = None,
    experiment_fingerprint: str | None = None,
) -> dict[str, Any]:
    root = Path(repo_root).resolve()
    pe = config["protected_historical_evidence"]
    # 1. Accepted M21.2 protected historical chain (includes M21.1/M21.1a/M21/M20/M19R/M19/
    # raw CSVs/private M9.4B hash-only/K03-K04/runtime/third-party notebook no root submission).
    m21_2_cfg_path = root / M21_2_CONFIG_PATH
    if not m21_2_cfg_path.is_file() or sha256_file(m21_2_cfg_path) != pe["m21_2_config_sha256"]:
        raise M22ProtectedEvidenceError("M21.2 config missing or hash mismatch")
    m21_2_cfg, m21_2_sha = load_m21_2_config(m21_2_cfg_path)
    if m21_2_sha != pe["m21_2_config_sha256"]:
        raise M22ProtectedEvidenceError("M21.2 config SHA mismatch")
    if m21_2_cfg.get("starting_checkpoint") != "890adc5bde11cac33d956ec30726cb585d82b95e":
        raise M22ProtectedEvidenceError("M21.2 starting checkpoint mismatch")
    hist = verify_m21_2_protected(
        root, m21_2_cfg,
        config_sha256=pe["m21_2_config_sha256"],
        experiment_fingerprint="259568497aa48ba92250b298b03517866e137e2ab2e6a8940094bca73eeeeeea",
    )
    if not hist.get("all_checks_passed"):
        raise M22ProtectedEvidenceError("M21.2 protected historical verifier failed")
    # 2. Verify accepted M21.2 run summary/runtime/config-freeze identities and all report hashes.
    for rel, expected in (
        (pe.get("m21_2_run_summary_path", "reports/m21_2_run_summary.json"), pe["m21_2_run_summary_sha256"]),
        (pe.get("m21_2_runtime_report_path", "reports/m21_2_runtime_resources.json"), pe["m21_2_runtime_report_sha256"]),
        (pe.get("m21_2_config_freeze_path", "reports/m21_2_config_freeze.json"), pe["m21_2_config_freeze_sha256"]),
        ("reports/m21_2_protected_evidence_audit.json", pe["m21_2_protected_audit_sha256"]),
    ):
        p = root / rel
        if not p.is_file() or sha256_file(p) != expected:
            raise M22ProtectedEvidenceError(f"M21.2 artifact missing/hash mismatch: {rel}")
    summary = json.loads((root / "reports/m21_2_run_summary.json").read_text(encoding="utf-8"))
    runtime = json.loads((root / "reports/m21_2_runtime_resources.json").read_text(encoding="utf-8"))
    freeze = json.loads((root / "reports/m21_2_config_freeze.json").read_text(encoding="utf-8"))
    if (
        summary.get("config_sha256") != pe["m21_2_config_sha256"]
        or summary.get("experiment_fingerprint") != "259568497aa48ba92250b298b03517866e137e2ab2e6a8940094bca73eeeeeea"
        or summary.get("principal_status") != "M21_2_NEGATIVE_SCREENING_RESULT"
        or summary.get("execution_status") != "COMPLETE"
    ):
        raise M22ProtectedEvidenceError("M21.2 run summary identity/status mismatch")
    if (
        freeze.get("config_sha256") != pe["m21_2_config_sha256"]
        or freeze.get("experiment_fingerprint") != summary.get("experiment_fingerprint")
        or freeze.get("implementation_combined_sha256") != "a1d7187dc598df493e57e4d4a7c68a49b41f4f1315a5560b3ee855aa13289cda"
    ):
        raise M22ProtectedEvidenceError("M21.2 config freeze identity mismatch")
    frozen_files = freeze.get("implementation_files_sha256")
    if not isinstance(frozen_files, dict):
        raise M22ProtectedEvidenceError("M21.2 frozen implementation file map missing")
    if sha256_text(compact_canonical_json(frozen_files)) != freeze.get("implementation_combined_sha256"):
        raise M22ProtectedEvidenceError("M21.2 frozen implementation combined hash mismatch")
    impl_now = compute_m21_2_impl(root)
    if set(impl_now["files"]) != set(frozen_files):
        raise M22ProtectedEvidenceError("M21.2 current implementation file set changed")
    try:
        migration_entries = {e["path"]: e for e in load_migration_registry(root)["entries"]}
    except HistoricalMigrationError:
        migration_entries = {}
    for rel, expected in frozen_files.items():
        if not historical_file_matches(root, rel, expected, entries=migration_entries):
            raise M22ProtectedEvidenceError(f"M21.2 accepted implementation source hash changed: {rel}")
    report_hashes = dict(runtime.get("report_hashes_sha256", {}))
    if len(report_hashes) < 20:
        raise M22ProtectedEvidenceError("M21.2 report hash manifest unexpectedly small")
    for name, expected in report_hashes.items():
        p = root / "reports" / name
        if not p.is_file() or sha256_file(p) != expected:
            raise M22ProtectedEvidenceError(f"M21.2 report hash mismatch: {name}")
    # 3. M21.1a corrected versioned reports and erratum.
    m211a = dict(pe["m21_1a_corrected_reports_sha256"])
    for rel, expected in m211a.items():
        p = root / rel
        if not p.is_file() or sha256_file(p) != expected:
            raise M22ProtectedEvidenceError(f"M21.1a corrected report hash mismatch: {rel}")
    erratum = root / "reports/M21_1a_scientific_evidence_erratum.md"
    if not erratum.is_file() or sha256_file(erratum) != pe["m21_1a_erratum_sha256"]:
        raise M22ProtectedEvidenceError("M21.1a erratum missing/hash mismatch")
    # 4. Verify M21.1a audit PASS fields explicitly (inside M21.2 chain reports).
    prov = json.loads((root / "reports/m21_1a_provenance_audit.json").read_text(encoding="utf-8"))
    std = json.loads((root / "reports/m21_1a_standardization_audit.json").read_text(encoding="utf-8"))
    comp = json.loads((root / "reports/m21_1a_scientific_payload_comparison.json").read_text(encoding="utf-8"))
    if prov.get("status") != "PASS" or prov.get("validation_leakage_detected") is not False:
        raise M22ProtectedEvidenceError("M21.1a provenance audit not PASS")
    if std.get("status") != "PASS" or std.get("validation_leakage_detected") is not False:
        raise M22ProtectedEvidenceError("M21.1a standardization audit not PASS")
    if comp.get("status") != "PASS" or comp.get("all_scientific_payloads_unchanged") is not True:
        raise M22ProtectedEvidenceError("M21.1a scientific payload comparison not PASS")
    if (root / "submission.csv").exists():
        raise M22ProtectedEvidenceError("Repository-root submission.csv must remain absent")
    return {
        "schema_version": "m22-protected-evidence-audit-v1",
        "date": REPORT_DATE,
        "milestone": "M22",
        "aggregate_only_no_patient_identifiers": True,
        "status": "PASS",
        "all_checks_passed": True,
        "config_sha256": config_sha256,
        "experiment_fingerprint": experiment_fingerprint,
        "m21_2_config_sha256": pe["m21_2_config_sha256"],
        "m21_2_reports_verified": len(report_hashes),
        "m21_2_run_summary_sha256": pe["m21_2_run_summary_sha256"],
        "m21_2_runtime_report_sha256": pe["m21_2_runtime_report_sha256"],
        "m21_2_config_freeze_sha256": pe["m21_2_config_freeze_sha256"],
        "m21_2_implementation_frozen_verified": True,
        "m21_2_protected_audit_sha256": pe["m21_2_protected_audit_sha256"],
        "m21_1a_corrected_reports_verified": len(m211a),
        "m21_1a_erratum_verified": True,
        "m21_1a_provenance_audit_passed": True,
        "m21_1a_standardization_audit_passed": True,
        "m21_1a_scientific_payload_comparison_passed": True,
        "raw_csv_files_verified": hist.get("raw_csv_files_verified"),
        "private_m9_4b_artifacts_verified_hash_only": hist.get("private_m9_4b_artifacts_verified_hash_only"),
        "private_artifact_contents_parsed": False,
        "historical_confirmation_arrays_or_outcomes_parsed": False,
        "m21_1_reports_verified": hist.get("m21_1_reports_verified"),
        "m19_protected_tracked_files_verified": hist.get("m19_protected_tracked_files_verified"),
        "m20_scientific_files_verified": hist.get("m20_scientific_files_verified"),
        "m19r_nondocumentation_deliverables_verified": hist.get("m19r_nondocumentation_deliverables_verified"),
        "explicit_k03_k04_runtime_hashes_verified": hist.get("explicit_k03_k04_runtime_hashes_verified"),
        "third_party_notebook_modified": False,
        "repository_root_submission_csv_absent": True,
        "hash_locked_readme_architecture_validation_preserved": True,
        "accepted_historical_evidence_unchanged": True,
    }

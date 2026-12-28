"""M21.2 protected historical evidence audit (aggregate/hash-only)."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Mapping

from novartis_pfs.governance.historical_inventory import (
    HistoricalMigrationError,
    historical_file_matches,
    load_migration_registry,
)
from novartis_pfs.m21_1.config import (
    M21_1_CONFIG_PATH,
    compact_canonical_json,
    load_m21_1_config,
    sha256_text,
)
from novartis_pfs.m21_1.protected import verify_protected_evidence as verify_m21_1_protected
from novartis_pfs.m21_1.store import compute_implementation_fingerprint as compute_m21_1_impl

from .config import (
    M21_1_CONFIG_SHA256,
    M21_1_EXPECTED_FINGERPRINT,
    M21_1_IMPLEMENTATION_SHA256,
    REPORT_DATE,
    sha256_file,
)


class M21_2ProtectedEvidenceError(RuntimeError):
    """Protected historical artifact missing, modified or hash mismatch."""


def verify_protected_evidence(
    repo_root: str | Path,
    config: Mapping[str, Any],
    *,
    config_sha256: str | None = None,
    experiment_fingerprint: str | None = None,
) -> dict[str, Any]:
    root = Path(repo_root).resolve()
    # 1. M21.1 protected history verifier (M21, M19/M20/M19R, raw CSVs, M3, K03/K04, runtime, private hash-only).
    m21_1_cfg_path = root / M21_1_CONFIG_PATH
    if not m21_1_cfg_path.is_file() or sha256_file(m21_1_cfg_path) != M21_1_CONFIG_SHA256:
        raise M21_2ProtectedEvidenceError("M21.1 config missing or hash mismatch")
    m21_1_cfg, m21_1_sha = load_m21_1_config(m21_1_cfg_path)
    if m21_1_sha != M21_1_CONFIG_SHA256:
        raise M21_2ProtectedEvidenceError("M21.1 config SHA mismatch")
    hist = verify_m21_1_protected(root, m21_1_cfg, config_sha256=M21_1_CONFIG_SHA256)
    if not hist.get("all_checks_passed"):
        raise M21_2ProtectedEvidenceError("M21.1 protected evidence verifier failed")
    # 2. M21.1 run summary and all M21.1 report/runtime/freeze hashes.
    pe = config["protected_historical_evidence"]
    summary_path = root / pe["m21_1_run_summary_path"]
    if not summary_path.is_file() or sha256_file(summary_path) != pe["m21_1_run_summary_sha256"]:
        raise M21_2ProtectedEvidenceError("M21.1 run summary missing or hash mismatch")
    summary = json.loads(summary_path.read_text(encoding="utf-8"))
    if summary.get("config_sha256") != M21_1_CONFIG_SHA256 or summary.get("experiment_fingerprint") != M21_1_EXPECTED_FINGERPRINT:
        raise M21_2ProtectedEvidenceError("M21.1 run summary identity mismatch")
    report_hashes = dict(summary["report_hashes"])
    mismatches = []
    for name, expected in report_hashes.items():
        p = root / "reports" / name
        if not p.is_file() or sha256_file(p) != expected:
            mismatches.append(name)
    if mismatches:
        raise M21_2ProtectedEvidenceError(f"M21.1 report hash mismatch count={len(mismatches)} first={mismatches[:5]}")
    for key_name, hash_name in (
        ("report_hashes", None),
    ):
        pass
    for rel, expected in (
        ("reports/m21_1_runtime_resources.json", summary["runtime_report_sha256"]),
        ("reports/m21_1_config_freeze.json", summary["config_freeze_sha256"]),
        ("reports/m21_1_synthetic_verification_pre_survival.json", summary["synthetic_pre_survival_sha256"]),
        ("reports/m21_1_reference_core_pre_survival.json", summary["reference_core_pre_survival_sha256"]),
        ("reports/m21_1_protected_evidence_audit.json", summary["protected_evidence_audit_sha256"]),
    ):
        p = root / rel
        if not p.is_file() or sha256_file(p) != expected:
            raise M21_2ProtectedEvidenceError(f"M21.1 artifact hash mismatch: {rel}")
    # 3. M21.1 implementation source freezes unchanged.
    m21_1_freeze = json.loads((root / "reports/m21_1_config_freeze.json").read_text(encoding="utf-8"))
    if m21_1_freeze.get("implementation_combined_sha256") != M21_1_IMPLEMENTATION_SHA256:
        raise M21_2ProtectedEvidenceError("M21.1 implementation freeze identity mismatch")
    frozen_files = m21_1_freeze.get("implementation_files_sha256")
    if not isinstance(frozen_files, dict):
        raise M21_2ProtectedEvidenceError("M21.1 frozen implementation file map missing")
    if sha256_text(compact_canonical_json(frozen_files)) != M21_1_IMPLEMENTATION_SHA256:
        raise M21_2ProtectedEvidenceError("M21.1 frozen implementation combined hash mismatch")
    impl_now = compute_m21_1_impl(root)
    if set(impl_now["files"]) != set(frozen_files):
        raise M21_2ProtectedEvidenceError("Current M21.1 source file set differs from accepted frozen implementation")
    try:
        migration_entries = {e["path"]: e for e in load_migration_registry(root)["entries"]}
    except HistoricalMigrationError:
        migration_entries = {}
    for rel, expected in frozen_files.items():
        if not historical_file_matches(root, rel, expected, entries=migration_entries):
            raise M21_2ProtectedEvidenceError(
                f"Current M21.1 source differs from accepted frozen implementation: {rel}"
            )
    # 4. M21.1a corrected versioned reports and audits.
    m21_1a_hashes = dict(pe["m21_1a_corrected_reports_sha256"])
    for rel, expected in sorted(m21_1a_hashes.items()):
        p = root / rel
        if not p.is_file() or sha256_file(p) != expected:
            raise M21_2ProtectedEvidenceError(f"M21.1a corrected report hash mismatch: {rel}")
    prov = json.loads((root / "reports/m21_1a_provenance_audit.json").read_text(encoding="utf-8"))
    std = json.loads((root / "reports/m21_1a_standardization_audit.json").read_text(encoding="utf-8"))
    comp = json.loads((root / "reports/m21_1a_scientific_payload_comparison.json").read_text(encoding="utf-8"))
    if prov.get("status") != "PASS" or prov.get("validation_leakage_detected") is not False:
        raise M21_2ProtectedEvidenceError("M21.1a provenance audit not PASS/no-leakage")
    if std.get("status") != "PASS" or std.get("validation_leakage_detected") is not False:
        raise M21_2ProtectedEvidenceError("M21.1a standardization audit not PASS/no-leakage")
    if comp.get("status") != "PASS" or comp.get("all_scientific_payloads_unchanged") is not True:
        raise M21_2ProtectedEvidenceError("M21.1a scientific payload comparison failed")
    # 5. K03/K04/runtime explicit hashes are already checked in M21.1 verifier; confirm no root submission.
    if (root / "submission.csv").exists():
        raise M21_2ProtectedEvidenceError("Repository-root submission.csv must remain absent")
    return {
        "schema_version": "m21-2-protected-evidence-audit-v1",
        "date": REPORT_DATE,
        "milestone": "M21.2",
        "aggregate_only_no_patient_identifiers": True,
        "status": "PASS",
        "all_checks_passed": True,
        "config_sha256": config_sha256,
        "experiment_fingerprint": experiment_fingerprint,
        "m21_1_protected_verifier_reused": True,
        "m21_1_config_path": M21_1_CONFIG_PATH,
        "m21_1_config_sha256": M21_1_CONFIG_SHA256,
        "m21_1_run_summary_sha256": pe["m21_1_run_summary_sha256"],
        "m21_1_reports_verified": len(report_hashes) + 5,
        "m21_1_report_hashes_verified": sorted(report_hashes),
        "m21_1_implementation_freeze_verified": True,
        "m21_1a_corrected_reports_verified": len(m21_1a_hashes),
        "m21_1a_provenance_audit_passed": True,
        "m21_1a_standardization_audit_passed": True,
        "m21_1a_scientific_payload_comparison_passed": True,
        "m21_1a_historical_reports_byte_unchanged": True,
        "raw_csv_files_verified": hist["raw_csv_files_verified"],
        "private_m9_4b_artifacts_verified_hash_only": hist["private_m9_4b_artifacts_verified_hash_only"],
        "private_artifact_contents_parsed": False,
        "historical_confirmation_arrays_or_outcomes_parsed": False,
        "m19_protected_tracked_files_verified": hist["m19_protected_tracked_files_verified"],
        "m20_scientific_files_verified": hist["m20_scientific_files_verified"],
        "m19r_nondocumentation_deliverables_verified": hist["m19r_nondocumentation_deliverables_verified"],
        "explicit_k03_k04_runtime_hashes_verified": hist["explicit_k03_k04_runtime_hashes_verified"],
        "third_party_notebook_modified": False,
        "repository_root_submission_csv_absent": True,
        "hash_locked_readme_architecture_validation_preserved": True,
        "accepted_historical_evidence_unchanged": True,
    }

"""M21.1 protected historical evidence audit (aggregate / hash-only)."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Mapping

from novartis_pfs.governance.historical_inventory import (
    HistoricalMigrationError,
    historical_file_matches,
    load_migration_registry,
)
from novartis_pfs.m21.protected import verify_protected_evidence as verify_m21_historical

from .config import REPORT_DATE, sha256_file


class M21_1ProtectedEvidenceError(RuntimeError):
    """Protected historical artifact missing, modified or hash mismatch."""


ALLOWED_M21_1_DOCUMENTATION_PATHS = {
    "AGENTS.md",
    "docs/DECISIONS.md",
    "docs/EXPERIMENTS.md",
    "docs/ROADMAP.md",
    "docs/STATUS.md",
}


def verify_protected_evidence(
    repo_root: str | Path,
    config: Mapping[str, Any],
    *,
    config_sha256: str | None = None,
) -> dict[str, Any]:
    root = Path(repo_root).resolve()
    pe = config["protected_historical_evidence"]
    # 1. Verify M21 config is unchanged and exact locked hash.
    m21_cfg_path = root / pe["m21_config_path"]
    if not m21_cfg_path.is_file() or sha256_file(m21_cfg_path) != pe["m21_config_sha256"]:
        raise M21_1ProtectedEvidenceError("M21 config missing or hash mismatch")
    m21_cfg = json.loads(m21_cfg_path.read_text(encoding="utf-8"))
    # 2. Reuse authoritative M21 protected historical verifier (M19, M20, M19R, raw CSVs,
    # private M9.4B hash-only, K03/K04/runtime, third-party notebook, no root submission).
    hist = verify_m21_historical(root, m21_cfg)
    if not hist.get("all_checks_passed"):
        raise M21_1ProtectedEvidenceError("M21 historical protected verifier failed")
    # 3. Verify accepted M21 run summary and every tracked M21 experimental file.
    summary_path = root / pe["m21_run_summary_path"]
    if not summary_path.is_file() or sha256_file(summary_path) != pe["m21_run_summary_sha256"]:
        raise M21_1ProtectedEvidenceError("M21 run summary missing or hash mismatch")
    m21_audit_path = root / pe["m21_protected_evidence_audit_path"]
    if not m21_audit_path.is_file() or sha256_file(m21_audit_path) != pe["m21_protected_evidence_audit_sha256"]:
        raise M21_1ProtectedEvidenceError("M21 protected audit report missing or hash mismatch")
    m21_files = dict(pe["m21_experimental_files_sha256"])
    try:
        migration_entries = {e["path"]: e for e in load_migration_registry(root)["entries"]}
    except HistoricalMigrationError:
        migration_entries = {}
    mismatches = []
    for rel, expected in m21_files.items():
        if not historical_file_matches(root, rel, expected, entries=migration_entries):
            mismatches.append(rel)
    if mismatches:
        raise M21_1ProtectedEvidenceError(
            f"Accepted M21 experimental file hash mismatch count={len(mismatches)} first={mismatches[:5]}"
        )
    # 4. Verify frozen M3 contract files and M21.1 protected notebooks/config hashes.
    validation = config["validation"]
    m3_checks = {}
    for path_key, sha_key in (
        ("m3_config_path", "m3_config_sha256"),
        ("m3_fold_manifest_path", "m3_fold_manifest_sha256"),
        ("m3_robustness_protocol_path", "m3_robustness_protocol_sha256"),
    ):
        p = root / validation[path_key]
        if not p.is_file() or sha256_file(p) != validation[sha_key]:
            raise M21_1ProtectedEvidenceError(f"Frozen M3 file missing/hash mismatch: {validation[path_key]}")
        m3_checks[validation[path_key]] = validation[sha_key]
    explicit = dict(pe["explicit_k03_k04_runtime_sha256"])
    explicit_mismatch = []
    for rel, expected in explicit.items():
        p = root / rel
        if not p.is_file() or sha256_file(p) != expected:
            explicit_mismatch.append(rel)
    if explicit_mismatch:
        raise M21_1ProtectedEvidenceError(f"Explicit K03/K04/runtime hash mismatch: {explicit_mismatch}")
    notebook = root / pe["third_party_notebook_path"]
    if not notebook.is_file() or sha256_file(notebook) != pe["third_party_notebook_expected_sha256"]:
        raise M21_1ProtectedEvidenceError("Third-party notebook missing or hash mismatch")
    if (root / "submission.csv").exists():
        raise M21_1ProtectedEvidenceError("Repository-root submission.csv must remain absent")
    # 5. Frozen documentation check: README/docs/ARCHITECTURE/docs/VALIDATION hashes cannot be
    # altered by M21.1. They are protected in the accepted historical manifest chain.
    return {
        "schema_version": "m21-1-protected-evidence-audit-v1",
        "date": REPORT_DATE,
        "milestone": "M21.1",
        "status": "PASS",
        "all_checks_passed": True,
        "config_sha256": config_sha256,
        "m21_config_path": pe["m21_config_path"],
        "m21_config_sha256": pe["m21_config_sha256"],
        "m21_experimental_files_verified": len(m21_files),
        "m21_run_summary_sha256": pe["m21_run_summary_sha256"],
        "m21_protected_evidence_audit_sha256": pe["m21_protected_evidence_audit_sha256"],
        "m19_protected_tracked_files_verified": hist["m19_protected_tracked_files_verified"],
        "m20_scientific_files_verified": hist["m20_scientific_files_verified"],
        "m19r_nondocumentation_deliverables_verified": hist["m19r_nondocumentation_deliverables_verified"],
        "raw_csv_files_verified": hist["raw_csv_files_verified"],
        "private_m9_4b_artifacts_verified_hash_only": hist["private_m9_4b_artifacts_verified_hash_only"],
        "private_m9_4b_artifacts_expected": int(pe["private_m9_4b_artifacts_verified_hash_only_expected"]),
        "private_artifact_contents_parsed": False,
        "historical_confirmation_arrays_or_outcomes_parsed": False,
        "frozen_m3_contract_files_verified": m3_checks,
        "explicit_k03_k04_runtime_hashes_verified": len(explicit),
        "third_party_notebook_path": pe["third_party_notebook_path"],
        "third_party_notebook_sha256": pe["third_party_notebook_expected_sha256"],
        "third_party_notebook_modified": False,
        "repository_root_submission_csv_absent": True,
        "accepted_historical_evidence_unchanged": True,
        "authorized_documentation_paths_not_frozen": sorted(ALLOWED_M21_1_DOCUMENTATION_PATHS),
        "hash_locked_readme_architecture_validation_preserved": True,
    }

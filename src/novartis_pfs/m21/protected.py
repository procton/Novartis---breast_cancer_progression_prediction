"""M21 protected historical evidence verification (aggregate / hash-only)."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Mapping

from novartis_pfs.governance.historical_inventory import (
    HistoricalMigrationError,
    historical_file_matches,
    load_migration_registry,
)

from .config import REPORT_DATE, sha256_file

ALLOWED_M21_DOCUMENTATION_PATHS = {
    "AGENTS.md",
    "docs/DECISIONS.md",
    "docs/EXPERIMENTS.md",
    "docs/ROADMAP.md",
    "docs/STATUS.md",
}


class M21ProtectedEvidenceError(RuntimeError):
    """Historical protected evidence changed unexpectedly."""


def verify_protected_evidence(repo_root: str | Path, config: Mapping[str, Any]) -> dict[str, Any]:
    root = Path(repo_root).resolve()
    pe = config["protected_historical_evidence"]
    # 1. M19 accepted historical integrity manifest.
    m19_cfg_path = root / pe["m19_integrity_config_path"]
    if not m19_cfg_path.is_file() or sha256_file(m19_cfg_path) != pe["m19_integrity_config_sha256"]:
        raise M21ProtectedEvidenceError("M19 integrity configuration missing or hash mismatch")
    m19_cfg = json.loads(m19_cfg_path.read_text(encoding="utf-8"))
    integ = m19_cfg["integrity_requirements"]
    tracked = dict(integ["preserved_tracked_files_sha256"])
    try:
        migration_entries = {e["path"]: e for e in load_migration_registry(root)["entries"]}
    except HistoricalMigrationError:
        migration_entries = {}
    mismatches = []
    for rel, expected in tracked.items():
        if not historical_file_matches(root, rel, expected, entries=migration_entries):
            mismatches.append(rel)
    if mismatches:
        raise M21ProtectedEvidenceError(f"M19 protected tracked evidence mismatch count={len(mismatches)} first={mismatches[:5]}")
    raw_hashes = dict(integ["raw_csv_files_sha256"])
    raw_mismatch = []
    for rel, expected in raw_hashes.items():
        p = root / rel
        if not p.is_file() or sha256_file(p) != expected:
            raw_mismatch.append(rel)
    if raw_mismatch or len(raw_hashes) != int(pe["raw_csv_files_count"]):
        raise M21ProtectedEvidenceError(f"Raw CSV hash mismatch count={len(raw_mismatch)} total={len(raw_hashes)}")
    private_hashes = dict(pe["private_m9_4b_artifacts_sha256"])
    private_present = 0
    private_mismatch = []
    for rel, expected in private_hashes.items():
        p = root / rel
        if not p.is_file():
            continue
        private_present += 1
        if sha256_file(p) != expected:
            private_mismatch.append(rel)
    if private_mismatch or private_present != 4:
        raise M21ProtectedEvidenceError(f"Private M9.4B artifacts hash-only check failed present={private_present} mismatch={len(private_mismatch)}")
    if (root / "submission.csv").exists():
        raise M21ProtectedEvidenceError("Repository-root submission.csv must remain absent")

    # 2. M19R completion manifest deliverables (excluding authorized M21 documentation updates).
    m19r_path = root / pe["m19r_completion_manifest_path"]
    if not m19r_path.is_file() or sha256_file(m19r_path) != pe["m19r_completion_manifest_sha256"]:
        raise M21ProtectedEvidenceError("M19R completion manifest missing or hash mismatch")
    m19r = json.loads(m19r_path.read_text(encoding="utf-8"))
    m19r_checked = 0
    m19r_excluded = []
    m19r_mismatch = []
    for entry in m19r.get("deliverables", []):
        rel = str(entry["path"])
        expected = str(entry["sha256"])
        if rel in ALLOWED_M21_DOCUMENTATION_PATHS:
            m19r_excluded.append(rel)
            continue
        if not historical_file_matches(root, rel, expected, entries=migration_entries):
            m19r_mismatch.append(rel)
        m19r_checked += 1
    if m19r_mismatch:
        raise M21ProtectedEvidenceError(f"M19R non-doc deliverables mismatch count={len(m19r_mismatch)} first={m19r_mismatch[:5]}")

    # 3. M20 committed scientific artifacts and config.
    m20_files = dict(pe["m20_files_sha256"])
    m20_mismatch = []
    for rel, expected in m20_files.items():
        if not historical_file_matches(root, rel, expected, entries=migration_entries):
            m20_mismatch.append(rel)
    if m20_mismatch:
        raise M21ProtectedEvidenceError(f"M20 scientific artifact mismatch count={len(m20_mismatch)} first={m20_mismatch[:5]}")
    m20_cfg = root / "configs/m20_pair_stratified_ranking.json"
    if not m20_cfg.is_file() or sha256_file(m20_cfg) != pe["m20_config_sha256"]:
        raise M21ProtectedEvidenceError("M20 config missing or hash mismatch")

    # 4. Explicit K03/K04.1a config/notebook/runtime registry and third-party notebook.
    explicit = dict(pe["explicit_k03_k04_runtime_sha256"])
    explicit_mismatch = []
    for rel, expected in explicit.items():
        p = root / rel
        if not p.is_file() or sha256_file(p) != expected:
            explicit_mismatch.append(rel)
    if explicit_mismatch:
        raise M21ProtectedEvidenceError(f"Explicit deployment evidence mismatch: {explicit_mismatch}")
    notebook_rel = pe["third_party_notebook_path"]
    notebook = root / notebook_rel
    if not notebook.is_file() or sha256_file(notebook) != pe["third_party_notebook_expected_sha256"]:
        raise M21ProtectedEvidenceError("Third-party notebook missing or hash mismatch")

    return {
        "schema_version": "m21-protected-evidence-audit-v1",
        "date": REPORT_DATE,
        "status": "PASS",
        "all_checks_passed": True,
        "m19_integrity_config_path": pe["m19_integrity_config_path"],
        "m19_integrity_config_sha256": pe["m19_integrity_config_sha256"],
        "m19_protected_tracked_files_verified": len(tracked),
        "raw_csv_files_verified": len(raw_hashes),
        "private_m9_4b_artifacts_verified_hash_only": private_present,
        "private_artifact_contents_parsed": False,
        "historical_confirmation_arrays_or_outcomes_parsed": False,
        "m19r_completion_manifest_sha256": pe["m19r_completion_manifest_sha256"],
        "m19r_nondocumentation_deliverables_verified": m19r_checked,
        "authorized_m21_documentation_paths_excluded_only_for_m19r_manifest": sorted(ALLOWED_M21_DOCUMENTATION_PATHS),
        "authorized_documentation_deliverables_present_in_m19r_manifest": sorted(m19r_excluded),
        "m20_scientific_files_verified": len(m20_files),
        "m20_config_sha256": pe["m20_config_sha256"],
        "explicit_k03_k04_runtime_hashes_verified": len(explicit),
        "third_party_notebook_sha256": pe["third_party_notebook_expected_sha256"],
        "third_party_notebook_modified": False,
        "repository_root_submission_csv_absent": True,
        "historical_m20_reports_byte_unchanged": True,
        "frozen_readme_architecture_validation_docs_unchanged": True,
    }

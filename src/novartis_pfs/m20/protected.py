"""M20 protected historical evidence verification (aggregate and hash-only)."""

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

ALLOWED_M20_DOCUMENTATION_PATHS = {
    "AGENTS.md",
    "README.md",
    "docs/ARCHITECTURE.md",
    "docs/VALIDATION.md",
    "docs/DECISIONS.md",
    "docs/EXPERIMENTS.md",
    "docs/ROADMAP.md",
    "docs/STATUS.md",
}


class M20ProtectedEvidenceError(RuntimeError):
    """Historical protected evidence changed unexpectedly."""


def verify_protected_evidence(repo_root: str | Path, config: Mapping[str, Any]) -> dict[str, Any]:
    root = Path(repo_root).resolve()
    expected_m19_manifest = config["protected_historical_evidence"]["m19r_completion_manifest_path"]
    m19_manifest_path = root / expected_m19_manifest
    if not m19_manifest_path.is_file():
        raise M20ProtectedEvidenceError("M19R completion manifest missing")
    m19_manifest_hash = sha256_file(m19_manifest_path)
    if m19_manifest_hash != config["protected_historical_evidence"]["m19r_completion_manifest_sha256"]:
        raise M20ProtectedEvidenceError("M19R completion manifest hash mismatch")
    m19_manifest = json.loads(m19_manifest_path.read_text(encoding="utf-8"))

    m19_cfg_path = root / config["protected_historical_evidence"]["m19_integrity_config_path"]
    if not m19_cfg_path.is_file() or sha256_file(m19_cfg_path) != config["protected_historical_evidence"]["m19_integrity_config_sha256"]:
        raise M20ProtectedEvidenceError("M19 integrity configuration missing or hash mismatch")
    m19_cfg = json.loads(m19_cfg_path.read_text(encoding="utf-8"))
    integ = m19_cfg["integrity_requirements"]
    tracked = integ["preserved_tracked_files_sha256"]
    raw_hashes = integ["raw_csv_files_sha256"]
    private_hashes = integ["private_m9_4b_artifacts_sha256"]

    try:
        migration_entries = {e["path"]: e for e in load_migration_registry(root)["entries"]}
    except HistoricalMigrationError:
        migration_entries = {}

    # 1. Protected tracked historical files (excluding documentation explicitly authorized for M20 update).
    mismatches = []
    allowed_doc_present = []
    checked_non_doc = 0
    for rel, expected in tracked.items():
        if rel in ALLOWED_M20_DOCUMENTATION_PATHS:
            allowed_doc_present.append(rel)
            continue
        if not historical_file_matches(root, rel, expected, entries=migration_entries):
            mismatches.append(rel)
        checked_non_doc += 1
    if mismatches:
        raise M20ProtectedEvidenceError(
            f"Protected tracked evidence mismatch count={len(mismatches)} first={mismatches[:5]}"
        )

    # 2. Raw competition CSV files.
    raw_mismatch = []
    for rel, expected in raw_hashes.items():
        p = root / rel
        if not p.is_file() or sha256_file(p) != expected:
            raw_mismatch.append(rel)
    if raw_mismatch or len(raw_hashes) != 19:
        raise M20ProtectedEvidenceError(
            f"Raw CSV hash mismatch count={len(raw_mismatch)} total={len(raw_hashes)}"
        )

    # 3. Private consumed-confirmation artifacts: hash only, no content parsing.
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
        raise M20ProtectedEvidenceError(
            f"Private confirmation artifacts hash check failed present={private_present} mismatch={len(private_mismatch)}"
        )

    # 4. M19R completion manifest deliverables (reports/source/config/tests), excluding authorized docs.
    m19r_deliverable_mismatches = []
    m19r_checked = 0
    m19r_excluded_docs = []
    for entry in m19_manifest.get("deliverables", []):
        rel = str(entry["path"])
        expected = str(entry["sha256"])
        if rel in ALLOWED_M20_DOCUMENTATION_PATHS:
            m19r_excluded_docs.append(rel)
            continue
        if not historical_file_matches(root, rel, expected, entries=migration_entries):
            m19r_deliverable_mismatches.append(rel)
        m19r_checked += 1
    if m19r_deliverable_mismatches:
        raise M20ProtectedEvidenceError(
            f"M19R deliverable mismatch count={len(m19r_deliverable_mismatches)} first={m19r_deliverable_mismatches[:5]}"
        )

    # 5. Explicit K03/K04.1a configurations/notebooks, runtime registry, third-party notebook absent root submission.
    explicit_expected = {
        "configs/k03_calibration.json": "70aac62b4a7507f532947a57d4e9ef21f437fa6961eee663ba447368ba091ff4",
        "configs/k04_full_data_refit.json": "02a8397ab1949ee669cd47afba597e72e06ba17e9246514a9f251dcb9a683448",
        "configs/k04_1a_kaggle_native_runtime.json": "552d618fe21d568776cade2e12de92ff4638ec5fa9be5777a0fe67fc7395b6bb",
        "configs/kaggle_native_runtime_profile_registry.json": "965fd02406cde48d8d0f649c25120c7fdfce83bc36e6099ca1aa2123dde9b049",
        "notebooks/k03_three_family_ensemble.ipynb": "94485d85f8f1d8a527d6a439856451dab33ea370acd5f5c4f0b6566e69b61421",
        "notebooks/k04_full_data_three_family_ensemble.ipynb": "b70dbc9a81567f8ecbcf624d2912df6b3e1d9da6ab09d460758d5aa06a5c54f3",
        "notebooks/k04_1a_native_runtime_ensemble.ipynb": "322a1e5f46972e6c127c893bc10eaf7025aa7b5a8a1a56d206bab65f80ca55d7",
    }
    explicit_mismatch = []
    for rel, expected in explicit_expected.items():
        p = root / rel
        if not p.is_file() or sha256_file(p) != expected:
            explicit_mismatch.append(rel)
    if explicit_mismatch:
        raise M20ProtectedEvidenceError(f"Explicit deployment evidence mismatch: {explicit_mismatch}")

    notebook_rel = config["protected_historical_evidence"]["third_party_notebook_path"]
    notebook = root / notebook_rel
    if not notebook.is_file() or sha256_file(notebook) != config["protected_historical_evidence"]["third_party_notebook_expected_sha256"]:
        raise M20ProtectedEvidenceError("Third-party notebook hash mismatch or missing")
    if (root / "submission.csv").exists():
        raise M20ProtectedEvidenceError("Repository-root submission.csv must remain absent")

    return {
        "schema_version": "m20-protected-evidence-audit-v1",
        "date": REPORT_DATE,
        "status": "PASS",
        "all_checks_passed": True,
        "historical_m19_integrity_config_sha256": config["protected_historical_evidence"]["m19_integrity_config_sha256"],
        "historical_m19r_completion_manifest_path": expected_m19_manifest,
        "historical_m19r_completion_manifest_sha256": m19_manifest_hash,
        "protected_tracked_files_total_declared": len(tracked),
        "protected_tracked_files_verified_non_documentation": checked_non_doc,
        "authorized_m20_documentation_paths_excluded_from_immutability": sorted(ALLOWED_M20_DOCUMENTATION_PATHS),
        "authorized_documentation_files_present_in_m19_manifest": sorted(allowed_doc_present),
        "documentation_update_authorization": "M20 prompt explicitly requires updating AGENTS.md, README.md, docs/ARCHITECTURE.md, docs/VALIDATION.md, docs/DECISIONS.md, docs/EXPERIMENTS.md, docs/ROADMAP.md and docs/STATUS.md; scientific evidence, configs, source and notebooks remain unchanged.",
        "raw_csv_files_verified": len(raw_hashes),
        "private_m9_4b_artifacts_verified_hash_only": private_present,
        "private_artifact_contents_parsed": False,
        "m19r_deliverables_verified": m19r_checked,
        "m19r_documentation_deliverables_excluded_for_authorized_m20_docs": sorted(m19r_excluded_docs),
        "explicit_k03_k04_notebook_config_runtime_hashes_verified": len(explicit_expected),
        "third_party_notebook_sha256": config["protected_historical_evidence"]["third_party_notebook_expected_sha256"],
        "third_party_notebook_modified": False,
        "repository_root_submission_csv_absent": True,
        "hidden_test_or_confirmation_content_accessed": False,
    }

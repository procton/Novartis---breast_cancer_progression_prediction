"""M23 protected historical evidence audit (aggregate / hash-only)."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Mapping

from novartis_pfs.governance.historical_inventory import (
    HistoricalMigrationError,
    historical_file_matches,
    load_migration_registry,
)
from novartis_pfs.m22.config import (
    M22_CONFIG_PATH,
    compact_canonical_json,
    config_fingerprint as m22_config_fingerprint,
    load_m22_config,
    sha256_file,
    sha256_text,
)
from novartis_pfs.m22.protected import verify_protected_evidence as verify_m22_protected


class M23ProtectedEvidenceError(RuntimeError):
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
    # Load accepted M22 config and invoke its protected chain (which includes M21.2's
    # chain covering M21.1a/M21.1/M21/M20/M19R/M19/M18..., raw CSVs and private M9.4B
    # hash-only confirmation artifacts, K03/K04/runtime and third-party notebook).
    m22_cfg_path = root / M22_CONFIG_PATH
    if not m22_cfg_path.is_file() or sha256_file(m22_cfg_path) != pe["m22_config_sha256"]:
        raise M23ProtectedEvidenceError("M22 config missing or hash mismatch")
    m22_cfg, m22_sha = load_m22_config(m22_cfg_path)
    if m22_sha != pe["m22_config_sha256"]:
        raise M23ProtectedEvidenceError("M22 config SHA mismatch")
    m22_fp = m22_config_fingerprint(m22_sha, m22_cfg["starting_checkpoint"])
    if m22_fp != pe["m22_experiment_fingerprint"]:
        raise M23ProtectedEvidenceError("M22 fingerprint mismatch")
    m22_hist = verify_m22_protected(
        root, m22_cfg,
        config_sha256=pe["m22_config_sha256"],
        experiment_fingerprint=pe["m22_experiment_fingerprint"],
    )
    if m22_hist.get("status") != "PASS" or m22_hist.get("all_checks_passed") is not True:
        raise M23ProtectedEvidenceError("M22 protected evidence chain not PASS")
    # Verify all M22 reports/artifacts and config explicitly against M23 config.
    m22_files = dict(pe["m22_report_and_artifact_sha256"])
    if len(m22_files) < 29:
        raise M23ProtectedEvidenceError("Unexpectedly small M22 protected file manifest")
    for rel, expected in m22_files.items():
        p = root / rel
        if not p.is_file() or sha256_file(p) != expected:
            raise M23ProtectedEvidenceError(f"M22 protected file missing/hash mismatch: {rel}")
    # Verify M22.1 versioned correction outputs.
    m221_files = dict(pe["m22_1_correction_sha256"])
    for rel, expected in m221_files.items():
        p = root / rel
        if not p.is_file() or sha256_file(p) != expected:
            raise M23ProtectedEvidenceError(f"M22.1 correction file missing/hash mismatch: {rel}")
    # Verify accepted M22 implementation source hashes (exact migration ledger allowed).
    impl_files = dict(pe["m22_implementation_files_sha256"])
    if sha256_text(compact_canonical_json(impl_files)) != pe["m22_implementation_combined_sha256"]:
        raise M23ProtectedEvidenceError("M22 frozen implementation combined hash mismatch")
    try:
        migration_entries = {e["path"]: e for e in load_migration_registry(root)["entries"]}
    except HistoricalMigrationError:
        migration_entries = {}
    for rel, expected in impl_files.items():
        if not historical_file_matches(root, rel, expected, entries=migration_entries):
            raise M23ProtectedEvidenceError(f"M22 implementation file missing/hash mismatch: {rel}")
    from novartis_pfs.m22.store import compute_implementation_fingerprint as compute_m22_impl
    impl_now = compute_m22_impl(root)
    if set(impl_now["files"]) != set(impl_files):
        raise M23ProtectedEvidenceError("M22 accepted implementation file set changed")
    # Verify M22 runtime manifest consistency.
    rt_path = root / "reports/m22_runtime_resources.json"
    rt = json.loads(rt_path.read_text(encoding="utf-8"))
    if (
        rt.get("config_sha256") != pe["m22_config_sha256"]
        or rt.get("experiment_fingerprint") != pe["m22_experiment_fingerprint"]
        or rt.get("implementation_combined_sha256") != pe["m22_implementation_combined_sha256"]
        or rt.get("principal_status") != "M22_TOXICITY_REPRESENTATION_PROMISING"
        or rt.get("execution_status") != "COMPLETE"
    ):
        raise M23ProtectedEvidenceError("M22 runtime manifest identity/status mismatch")
    runtime_report_hashes = dict(rt.get("report_hashes_sha256", {}))
    for name, expected in runtime_report_hashes.items():
        rel = f"reports/{name}"
        if rel not in m22_files or m22_files[rel] != expected:
            raise M23ProtectedEvidenceError(f"M22 runtime report hash manifest mismatch: {rel}")
    # Verify frozen M3 hashes explicitly.
    val = config["validation"]
    for pkey, hkey in (
        ("m3_config_path", "m3_config_sha256"),
        ("m3_fold_manifest_path", "m3_fold_manifest_sha256"),
        ("m3_robustness_protocol_path", "m3_robustness_protocol_sha256"),
    ):
        p = root / val[pkey]
        if not p.is_file() or sha256_file(p) != val[hkey]:
            raise M23ProtectedEvidenceError(f"Frozen M3 file missing/hash mismatch: {val[pkey]}")
    # Optional locally available third-party notebook is checked unchanged if present.
    third_party = root / "other/day-99-a-second-opinion-beyond-0-73.ipynb"
    third_party_present = third_party.is_file()
    if third_party_present and sha256_file(third_party) != pe["local_m18d_third_party_notebook_hash"]:
        raise M23ProtectedEvidenceError("Third-party notebook hash changed")
    if (root / "submission.csv").exists():
        raise M23ProtectedEvidenceError("Repository-root submission.csv must remain absent")
    return {
        "schema_version": "m23-protected-evidence-audit-v1",
        "date": config.get("date"),
        "milestone": "M23",
        "aggregate_only_no_patient_identifiers": True,
        "status": "PASS",
        "all_checks_passed": True,
        "config_sha256": config_sha256,
        "experiment_fingerprint": experiment_fingerprint,
        "m22_config_sha256": pe["m22_config_sha256"],
        "m22_reports_and_artifacts_verified": len(m22_files),
        "m22_implementation_files_verified": len(impl_files),
        "m22_implementation_combined_sha256": pe["m22_implementation_combined_sha256"],
        "m22_runtime_manifest_report_hashes_verified": len(runtime_report_hashes),
        "m22_1_correction_files_verified": len(m221_files),
        "m21_2_protected_chain_status": m22_hist.get("status"),
        "m22_protected_audit_sha256": sha256_file(root / "reports/m22_protected_evidence_audit.json"),
        "raw_csv_files_verified": m22_hist.get("raw_csv_files_verified"),
        "private_m9_4b_artifacts_verified_hash_only": m22_hist.get("private_m9_4b_artifacts_verified_hash_only"),
        "private_artifact_contents_parsed": False,
        "historical_confirmation_arrays_or_outcomes_parsed": False,
        "m21_1_reports_verified": m22_hist.get("m21_1_reports_verified"),
        "m19_protected_tracked_files_verified": m22_hist.get("m19_protected_tracked_files_verified"),
        "m20_scientific_files_verified": m22_hist.get("m20_scientific_files_verified"),
        "m19r_nondocumentation_deliverables_verified": m22_hist.get("m19r_nondocumentation_deliverables_verified"),
        "explicit_k03_k04_runtime_hashes_verified": m22_hist.get("explicit_k03_k04_runtime_hashes_verified"),
        "m3_frozen_files_verified": 3,
        "third_party_notebook_present": third_party_present,
        "third_party_notebook_modified": False,
        "repository_root_submission_csv_absent": True,
        "hash_locked_readme_architecture_validation_preserved": True,
        "accepted_historical_evidence_unchanged": True,
    }

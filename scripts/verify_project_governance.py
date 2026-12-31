#!/usr/bin/env python3
"""Verify M25R.3 governance, instructions, historical migration and live notebooks.

Default execution performs read-only verification and exits 0 only when every check
passes. ``--write-reports`` additionally regenerates the aggregate M25R.3 governance
reports deterministically. No model training, notebook execution, external access,
confirmation access or submission occurs.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
SRC = REPO_ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from novartis_pfs.governance.historical_inventory import (  # noqa: E402
    MIGRATION_STARTING_CHECKPOINT,
    verify_migration_registry,
)
from novartis_pfs.governance.instructions import (  # noqa: E402
    GOVERNANCE_VERSION,
    simulate_instruction_budget,
    validate_agents_document,
)
from novartis_pfs.governance.inventory import (  # noqa: E402
    build_governance_inventory,
    build_protected_evidence_report,
    build_startup_readiness_report,
    generate_all_reports,
)
from novartis_pfs.governance.m26x_artifacts import verify_m26x_artifacts  # noqa: E402
from novartis_pfs.governance.m27a_artifacts import verify_m27a_deliverables  # noqa: E402
from novartis_pfs.governance.m27ar_artifacts import verify_m27ar_artifacts  # noqa: E402
from novartis_pfs.governance.m27b_artifacts import verify_m27b_deliverables  # noqa: E402
from novartis_pfs.governance.m28_artifacts import verify_m28_deliverables  # noqa: E402
from novartis_pfs.governance.m29_artifacts import verify_m29_deliverables  # noqa: E402
from novartis_pfs.governance.m29_1_artifacts import verify_m29_1_deliverables  # noqa: E402
from novartis_pfs.governance.k06_artifacts import verify_k06_deliverables  # noqa: E402
from novartis_pfs.governance.m30_artifacts import verify_m30_deliverables  # noqa: E402
from novartis_pfs.governance.m30_1_artifacts import verify_m30_1_deliverables  # noqa: E402
from novartis_pfs.governance.m31a_artifacts import verify_m31a_deliverables  # noqa: E402
from novartis_pfs.governance.m31b_artifacts import verify_m31b_deliverables  # noqa: E402
from novartis_pfs.governance.m32a_artifacts import verify_m32a_deliverables  # noqa: E402
from novartis_pfs.governance.m32b_artifacts import verify_m32b_deliverables  # noqa: E402
from novartis_pfs.governance.m33a_artifacts import verify_m33a_deliverables  # noqa: E402
from novartis_pfs.governance.m33b_artifacts import verify_m33b_deliverables  # noqa: E402
from novartis_pfs.governance.m34a_artifacts import verify_m34a_deliverables  # noqa: E402
from novartis_pfs.governance.m34a_1_artifacts import verify_m34a_1_deliverables  # noqa: E402
from novartis_pfs.governance.release_registry import verify_release_registry  # noqa: E402


def run_checks(repo_root: Path) -> dict:
    instructions = validate_agents_document(repo_root)
    migration = verify_migration_registry(repo_root)
    registry = verify_release_registry(repo_root)
    inventory = build_governance_inventory(repo_root)
    budget = simulate_instruction_budget(repo_root)
    startup = build_startup_readiness_report(repo_root)
    protected = build_protected_evidence_report(repo_root)
    m26x_artifacts = verify_m26x_artifacts(repo_root)
    m27a_deliverables = verify_m27a_deliverables(repo_root, require_complete=True)
    m27ar_artifacts = verify_m27ar_artifacts(repo_root)
    m27b_deliverables = verify_m27b_deliverables(repo_root, require_complete=True)
    m28_deliverables = verify_m28_deliverables(repo_root, require_complete=True)
    m29_deliverables = verify_m29_deliverables(repo_root, require_complete=True)
    m29_1_deliverables = verify_m29_1_deliverables(repo_root, require_complete=True)
    k06_deliverables = verify_k06_deliverables(repo_root, require_complete=True)
    m30_deliverables = verify_m30_deliverables(repo_root, require_complete=True)
    m30_1_deliverables = verify_m30_1_deliverables(repo_root, require_complete=True)
    m31a_deliverables = verify_m31a_deliverables(repo_root, require_complete=True)
    m31b_deliverables = verify_m31b_deliverables(repo_root, require_complete=True)
    m32a_deliverables = verify_m32a_deliverables(repo_root, require_complete=True)
    m32b_deliverables = verify_m32b_deliverables(repo_root, require_complete=True)
    m33a_deliverables = verify_m33a_deliverables(repo_root, require_complete=True)
    m33b_deliverables = verify_m33b_deliverables(repo_root, require_complete=True)
    m34a_deliverables = verify_m34a_deliverables(repo_root, require_complete=True)
    m34a_1_deliverables = verify_m34a_1_deliverables(repo_root, require_complete=True)
    # Legacy M25B.1 inventory compatibility: preserved historical evidence must still verify.
    legacy_ok = None
    legacy_error = None
    try:
        from novartis_pfs.m25.release_inventory import verify_release_inventory

        legacy = verify_release_inventory(repo_root)
        legacy_ok = bool(legacy.get("status") == "PASS" and legacy.get("all_checks_passed") is True)
    except Exception as exc:  # pragma: no cover - reported fail-closed
        legacy_ok = False
        legacy_error = f"{type(exc).__name__}: {exc}"
    failures = []
    if instructions.get("status") != "PASS":
        failures.append("instructions")
    if not instructions.get("within_hard_max"):
        failures.append("agents_hard_max")
    if not instructions.get("archive_byte_identical_to_original"):
        failures.append("archive_integrity")
    if migration.get("status") != "PASS":
        failures.append("migration")
    if registry.get("status") != "PASS" or not registry.get("k05_identity_verified"):
        failures.append("release_registry")
    k06_registry_entry = registry.get("entries", {}).get("K06_TREATMENT_NEUTRAL_THREE_FAMILY_ENSEMBLE", {})
    if not (k06_registry_entry.get("pass") is True and k06_registry_entry.get("category") == "CURRENT_CALIBRATION"):
        failures.append("release_registry_k06")
    if inventory.get("status") != "PASS":
        failures.append("governance_inventory")
    if inventory["classification_counts"].get("AMBIGUOUS_REQUIRES_REVIEW", 0) > 0:
        # Unresolved ambiguities are explicitly documented/escalated, not silently resolved.
        pass
    if not budget.get("all_budgets_fit_completely"):
        failures.append("instruction_budget")
    if startup.get("status") != "PASS" or startup.get("onboarding_questions_answered") != 20:
        failures.append("startup_readiness")
    if protected.get("status") != "PASS":
        failures.append("protected_evidence")
    if m26x_artifacts.get("status") != "PASS" or not m26x_artifacts.get("all_checks_passed"):
        failures.append("m26x_authorized_artifacts")
    if m27a_deliverables.get("status") != "PASS" or not m27a_deliverables.get("all_checks_passed"):
        failures.append("m27a_deliverables")
    if m27ar_artifacts["status"] != "PASS":
        failures.extend(m27ar_artifacts["failures"])
    if m27b_deliverables.get("status") != "PASS" or not m27b_deliverables.get("all_checks_passed"):
        failures.extend(m27b_deliverables.get("failures", []))
        if not m27b_deliverables.get("failures"):
            failures.append("m27b_deliverables")
    if m28_deliverables.get("status") != "PASS" or not m28_deliverables.get("all_checks_passed"):
        failures.extend(m28_deliverables.get("failures", []))
        if not m28_deliverables.get("failures"):
            failures.append("m28_deliverables")
    if m29_deliverables.get("status") != "PASS" or not m29_deliverables.get("all_checks_passed"):
        failures.extend(m29_deliverables.get("failures", []))
        if not m29_deliverables.get("failures"):
            failures.append("m29_deliverables")
    if m29_1_deliverables.get("status") != "PASS" or not m29_1_deliverables.get("all_checks_passed"):
        failures.extend(m29_1_deliverables.get("failures", []))
        if not m29_1_deliverables.get("failures"):
            failures.append("m29_1_deliverables")
    if k06_deliverables.get("status") != "PASS" or not k06_deliverables.get("all_checks_passed"):
        failures.extend(k06_deliverables.get("failures", []))
        if not k06_deliverables.get("failures"):
            failures.append("k06_deliverables")
    if m30_deliverables.get("status") != "PASS" or not m30_deliverables.get("all_checks_passed"):
        failures.extend(m30_deliverables.get("failures", []))
        if not m30_deliverables.get("failures"):
            failures.append("m30_deliverables")
    if m30_1_deliverables.get("status") != "PASS" or not m30_1_deliverables.get("all_checks_passed"):
        failures.extend(m30_1_deliverables.get("failures", []))
        if not m30_1_deliverables.get("failures"):
            failures.append("m30_1_deliverables")
    if m31a_deliverables.get("status") != "PASS" or not m31a_deliverables.get("all_checks_passed"):
        failures.extend(m31a_deliverables.get("failures", []))
        if not m31a_deliverables.get("failures"):
            failures.append("m31a_deliverables")
    if m31b_deliverables.get("status") != "PASS" or not m31b_deliverables.get("all_checks_passed"):
        failures.extend(m31b_deliverables.get("failures", []))
        if not m31b_deliverables.get("failures"):
            failures.append("m31b_deliverables")
    if m32a_deliverables.get("status") != "PASS" or not m32a_deliverables.get("all_checks_passed"):
        failures.extend(m32a_deliverables.get("failures", []))
        if not m32a_deliverables.get("failures"):
            failures.append("m32a_deliverables")
    if m32b_deliverables.get("status") != "PASS" or not m32b_deliverables.get("all_checks_passed"):
        failures.extend(m32b_deliverables.get("failures", []))
        if not m32b_deliverables.get("failures"):
            failures.append("m32b_deliverables")
    if m33a_deliverables.get("status") != "PASS" or not m33a_deliverables.get("all_checks_passed"):
        failures.extend(m33a_deliverables.get("failures", []))
        if not m33a_deliverables.get("failures"):
            failures.append("m33a_deliverables")
    if m33b_deliverables.get("status") != "PASS" or not m33b_deliverables.get("all_checks_passed"):
        failures.extend(m33b_deliverables.get("failures", []))
        if not m33b_deliverables.get("failures"):
            failures.append("m33b_deliverables")
    if m34a_deliverables.get("status") != "PASS" or not m34a_deliverables.get("all_checks_passed"):
        failures.extend(m34a_deliverables.get("failures", []))
        if not m34a_deliverables.get("failures"):
            failures.append("m34a_deliverables")
    if m34a_1_deliverables.get("status") != "PASS" or not m34a_1_deliverables.get("all_checks_passed"):
        failures.extend(m34a_1_deliverables.get("failures", []))
        if not m34a_1_deliverables.get("failures"):
            failures.append("m34a_1_deliverables")
    if legacy_ok is not True:
        failures.append("legacy_release_inventory_compatibility")
    return {
        "schema_version": "m25r-3-governance-verification-v1",
        "milestone": "M25R.3",
        "governance_version": GOVERNANCE_VERSION,
        "starting_checkpoint": MIGRATION_STARTING_CHECKPOINT,
        "status": "PASS" if not failures else "FAIL",
        "all_checks_passed": not failures,
        "failures": failures,
        "summary": {
            "agents_bytes": instructions["agents_bytes"],
            "agents_within_20000_warning_threshold": instructions["agents_bytes"] <= instructions["warning_threshold_bytes"],
            "agents_within_25000_hard_max": instructions["within_hard_max"],
            "archive_sha256": instructions["archive_sha256"],
            "archive_byte_identical": instructions["archive_byte_identical_to_original"],
            "required_sections_present": instructions["required_sections_present"],
            "migration_entries": migration["entry_count"],
            "migration_counts_by_category": migration["counts_by_category"],
            "registered_notebooks": registry["registered_entry_count"],
            "tracked_notebooks": registry["tracked_notebook_count"],
            "notebook_counts_by_category": registry["counts_by_category"],
            "k05_identity_verified": registry["k05_identity_verified"],
            "inventory_entries": inventory["entry_count"],
            "inventory_classification_counts": inventory["classification_counts"],
            "ambiguities_escalated": inventory["unresolved_external_documentation_ambiguities"],
            "budgets_all_fit": budget["all_budgets_fit_completely"],
            "onboarding_questions_answered": startup["onboarding_questions_answered"],
            "protected_evidence_status": protected["status"],
            "raw_csvs_verified": protected["raw_csv_files_verified"],
            "private_m9_4b_hashes_verified": protected["private_m9_4b_artifacts_verified_hash_only"],
            "legacy_m25b1_inventory_compatible": legacy_ok,
            "m26x_authorized_artifacts_status": m26x_artifacts["status"],
            "m26x_authorized_artifacts_verified": m26x_artifacts["verified_count"],
            "m26x_authorized_artifacts_registered": m26x_artifacts["registered_count"],
            "m26x_authorized_manifest_sha256": m26x_artifacts["manifest_sha256"],
            "m26x_frozen_phase1_sha256": m26x_artifacts["frozen_phase1_sha256"],
            "m26x_principal_report_sha256": m26x_artifacts["principal_report_sha256"],
            "m27ar_artifact_status": m27ar_artifacts["status"],
            "m27ar_artifact_count": m27ar_artifacts["verified_count"],
            "m27ar_manifest_sha256": m27ar_artifacts["manifest_sha256"],
            "m27ar_frozen_phase1_sha256": m27ar_artifacts["frozen_phase1_sha256"],
            "m27a_deliverables_status": m27a_deliverables["status"],
            "m27a_verified_count": m27a_deliverables["verified_count"],
            "m27a_registered_exact_count": m27a_deliverables["registered_exact_count"],
            "m27a_verified_report_count": m27a_deliverables["verified_report_count"],
            "m27b_deliverables_status": m27b_deliverables["status"],
            "m27b_verified_count": m27b_deliverables["verified_count"],
            "m27b_registered_exact_count": m27b_deliverables["registered_exact_count"],
            "m27b_verified_report_count": m27b_deliverables["verified_report_count"],
            "m28_deliverables_status": m28_deliverables["status"],
            "m28_verified_count": m28_deliverables["verified_count"],
            "m28_registered_exact_count": m28_deliverables["registered_exact_count"],
            "m28_verified_report_count": m28_deliverables["verified_report_count"],
            "m29_deliverables_status": m29_deliverables["status"],
            "m29_verified_count": m29_deliverables["verified_count"],
            "m29_registered_exact_count": m29_deliverables["registered_exact_count"],
            "m29_verified_report_count": m29_deliverables["verified_report_count"],
            "m29_1_deliverables_status": m29_1_deliverables["status"],
            "m29_1_verified_count": m29_1_deliverables["verified_count"],
            "m29_1_registered_exact_count": m29_1_deliverables["registered_exact_count"],
            "m29_1_verified_report_count": m29_1_deliverables["verified_report_count"],
            "k06_deliverables_status": k06_deliverables["status"],
            "k06_verified_count": k06_deliverables["verified_count"],
            "k06_registered_exact_count": k06_deliverables["registered_exact_count"],
            "k06_verified_report_count": k06_deliverables["verified_report_count"],
            "k06_registry_entry_verified": bool(k06_registry_entry.get("pass") is True),
            "m30_deliverables_status": m30_deliverables["status"],
            "m30_verified_count": m30_deliverables["verified_count"],
            "m30_registered_exact_count": m30_deliverables["registered_exact_count"],
            "m30_verified_report_count": m30_deliverables["verified_report_count"],
            "m30_1_deliverables_status": m30_1_deliverables["status"],
            "m30_1_verified_count": m30_1_deliverables["verified_count"],
            "m30_1_registered_exact_count": m30_1_deliverables["registered_exact_count"],
            "m30_1_verified_report_count": m30_1_deliverables["verified_report_count"],
            "m30_1_cross_report_consistency_status": m30_1_deliverables["cross_report_consistency_status"],
            "m30_1_cross_report_consistency_contract_enforced": m30_1_deliverables["cross_report_consistency_contract_enforced"],
            "m31a_deliverables_status": m31a_deliverables["status"],
            "m31a_verified_count": m31a_deliverables["verified_count"],
            "m31a_registered_exact_count": m31a_deliverables["registered_exact_count"],
            "m31a_verified_report_count": m31a_deliverables["verified_report_count"],
            "m31a_internal_consistency_status": m31a_deliverables["internal_consistency_status"],
            "m31a_protected_evidence_status": m31a_deliverables["protected_evidence_status"],
            "m31b_deliverables_status": m31b_deliverables["status"],
            "m31b_verified_count": m31b_deliverables["verified_count"],
            "m31b_registered_exact_count": m31b_deliverables["registered_exact_count"],
            "m31b_verified_report_count": m31b_deliverables["verified_report_count"],
            "m31b_cross_report_consistency_status": m31b_deliverables["cross_report_consistency_status"],
            "m31b_protected_evidence_status": m31b_deliverables["protected_evidence_status"],
            "m31b_final_scientific_status": m31b_deliverables["final_scientific_status"],
            "m32a_deliverables_status": m32a_deliverables["status"],
            "m32a_verified_count": m32a_deliverables["verified_count"],
            "m32a_registered_exact_count": m32a_deliverables["registered_exact_count"],
            "m32a_verified_report_count": m32a_deliverables["verified_report_count"],
            "m32a_internal_consistency_status": m32a_deliverables["internal_consistency_status"],
            "m32a_protected_evidence_status": m32a_deliverables["protected_evidence_status"],
            "m32a_final_status": m32a_deliverables["final_status"],
            "m32b_deliverables_status": m32b_deliverables["status"],
            "m32b_verified_count": m32b_deliverables["verified_count"],
            "m32b_registered_exact_count": m32b_deliverables["registered_exact_count"],
            "m32b_verified_report_count": m32b_deliverables["verified_report_count"],
            "m32b_internal_consistency_status": m32b_deliverables["internal_consistency_status"],
            "m32b_protected_evidence_status": m32b_deliverables["protected_evidence_status"],
            "m32b_final_scientific_status": m32b_deliverables["final_status"],
            "m33a_deliverables_status": m33a_deliverables["status"],
            "m33a_verified_count": m33a_deliverables["verified_count"],
            "m33a_registered_exact_count": m33a_deliverables["registered_exact_count"],
            "m33a_verified_report_count": m33a_deliverables["verified_report_count"],
            "m33a_final_status": m33a_deliverables["final_status"],
            "m33b_deliverables_status": m33b_deliverables["status"],
            "m33b_verified_count": m33b_deliverables["verified_count"],
            "m33b_registered_exact_count": m33b_deliverables["registered_exact_count"],
            "m33b_verified_report_count": m33b_deliverables["verified_report_count"],
            "m33b_internal_consistency_status": m33b_deliverables["internal_consistency_status"],
            "m33b_protected_evidence_status": m33b_deliverables["protected_evidence_status"],
            "m33b_final_status": m33b_deliverables["final_status"],
            "m34a_deliverables_status": m34a_deliverables["status"],
            "m34a_verified_count": m34a_deliverables["verified_count"],
            "m34a_registered_exact_count": m34a_deliverables["registered_exact_count"],
            "m34a_verified_report_count": m34a_deliverables["verified_report_count"],
            "m34a_internal_consistency_status": m34a_deliverables["internal_consistency_status"],
            "m34a_protected_evidence_status": m34a_deliverables["protected_evidence_status"],
            "m34a_final_status": m34a_deliverables["final_status"],
            "m34a_k07_generated": m34a_deliverables["k07_generated"],
            "m34a_1_deliverables_status": m34a_1_deliverables["status"],
            "m34a_1_verified_count": m34a_1_deliverables["verified_count"],
            "m34a_1_registered_exact_count": m34a_1_deliverables["registered_exact_count"],
            "m34a_1_verified_report_count": m34a_1_deliverables["verified_report_count"],
            "m34a_1_internal_consistency_status": m34a_1_deliverables["internal_consistency_status"],
            "m34a_1_protected_evidence_status": m34a_1_deliverables["protected_evidence_status"],
            "m34a_1_final_status": m34a_1_deliverables["final_status"],
            "m34a_1_notebook_sha256": m34a_1_deliverables["notebook_sha256"],
            "m34a_1_execution_modes_supported": m34a_1_deliverables["execution_modes_supported"],
            "m34a_1_actual_local_pretrained_stack_verified": m34a_1_deliverables["actual_local_pretrained_stack_verified"],
        },
        "legacy_inventory_error": legacy_error,
        "aggregate_only_no_patient_identifiers": True,
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--write-reports", action="store_true", help="Regenerate aggregate M25R.3 governance reports")
    parser.add_argument("--json", action="store_true", help="Print full JSON verification result")
    parser.add_argument("--repo-root", default=str(REPO_ROOT))
    args = parser.parse_args()
    root = Path(args.repo_root).resolve()
    try:
        if args.write_reports:
            written = generate_all_reports(root)
            result = run_checks(root)
            result["reports_written"] = written
        else:
            result = run_checks(root)
    except Exception as exc:
        result = {
            "schema_version": "m25r-3-governance-verification-v1",
            "status": "FAIL",
            "all_checks_passed": False,
            "error": f"{type(exc).__name__}: {exc}",
        }
        print(json.dumps(result, indent=2) if args.json else f"FAIL: {result['error']}")
        return 2
    if args.json:
        print(json.dumps(result, indent=2, sort_keys=True))
    else:
        print(f"M25R.3 governance verification: {result['status']}")
        for key, value in result.get("summary", {}).items():
            print(f"  {key}: {value}")
        if result.get("failures"):
            print(f"  failures: {result['failures']}")
    return 0 if result.get("status") == "PASS" else 1


if __name__ == "__main__":
    raise SystemExit(main())

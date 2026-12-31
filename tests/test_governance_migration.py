from __future__ import annotations

import hashlib
import json
import re
import subprocess
from pathlib import Path

import pytest

from novartis_pfs.governance.historical_inventory import (
    HISTORICAL_MIGRATION_PATH,
    MIGRATION_STARTING_CHECKPOINT,
    HistoricalMigrationError,
    historical_file_matches,
    historical_manifest_matches,
    load_migration_registry,
    verify_migration_registry,
)
from novartis_pfs.governance.inventory import (
    CLASSIFICATIONS,
    TRACEABILITY_FIELDS,
    build_governance_inventory,
    build_protected_evidence_report,
    build_startup_readiness_report,
)
from novartis_pfs.governance.instructions import (
    ARCHIVE_PATH,
    GOVERNANCE_VERSION,
    evaluate_size_limits,
    validate_agents_document,
)
from novartis_pfs.governance.m26x_artifacts import (
    M26X_AUTHORIZED_MANIFEST_PATH,
    load_m26x_manifest,
    verify_m26x_artifacts,
)
from novartis_pfs.governance.m27ar_artifacts import (
    ARTIFACT_PATHS as M27AR_PATHS,
    MANIFEST_PATH as M27AR_MANIFEST_PATH,
    PHASE_ONE_PATH as M27AR_PHASE_ONE_PATH,
    verify_m27ar_artifacts,
)
from novartis_pfs.governance.m27a_artifacts import (
    M27A_AUTHORIZED_EXACT,
    M27A_AUTHORIZED_NEW_PREFIXES,
    M27A_AUTHORIZED_REPORT_PATHS,
    verify_m27a_deliverables,
)
from novartis_pfs.governance.m27b_artifacts import (
    M27B_AUTHORIZED_EXACT,
    M27B_AUTHORIZED_NEW_PREFIXES,
    M27B_AUTHORIZED_REPORT_PATHS,
    verify_m27b_deliverables,
)
from novartis_pfs.governance.m28_artifacts import (
    M28_AUTHORIZED_EXACT,
    M28_AUTHORIZED_NEW_PREFIXES,
    M28_AUTHORIZED_REPORT_PATHS,
    verify_m28_deliverables,
)
from novartis_pfs.governance.m29_artifacts import (
    M29_AUTHORIZED_EXACT,
    M29_AUTHORIZED_NEW_PREFIXES,
    M29_AUTHORIZED_REPORT_PATHS,
    verify_m29_deliverables,
)
from novartis_pfs.governance.m29_1_artifacts import (
    M29_1_AUTHORIZED_EXACT,
    M29_1_AUTHORIZED_NEW_PREFIXES,
    M29_1_AUTHORIZED_REPORT_PATHS,
    verify_m29_1_deliverables,
)
from novartis_pfs.governance.k06_artifacts import (
    K06_AUTHORIZED_EXACT,
    K06_AUTHORIZED_NEW_PREFIXES,
    K06_AUTHORIZED_NOTEBOOK_PATH,
    K06_AUTHORIZED_REPORT_PATHS,
    verify_k06_deliverables,
)
from novartis_pfs.governance.m30_artifacts import (
    M30_AUTHORIZED_EXACT,
    M30_AUTHORIZED_NEW_PREFIXES,
    M30_AUTHORIZED_REPORT_PATHS,
    verify_m30_deliverables,
)
from novartis_pfs.governance.m30_1_artifacts import (
    M30_1_AUTHORIZED_EXACT,
    M30_1_AUTHORIZED_NEW_PREFIXES,
    M30_1_AUTHORIZED_REPORT_PATHS,
    verify_m30_1_deliverables,
)
from novartis_pfs.governance.m31a_artifacts import (
    M31A_AUTHORIZED_EXACT,
    M31A_AUTHORIZED_NEW_PREFIXES,
    M31A_AUTHORIZED_REPORT_PATHS,
    verify_m31a_deliverables,
)
from novartis_pfs.governance.m31b_artifacts import (
    M31B_AUTHORIZED_EXACT,
    M31B_AUTHORIZED_NEW_PREFIXES,
    M31B_AUTHORIZED_REPORT_PATHS,
    verify_m31b_deliverables,
)
from novartis_pfs.governance.m32a_artifacts import (
    M32A_AUTHORIZED_EXACT,
    M32A_AUTHORIZED_NEW_PREFIXES,
    M32A_AUTHORIZED_REPORT_PATHS,
    verify_m32a_deliverables,
)
from novartis_pfs.governance.m32b_artifacts import (
    M32B_AUTHORIZED_EXACT,
    M32B_AUTHORIZED_NEW_PREFIXES,
    M32B_AUTHORIZED_REPORT_PATHS,
    verify_m32b_deliverables,
)
from novartis_pfs.governance.m33a_artifacts import (
    M33A_AUTHORIZED_EXACT,
    M33A_AUTHORIZED_NEW_PREFIXES,
    M33A_AUTHORIZED_REPORT_PATHS,
    verify_m33a_deliverables,
)
from novartis_pfs.governance.m33b_artifacts import (
    M33B_AUTHORIZED_EXACT,
    M33B_AUTHORIZED_NEW_PREFIXES,
    M33B_AUTHORIZED_REPORT_PATHS,
    verify_m33b_deliverables,
)
from novartis_pfs.governance.m34a_artifacts import (
    M34A_AUTHORIZED_EXACT,
    M34A_AUTHORIZED_NEW_PREFIXES,
    M34A_AUTHORIZED_REPORT_PATHS,
    verify_m34a_deliverables,
)
from novartis_pfs.governance.m34a_1_artifacts import (
    M34A_1_AUTHORIZED_EXACT,
    M34A_1_AUTHORIZED_NEW_PREFIXES,
    M34A_1_AUTHORIZED_REPORT_PATHS,
    M34A_1_NOTEBOOK_PATH,
    verify_m34a_1_deliverables,
)

ROOT = Path(__file__).resolve().parents[1]


def _sha_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _git_show(rel: str) -> bytes:
    return subprocess.run(
        ["git", "-C", str(ROOT), "show", f"{MIGRATION_STARTING_CHECKPOINT}:{rel}"],
        capture_output=True, check=True,
    ).stdout


def test_migration_ledger_exact_old_new_recovery_and_no_wildcards(tmp_path: Path) -> None:
    payload = load_migration_registry(ROOT)
    assert payload["schema_version"] == "m25r-3-historical-migration-v1"
    assert payload["wildcard_acceptance"] is False
    assert payload["starting_checkpoint"] == MIGRATION_STARTING_CHECKPOINT
    entries = payload["entries"]
    assert len(entries) == 24
    verified = verify_migration_registry(ROOT)
    assert verified["status"] == "PASS" and verified["all_checks_passed"] is True
    assert verified["entry_count"] == 24
    assert verified["counts_by_category"] == {
        "AUTHORIZED_DOCUMENT_UPDATE": 3,
        "AUTHORIZED_VERIFICATION_SOURCE_MIGRATION": 15,
        "AUTHORIZED_VERIFICATION_TEST_MIGRATION": 6,
    }
    seen: set[str] = set()
    for entry in entries:
        rel = entry["path"]
        assert rel not in seen
        seen.add(rel)
        assert "*" not in rel and "?" not in rel and ".." not in rel
        assert not rel.startswith(("data/", "notebooks/", "configs/", "reports/", "artifacts/"))
        assert entry["old_sha256"] != entry["new_sha256"]
        old_bytes = _git_show(rel)
        assert _sha_bytes(old_bytes) == entry["old_sha256"]
        current_bytes = (ROOT / rel).read_bytes()
        assert _sha_bytes(current_bytes) == entry["new_sha256"]
        assert entry["old_bytes_git_reference"] == f"{MIGRATION_STARTING_CHECKPOINT}:{rel}"
        assert entry["rationale"].strip()
    # Exact helper behavior: old bytes accepted only via exact entry; tampering/unknown rejected.
    readme = next(e for e in entries if e["path"] == "README.md")
    assert historical_file_matches(ROOT, "README.md", readme["old_sha256"]) is True
    assert historical_file_matches(ROOT, "README.md", "0" * 64) is False
    assert historical_file_matches(ROOT, "docs/STATUS.md", "0" * 64) is False
    # No wildcard path or duplicate migration entries accepted.
    bad = json.loads(json.dumps(payload))
    bad["entries"].append(json.loads(json.dumps(bad["entries"][0])))
    tmp = tmp_path / "bad_migration.json"
    tmp.write_text(json.dumps(bad), encoding="utf-8")
    with pytest.raises(HistoricalMigrationError):
        load_migration_registry(ROOT, tmp)
    # Old historical manifests remain byte-identical to starting checkpoint.
    for rel in (
        "configs/m17a_targeted_cdk46_external_qualification.json",
        "configs/m19_asymmetric_residual_survival.json",
        "configs/m21_anonymous_phenotype_learning.json",
        "configs/m21_1_regularization_decomposition.json",
        "configs/m21_2_explicit_complementarity.json",
        "configs/m22_prevalence_aware_toxicity.json",
        "configs/m23_score_normalization_integration.json",
        "configs/m25r_2_temporal_integrity.json",
    ):
        assert (ROOT / rel).read_bytes() == _git_show(rel), rel


def test_governance_inventory_complete_classified_and_destinations_exist() -> None:
    inv = build_governance_inventory(ROOT)
    assert inv["schema_version"] == "m25r-3-governance-inventory-v1"
    assert inv["status"] == "PASS" and inv["all_checks_passed"] is True
    assert inv["governance_version"] == GOVERNANCE_VERSION
    entries = inv["entries"]
    assert len(entries) >= 150
    ids = [e["rule_id"] for e in entries]
    assert len(ids) == len(set(ids))
    assert list(TRACEABILITY_FIELDS) == [
        "rule_id", "original_source_path", "source_section_or_line_range",
        "source_fingerprint", "rule_summary", "classification",
        "authoritative_destination", "current_applicability",
        "superseding_decision", "verification_mechanism", "migration_status",
    ]
    empty_sha = hashlib.sha256(b"").hexdigest()
    for e in entries:
        assert set(e) == set(TRACEABILITY_FIELDS)
        assert e["classification"] in CLASSIFICATIONS
        assert re.fullmatch(r"[0-9a-f]{64}", e["source_fingerprint"])
        assert e["source_fingerprint"] != empty_sha
        assert e["rule_summary"] and e["authoritative_destination"]
        assert e["current_applicability"] and e["verification_mechanism"] and e["migration_status"]
        if e["classification"] == "SUPERSEDED":
            assert e["superseding_decision"] and "None" != e["superseding_decision"]
        if e["classification"] == "AMBIGUOUS_REQUIRES_REVIEW":
            assert "escalat" in e["superseding_decision"].lower() or "review" in e["superseding_decision"].lower()
    # All 23 compact operational sections mapped.
    for n in range(1, 24):
        assert any(e["rule_id"] == f"AGENTS-M25R3-S{n:02d}" for e in entries)
    # Every ADR in docs/DECISIONS.md is represented (including active, historical and superseded).
    dec_text = (ROOT / "docs/DECISIONS.md").read_text(encoding="utf-8")
    decision_adrs = set(re.findall(r"^\|\s*(ADR-\d{3})\s*\|", dec_text, flags=re.M))
    decision_adrs |= set(re.findall(r"^###\s+(ADR-\d{3})\s+—", dec_text, flags=re.M))
    documented_adrs = {e["rule_id"] for e in entries if re.fullmatch(r"ADR-\d{3}", e["rule_id"])}
    assert decision_adrs <= documented_adrs
    # Active mandatory restrictions are accounted for by semantic review keywords in destinations.
    for semantic_key in (
        "Owner", "confirmation partition", "Day-99", "Harrell", "privacy",
        "external", "CPU-only", "Kaggle Native Runtime First", "human-readable",
        "release registry", "regression", "submit", "completion report",
    ):
        assert any(semantic_key.lower() in (e["rule_summary"] + " " + e["current_applicability"]).lower() for e in entries), semantic_key
    assert inv["classification_counts"]["SUPERSEDED"] >= 4
    assert inv["classification_counts"]["HISTORICAL_MILESTONE"] >= 20
    assert inv["unresolved_policy_conflicts_between_binding_rules"] == []
    assert inv["unresolved_external_documentation_ambiguities"] == ["AMBIGUITY-M25R-10", "AMBIGUITY-M25R-01"]
    assert inv["all_active_rules_have_existing_destination"] is True
    # Generated report and CSV traceability exist and match schema.
    committed = json.loads((ROOT / "reports/m25r_3_governance_inventory.json").read_text(encoding="utf-8"))
    historical_classes = {row["rule_id"]: row["classification"] for row in committed["entries"]}
    live_classes = {row["rule_id"]: row["classification"] for row in entries}
    extension = {
        "ADR-097": "HISTORICAL_MILESTONE",
        "ADR-098": "HISTORICAL_MILESTONE",
        "ADR-099": "HISTORICAL_MILESTONE",
        "ADR-100": "HISTORICAL_MILESTONE",
        "ADR-101": "HISTORICAL_MILESTONE",
        "ADR-102": "HISTORICAL_MILESTONE",
        "ADR-103": "HISTORICAL_MILESTONE",
        "ADR-104": "HISTORICAL_MILESTONE",
        "ADR-105": "HISTORICAL_MILESTONE",
        "ADR-106": "HISTORICAL_MILESTONE",
        "ADR-107": "HISTORICAL_MILESTONE",
        "ADR-108": "HISTORICAL_MILESTONE",
        "ADR-109": "HISTORICAL_MILESTONE",
        "ADR-110": "HISTORICAL_MILESTONE",
        "ADR-111": "HISTORICAL_MILESTONE",
        "ADR-112": "HISTORICAL_MILESTONE",
    }
    assert historical_classes.keys().isdisjoint(extension)
    assert live_classes == historical_classes | extension
    historical_live = [row for row in entries if row["rule_id"] in historical_classes]
    assert committed["entry_count"] == len(historical_live)
    historical_live_counts = {
        label: sum(row["classification"] == label for row in historical_live)
        for label in committed["classification_counts"]
    }
    assert committed["classification_counts"] == historical_live_counts
    assert inv["entry_count"] == committed["entry_count"] + len(extension)
    csv_lines = (ROOT / "reports/m25r_3_governance_traceability.csv").read_text(encoding="utf-8").splitlines()
    assert csv_lines[0] == ",".join(TRACEABILITY_FIELDS)
    assert len(csv_lines) == len(historical_live) + 1


def test_startup_readiness_answers_all_20_and_protected_evidence_clean() -> None:
    startup = build_startup_readiness_report(ROOT)
    assert startup["status"] == "PASS" and startup["all_checks_passed"] is True
    assert startup["onboarding_questions_total"] == 20
    assert startup["onboarding_questions_answered"] == 20
    assert startup["all_20_questions_clear_consistent_and_traceable"] is True
    assert startup["external_agent_startup_validation_claimed"] is False
    assert startup["simulation_kind"] == "LOCAL_INSTRUCTION_BUDGET_AND_DOCUMENTATION_ONBOARDING_AUDIT"
    assert len(startup["answers"]) == 20
    for i, ans in enumerate(startup["answers"], start=1):
        assert ans["question_number"] == i
        assert ans["answered"] is True and ans["consistent_with_current_docs"] is True
        assert ans["answer"].strip() and ans["traceable_sources"]
    # Specific current scientific states are consistent across answers.
    joined = " ".join(a["answer"] for a in startup["answers"])
    for expected in (
        "974 patients", "515 events", "459 censored", "172-patient confirmation", "M9.4B",
        "0.649927529242", "0.652473955657", "0.652279371390", "CPU-only",
        "Kaggle Native Runtime First Policy", "M26", "not authorized",
        "notebook_release_registry.json", "P1", "P2", "P3",
    ):
        assert expected in joined, expected
    prot = build_protected_evidence_report(ROOT)
    assert prot["status"] == "PASS" and prot["all_checks_passed"] is True
    assert prot["raw_csv_file_count"] == 19 and prot["raw_csv_files_verified"] == 19
    assert prot["private_m9_4b_artifacts_verified_hash_only"] == 4
    assert prot["private_artifact_contents_parsed"] is False
    assert prot["third_party_notebook_unchanged"] is True
    assert prot["repository_root_submission_csv_absent"] is True
    assert prot["no_new_patient_identifiers_in_m25r_3_reports"] is True
    assert all(v["match"] for v in prot["m3_scientific_definition_hashes"].values())
    assert all(v["match"] for v in prot["key_notebook_config_evidence_hashes"].values())


def test_working_tree_changes_against_starting_checkpoint_are_authorized_only() -> None:
    raw = load_migration_registry(ROOT)
    migrated = {e["path"] for e in raw["entries"]}
    m26x_manifest = load_m26x_manifest(ROOT)
    m26x_registered = {a["relative_path"] for a in m26x_manifest["artifacts"]}
    m26x_check = verify_m26x_artifacts(ROOT)
    assert m26x_check["status"] == "PASS" and m26x_check["all_checks_passed"] is True
    assert m26x_check["registered_count"] == 37
    assert m26x_check["verified_count"] == 37
    assert len(m26x_registered) == 37
    assert m26x_registered == set(m26x_check["registered_paths"])
    assert (ROOT / M26X_AUTHORIZED_MANIFEST_PATH).is_file()
    m27a_check = verify_m27a_deliverables(ROOT, require_complete=True)
    assert m27a_check["status"] == "PASS" and m27a_check["all_checks_passed"] is True
    assert m27a_check["verified_report_count"] == len(M27A_AUTHORIZED_REPORT_PATHS)
    m27ar_check = verify_m27ar_artifacts(ROOT)
    assert m27ar_check["status"] == "PASS", m27ar_check["failures"]
    assert set(m27ar_check["registered_paths"]) == M27AR_PATHS
    m27b_check = verify_m27b_deliverables(ROOT, require_complete=True)
    assert m27b_check["status"] == "PASS" and m27b_check["all_checks_passed"] is True
    assert m27b_check["verified_report_count"] == len(M27B_AUTHORIZED_REPORT_PATHS)
    m28_check = verify_m28_deliverables(ROOT, require_complete=True)
    assert m28_check["status"] == "PASS" and m28_check["all_checks_passed"] is True
    assert m28_check["verified_report_count"] == len(M28_AUTHORIZED_REPORT_PATHS)
    m29_check = verify_m29_deliverables(ROOT, require_complete=True)
    assert m29_check["status"] == "PASS" and m29_check["all_checks_passed"] is True
    assert m29_check["verified_report_count"] == len(M29_AUTHORIZED_REPORT_PATHS)
    m29_1_check = verify_m29_1_deliverables(ROOT, require_complete=True)
    assert m29_1_check["status"] == "PASS" and m29_1_check["all_checks_passed"] is True
    assert m29_1_check["verified_report_count"] == len(M29_1_AUTHORIZED_REPORT_PATHS)
    k06_check = verify_k06_deliverables(ROOT, require_complete=True)
    assert k06_check["status"] == "PASS" and k06_check["all_checks_passed"] is True
    assert k06_check["verified_report_count"] == len(K06_AUTHORIZED_REPORT_PATHS)
    m30_check = verify_m30_deliverables(ROOT, require_complete=True)
    assert m30_check["status"] == "PASS" and m30_check["all_checks_passed"] is True
    assert m30_check["verified_report_count"] == len(M30_AUTHORIZED_REPORT_PATHS)
    m30_1_check = verify_m30_1_deliverables(ROOT, require_complete=True)
    assert m30_1_check["status"] == "PASS" and m30_1_check["all_checks_passed"] is True
    assert m30_1_check["verified_report_count"] == len(M30_1_AUTHORIZED_REPORT_PATHS)
    assert m30_1_check["cross_report_consistency_contract_enforced"] is True
    m31a_check = verify_m31a_deliverables(ROOT, require_complete=True)
    assert m31a_check["status"] == "PASS" and m31a_check["all_checks_passed"] is True
    assert m31a_check["verified_report_count"] == len(M31A_AUTHORIZED_REPORT_PATHS)
    assert m31a_check["internal_consistency_enforced"] is True
    assert m31a_check["protected_evidence_enforced"] is True
    m31b_check = verify_m31b_deliverables(ROOT, require_complete=True)
    assert m31b_check["status"] == "PASS" and m31b_check["all_checks_passed"] is True
    assert m31b_check["verified_report_count"] == len(M31B_AUTHORIZED_REPORT_PATHS)
    assert m31b_check["cross_report_consistency_status"] == "PASS"
    assert m31b_check["protected_evidence_status"] == "PASS"
    m32a_check = verify_m32a_deliverables(ROOT, require_complete=True)
    assert m32a_check["status"] == "PASS" and m32a_check["all_checks_passed"] is True
    assert m32a_check["verified_report_count"] == len(M32A_AUTHORIZED_REPORT_PATHS)
    assert m32a_check["internal_consistency_status"] == "PASS"
    assert m32a_check["protected_evidence_status"] == "PASS"
    m32b_check = verify_m32b_deliverables(ROOT, require_complete=True)
    assert m32b_check["status"] == "PASS" and m32b_check["all_checks_passed"] is True
    assert m32b_check["verified_report_count"] == len(M32B_AUTHORIZED_REPORT_PATHS)
    assert m32b_check["internal_consistency_status"] == "PASS"
    assert m32b_check["protected_evidence_status"] == "PASS"
    m33a_check = verify_m33a_deliverables(ROOT, require_complete=True)
    assert m33a_check["status"] == "PASS" and m33a_check["all_checks_passed"] is True
    assert m33a_check["verified_report_count"] == len(M33A_AUTHORIZED_REPORT_PATHS)
    assert m33a_check["final_status"] in {
        "M33A_DISTINCT_TEMPORAL_INFORMATION_IDENTIFIED",
        "M33A_LIMITED_TEMPORAL_INFORMATION_IDENTIFIED",
        "M33A_TEMPORAL_INFORMATION_ALREADY_REPRESENTED",
        "M33A_INSUFFICIENT_LONGITUDINAL_SUPPORT",
        "M33A_BLOCKED_INTEGRITY_OR_BUDGET",
    }
    m33b_check = verify_m33b_deliverables(ROOT, require_complete=True)
    assert m33b_check["status"] == "PASS" and m33b_check["all_checks_passed"] is True
    assert m33b_check["verified_report_count"] == len(M33B_AUTHORIZED_REPORT_PATHS)
    assert m33b_check["internal_consistency_status"] == "PASS"
    assert m33b_check["protected_evidence_status"] == "PASS"
    assert m33b_check["final_status"] in {
        "M33B_TEMPORAL_PREDICTIVE_SIGNAL_IDENTIFIED",
        "M33B_SECONDARY_TEMPORAL_SIGNAL_REQUIRES_REVIEW",
        "M33B_DISTINCT_INFORMATION_WITHOUT_COMPETITIVE_GAIN",
        "M33B_TEMPORAL_SIGNAL_EXPLAINED_BY_CONTROLS",
        "M33B_PARTIAL_CAMPAIGN_RESUMABLE",
        "M33B_BLOCKED_INTEGRITY_OR_RUNTIME",
    }
    m34a_check = verify_m34a_deliverables(ROOT, require_complete=True)
    assert m34a_check["status"] == "PASS" and m34a_check["all_checks_passed"] is True
    assert m34a_check["verified_report_count"] == len(M34A_AUTHORIZED_REPORT_PATHS)
    assert m34a_check["internal_consistency_status"] == "PASS"
    assert m34a_check["protected_evidence_status"] == "PASS"
    assert m34a_check["final_status"] in {
        "M34A_EXACT_REPLICATION_READY_FOR_MANUAL_KAGGLE_EXECUTION",
        "M34A_REPLICATION_READY_WITH_DOCUMENTED_DEVIATIONS",
        "M34A_BLOCKED_ASSET_OR_RUNTIME_REQUIREMENT",
        "M34A_BLOCKED_COMPLIANCE_OR_AUTHORIZATION",
        "M34A_REPLICATION_PARITY_FAILED",
    }
    m34a_1_check = verify_m34a_1_deliverables(ROOT, require_complete=True)
    assert m34a_1_check["status"] == "PASS" and m34a_1_check["all_checks_passed"] is True
    assert m34a_1_check["verified_report_count"] == len(M34A_1_AUTHORIZED_REPORT_PATHS)
    assert m34a_1_check["internal_consistency_status"] == "PASS"
    assert m34a_1_check["protected_evidence_status"] == "PASS"
    assert m34a_1_check["actual_local_pretrained_stack_verified"] is False
    assert m34a_1_check["final_status"] in {
        "M34A_1_READY_FOR_KAGGLE_DISCOVERY",
        "M34A_1_READY_FOR_KAGGLE_VERIFIED_RUNTIME",
        "M34A_1_PRETRAINED_STACK_VERIFIED_LOCALLY",
        "M34A_1_BLOCKED_SECURITY_OR_LICENSE",
        "M34A_1_TECHNICAL_FAILURE",
    }
    assert m32b_check["final_status"] in {
        "M32B_MULTIPLE_COMPETITIVE_CANDIDATES_IDENTIFIED",
        "M32B_REGISTRY_IMPROVEMENT_IDENTIFIED",
        "M32B_PORTABILITY_CANDIDATE_IDENTIFIED",
        "M32B_EXPERIMENTAL_SUBMISSION_REVIEW_RECOMMENDED",
        "M32B_NO_COMPETITIVE_CANDIDATE_IDENTIFIED",
        "M32B_PARTIAL_CAMPAIGN_RESUMABLE",
        "M32B_BLOCKED_INTEGRITY_OR_RUNTIME",
    }
    assert m32a_check["final_status"] in {
        "M32A_IMMEDIATELY_EXECUTABLE_OPPORTUNITY_IDENTIFIED",
        "M32A_CONDITIONAL_DEPENDENCY_OPPORTUNITY",
        "M32A_CONDITIONAL_GPU_OPPORTUNITY",
        "M32A_LICENSE_OR_ASSET_CLEARANCE_REQUIRED",
        "M32A_OWNER_RUNTIME_DIAGNOSTICS_REQUIRED",
        "M32A_NO_MATERIAL_NEW_OPPORTUNITY",
        "M32A_PARTIAL_EXTERNAL_VERIFICATION",
        "M32A_BLOCKED",
    }
    assert m31b_check["final_scientific_status"] in {
        "M31B_MULTIPLE_COMPETITIVE_ARCHITECTURES_IDENTIFIED",
        "M31B_REGISTRY_IMPROVEMENT_IDENTIFIED",
        "M31B_PORTABILITY_CANDIDATE_IDENTIFIED",
        "M31B_EXPERIMENTAL_SUBMISSION_REVIEW_RECOMMENDED",
        "M31B_NO_COMPETITIVE_ARCHITECTURE_IDENTIFIED",
    }
    baseline = MIGRATION_STARTING_CHECKPOINT
    diff = subprocess.run(
        ["git", "-C", str(ROOT), "diff", "--name-only", baseline, "--", "."],
        capture_output=True, text=True, check=True,
    ).stdout.splitlines()
    untracked = subprocess.run(
        ["git", "-C", str(ROOT), "ls-files", "--others", "--exclude-standard"],
        capture_output=True, text=True, check=True,
    ).stdout.splitlines()
    changed = sorted(set(diff) | set(untracked))
    allowed_exact = {
        "AGENTS.md", "README.md",
        "docs/GOVERNANCE.md", "docs/PROJECT_MAP.md",
        "docs/STATUS.md", "docs/ARCHITECTURE.md", "docs/DECISIONS.md",
        "docs/ROADMAP.md", "docs/VALIDATION.md", "docs/EXPERIMENTS.md",
        "configs/notebook_release_registry.json",
        "configs/m25r_3_historical_migration.json",
        "scripts/verify_project_governance.py",
        "configs/m26_time_dependent_pairwise_survival.json",
        "scripts/run_m26_campaign.py",
        "configs/m27b_ecog_incremental_risk.json",
        "scripts/run_m27b_campaign.py",
        "configs/m28_knowledge_distillation.json",
        "scripts/run_m28_campaign.py",
        "configs/m29_treatment_conditional_survival.json",
        "scripts/run_m29_campaign.py",
        "configs/m29_1_stress_integrity_correction.json",
        "scripts/run_m29_1_campaign.py",
        "configs/k06_treatment_neutral_ensemble.json",
        "scripts/run_k06_refit.py",
        "scripts/generate_k06_notebook.py",
        "scripts/verify_k06_parity.py",
        "scripts/audit_k06_release.py",
        "configs/m30_competitive_reconstruction.json",
        "scripts/run_m30_campaign.py",
        "configs/m30_1_bootstrap_reporting_correction.json",
        "scripts/run_m30_1_correction.py",
        "configs/m31a_competitive_architecture_audit.json",
        "scripts/run_m31a_audit.py",
        "reports/m31b_proposed_protocol.json",
        "configs/m31b_independent_study_ensembles.json",
        "scripts/run_m31b_campaign.py",
        "configs/m32a_foundation_dependency_reassessment.json",
        "scripts/run_m32a_audit.py",
        "reports/m32b_proposed_protocol.json",
        "configs/m32b_catboost_kernel_competitive.json",
        "configs/kaggle_native_runtime_owner_observations.json",
        "scripts/run_m32b_campaign.py",
        *M33A_AUTHORIZED_EXACT,
        *M33B_AUTHORIZED_EXACT,
        *M34A_AUTHORIZED_EXACT,
        *M34A_1_AUTHORIZED_EXACT,
        K06_AUTHORIZED_NOTEBOOK_PATH,
    }
    allowed_prefixes = (
        "docs/governance/", "src/novartis_pfs/governance/", "tests/test_governance_",
        "tests/test_notebook_release_registry.py", "tests/test_historical_inventory_compatibility.py",
        "reports/m25r_3_", "reports/M25R_3_",
        "src/novartis_pfs/m26/", "tests/test_m26_", "reports/m26_", "reports/M26_",
        "src/novartis_pfs/m27b/", "tests/test_m27b_", "reports/m27b_", "reports/M27B_",
        "src/novartis_pfs/m28/", "tests/test_m28_", "reports/m28_", "reports/M28_",
        "src/novartis_pfs/m29/", "tests/test_m29_", "reports/m29_", "reports/M29_",
        "src/novartis_pfs/m29_1/", "tests/test_m29_1_", "reports/m29_1_", "reports/M29_1_",
        "src/novartis_pfs/deployment/k06_", "tests/test_k06_", "reports/k06_", "reports/K06_",
        "src/novartis_pfs/m30/", "tests/test_m30_", "reports/m30_", "reports/M30_",
        "src/novartis_pfs/m30_1/", "tests/test_m30_1_", "reports/m30_1_", "reports/M30_1_",
        "src/novartis_pfs/m31a/", "tests/test_m31a_", "reports/m31a_", "reports/M31A_",
        "src/novartis_pfs/m31b/", "tests/test_m31b_", "reports/m31b_", "reports/M31B_",
        "src/novartis_pfs/m32a/", "tests/test_m32a_", "reports/m32a_", "reports/M32A_",
        "src/novartis_pfs/m32b/", "tests/test_m32b_", "reports/m32b_", "reports/M32B_",
        *M33A_AUTHORIZED_NEW_PREFIXES,
        *M33B_AUTHORIZED_NEW_PREFIXES,
        *M34A_AUTHORIZED_NEW_PREFIXES,
        *M34A_1_AUTHORIZED_NEW_PREFIXES,
    )
    unauthorized = []
    for rel in changed:
        if (
            rel in migrated
            or rel in allowed_exact
            or any(rel.startswith(p) for p in allowed_prefixes)
            or rel in m26x_registered
            or rel in m27ar_check["registered_paths"]
            or rel in M27A_AUTHORIZED_EXACT
            or any(rel.startswith(p) for p in M27A_AUTHORIZED_NEW_PREFIXES)
            or rel in M27B_AUTHORIZED_EXACT
            or any(rel.startswith(p) for p in M27B_AUTHORIZED_NEW_PREFIXES)
            or rel in M28_AUTHORIZED_EXACT
            or any(rel.startswith(p) for p in M28_AUTHORIZED_NEW_PREFIXES)
            or rel in M29_AUTHORIZED_EXACT
            or any(rel.startswith(p) for p in M29_AUTHORIZED_NEW_PREFIXES)
            or rel in M29_1_AUTHORIZED_EXACT
            or any(rel.startswith(p) for p in M29_1_AUTHORIZED_NEW_PREFIXES)
            or rel in K06_AUTHORIZED_EXACT
            or any(rel.startswith(p) for p in K06_AUTHORIZED_NEW_PREFIXES)
            or rel in M30_AUTHORIZED_EXACT
            or any(rel.startswith(p) for p in M30_AUTHORIZED_NEW_PREFIXES)
            or rel in M30_1_AUTHORIZED_EXACT
            or any(rel.startswith(p) for p in M30_1_AUTHORIZED_NEW_PREFIXES)
            or rel in M31A_AUTHORIZED_EXACT
            or any(rel.startswith(p) for p in M31A_AUTHORIZED_NEW_PREFIXES)
            or rel in M31B_AUTHORIZED_EXACT
            or any(rel.startswith(p) for p in M31B_AUTHORIZED_NEW_PREFIXES)
            or rel in M32A_AUTHORIZED_EXACT
            or any(rel.startswith(p) for p in M32A_AUTHORIZED_NEW_PREFIXES)
            or rel in M32B_AUTHORIZED_EXACT
            or any(rel.startswith(p) for p in M32B_AUTHORIZED_NEW_PREFIXES)
            or rel in M33A_AUTHORIZED_EXACT
            or any(rel.startswith(p) for p in M33A_AUTHORIZED_NEW_PREFIXES)
            or rel in M33B_AUTHORIZED_EXACT
            or any(rel.startswith(p) for p in M33B_AUTHORIZED_NEW_PREFIXES)
            or rel in M34A_AUTHORIZED_EXACT
            or any(rel.startswith(p) for p in M34A_AUTHORIZED_NEW_PREFIXES)
            or rel in M34A_1_AUTHORIZED_EXACT
            or any(rel.startswith(p) for p in M34A_1_AUTHORIZED_NEW_PREFIXES)
        ):
            continue
        unauthorized.append(rel)
    assert unauthorized == [], unauthorized
    # No changed raw data, notebooks, artifacts or existing scientific reports/configs.
    for rel in changed:
        if rel in {K06_AUTHORIZED_NOTEBOOK_PATH, M34A_1_NOTEBOOK_PATH}:
            continue
        assert not rel.startswith(("data/", "notebooks/", "artifacts/", "kaggle_datasets/")), rel
    # Dedicated governance verification command passes end-to-end.
    proc = subprocess.run(
        [str(ROOT / ".venv/bin/python"), str(ROOT / "scripts/verify_project_governance.py"), "--json"],
        cwd=ROOT, capture_output=True, text=True, check=False,
    )
    assert proc.returncode == 0, proc.stderr[-1000:] + proc.stdout[-1000:]
    payload = json.loads(proc.stdout)
    assert payload["status"] == "PASS" and payload["all_checks_passed"] is True
    assert payload["summary"]["migration_entries"] == 24
    assert payload["summary"]["registered_notebooks"] == 16
    assert payload["summary"]["onboarding_questions_answered"] == 20
    assert payload["summary"]["m27b_deliverables_status"] == "PASS"
    assert payload["summary"]["m28_deliverables_status"] == "PASS"
    assert payload["summary"]["m29_deliverables_status"] == "PASS"
    assert payload["summary"]["m29_1_deliverables_status"] == "PASS"
    assert payload["summary"]["k06_deliverables_status"] == "PASS"
    assert payload["summary"]["k06_verified_report_count"] == len(K06_AUTHORIZED_REPORT_PATHS)
    assert payload["summary"]["k06_registry_entry_verified"] is True
    assert payload["summary"]["m30_deliverables_status"] == "PASS"
    assert payload["summary"]["m30_verified_report_count"] == len(M30_AUTHORIZED_REPORT_PATHS)
    assert payload["summary"]["m30_1_deliverables_status"] == "PASS"
    assert payload["summary"]["m30_1_verified_report_count"] == len(M30_1_AUTHORIZED_REPORT_PATHS)
    assert payload["summary"]["m30_1_cross_report_consistency_status"] == "PASS"
    assert payload["summary"]["m30_1_cross_report_consistency_contract_enforced"] is True
    assert payload["summary"]["m31a_deliverables_status"] == "PASS"
    assert payload["summary"]["m31a_verified_report_count"] == len(M31A_AUTHORIZED_REPORT_PATHS)
    assert payload["summary"]["m31a_internal_consistency_status"] == "PASS"
    assert payload["summary"]["m31a_protected_evidence_status"] == "PASS"
    assert payload["summary"]["m31b_deliverables_status"] == "PASS"
    assert payload["summary"]["m31b_verified_report_count"] == len(M31B_AUTHORIZED_REPORT_PATHS)
    assert payload["summary"]["m31b_cross_report_consistency_status"] == "PASS"
    assert payload["summary"]["m31b_protected_evidence_status"] == "PASS"
    assert payload["summary"]["m31b_final_scientific_status"] in {
        "M31B_MULTIPLE_COMPETITIVE_ARCHITECTURES_IDENTIFIED",
        "M31B_REGISTRY_IMPROVEMENT_IDENTIFIED",
        "M31B_PORTABILITY_CANDIDATE_IDENTIFIED",
        "M31B_EXPERIMENTAL_SUBMISSION_REVIEW_RECOMMENDED",
        "M31B_NO_COMPETITIVE_ARCHITECTURE_IDENTIFIED",
    }
    assert payload["summary"]["m32a_deliverables_status"] == "PASS"
    assert payload["summary"]["m32a_verified_report_count"] == len(M32A_AUTHORIZED_REPORT_PATHS)
    assert payload["summary"]["m32a_internal_consistency_status"] == "PASS"
    assert payload["summary"]["m32a_protected_evidence_status"] == "PASS"
    assert payload["summary"]["m32a_final_status"] in {
        "M32A_IMMEDIATELY_EXECUTABLE_OPPORTUNITY_IDENTIFIED",
        "M32A_CONDITIONAL_DEPENDENCY_OPPORTUNITY",
        "M32A_CONDITIONAL_GPU_OPPORTUNITY",
        "M32A_LICENSE_OR_ASSET_CLEARANCE_REQUIRED",
        "M32A_OWNER_RUNTIME_DIAGNOSTICS_REQUIRED",
        "M32A_NO_MATERIAL_NEW_OPPORTUNITY",
        "M32A_PARTIAL_EXTERNAL_VERIFICATION",
        "M32A_BLOCKED",
    }
    assert payload["summary"]["m32b_deliverables_status"] == "PASS"
    assert payload["summary"]["m32b_verified_report_count"] == len(M32B_AUTHORIZED_REPORT_PATHS)
    assert payload["summary"]["m32b_internal_consistency_status"] == "PASS"
    assert payload["summary"]["m32b_protected_evidence_status"] == "PASS"
    assert payload["summary"]["m32b_final_scientific_status"] in {
        "M32B_MULTIPLE_COMPETITIVE_CANDIDATES_IDENTIFIED",
        "M32B_REGISTRY_IMPROVEMENT_IDENTIFIED",
        "M32B_PORTABILITY_CANDIDATE_IDENTIFIED",
        "M32B_EXPERIMENTAL_SUBMISSION_REVIEW_RECOMMENDED",
        "M32B_NO_COMPETITIVE_CANDIDATE_IDENTIFIED",
    }
    assert payload["summary"]["m33a_deliverables_status"] == "PASS"
    assert payload["summary"]["m33a_verified_report_count"] == len(M33A_AUTHORIZED_REPORT_PATHS)
    assert payload["summary"]["m33a_final_status"] in {
        "M33A_DISTINCT_TEMPORAL_INFORMATION_IDENTIFIED",
        "M33A_LIMITED_TEMPORAL_INFORMATION_IDENTIFIED",
        "M33A_TEMPORAL_INFORMATION_ALREADY_REPRESENTED",
        "M33A_INSUFFICIENT_LONGITUDINAL_SUPPORT",
        "M33A_BLOCKED_INTEGRITY_OR_BUDGET",
    }
    assert payload["summary"]["m33b_deliverables_status"] == "PASS"
    assert payload["summary"]["m33b_verified_report_count"] == len(M33B_AUTHORIZED_REPORT_PATHS)
    assert payload["summary"]["m33b_internal_consistency_status"] == "PASS"
    assert payload["summary"]["m33b_protected_evidence_status"] == "PASS"
    assert payload["summary"]["m33b_final_status"] in {
        "M33B_TEMPORAL_PREDICTIVE_SIGNAL_IDENTIFIED",
        "M33B_SECONDARY_TEMPORAL_SIGNAL_REQUIRES_REVIEW",
        "M33B_DISTINCT_INFORMATION_WITHOUT_COMPETITIVE_GAIN",
        "M33B_TEMPORAL_SIGNAL_EXPLAINED_BY_CONTROLS",
        "M33B_PARTIAL_CAMPAIGN_RESUMABLE",
        "M33B_BLOCKED_INTEGRITY_OR_RUNTIME",
    }
    assert payload["summary"]["m34a_deliverables_status"] == "PASS"
    assert payload["summary"]["m34a_verified_report_count"] == len(M34A_AUTHORIZED_REPORT_PATHS)
    assert payload["summary"]["m34a_internal_consistency_status"] == "PASS"
    assert payload["summary"]["m34a_protected_evidence_status"] == "PASS"
    assert payload["summary"]["m34a_k07_generated"] is False
    assert payload["summary"]["m34a_final_status"] in {
        "M34A_EXACT_REPLICATION_READY_FOR_MANUAL_KAGGLE_EXECUTION",
        "M34A_REPLICATION_READY_WITH_DOCUMENTED_DEVIATIONS",
        "M34A_BLOCKED_ASSET_OR_RUNTIME_REQUIREMENT",
        "M34A_BLOCKED_COMPLIANCE_OR_AUTHORIZATION",
        "M34A_REPLICATION_PARITY_FAILED",
    }
    assert payload["summary"]["m34a_1_deliverables_status"] == "PASS"
    assert payload["summary"]["m34a_1_verified_report_count"] == len(M34A_1_AUTHORIZED_REPORT_PATHS)
    assert payload["summary"]["m34a_1_internal_consistency_status"] == "PASS"
    assert payload["summary"]["m34a_1_protected_evidence_status"] == "PASS"
    assert payload["summary"]["m34a_1_notebook_sha256"] == "de97905ae0b49a4f782f5f3f251ef088c9a90869b99ed190816f35e5ac7f7665"
    assert payload["summary"]["m34a_1_execution_modes_supported"] == ["MODE_DISCOVERY", "MODE_VERIFIED_RUNTIME"]
    assert payload["summary"]["m34a_1_actual_local_pretrained_stack_verified"] is False
    assert payload["summary"]["m34a_1_final_status"] in {
        "M34A_1_READY_FOR_KAGGLE_DISCOVERY",
        "M34A_1_READY_FOR_KAGGLE_VERIFIED_RUNTIME",
        "M34A_1_PRETRAINED_STACK_VERIFIED_LOCALLY",
        "M34A_1_BLOCKED_SECURITY_OR_LICENSE",
        "M34A_1_TECHNICAL_FAILURE",
    }


def test_m27ar_artifact_registration_rejects_unknown_mutated_and_symlinked_paths(tmp_path: Path) -> None:
    for relative in M27AR_PATHS | {M27AR_MANIFEST_PATH}:
        output = tmp_path / relative
        output.parent.mkdir(parents=True, exist_ok=True)
        output.write_bytes((ROOT / relative).read_bytes())
    assert verify_m27ar_artifacts(tmp_path)["status"] == "PASS"

    for file in ("unexpected.md", "data.csv", "notebook.ipynb", "weights.bin"):
        rogue = tmp_path / "reports/m27ar" / file
        rogue.write_text("unregistered", encoding="utf-8")
        assert verify_m27ar_artifacts(tmp_path)["status"] == "FAIL"
        rogue.unlink()

    phase_one = tmp_path / M27AR_PHASE_ONE_PATH
    assert phase_one.is_file()
    phase_one.write_bytes(phase_one.read_bytes() + b"\n")
    assert "SHA-256 mismatch" in verify_m27ar_artifacts(tmp_path)["failures"][0]
    phase_one.unlink()
    phase_one.symlink_to(ROOT / M27AR_PHASE_ONE_PATH)
    assert "symlink rejected" in verify_m27ar_artifacts(tmp_path)["failures"][0]
